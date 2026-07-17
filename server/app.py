"""FastAPI backend for the testpaper bbox + Q&A demo.

Endpoints:
    POST /api/upload        multipart image -> {session_id, image_url, size}
    POST /api/ask           {session_id, question} -> {answer, crops, pipeline, log}
    GET  /uploads/...       serve the uploaded paper image
    GET  /crops/...         serve cropped question images
    GET  /                  the single-page frontend

The whole engine is the hardcoded glm-5v-turbo workflow: on /ask it first
crops the relevant objective questions, then answers using those crops.
"""

from __future__ import annotations

import json
import queue
import shutil
import sys
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

# Make the sibling `workflow` package importable when run from anywhere.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from workflow import answer_with_crops, run_bbox_pipeline  # noqa: E402
from workflow.crop import crop_boxes  # noqa: E402
from workflow.glm_client import call_glm, call_glm_stream  # noqa: E402
from workflow.tamil_ocr import run_tamil_ocr  # noqa: E402

DATA_DIR = _ROOT / "server" / "_data"
UPLOAD_DIR = DATA_DIR / "uploads"
CROP_DIR = DATA_DIR / "crops"
STATIC_DIR = Path(__file__).resolve().parent / "static"

for d in (UPLOAD_DIR, CROP_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Testpaper BBox Q&A", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")
app.mount("/crops", StaticFiles(directory=str(CROP_DIR)), name="crops")

# In-memory session store: session_id -> {"image_path": str}
_SESSIONS: dict[str, dict] = {}

_ALLOWED_EXT = {".png", ".jpg", ".jpeg"}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.post("/api/upload")
async def upload(image: UploadFile) -> JSONResponse:
    ext = Path(image.filename or "").suffix.lower()
    if ext not in _ALLOWED_EXT:
        raise HTTPException(400, f"Only {sorted(_ALLOWED_EXT)} supported, got {ext or 'unknown'}")

    session_id = uuid.uuid4().hex[:12]
    # glm-5v-turbo accepts jpg/jpeg/png; normalize to JPEG — PNG on photos
    # easily blows past the 5MB API limit (a 5MB phone-JPG becomes ~10MB PNG).
    raw_path = UPLOAD_DIR / f"{session_id}_raw{ext}"
    with raw_path.open("wb") as f:
        shutil.copyfileobj(image.file, f)

    try:
        img = Image.open(raw_path).convert("RGB")
    except Exception as e:
        raw_path.unlink(missing_ok=True)
        raise HTTPException(400, f"Cannot read image: {e}")

    jpg_path = UPLOAD_DIR / f"{session_id}.jpg"
    img.save(jpg_path, "JPEG", quality=85, optimize=True)
    if raw_path != jpg_path:
        raw_path.unlink(missing_ok=True)

    _SESSIONS[session_id] = {"image_path": str(jpg_path)}
    return JSONResponse(
        {
            "session_id": session_id,
            "image_url": f"/uploads/{jpg_path.name}",
            "size": {"width": img.width, "height": img.height},
        }
    )


@app.post("/api/ask")
async def ask(session_id: str = Form(...), question: str = Form(...)) -> JSONResponse:
    payload = _run_ask_collect(session_id, question)
    return JSONResponse(payload)


@app.post("/api/ask_stream")
async def ask_stream(session_id: str = Form(...), question: str = Form(...)) -> StreamingResponse:
    """Same as /api/ask but streams progress as newline-delimited JSON.

    Each line is a JSON event: {"type": "log"|"crops"|"answer"|"done"|"error", ...}.
    The frontend renders logs live and shows crops before the slow answer call,
    so a 1–3 minute request never looks frozen.
    """
    sess = _SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(404, "Session not found. Please upload an image first.")
    q = (question or "").strip()
    if not q:
        raise HTTPException(400, "Question cannot be empty.")

    events: "queue.Queue[dict | None]" = queue.Queue()

    def emit(evt: dict) -> None:
        events.put(evt)

    def worker() -> None:
        try:
            _run_ask(session_id, q, emit)
        except Exception as e:  # pragma: no cover - defensive
            emit({"type": "error", "msg": f"Internal server error: {e}"})
        finally:
            events.put(None)  # sentinel: stream finished

    threading.Thread(target=worker, daemon=True).start()

    def generate():
        while True:
            evt = events.get()
            if evt is None:
                break
            yield json.dumps(evt, ensure_ascii=False) + "\n"

    return StreamingResponse(
        generate(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


_DIRECT_PROMPT = (
    "First, observe how many questions there are in total. "
    "For each question, think carefully and analyze it thoroughly — "
    "at minimum, carefully read the question's surrounding context and "
    "work out the logic. Answering is not about speed; it is about "
    "double-checking repeatedly, then thinking through each question carefully. "
    "Take them one at a time, and do not get distracted."
)

QUESTION_THRESHOLD = 10  # exposed to the router model via the prompt

# Languages that trigger the OCR-augmented path. ocr_tamil is Tamil-specific
# but we run it anyway for Jawi; the frontend OCR box lets the user see when
# it produces garbage.
_OCR_LANGUAGES = ("tamil", "jawi")

_ROUTE_PROMPT = (
    f"Look at this test paper image. You must decide TWO things.\n\n"
    f"1) ROUTE: Count the distinct questions (every numbered or bulleted "
    f"question stem). If there are {QUESTION_THRESHOLD} or fewer, the route "
    f"is 'direct'. If there are more, the route is 'workflow'.\n"
    f"2) LANGUAGE: Identify the PRIMARY script/language used in the question "
    f"text. If it is Tamil, output 'tamil'. If it is Jawi (Arabic-script "
    f"Malay), output 'jawi'. Otherwise output 'other'.\n\n"
    f"Output EXACTLY two lines, nothing else:\n"
    f"  line 1: direct | workflow\n"
    f"  line 2: tamil | jawi | other\n"
    f"No punctuation, no extra text, no explanation."
)


def _build_direct_prompt(user_q: str) -> str:
    user_q = (user_q or "").strip()
    if not user_q:
        return _DIRECT_PROMPT
    return (
        f"{_DIRECT_PROMPT}\n\n"
        f"User question: {user_q}\n"
        "Reply in the same language as the user's question."
    )


def _build_tamil_prompt(user_q: str, ocr_text: str) -> str:
    """Prompt for the tamil path: pass the OCR text in alongside the image.

    GLM-5v-turbo's vision is unreliable on Tamil script; the OCR-extracted
    text (from ocr_tamil) gives the model the question content directly.
    The model should still consult the image for layout/diagrams.
    """
    user_q = (user_q or "").strip()
    base = (
        "This test paper image is written in a non-Latin script (Tamil or "
        "similar) that the vision model may not read reliably. Below is "
        "OCR-extracted text from the SAME image. Use BOTH the image and the "
        "OCR text to understand the questions — the OCR gives you the words, "
        "the image gives you layout, numbering, diagrams, and handwriting "
        "context.\n\n"
        "For each question: read carefully, work out the logic, and double-"
        "check before answering. Take them one at a time.\n\n"
        "=== OCR-extracted text (one segment per line) ===\n"
        f"{ocr_text}\n"
        "=== End of OCR text ==="
    )
    if user_q:
        base += (
            f"\n\nUser question: {user_q}\n"
            "Reply in the same language as the user's question."
        )
    return base


def _route_decision(image_path: str) -> tuple[str, str]:
    """Quick glm-5v-turbo call (thinking OFF, low temperature) that returns
    ``(route, language)``. ``route`` is 'direct' or 'workflow'; ``language``
    is 'tamil', 'jawi', or 'other'. Falls back to ('workflow', 'other') if
    the call fails or the output can't be parsed.
    """
    res = call_glm(
        [image_path], _ROUTE_PROMPT,
        thinking=False, temperature=0.2, max_tokens=512,
    )
    if not res.get("success"):
        return "workflow", "other"

    text = (res.get("content") or "").strip().lower()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    route = "workflow"
    language = "other"
    for ln in lines:
        # Be tolerant: the model may write "route: direct" or similar.
        if "direct" in ln and "workflow" not in ln:
            route = "direct"
        elif "workflow" in ln and "direct" not in ln:
            route = "workflow"
        if "tamil" in ln:
            language = "tamil"
        elif "jawi" in ln:
            language = "jawi"
    return route, language


def _run_ask(session_id: str, question: str, emit) -> None:
    """Core engine: quick route + language check, then dispatch.

    Tamil/Jawi path takes precedence over direct/workflow — the OCR step
    gives the model reliable text that its vision can't read on its own.
    """
    sess = _SESSIONS.get(session_id)
    if not sess:
        emit({"type": "error", "msg": "Session not found. Please upload an image first."})
        return
    image_path = sess["image_path"]

    def _log(msg: str) -> None:
        emit({"type": "log", "msg": msg})

    # ---- Step 1: ask the model for route + language (thinking OFF) ----
    _log("Step 1 · Routing decision (glm-5v-turbo, thinking OFF)…")
    route, language = _route_decision(image_path)
    _log(f"Route: {route.upper()}  ·  Language: {language.upper()}.")

    emit({"type": "meta", "route": route, "language": language})

    # ---- Step 2: dispatch — OCR path wins for Tamil/Jawi ----
    if language in _OCR_LANGUAGES:
        _log(f"Language is {language.upper()} — taking the OCR-augmented path.")
        if language == "jawi":
            _log("Note: ocr_tamil is Tamil-specific; OCR for Jawi may be unreliable.")
        _run_tamil_path(image_path, question, emit, _log)
    elif route == "direct":
        _run_direct_path(image_path, question, emit, _log, None)
    else:
        _run_workflow_path(image_path, session_id, question, emit, _log)

    emit({"type": "done"})


def _run_direct_path(image_path: str, question: str, emit, _log, count) -> None:
    """Direct path: stream glm-5v-turbo on the full image with thinking ON.

    Emits incremental thinking_delta / content_delta events as the model
    produces them, then a final answer event carrying usage metadata.
    """
    _log("Step 2 · Direct call · glm-5v-turbo on the full image "
         "(thinking ON, streaming)…")
    prompt = _build_direct_prompt(question)
    _stream_glm_answer(image_path, prompt, emit, _log, label="Direct call")


def _stream_glm_answer(image_path: str, prompt: str, emit, _log, label: str) -> None:
    """Shared streaming loop for direct/tamil paths.

    Emits thinking_delta / content_delta as chunks arrive, then a final
    answer event with usage. On stream error, emits an answer event with
    `error` set so the frontend can surface it.
    """
    thinking_acc: list[str] = []
    content_acc: list[str] = []
    usage: dict = {}
    for chunk in call_glm_stream([image_path], prompt, thinking=True):
        ct = chunk.get("type")
        if ct == "thinking_delta":
            thinking_acc.append(chunk["text"])
            emit({"type": "thinking_delta", "text": chunk["text"]})
        elif ct == "content_delta":
            content_acc.append(chunk["text"])
            emit({"type": "content_delta", "text": chunk["text"]})
        elif ct == "done":
            usage = chunk.get("usage", {}) or {}
        elif ct == "error":
            emit({"type": "answer", "content": "".join(content_acc),
                  "thinking": "".join(thinking_acc) or None,
                  "error": chunk.get("error", "Unknown error")})
            _log(f"{label} failed: {chunk.get('error')}")
            return
    emit({
        "type": "answer",
        "content": "".join(content_acc),
        "thinking": "".join(thinking_acc) or None,
        "usage": usage,
    })
    _log(f"Done — {label} streamed.")


def _run_tamil_path(image_path: str, question: str, emit, _log) -> None:
    """Tamil/Jawi path: OCR the image, then stream glm-5v-turbo with the
    image + OCR text together.

    The OCR text compensates for GLM's weak Tamil-script reading; the image
    is still passed so the model can use layout, numbering, diagrams.
    """
    _log("Step 2 · Tamil path · running ocr_tamil (CRAFT + PARSEQ)…")
    _log("(First call downloads ~270MB of weights and can take ~85s; "
         "later calls run in ~10s.)")
    ocr = run_tamil_ocr(image_path, timeout=240)

    emit({
        "type": "ocr_result",
        "success": bool(ocr.get("success")),
        "segments": ocr.get("segments") or [],
        "text": ocr.get("text") or "",
        "error": ocr.get("error"),
    })

    if not ocr.get("success"):
        _log(f"⚠ OCR failed: {ocr.get('error')}; falling back to direct path.")
        _run_direct_path(image_path, question, emit, _log, None)
        return

    segments = ocr.get("segments") or []
    ocr_text = "\n".join(segments)
    _log(f"OCR done: {len(segments)} segment(s), {len(ocr_text)} chars. "
        "Streaming glm-5v-turbo with image + OCR text (thinking ON)…")

    prompt = _build_tamil_prompt(question, ocr_text)
    _stream_glm_answer(image_path, prompt, emit, _log, label="Tamil path")


def _run_workflow_path(image_path: str, session_id: str, question: str, emit, _log) -> None:
    """Workflow path: bbox pipeline → crop → parallel per-question answer."""
    # 1) crop first — run the bbox workflow.
    try:
        pipeline = run_bbox_pipeline(image_path, question, log=_log)
    except Exception as e:
        emit({"type": "error", "msg": f"Cropping pipeline failed: {e}"})
        return

    emit({"type": "meta", "targets": pipeline.targets, "notes": pipeline.notes})

    # 2) crop each question's boxes to disk.
    session_crop_dir = CROP_DIR / session_id
    session_crop_dir.mkdir(parents=True, exist_ok=True)
    ask_id = uuid.uuid4().hex[:6]

    crops_payload: list[dict] = []
    crop_groups: list[tuple[str, list[str]]] = []
    answer_qs: list[int] = []

    for qr in pipeline.questions:
        if not qr.boxes:
            crops_payload.append({"q": qr.q, "type": qr.type, "error": qr.error, "images": []})
            continue
        prefix = f"{ask_id}_q{qr.q}"
        try:
            saved = crop_boxes(image_path, qr.boxes, str(session_crop_dir), prefix)
        except Exception as e:
            crops_payload.append({"q": qr.q, "type": qr.type, "error": f"Cropping failed: {e}", "images": []})
            continue

        images = []
        group_paths: list[str] = []
        for part_idx, item in enumerate(saved):
            url = f"/crops/{session_id}/{item['filename']}"
            group_paths.append(item["path"])
            role = _part_role(qr, part_idx, len(saved))
            images.append(
                {
                    "url": url,
                    "filename": item["filename"],
                    "box_norm": item["box_norm"],
                    "box_px": item["box_px"],
                    "size": item["size"],
                    "role": role,
                }
            )
        crops_payload.append(
            {"q": qr.q, "type": qr.type, "reason": qr.reason, "error": None, "images": images}
        )
        # All crops for this question go to ONE parallel call (handles cross-column
        # questions: both halves seen together so the model can answer).
        crop_groups.append((f"Q{qr.q}", group_paths))
        answer_qs.append(qr.q)

    # Push crops to the client BEFORE the slow answer call.
    emit({"type": "crops", "crops": crops_payload})

    # 3) answer using the crops — stream per-question answers as they complete.
    if crop_groups:
        total_crops = sum(len(p) for _, p in crop_groups)
        _log(f"Answering from {len(crop_groups)} question(s) / {total_crops} crop(s) (parallel, may take 30–90s)…")

        _not_relevant = "Not relevant to this question"

        def _on_answer(idx: int, res: dict) -> None:
            q_num = answer_qs[idx] if idx < len(answer_qs) else None
            content = res.get("content", "") if res.get("success") else ""
            relevant = bool(content) and not content.strip().startswith(_not_relevant)
            emit({
                "type": "answer",
                "q": q_num,
                "q_label": crop_groups[idx][0],
                "content": content,
                "relevant": relevant,
                "thinking": res.get("thinking") if res.get("success") else None,
                "error": res.get("error") if not res.get("success") else None,
            })

        ans = answer_with_crops(crop_groups, question, log=_log, on_result=_on_answer)
        if not ans.get("success"):
            _log(f"Answering failed: {ans.get('error')}")
    else:
        emit({"type": "answer", "answer": "", "thinking": None})
        _log("No questions were cropped successfully; cannot answer.")


def _run_ask_collect(session_id: str, question: str) -> dict:
    """Non-streaming variant: run the engine and collect all events into one payload."""
    payload: dict = {
        "session_id": session_id,
        "question": question,
        "targets": [],
        "answers": [],
        "crops": [],
        "notes": [],
        "log": [],
        "route": None,
        "language": None,
        "ocr": None,
    }
    error_holder: dict = {}

    def emit(evt: dict) -> None:
        t = evt.get("type")
        if t == "log":
            payload["log"].append(evt["msg"])
        elif t == "meta":
            if "route" in evt:
                payload["route"] = evt["route"]
            if "language" in evt:
                payload["language"] = evt["language"]
            payload["targets"] = evt.get("targets", []) or payload["targets"]
            payload["notes"] = evt.get("notes", []) or payload["notes"]
        elif t == "ocr_result":
            payload["ocr"] = {
                "success": evt.get("success"),
                "segments": evt.get("segments") or [],
                "text": evt.get("text") or "",
                "error": evt.get("error"),
            }
        elif t == "crops":
            payload["crops"] = evt.get("crops", [])
        elif t == "answer":
            # Per-question answer event (streamed from answer_with_crops).
            if "q" in evt:
                payload["answers"].append({
                    "q": evt.get("q"),
                    "q_label": evt.get("q_label"),
                    "content": evt.get("content", ""),
                    "relevant": evt.get("relevant", False),
                    "thinking": evt.get("thinking"),
                    "error": evt.get("error"),
                })
            else:
                # Legacy single-answer fallback (no crops case).
                payload["answers"].append({
                    "q": None, "q_label": None,
                    "content": evt.get("answer", ""),
                    "relevant": bool(evt.get("answer", "")),
                    "thinking": evt.get("thinking"),
                    "error": None,
                })
        elif t == "error":
            error_holder["msg"] = evt["msg"]

    sess = _SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(404, "Session not found. Please upload an image first.")
    q = (question or "").strip()
    if not q:
        raise HTTPException(400, "Question cannot be empty.")

    _run_ask(session_id, q, emit)
    if error_holder:
        raise HTTPException(500, error_holder["msg"])
    return payload


def _part_role(qr, part_idx: int, total: int) -> str:
    """Human label for a crop part (mainly for cross-column stem/options)."""
    if len(qr.boxes) > 1 and total == 2:
        return "Stem" if part_idx == 0 else "Options"
    return ""


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "sessions": len(_SESSIONS)}
