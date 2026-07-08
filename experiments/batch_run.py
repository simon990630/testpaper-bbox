"""Concurrent batch-run of the bbox pipeline.

Two-stage pipeline with separate rate limiters:
  Stage 1  GLM-OCR layout_parsing     (~4 concurrent — OCR has lower ceiling)
  Stage 2  glm-5v-turbo bbox parsing  (~25 concurrent)

Each image flows: OCR pool -> LLM pool. Pre-computed OCR is passed via
``run_bbox_pipeline(ocr_result=...)`` so the LLM call skips redundant OCR.

Outputs per image (under runs_v2/<slug>__<stem>/):
  - overlay.png   single=red, multi-box=blue, group=green, error=gray
  - q{N}[_{i}].png crops
  - result.json   full per-question payload

Plus runs_v2/_summary_v2.json.

Usage:
    python batch_run.py
"""
from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path("/Users/zhangjun/zj_code/YTL-Simon/testpaper-ground")
sys.path.insert(0, str(ROOT / "testpaper-bbox"))

from workflow.crop import crop_boxes, denormalize  # noqa: E402
from workflow.glm_client import call_layout_parsing  # noqa: E402
from workflow.pipeline import run_bbox_pipeline  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SOURCE_DIRS = [
    (ROOT / "testpaper_data" / "objective",                                                            "objective"),
    (ROOT / "testpaper_data" / "subjective",                                                           "subjective"),
    (ROOT / "testpaper_data" / "Test Sample 2 (2nd of June 2026)" / "objective" / "convert_to_8MB",    "sample2"),
    (ROOT / "testpaper_data" / "Structured & Essay Question Samples",                                  "structured"),
    (ROOT / "testpaper_data" / "primary_test_data",                                                    "primary"),
    (ROOT / "testpaper_data" / "shannon_0708",                                                         "shannon"),
]
STANDALONE_IMAGES = [
    (ROOT / "testpaper_data" / "homework-1783293622.jpg", "standalone"),
    (ROOT / "testpaper_data" / "IMG_1324.jpg",            "standalone"),
]

RUNS_DIR     = ROOT / "runs_v9"
OCR_LANGUAGE = "MAL"
OCR_WORKERS  = 2    # GLM-OCR has tight rate limit (~10 RPM); keep low
LLM_WORKERS  = 25   # glm-5v-turbo concurrency
OCR_RETRY_BACKOFFS = [10, 30, 60]  # seconds, retry on 429 / network errors

COLOR_SINGLE = (230, 30, 30, 200)
COLOR_MULTI  = (40, 110, 230, 200)
COLOR_GROUP  = (60, 170, 90, 200)
COLOR_ERR    = (120, 120, 120, 200)

PRINT_LOCK = threading.Lock()


def _log(msg: str) -> None:
    with PRINT_LOCK:
        print(msg, flush=True)


def _page_name(slug: str, img_path: Path) -> str:
    return f"{slug}__{img_path.stem}"


def _draw_overlay(img_path: Path, questions: list, out_path: Path) -> None:
    img = Image.open(img_path).convert("RGBA")
    W, H = img.size
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for qr in questions:
        if not qr.boxes:
            color = COLOR_ERR
        elif len(qr.boxes) > 1:
            color = COLOR_MULTI
        elif qr.type == "group":
            color = COLOR_GROUP
        else:
            color = COLOR_SINGLE
        for box in qr.boxes:
            x1, y1, x2, y2 = denormalize(box, W, H)
            d.rectangle([x1, y1, x2, y2], outline=color, width=max(4, W // 400))
            d.text((x1 + 6, y1 + 4), f"Q{qr.q}", fill=color)
    out = Image.alpha_composite(img, overlay).convert("RGB")
    out.save(out_path)


def _save_result_json(out_dir: Path, img_path: Path, result, error: str | None) -> None:
    W, H = Image.open(img_path).size
    questions_payload = []
    for qr in (result.questions if result else []):
        if not qr.boxes:
            questions_payload.append({"q": qr.q, "type": qr.type, "error": qr.error, "crops": []})
            continue
        saved = crop_boxes(str(img_path), qr.boxes, str(out_dir), f"q{qr.q}")
        questions_payload.append({
            "q": qr.q, "type": qr.type, "reason": qr.reason,
            "boxes_norm": qr.boxes,
            "boxes_px": [denormalize(b, W, H) for b in qr.boxes],
            "crops": [
                {"filename": s["filename"], "box_norm": s["box_norm"], "box_px": s["box_px"]}
                for s in saved
            ],
        })
    payload = {
        "image": str(img_path),
        "page": {"width": W, "height": H},
        "targets": list(result.targets) if result else [],
        "notes": list(result.notes) if result else ([f"PIPELINE ERROR: {error}"] if error else []),
        "questions": questions_payload,
    }
    (out_dir / "result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))


def _collect_images() -> list[tuple[Path, str]]:
    cases: list[tuple[Path, str]] = []
    for src_dir, slug in SOURCE_DIRS:
        if not src_dir.exists():
            _log(f"!! source dir missing: {src_dir}")
            continue
        cases.extend(
            (p, slug)
            for p in sorted(src_dir.iterdir())
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"} and not p.name.startswith(".")
        )
    cases.extend((p, slug) for p, slug in STANDALONE_IMAGES if p.exists())
    return cases


# ---------------------------------------------------------------------------
# Stage workers
# ---------------------------------------------------------------------------
def _ocr_worker(img_path: Path) -> tuple[Path, dict | None, str | None]:
    last_err: str | None = None
    for attempt, backoff in enumerate([0] + OCR_RETRY_BACKOFFS):
        if backoff:
            _log(f"  [{img_path.name}] OCR retry attempt {attempt} after {backoff}s backoff")
            time.sleep(backoff)
        try:
            ocr = call_layout_parsing(str(img_path), language=OCR_LANGUAGE)
            return img_path, ocr, None
        except Exception as e:
            last_err = str(e)
            # Retry only on rate-limit / transient network; bail on size errors etc.
            if "429" not in last_err and "Too Many Requests" not in last_err:
                break
    return img_path, None, last_err


def _llm_worker(img_path: Path, slug: str, ocr: dict) -> tuple[Path, str, object, str | None]:
    page_name = _page_name(slug, img_path)
    try:
        result = run_bbox_pipeline(
            str(img_path), "all",
            language=OCR_LANGUAGE,
            ocr_result=ocr,
            log=lambda m, _pn=page_name: _log(f"  [{_pn}] {m}"),
        )
        return img_path, slug, result, None
    except Exception as e:
        return img_path, slug, None, str(e)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    cases = _collect_images()
    _log(f"=== {len(cases)} images | OCR×{OCR_WORKERS} LLM×{LLM_WORKERS} | -> {RUNS_DIR} ===\n")

    summary_by_path: dict[Path, dict] = {}

    # ----- Stage 1: OCR (limited concurrency) -----
    ocr_results: dict[Path, dict | None] = {}
    t_ocr_start = time.time()
    with ThreadPoolExecutor(max_workers=OCR_WORKERS, thread_name_prefix="ocr") as pool:
        futures = {pool.submit(_ocr_worker, p): p for p, _ in cases}
        for i, fut in enumerate(as_completed(futures), 1):
            img_path, ocr, err = fut.result()
            slug = next(s for p, s in cases if p == img_path)
            ocr_results[img_path] = ocr
            page_name = _page_name(slug, img_path)
            if err:
                _log(f"[{i:>2}/{len(cases)}] [{page_name}] OCR FAILED: {err}")
                summary_by_path[img_path] = {
                    "page": page_name, "image": str(img_path),
                    "error": f"OCR: {err}", "questions": 0, "boxes": 0,
                    "types": [], "multi": [],
                }
            else:
                n_blocks = len(ocr.get("layout_details", [None])[0] or []) if ocr else 0
                _log(f"[{i:>2}/{len(cases)}] [{page_name}] OCR ok ({n_blocks} blocks)")
    _log(f"\n--- Stage 1 OCR done in {time.time()-t_ocr_start:.1f}s ---\n")

    # ----- Stage 2: LLM (high concurrency) -----
    t_llm_start = time.time()
    pending = [(p, s) for p, s in cases if ocr_results.get(p) is not None]
    completed = 0
    total = len(pending)
    with ThreadPoolExecutor(max_workers=LLM_WORKERS, thread_name_prefix="llm") as pool:
        futures = {
            pool.submit(_llm_worker, p, s, ocr_results[p]): p
            for p, s in pending
        }
        for fut in as_completed(futures):
            completed += 1
            img_path, slug, result, err = fut.result()
            page_name = _page_name(slug, img_path)
            out_dir = RUNS_DIR / page_name
            out_dir.mkdir(parents=True, exist_ok=True)

            _save_result_json(out_dir, img_path, result, err)
            if result and result.questions:
                try:
                    _draw_overlay(img_path, result.questions, out_dir / "overlay.png")
                except Exception as draw_err:
                    _log(f"  [{page_name}] overlay draw failed: {draw_err}")

            if err:
                _log(f"[{completed:>2}/{total}] [{page_name}] LLM FAILED: {err}")
                summary_by_path[img_path] = {
                    "page": page_name, "image": str(img_path),
                    "error": f"LLM: {err}", "questions": 0, "boxes": 0,
                    "types": [], "multi": [],
                }
            else:
                qs_with_boxes = [q for q in result.questions if q.boxes]
                n_q = len(qs_with_boxes)
                n_box = sum(len(q.boxes) for q in qs_with_boxes)
                multi = [q.q for q in qs_with_boxes if len(q.boxes) > 1]
                types = sorted({q.type for q in qs_with_boxes})
                _log(f"[{completed:>2}/{total}] [{page_name}] {n_q} q, {n_box} boxes, "
                     f"types={types} multi={multi}")
                summary_by_path[img_path] = {
                    "page": page_name, "image": str(img_path),
                    "questions": n_q, "boxes": n_box,
                    "types": types, "multi": multi,
                    "notes": list(result.notes),
                }
    _log(f"\n--- Stage 2 LLM done in {time.time()-t_llm_start:.1f}s ---\n")

    # Preserve input order in summary
    summary = [summary_by_path[p] for p, _ in cases if p in summary_by_path]

    (RUNS_DIR / "_summary_v2.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    _log(f"Wrote {RUNS_DIR / '_summary_v2.json'} ({len(summary)} pages)\n")

    _log("=== SUMMARY ===")
    _log(f"{'page':<55} {'q':>3} {'box':>4} {'multi':<10} {'types':<25}")
    for e in summary:
        multi_str = ",".join(str(q) for q in e.get("multi", []))
        types_str = ",".join(e.get("types", []))
        err = e.get("error")
        if err:
            _log(f"{e['page']:<55} ERROR: {err[:60]}")
        else:
            _log(f"{e['page']:<55} {e.get('questions',0):>3} {e.get('boxes',0):>4} "
                 f"{multi_str:<10} {types_str:<25}")


if __name__ == "__main__":
    main()
