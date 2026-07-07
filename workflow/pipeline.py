"""The testpaper-bbox workflow backend.

Implements the three-stage bbox-mcq algorithm (ported from
``.claude/skills/testpaper-bbox-mcq/scripts/bbox_mcq.py``):

    Step 1  GLM-OCR ``layout_parsing``  image-only, NO prompt -> layout blocks
            + deterministic geometry    -> candidate box(es) per question
    Step 2  glm-5v-turbo VERIFY         drawn box on a zoomed context crop
                                       -> is it complete? what's cut off / extra?
    Step 3  OCR REFINE                  resolve the verdict back onto real
                                       OCR blocks; final box = union of blocks.

Coordinates: pipeline always emits ``boxes`` in 0–1000 normalized space so the
existing :func:`workflow.crop.crop_boxes` keeps working unchanged.

Public entry points (preserved for the FastAPI layer):

    * :func:`run_bbox_pipeline` — bbox-only; returns a :class:`PipelineResult`.
    * :func:`answer_with_crops` — final answer step; unchanged.
    * :func:`parse_intent` / :func:`resolve_targets` — intent handling.
"""

from __future__ import annotations

import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw

from . import prompts
from .glm_client import call_glm, call_layout_parsing
from .parsing import extract_json

# ---------------------------------------------------------------------------
# Data types (shape preserved for server/app.py)
# ---------------------------------------------------------------------------


@dataclass
class QuestionResult:
    q: int
    type: str  # "single" | "cross-column"
    boxes: list[list[float]] = field(default_factory=list)  # 0-1000 normalized
    reason: str | None = None
    ocr: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "q": self.q,
            "type": self.type,
            "boxes": self.boxes,
            "reason": self.reason,
            "ocr": self.ocr,
            "error": self.error,
        }


@dataclass
class PipelineResult:
    image_path: str
    targets: list[int]
    questions: list[QuestionResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_path": self.image_path,
            "targets": self.targets,
            "questions": [q.to_dict() for q in self.questions],
            "notes": self.notes,
        }


ALL = "all"

# ---------------------------------------------------------------------------
# Geometry constants (mirrors bbox_mcq.py)
# ---------------------------------------------------------------------------

ANCHOR_RE = re.compile(r"^\s*(\d{1,2})(?:\s*[.\uff0e]\s*|\s+)\S")
OPTION_LABEL_RE = re.compile(r"^\s*[ABCD][\s.．、]")
COL_GAP_FRAC = 0.08
WIDE_FRAC = 0.35
GAP_FRAC = 0.10
NUDGE_FRAC = 0.025  # edge expansion when a cut-off piece has no matching OCR block


# ---------------------------------------------------------------------------
# Intent parsing (unchanged behaviour, kept for /api/ask)
# ---------------------------------------------------------------------------

_ALL_KEYWORDS = ("整张", "整份", "全部", "所有", "每一题", "每道", "all", "whole", "entire")


def parse_intent(question: str) -> tuple[str, list[int] | None]:
    """Fast, model-free intent parse.

    Returns ("list", [ints]) when explicit question numbers are present,
    ("all", None) when the user clearly wants the whole paper, or
    ("unknown", None) when a model call is needed to disambiguate.
    """
    text = (question or "").strip()
    if not text:
        return ALL, None

    lowered = text.lower()
    if any(k in lowered for k in _ALL_KEYWORDS):
        # "全部" etc. — but only treat as ALL if no explicit numbers override.
        nums = _extract_numbers(text)
        if nums:
            return "list", nums
        return ALL, None

    nums = _extract_numbers(text)
    if nums:
        return "list", nums
    return "unknown", None


def _extract_numbers(text: str) -> list[int]:
    """Pull question numbers from phrasing like 第1、4、9题 / 1,4,9 / 第3题."""
    nums: list[int] = []
    for m in re.finditer(r"第\s*(\d+)\s*题", text):
        nums.append(int(m.group(1)))
    for m in re.finditer(r"第?\s*([\d\s,，、和及\-~]+?)\s*题", text):
        for n in re.findall(r"\d+", m.group(1)):
            nums.append(int(n))
    if not nums:
        bare = re.findall(r"\d+", text)
        if bare and len(re.sub(r"[\d\s,，、和及\-~]", "", text)) <= 3:
            nums = [int(n) for n in bare]
    seen: set[int] = set()
    ordered: list[int] = []
    for n in nums:
        if n not in seen:
            seen.add(n)
            ordered.append(n)
    return ordered


# ---------------------------------------------------------------------------
# Geometry: OCR block -> Elem, column detection, question grouping
# ---------------------------------------------------------------------------


class Elem:
    """One OCR layout block with pixel bbox + content + assigned column."""

    __slots__ = ("label", "content", "box", "col")

    def __init__(self, el: dict, W: int, H: int):
        self.label = el.get("label", "text")
        self.content = el.get("content", "") or ""
        b = [float(v) for v in el["bbox_2d"]]
        if max(b) <= 1.5:  # normalized 0-1 -> px
            b = [b[0] * W, b[1] * H, b[2] * W, b[3] * H]
        self.box = b
        self.col = -1


def _cx(b): return (b[0] + b[2]) / 2
def _w(b): return b[2] - b[0]


def _union(boxes: list[list[float]]) -> list[float]:
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _to_norm(b, W, H):
    return [round(b[0] / W * 1000), round(b[1] / H * 1000),
            round(b[2] / W * 1000), round(b[3] / H * 1000)]


def _anchor_num(content: str):
    m = ANCHOR_RE.match(content or "")
    return int(m.group(1)) if m else None


def _has_options(text: str) -> bool:
    return len(re.findall(r"(?:^|\n|\s)([ABCD])[\s.．、]", text or "")) >= 2


def _is_noise(e: Elem, H: int) -> bool:
    c = (e.content or "").strip()
    if re.fullmatch(r"\d{1,4}", c):
        return True
    if e.label == "image" and not c and e.box[1] > 0.90 * H:
        return True
    return False


def _cluster_1d(vals, gap):
    vals = sorted(vals)
    out = [[vals[0]]]
    for x in vals[1:]:
        (out.append([x]) if x - out[-1][-1] > gap else out[-1].append(x))
    return out


def _detect_column_margins(elems: list[Elem], W: int, H: int) -> list[float]:
    lefts = [e.box[0] for e in elems
             if _anchor_num(e.content) and 1 <= _anchor_num(e.content) <= 60 and e.box[3] < 0.97 * H]
    if len(lefts) >= 2:
        return [sum(c) / len(c) for c in _cluster_1d(lefts, COL_GAP_FRAC * W)]
    narrow = [e for e in elems if _w(e.box) < WIDE_FRAC * W] or elems
    centers = [_cx(e.box) for e in narrow] or [0.0]
    return [sum(c) / len(c) for c in _cluster_1d(centers, GAP_FRAC * W)]


def _assign_columns(elems: list[Elem], margins: list[float]) -> list[list[Elem]]:
    cols = [[] for _ in margins]
    for e in elems:
        cx = _cx(e.box)
        i = 0
        for k, m in enumerate(margins):
            if cx >= m:
                i = k
            else:
                break
        e.col = i
        cols[i].append(e)
    for c in cols:
        c.sort(key=lambda e: e.box[1])
    return cols


def _next_anchor_pos(col, start):
    for j in range(start + 1, len(col)):
        if _anchor_num(col[j].content) is not None:
            return j
    return len(col)


# ---------------------------------------------------------------------------
# Step 1 — group blocks into candidate question boxes (deterministic)
# ---------------------------------------------------------------------------


class _Question:
    """Internal per-question candidate, refined in Step 3."""

    def __init__(self, q: int, groups: list[list[Elem]], reason: str = ""):
        self.q = q
        self.groups = groups
        self.reason = reason
        self.verify: dict | None = None
        self.refined = False
        self._nudges: dict[str, float] | None = None
        # Batched-LLM verdict (new Step 2). When set, overrides groups-based
        # box/type/reason emission. Boxes are 0-1000 normalized.
        self.final_boxes_norm: list[list[float]] | None = None
        self.final_type: str | None = None
        self.final_reason: str | None = None

    def boxes_px(self):
        return [_union([e.box for e in g]) for g in self.groups if g]


def _group_question(cols, ci, pi, H) -> _Question:
    """Group an OBJECTIVE (MCQ) question: stem + options in a compact column span."""
    col = cols[ci]
    anchor = col[pi]
    end = _next_anchor_pos(col, pi)
    gap_cut = 0.14 * H
    span = [anchor]
    prev_bottom = anchor.box[3]
    for e in col[pi + 1:end]:
        if _is_noise(e, H):
            continue
        if e.box[1] - prev_bottom > gap_cut:
            break
        span.append(e)
        prev_bottom = max(prev_bottom, e.box[3])

    inline_opts = any(_has_options(e.content) for e in span)
    q = _anchor_num(anchor.content)
    if not inline_opts and ci + 1 < len(cols):
        # No A/B/C/D found below the stem in this column -> options wrapped
        # to top of next column. span may be just the anchor (short stem) or
        # anchor + figure + caption (e.g. "Rajah 5" geometry questions), so
        # group[0] is the whole span, not just the anchor.
        nxt = cols[ci + 1]
        first = _next_anchor_pos(nxt, -1)
        above = [e for e in nxt[:first] if not _is_noise(e, H)]
        cand = [e for e in above if _has_options(e.content)] or \
               [e for e in above if OPTION_LABEL_RE.match(e.content)]
        if cand:
            opt_block = cand[-1]
            return _Question(q, [span, [opt_block]],
                             reason="Cross-column: stem at bottom of this column, options wrapped to top of next column")

    return _Question(q, [span])


def _filter_phantom_anchors(
    anchors: list[tuple[int, int, int]],
    *,
    log: Callable[[str], None] | None = None,
) -> tuple[list[tuple[int, int, int]], list[str]]:
    """Drop phantom anchors produced by OCR misreads.

    A common failure mode: an option label like ``D.`` gets misread as ``16.``,
    injecting a spurious question number into the sequence. Rule: an anchor is
    treated as a phantom if both neighbors are close to each other (<=2 apart)
    while it sits far from both (>=3 apart). Only triggers when there are >=3
    anchors.

    Operates in reading order (col, then pi), so it works for cross-column
    sequences like ``[Q6 col0, Q7 col1, Q16 col1, Q8 col1, Q9 col1]``.
    """
    _log = log or (lambda _m: None)
    notes: list[str] = []
    if len(anchors) < 3:
        return list(anchors), notes

    current = sorted(anchors, key=lambda a: (a[1], a[2]))  # reading order
    while len(current) >= 3:
        nums = [a[0] for a in current]
        phantom_idx = None
        for i in range(1, len(current) - 1):
            prev_n, cur_n, next_n = nums[i - 1], nums[i], nums[i + 1]
            if (abs(cur_n - prev_n) >= 3 and abs(cur_n - next_n) >= 3
                    and abs(prev_n - next_n) <= 2):
                phantom_idx = i
                break
        if phantom_idx is None:
            break
        phantom = current.pop(phantom_idx)
        note = (f"OCR sequence anomaly: Q{phantom[0]} at (col{phantom[1]},pi{phantom[2]}) "
                f"sits between Q{nums[phantom_idx - 1]} and Q{nums[phantom_idx + 1]} "
                f"(likely an option 'D.' misread as '{phantom[0]}.'), dropped as phantom anchor")
        notes.append(note)
        _log(note)
    return current, notes


def _detect_anchors(ocr_result: dict, *, log: Callable[[str], None] | None = None):
    """Run column assignment + anchor detection + phantom filtering.

    Returns ``(W, H, elems, margins, cols, anchors, phantom_notes)`` where
    ``anchors`` is the cleaned ``(n, ci, pi)`` list, sorted by question number.

    Memoized on the OCR dict so multiple callers in one pipeline run (e.g.
    ``_available_from_ocr`` then ``_build_questions``) don't re-log the same
    phantom notes.
    """
    cached = ocr_result.get("_bbox_anchors_cache")
    if cached is not None:
        return cached

    page = ocr_result["data_info"]["pages"][0]
    W, H = int(page["width"]), int(page["height"])
    elems = [Elem(e, W, H) for e in ocr_result["layout_details"][0]]
    margins = _detect_column_margins(elems, W, H)
    cols = _assign_columns(elems, margins)

    anchors = []
    for ci, col in enumerate(cols):
        for pi, e in enumerate(col):
            n = _anchor_num(e.content)
            if n is not None and 1 <= n <= 60 and e.box[3] < 0.97 * H:
                anchors.append((n, ci, pi))
    anchors, phantom_notes = _filter_phantom_anchors(anchors, log=log)
    anchors.sort()
    out = (W, H, elems, margins, cols, anchors, phantom_notes)
    ocr_result["_bbox_anchors_cache"] = out
    return out


def _build_questions(ocr_result: dict, targets, *, log: Callable[[str], None] | None = None):
    """Map raw OCR JSON -> (W, H, elems, margins, available, [_Question, ...], phantom_notes)."""
    W, H, elems, margins, cols, anchors, phantom_notes = _detect_anchors(ocr_result, log=log)
    available = [n for n, _, _ in anchors]
    index = {n: (ci, pi) for n, ci, pi in anchors}

    want = targets if targets else available
    questions = []
    for q in want:
        if q not in index:
            questions.append(_Question(q, []))
            continue
        ci, pi = index[q]
        questions.append(_group_question(cols, ci, pi, H))
    return W, H, elems, margins, available, questions, phantom_notes


# ---------------------------------------------------------------------------
# Step 2 — verify each candidate with glm-5v-turbo on a zoomed overlay
# ---------------------------------------------------------------------------


def _context_overlay(image_path, boxes, save_path, W, H):
    """Crop a zoomed region = union(boxes) + margin, draw the box(es) inside it."""
    img = Image.open(image_path).convert("RGB")
    u = _union(boxes)
    mh = max(0.10 * H, 70)
    mw = max(0.06 * W, 70)
    ox, oy = max(0, u[0] - mw), max(0, u[1] - mh)
    ex, ey = min(W, u[2] + mw), min(H, u[3] + mh)
    ctx = img.crop((round(ox), round(oy), round(ex), round(ey)))
    d = ImageDraw.Draw(ctx)
    for b in boxes:
        d.rectangle([round(b[0] - ox), round(b[1] - oy), round(b[2] - ox), round(b[3] - oy)],
                    outline=(230, 30, 30), width=4)
    ctx.save(save_path)


def _verify_question(image_path, ques: _Question, W, H) -> dict:
    if not ques.groups:
        return {}
    expected = "\n".join(f"- {e.content.strip()[:120]}"
                         for g in ques.groups for e in g if e.content.strip())
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    tmp.close()
    _context_overlay(image_path, ques.boxes_px(), tmp.name, W, H)
    prompt = prompts.VERIFY.format(q=ques.q, expected=expected or "（无）")
    res = call_glm([tmp.name], prompt, thinking=True, temperature=0.2, top_p=0.6, timeout=120)
    try:
        os.unlink(tmp.name)
    except OSError:
        pass
    if not res.get("success"):
        return {"error": res.get("error"), "complete": None}
    try:
        return extract_json(res["content"]) or {"complete": None, "raw": res["content"][:200]}
    except ValueError:
        return {"complete": None, "raw": res["content"][:200]}


# ---------------------------------------------------------------------------
# Step 3 — refine candidate boxes from OCR data using the verdict
# ---------------------------------------------------------------------------


def _norm_text(s: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]", "", (s or "").lower())


def _match_block(text, elems) -> Elem | None:
    t = _norm_text(text)
    if len(t) < 4:
        return None
    best, best_score = None, 0.0
    for e in elems:
        c = _norm_text(e.content)
        if not c:
            continue
        if t in c or c in t:
            score = min(len(t), len(c)) / max(len(t), len(c))
        else:
            ts = set(re.findall(r"[0-9a-z\u4e00-\u9fff]+", text.lower()))
            cs = set(re.findall(r"[0-9a-z\u4e00-\u9fff]+", e.content.lower()))
            score = len(ts & cs) / max(1, len(ts | cs)) if ts else 0.0
        if score > best_score:
            best, best_score = e, score
    return best if best_score >= 0.5 else None


def _refine_question(ques: _Question, verdict: dict, all_elems, W, H):
    if not verdict or verdict.get("complete") is True or not ques.groups:
        return
    members = {id(e): e for g in ques.groups for e in g}
    nudges = {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0}
    added, removed, nudged = [], [], []

    for item in (verdict.get("cut_off") or []):
        text = item.get("text", "")
        edge = (item.get("edge") or "").lower()
        blk = _match_block(text, [e for e in all_elems if id(e) not in members])
        if blk is not None:
            gi = min(range(len(ques.groups)),
                     key=lambda i: abs(_cx(_union([e.box for e in ques.groups[i]])) - _cx(blk.box)))
            ques.groups[gi].append(blk)
            members[id(blk)] = blk
            added.append(text[:40])
        elif edge in nudges:
            nudges[edge] = NUDGE_FRAC * (H if edge in ("top", "bottom") else W)
            nudged.append(f"{edge}:{text[:30]}")

    for item in (verdict.get("extra") or []):
        blk = _match_block(item.get("text", ""), list(members.values()))
        if blk is not None and _anchor_num(blk.content) is None:  # never drop the anchor
            for g in ques.groups:
                if blk in g and len(g) > 1:
                    g.remove(blk)
                    members.pop(id(blk), None)
                    removed.append(item.get("text", "")[:40])
                    break

    ques.refined = bool(added or removed or nudged)
    ques._nudges = nudges


def _final_boxes_px(ques: _Question, W, H) -> list[list[float]]:
    boxes = ques.boxes_px()
    nud = ques._nudges
    if nud and len(boxes) == 1:
        b = boxes[0]
        boxes = [[b[0] - nud["left"], b[1] - nud["top"],
                  b[2] + nud["right"], b[3] + nud["bottom"]]]
    out = []
    for b in boxes:
        out.append([max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])])
    return out


# ---------------------------------------------------------------------------
# Enumerate (deterministic from OCR anchors — replaces the model ENUMERATE call)
# ---------------------------------------------------------------------------


def enumerate_questions(image_path: str, *, log: Callable[[str], None] | None = None) -> list[int]:
    """List objective-question numbers via OCR anchors (no model call)."""
    _log = log or (lambda _m: None)
    _log("Calling GLM-OCR to read the layout…")
    ocr_result = call_layout_parsing(image_path)
    page = ocr_result["data_info"]["pages"][0]
    W, H = int(page["width"]), int(page["height"])
    elems = [Elem(e, W, H) for e in ocr_result["layout_details"][0]]
    nums = sorted({n for n in (_anchor_num(e.content) for e in elems)
                   if n is not None and 1 <= n <= 60})
    _log(f"OCR enumerated question numbers: {nums}")
    return nums


def resolve_targets(
    image_path: str,
    question: str,
    *,
    log: Callable[[str], None] | None = None,
) -> list[int]:
    """Turn a user question into a concrete list of target question numbers."""
    _log = log or (lambda _m: None)
    kind, nums = parse_intent(question)
    if kind == "list" and nums:
        _log(f"Intent (rules): questions {nums}")
        return nums
    if kind == ALL:
        _log("Intent (rules): whole paper → enumerate all objective questions")
        return enumerate_questions(image_path, log=_log)

    # unknown -> ask the model to map the free-form question to targets.
    _log("Intent (model): determining which questions are involved…")
    res = call_glm([image_path], prompts.INTENT.format(question=question), thinking=False)
    if not res.get("success"):
        _log(f"Intent model call failed, falling back to full enumeration: {res.get('error')}")
        return enumerate_questions(image_path, log=_log)
    try:
        obj = extract_json(res["content"])
        target = obj.get("target")
    except ValueError:
        target = None
    if isinstance(target, list) and target:
        cleaned = [int(x) for x in target if str(x).strip().lstrip("-").isdigit()]
        if cleaned:
            _log(f"Intent (model): questions {cleaned}")
            return cleaned
    _log("Intent (model): judged as whole paper → enumerate")
    return enumerate_questions(image_path, log=_log)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def _resolve_targets_with_ocr(
    image_path: str,
    question: str,
    ocr_result: dict,
    *,
    log: Callable[[str], None] | None = None,
) -> list[int]:
    """Same as resolve_targets, but reuse an already-fetched OCR result for the
    ALL path (avoids a second layout_parsing call when intent is ambiguous)."""
    _log = log or (lambda _m: None)
    kind, nums = parse_intent(question)
    if kind == "list" and nums:
        _log(f"Intent (rules): questions {nums}")
        return nums
    if kind == ALL:
        _log("Intent (rules): whole paper → enumerate via OCR anchors")
        return _available_from_ocr(ocr_result, log=_log)

    _log("Intent (model): determining which questions are involved…")
    res = call_glm([image_path], prompts.INTENT.format(question=question), thinking=False)
    if not res.get("success"):
        _log(f"Intent model call failed, falling back to OCR-anchor enumeration: {res.get('error')}")
        return _available_from_ocr(ocr_result, log=_log)
    try:
        obj = extract_json(res["content"])
        target = obj.get("target")
    except ValueError:
        target = None
    if isinstance(target, list) and target:
        cleaned = [int(x) for x in target if str(x).strip().lstrip("-").isdigit()]
        if cleaned:
            _log(f"Intent (model): questions {cleaned}")
            return cleaned
    _log("Intent (model): judged as whole paper → OCR-anchor enumeration")
    return _available_from_ocr(ocr_result, log=_log)


def _available_from_ocr(ocr_result: dict, *, log: Callable[[str], None] | None = None) -> list[int]:
    _log = log or (lambda _m: None)
    W, H, elems, margins, cols, anchors, phantom_notes = _detect_anchors(ocr_result, log=_log)
    nums = sorted({n for n, _, _ in anchors})
    _log(f"OCR anchors enumerated question numbers: {nums}")
    return nums


# ---------------------------------------------------------------------------
# Step 2 — batched LLM verify: glm-5v-turbo sees the whole page + all OCR
# blocks and emits final per-question normalized boxes in one call.
# Replaces the old per-question VERIFY + REFINE two-step.
# ---------------------------------------------------------------------------


def _format_ocr_blocks_for_prompt(ocr_result: dict) -> str:
    """Flatten layout_details into prompt text. Each line:
    `[idx] label: content_snippet bbox=[x1,y1,x2,y2]` (0-1000 normalized)."""
    page = ocr_result["data_info"]["pages"][0]
    W, H = int(page["width"]), int(page["height"])
    blocks = ocr_result["layout_details"][0]
    lines: list[str] = []
    for idx, b in enumerate(blocks):
        e = Elem(b, W, H)
        content = (e.content or "").strip().replace("\n", " ")
        if len(content) > 80:
            content = content[:80] + "…"
        bbox = [
            round(e.box[0] / W * 1000),
            round(e.box[1] / H * 1000),
            round(e.box[2] / W * 1000),
            round(e.box[3] / H * 1000),
        ]
        content_repr = content if content else "(empty)"
        lines.append(
            f"[{idx}] {e.label}: {content_repr} "
            f"bbox=[{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}]"
        )
    return "\n".join(lines)


def _resolve_target_instruction(
    image_path: str,
    question: str,
    ocr_result: dict,
    *,
    log: Callable[[str], None] | None = None,
) -> tuple[str, list[int]]:
    """Decide what to tell the LLM. Returns (instruction_text, fallback_targets).

    instruction_text is the string plugged into the prompt's {targets}: either
    "ALL" or a str-list like "[1, 4, 10]". fallback_targets is the OCR-enumerated
    list for PipelineResult display when instruction is "ALL" (model may return
    a different set, that's authoritative — fallback is just for early display).
    """
    _log = log or (lambda _m: None)
    kind, nums = parse_intent(question)
    if kind == "list" and nums:
        _log(f"Intent (rules): questions {nums}")
        return str(nums), nums
    if kind == ALL:
        _log("Intent (rules): whole paper → tell LLM ALL")
        fallback = _available_from_ocr(ocr_result, log=_log)
        return "ALL", fallback

    _log("Intent (model): determining which questions are involved…")
    res = call_glm([image_path], prompts.INTENT.format(question=question), thinking=False)
    if not res.get("success"):
        _log(f"Intent model call failed, falling back to ALL: {res.get('error')}")
        return "ALL", _available_from_ocr(ocr_result, log=_log)
    try:
        obj = extract_json(res["content"])
        target = obj.get("target")
    except ValueError:
        target = None
    if isinstance(target, list) and target:
        cleaned = [int(x) for x in target if str(x).strip().lstrip("-").isdigit()]
        if cleaned:
            _log(f"Intent (model): questions {cleaned}")
            return str(cleaned), cleaned
    _log("Intent (model): judged as whole paper → ALL")
    return "ALL", _available_from_ocr(ocr_result, log=_log)


def _verify_batched_llm(
    image_path: str,
    ocr_result: dict,
    target_instruction: str,
    *,
    log: Callable[[str], None] | None = None,
) -> list[dict]:
    """One glm-5v-turbo call over the whole page. Returns parsed `results` list."""
    _log = log or (lambda _m: None)
    blocks_text = _format_ocr_blocks_for_prompt(ocr_result)
    n_blocks = ocr_result["layout_details"][0].__len__()
    prompt = prompts.BBOX_BATCHED.format(
        ocr_blocks=blocks_text, targets=target_instruction
    )
    _log(f"Step 2 glm-5v-turbo batched verify: {n_blocks} OCR blocks, "
         f"targets={target_instruction}…")
    res = call_glm(
        [image_path], prompt,
        thinking=True, temperature=0.2, top_p=0.6, timeout=360,
    )
    if not res.get("success"):
        _log(f"Step 2 FAILED: {res.get('error')}")
        return []
    content = res.get("content") or ""
    try:
        parsed = extract_json(content)
    except ValueError:
        _log(f"Step 2 FAILED: could not parse JSON from model output "
             f"(head: {content[:200]!r})")
        return []
    if not isinstance(parsed, dict):
        # Some models emit a bare list at the top level — accept it.
        if isinstance(parsed, list):
            parsed = {"results": parsed}
        else:
            _log(f"Step 2 FAILED: model output top-level not a JSON object "
                 f"(got {type(parsed).__name__})")
            return []
    results = parsed.get("results")
    # Defensive: the model may group results by section, e.g.
    # {"results": {"Kertas 1": [...], "Kertas 2": [...]}} — flatten values.
    if isinstance(results, dict):
        flat: list = []
        for v in results.values():
            if isinstance(v, list):
                flat.extend(v)
            elif isinstance(v, dict):
                flat.append(v)
        _log(f"Step 2 note: 'results' was a dict (likely grouped by section), "
             f"flattened {len(flat)} entries")
        results = flat
    # Some models emit the list under a different key ("questions", "items").
    if not isinstance(results, list):
        for alt_key in ("questions", "items", "data"):
            v = parsed.get(alt_key)
            if isinstance(v, list):
                _log(f"Step 2 note: 'results' missing, used alt key '{alt_key}'")
                results = v
                break
    if not isinstance(results, list):
        _log(f"Step 2 FAILED: could not find a list of results in model output "
             f"(keys={list(parsed.keys())})")
        return []
    _log(f"Step 2 done: model returned {len(results)} question(s)")
    return results


def _apply_llm_results(llm_results: list[dict]) -> tuple[list[_Question], list[str]]:
    """Convert LLM verdict list to internal _Question objects (sorted by q).

    Returns (questions, notes). Notes captures validation drops (invalid coords,
    missing fields). Each _Question has final_boxes_norm / final_type /
    final_reason set; groups stays empty (the LLM owns the geometry now).
    """
    questions: list[_Question] = []
    notes: list[str] = []
    seen_qs: set[int] = set()
    next_synthetic = 9001  # fallback index for entries the model labelled with non-numeric q
    for r in llm_results:
        if not isinstance(r, dict):
            continue
        q_raw = r.get("q")
        q: int | None = None
        if isinstance(q_raw, bool):
            q = None  # bool is subclass of int; reject explicitly
        elif isinstance(q_raw, int):
            q = q_raw
        elif isinstance(q_raw, str):
            m = re.match(r"\s*(\d+)", q_raw) or re.search(r"(\d+)", q_raw)
            if m:
                q = int(m.group(1))
        if q is None:
            # Last-resort: assign a synthetic index so we don't lose the box.
            # Lets us see the crop and judge whether the model found a real
            # question the prompt should have encouraged numbering for.
            q = next_synthetic
            next_synthetic += 1
            label = (q_raw if isinstance(q_raw, str) else repr(q_raw))[:40]
            notes.append(f"Synthetic q={q} for non-numeric label {label!r}")
        if q in seen_qs:
            # If model emitted same int twice (e.g. two "1" labels), bump to synthetic
            orig = q
            q = next_synthetic
            next_synthetic += 1
            notes.append(f"Duplicate q={orig} → synthetic q={q}")
            label = (q_raw if isinstance(q_raw, str) else "")[:40]
            if label:
                notes.append(f"  (label was {label!r})")
        seen_qs.add(q)
        raw_boxes = r.get("boxes") or []
        clean: list[list[float]] = []
        for b in raw_boxes:
            if not (isinstance(b, (list, tuple)) and len(b) == 4):
                continue
            try:
                x1, y1, x2, y2 = [float(v) for v in b]
            except (TypeError, ValueError):
                continue
            if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
                notes.append(f"Q{q}: dropped out-of-range or degenerate box {b}")
                continue
            clean.append([x1, y1, x2, y2])
        if not clean:
            notes.append(f"Q{q}: no valid boxes after validation, dropped")
            continue
        ques = _Question(q=q, groups=[], reason="")
        ques.final_boxes_norm = clean
        ques.final_type = r.get("type") or ("cross-column" if len(clean) > 1 else "single")
        ques.final_reason = (r.get("notes") or "").strip() or None
        questions.append(ques)
        seen_qs.add(q)
    questions.sort(key=lambda x: x.q)
    return questions, notes





def run_bbox_pipeline(
    image_path: str,
    question: str,
    *,
    targets: list[int] | None = None,
    language: str | None = None,
    log: Callable[[str], None] | None = None,
    max_workers: int | None = None,
    ocr_result: dict | None = None,
) -> PipelineResult:
    """Run the OCR -> batched-LLM bbox pipeline.

    One ``layout_parsing`` call seeds OCR layout blocks; ONE glm-5v-turbo call
    over the whole page validates & emits final per-question boxes (type-
    agnostic: handles both objective MCQ and subjective questions). Returns a
    :class:`PipelineResult` with ``boxes`` in 0–1000 normalized space.

    ``language`` is forwarded to GLM-OCR (e.g. "MAL", "ENG"); ``None`` keeps
    the server default (CHN_ENG). ``max_workers`` is kept in the signature for
    API compatibility but no longer used (the new flow is a single LLM call).
    """
    _log = log or (lambda _m: None)
    _ = max_workers  # accepted for API compat, no longer used

    # --- Step 1: OCR (image-only, no prompt) ---------------------------------
    if not Path(image_path).exists():
        raise RuntimeError(f"image not found: {image_path}")
    if ocr_result is None:
        _log(f"Step 1 GLM-OCR layout_parsing: reading the layout"
             f"{f' (language={language})' if language else ''}…")
        try:
            ocr_result = call_layout_parsing(image_path, language=language)
        except Exception as e:
            raise RuntimeError(f"OCR layout_parsing call failed: {e}")
    else:
        _log("Step 1 GLM-OCR layout_parsing: using pre-computed OCR result")

    page = ocr_result["data_info"]["pages"][0]
    W, H = int(page["width"]), int(page["height"])
    n_blocks = len(ocr_result["layout_details"][0])
    _log(f"Step 1 done: page {W}x{H}, {n_blocks} OCR layout blocks")

    # Resolve intent — produce (prompt instruction, fallback target list).
    # The LLM uses the instruction; the fallback list is just for early display.
    if targets is None:
        target_instruction, fallback_targets = _resolve_target_instruction(
            image_path, question, ocr_result, log=_log,
        )
    else:
        target_instruction = str(targets)
        fallback_targets = targets

    result = PipelineResult(image_path=image_path, targets=fallback_targets)
    if not fallback_targets and target_instruction != "ALL":
        result.notes.append("No target questions resolved.")
        return result

    # --- Step 2: one batched glm-5v-turbo call over the whole page -----------
    llm_results = _verify_batched_llm(
        image_path, ocr_result, target_instruction, log=_log,
    )
    questions, validation_notes = _apply_llm_results(llm_results)
    result.notes.extend(validation_notes)
    if not questions:
        result.notes.append("LLM returned no valid questions.")
        return result

    # Authoritative target list is what the model actually found.
    result.targets = [q.q for q in questions]

    # --- Emit results in QuestionResult shape --------------------------------
    out_questions: list[QuestionResult] = []
    ok = 0
    for ques in questions:
        boxes_norm = ques.final_boxes_norm or []
        # Round + clamp for output stability.
        boxes_norm = [
            [max(0, min(1000, int(round(v)))) for v in b]
            for b in boxes_norm
        ]
        qtype = ques.final_type or ("cross-column" if len(boxes_norm) > 1 else "single")
        out_questions.append(QuestionResult(
            q=ques.q,
            type=qtype,
            boxes=boxes_norm,
            reason=ques.final_reason,
            ocr={"n_blocks": n_blocks},
            error=None if boxes_norm else "Failed to produce a valid box",
        ))
        if boxes_norm:
            ok += 1

    result.questions = out_questions
    _log(f"Step 2 done: {ok}/{len(out_questions)} question(s) boxed successfully")
    return result


# ---------------------------------------------------------------------------
# Final answer with crops (unchanged contract)
# ---------------------------------------------------------------------------


def answer_with_crops(
    crop_paths: list[str],
    question: str,
    q_labels: list[str],
    *,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Feed the cropped question images + user question back to glm-5v-turbo."""
    _log = log or (lambda _m: None)
    if not crop_paths:
        return {"success": False, "error": "No crop images available; cannot answer."}
    prompt = prompts.ANSWER.format(q_labels="、".join(q_labels), question=question)
    _log(f"Answer stage: feeding {len(crop_paths)} crop image(s) to the model…")
    res = call_glm(crop_paths, prompt, thinking=True, timeout=240)
    return res
