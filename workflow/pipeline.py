"""The testpaper-bbox workflow backend.

Three-stage bbox pipeline (semantics → visual geometry → fallback):

    Stage 0  GLM-OCR ``layout_parsing``  image-only → layout blocks.
    Call 1   glm-5v-turbo GROUP_BLOCKS   whole page + OCR blocks → per-question
                                         block-index groups (no coordinates).
    Call 2   glm-5v-turbo EMIT_BOXES     whole page + grouped blocks → final
                                         0–1000 boxes, visually verified.
    Fallback deterministic geometry      ``_blocks_to_boxes`` used per-question
                                         when Call 2 omits a question or fails.

Coordinates: pipeline always emits ``boxes`` in 0–1000 normalized space so the
existing :func:`workflow.crop.crop_boxes` keeps working unchanged.

Public entry points:

    * :func:`run_bbox_pipeline` — bbox-only; returns a :class:`PipelineResult`.
    * :func:`answer_with_crops` — final answer step; one parallel glm-5v-turbo call per crop.
    * :func:`parse_intent` — fast, model-free intent parse.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import prompts
from .glm_client import call_glm, call_layout_parsing
from .parsing import extract_json

# ---------------------------------------------------------------------------
# Data types (shape preserved for server/app.py)
# ---------------------------------------------------------------------------


@dataclass
class QuestionResult:
    q: int
    type: str  # "single" | "multi" (derived from box count)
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
COL_GAP_FRAC = 0.08
WIDE_FRAC = 0.35
GAP_FRAC = 0.10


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


# ---------------------------------------------------------------------------
# OCR anchors — column detection + question-number anchors + phantom filter.
# Used by ``_available_from_ocr`` for intent-resolution fallback enumeration.
# ---------------------------------------------------------------------------


class _Question:
    """Internal per-question candidate.

    Carries LLM-grouped block refs (resolved in ``_apply_llm_results``) and the
    final normalized boxes/type/reason emitted by Stage 2 geometry.
    """

    def __init__(self, q: int, groups: list[list[Elem]] | None = None, reason: str = ""):
        self.q = q
        self.groups = groups or []
        self.reason = reason
        # LLM verdict (Stage 1 output). Boxes are 0-1000 normalized.
        self.final_boxes_norm: list[list[float]] | None = None
        self.final_type: str | None = None
        self.final_reason: str | None = None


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
    ``_available_from_ocr``) don't re-log the same phantom notes.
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


def _snippet_matches(content: str, snippet: str) -> bool:
    """True if ``snippet`` plausibly came from ``content`` (audit for block idx)."""
    if not snippet:
        return True
    c = _norm_text(content)
    s = _norm_text(snippet)
    if not s:
        return True
    if s in c:
        return True
    # Token-overlap fallback (short snippets / OCR noise).
    cs = set(re.findall(r"[0-9a-z\u4e00-\u9fff]+", content.lower()))
    ss = set(re.findall(r"[0-9a-z\u4e00-\u9fff]+", snippet.lower()))
    return bool(ss) and len(ss & cs) / len(ss) >= 0.6


def _y_overlap_norm(a: list[float], b: list[float]) -> float:
    """Fraction of vertical overlap between two 0–1000 normalized boxes."""
    overlap = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    span = max(a[3], b[3]) - min(a[1], b[1])
    return overlap / span if span > 0 else 0.0


def _blocks_to_boxes(
    block_refs: list,
    all_elems: list[Elem],
    W: int,
    H: int,
    q: int | None = None,
) -> tuple[list[list[float]], list[Elem], list[str]]:
    """Stage 2 geometry: resolve block refs to normalized boxes + resolved elems.

    Each ref is ``{"idx": int, "snippet": str}``; bare ints are accepted as a
    fallback. Returns ``(boxes, resolved_elems, audit_notes)``; boxes are
    0–1000 normalized, one per occupied column (cross-column → multi-box).

    The snippet audit guards against model index miscounts: if the snippet
    fuzzy-matches a different block than the named idx, the matched block wins.
    """
    notes: list[str] = []
    qtag = f"Q{q}: " if q is not None else ""

    # --- Resolve each ref to an Elem (snippet audit guards idx miscounts).
    resolved: list[Elem] = []
    for ref in block_refs:
        idx: int | None = None
        snippet = ""
        if isinstance(ref, dict):
            raw_idx = ref.get("idx")
            if isinstance(raw_idx, bool):
                raw_idx = None
            if isinstance(raw_idx, int):
                idx = raw_idx
            elif isinstance(raw_idx, str) and raw_idx.strip().lstrip("-").isdigit():
                idx = int(raw_idx)
            snippet = (ref.get("snippet") or "").strip()
        elif isinstance(ref, int) and not isinstance(ref, bool):
            idx = ref

        cand = all_elems[idx] if idx is not None and 0 <= idx < len(all_elems) else None
        elem: Elem | None = None
        if cand is not None and (not snippet or _snippet_matches(cand.content, snippet)):
            elem = cand
        elif snippet:
            m = _match_block(snippet, all_elems)
            if m is not None:
                if cand is not None and m is not cand:
                    notes.append(f"{qtag}idx {idx} snippet mismatch → matched "
                                 f"block content {m.content[:30]!r}")
                elem = m
            elif cand is not None:
                notes.append(f"{qtag}idx {idx} snippet {snippet[:20]!r} unmatched, trusting idx")
                elem = cand
            else:
                notes.append(f"{qtag}snippet {snippet[:20]!r} not found in OCR blocks")
        elif cand is not None:
            elem = cand
        else:
            notes.append(f"{qtag}block ref has no usable idx/snippet: {ref!r}")

        if elem is not None and elem not in resolved:
            resolved.append(elem)

    if not resolved:
        return [], [], notes

    # --- Assign resolved blocks to page columns; one box per occupied column.
    margins = _detect_column_margins(resolved, W, H)
    cols = _assign_columns(resolved, margins)
    col_boxes: list[tuple[list[Elem], list[float]]] = [
        (c, _to_norm(_union([e.box for e in c]), W, H)) for c in cols if c
    ]

    # --- Singleton-figure guard: a lone figure/table column is likely a wide
    # figure split off by column detection — fold into the y-nearest column.
    if len(col_boxes) > 1:
        fig_labels = {"image", "figure", "table"}
        for i, (c, b) in enumerate(col_boxes):
            if len(c) != 1 or c[0].label not in fig_labels:
                continue
            best_j, best_ov = None, 0.0
            for j, (oc, ob) in enumerate(col_boxes):
                if j == i or not oc:
                    continue
                ov = _y_overlap_norm(b, ob)
                if ov > best_ov:
                    best_ov, best_j = ov, j
            if best_j is not None and best_ov > 0.0:
                merged_elems = col_boxes[best_j][0] + c
                col_boxes[best_j] = (
                    merged_elems,
                    _to_norm(_union([e.box for e in merged_elems]), W, H),
                )
                col_boxes[i] = ([], [])
                notes.append(f"{qtag}merged singleton figure block into adjacent column")
        col_boxes = [(c, b) for c, b in col_boxes if c]

    return [b for _, b in col_boxes], resolved, notes


def _available_from_ocr(ocr_result: dict, *, log: Callable[[str], None] | None = None) -> list[int]:
    _log = log or (lambda _m: None)
    W, H, elems, margins, cols, anchors, phantom_notes = _detect_anchors(ocr_result, log=_log)
    nums = sorted({n for n, _, _ in anchors})
    _log(f"OCR anchors enumerated question numbers: {nums}")
    return nums


# ---------------------------------------------------------------------------
# Call 1 — one glm-5v-turbo call over the whole page + OCR blocks emits
# per-question block-index groups (GROUP_BLOCKS prompt). Call 2
# (_emit_boxes_llm / EMIT_BOXES) visually verifies and emits normalized boxes.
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


def _group_blocks_llm(
    image_path: str,
    ocr_result: dict,
    target_instruction: str,
    *,
    log: Callable[[str], None] | None = None,
) -> list[dict]:
    """Stage 1: one glm-5v-turbo call over the whole page. Returns parsed `results` list."""
    _log = log or (lambda _m: None)
    blocks_text = _format_ocr_blocks_for_prompt(ocr_result)
    n_blocks = ocr_result["layout_details"][0].__len__()
    prompt = prompts.GROUP_BLOCKS.format(
        ocr_blocks=blocks_text, targets=target_instruction
    )
    _log(f"Stage 1 glm-5v-turbo block-grouping: {n_blocks} OCR blocks, "
         f"targets={target_instruction}…")
    res = call_glm(
        [image_path], prompt,
        thinking=True, temperature=0.2, top_p=0.6, timeout=360,
    )
    if not res.get("success"):
        _log(f"Stage 1 FAILED: {res.get('error')}")
        return []
    content = res.get("content") or ""
    try:
        parsed = extract_json(content)
    except ValueError:
        _log(f"Stage 1 FAILED: could not parse JSON from model output "
             f"(head: {content[:200]!r})")
        return []
    if not isinstance(parsed, dict):
        # Some models emit a bare list at the top level — accept it.
        if isinstance(parsed, list):
            parsed = {"results": parsed}
        else:
            _log(f"Stage 1 FAILED: model output top-level not a JSON object "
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
        _log(f"Stage 1 note: 'results' was a dict (likely grouped by section), "
             f"flattened {len(flat)} entries")
        results = flat
    # Some models emit the list under a different key ("questions", "items",
    # or Chinese "结果" — glm occasionally flips to Chinese keys).
    if not isinstance(results, list):
        for alt_key in ("questions", "items", "data", "结果", "题目"):
            v = parsed.get(alt_key)
            if isinstance(v, list):
                _log(f"Stage 1 note: 'results' missing, used alt key '{alt_key}'")
                results = v
                break
    if not isinstance(results, list):
        # The model may emit a single question object at the top level
        # instead of {"results": [...]}.
        if isinstance(parsed, dict) and "blocks" in parsed:
            _log("Stage 1 note: model emitted a bare question object, wrapped as list")
            results = [parsed]
    if not isinstance(results, list):
        _log(f"Stage 1 FAILED: could not find a list of results in model output "
             f"(keys={list(parsed.keys()) if isinstance(parsed, dict) else type(parsed).__name__})")
        return []
    _log(f"Stage 1 done: model returned {len(results)} question(s)")
    return results


def _format_grouped_blocks(grouped: list[dict], ocr_result: dict) -> str:
    """Render Call 1 output for the Call 2 prompt.

    Each question is listed with its block indices, a short content snippet,
    and the block's 0–1000 bbox — giving the model a starting point to locate
    each block on the page before visually verifying and adjusting the box.
    """
    page = ocr_result["data_info"]["pages"][0]
    W, H = int(page["width"]), int(page["height"])
    all_blocks = ocr_result["layout_details"][0]

    lines: list[str] = []
    for g in grouped:
        if not isinstance(g, dict):
            continue
        q = g.get("q", "?")
        parts = g.get("parts") or []
        parts_str = ",".join(parts) if parts else "-"
        lines.append(f"Q{q} (parts=[{parts_str}]):")
        for ref in (g.get("blocks") or []):
            idx = ref.get("idx") if isinstance(ref, dict) else ref
            if isinstance(idx, bool) or not isinstance(idx, int):
                continue
            if not (0 <= idx < len(all_blocks)):
                continue
            e = Elem(all_blocks[idx], W, H)
            bbox = [
                round(e.box[0] / W * 1000),
                round(e.box[1] / H * 1000),
                round(e.box[2] / W * 1000),
                round(e.box[3] / H * 1000),
            ]
            content = (e.content or "").strip().replace("\n", " ")
            if len(content) > 40:
                content = content[:40] + "…"
            lines.append(
                f"  [{idx}] {e.label}: {content or '(empty)'} bbox={bbox}"
            )
        gnotes = (g.get("notes") or "").strip()
        if gnotes:
            lines.append(f"  notes: {gnotes}")
        lines.append("")
    return "\n".join(lines).rstrip()


def _normalize_llm_results(
    raw_results: list[dict],
) -> tuple[list[dict], list[str]]:
    """Parse + dedup q values so every entry has a stable int ``q``.

    Returns ``(normalized, notes)``. ``normalized`` is a list of shallow-copied
    dicts with ``q`` overwritten to the stable int. Synthetic ids (9001+) are
    assigned for non-numeric labels and duplicates so no group is silently
    dropped. Both Call 2 and ``_apply_llm_results`` consume this stable form.
    """
    notes: list[str] = []
    normalized: list[dict] = []
    seen_qs: set[int] = set()
    next_synthetic = 9001
    for r in raw_results:
        if not isinstance(r, dict):
            continue
        r = dict(r)
        q_raw = r.get("q")
        q: int | None = None
        if isinstance(q_raw, bool):
            q = None
        elif isinstance(q_raw, int):
            q = q_raw
        elif isinstance(q_raw, str):
            m = re.match(r"\s*(\d+)", q_raw) or re.search(r"(\d+)", q_raw)
            if m:
                q = int(m.group(1))
        if q is None:
            q = next_synthetic
            next_synthetic += 1
            label = (q_raw if isinstance(q_raw, str) else repr(q_raw))[:40]
            notes.append(f"Synthetic q={q} for non-numeric label {label!r}")
        if q in seen_qs:
            orig = q
            q = next_synthetic
            next_synthetic += 1
            notes.append(f"Duplicate q={orig} → synthetic q={q}")
        seen_qs.add(q)
        r["q"] = q
        normalized.append(r)
    return normalized, notes


def _emit_boxes_llm(
    image_path: str,
    grouped: list[dict],
    ocr_result: dict,
    *,
    log: Callable[[str], None] | None = None,
) -> dict[int, list[list[float]]]:
    """Call 2: visually verify each group + emit final 0–1000 boxes.

    Returns ``{q: boxes}`` for every question the model answered. The caller
    falls back to deterministic geometry (``_blocks_to_boxes``) for any ``q``
    missing from this map.
    """
    _log = log or (lambda _m: None)
    grouped_text = _format_grouped_blocks(grouped, ocr_result)
    n_q = len(grouped)
    prompt = prompts.EMIT_BOXES.format(grouped_blocks=grouped_text)
    _log(f"Call 2 glm-5v-turbo box emission: {n_q} question(s)…")
    res = call_glm(
        [image_path], prompt,
        thinking=True, temperature=0.2, top_p=0.6, timeout=360,
    )
    if not res.get("success"):
        _log(f"Call 2 FAILED: {res.get('error')}")
        return {}
    content = res.get("content") or ""
    try:
        parsed = extract_json(content)
    except ValueError:
        _log(f"Call 2 FAILED: could not parse JSON (head: {content[:200]!r})")
        return {}
    results = parsed.get("results") if isinstance(parsed, dict) else parsed
    if not isinstance(results, list):
        for alt_key in ("questions", "items", "data", "结果", "题目"):
            v = parsed.get(alt_key) if isinstance(parsed, dict) else None
            if isinstance(v, list):
                results = v
                break
    if not isinstance(results, list):
        _log(f"Call 2 FAILED: no results list (keys="
             f"{list(parsed.keys()) if isinstance(parsed, dict) else type(parsed).__name__})")
        return {}

    boxes_map: dict[int, list[list[float]]] = {}
    for r in results:
        if not isinstance(r, dict):
            continue
        q_raw = r.get("q")
        q: int | None = None
        if isinstance(q_raw, bool):
            continue
        elif isinstance(q_raw, int):
            q = q_raw
        elif isinstance(q_raw, str):
            m = re.search(r"\d+", q_raw)
            q = int(m.group(0)) if m else None
        if q is None:
            continue
        raw_boxes = r.get("boxes") or []
        boxes: list[list[float]] = []
        for b in raw_boxes:
            if not isinstance(b, (list, tuple)) or len(b) != 4:
                continue
            try:
                coords = [float(v) for v in b]
            except (TypeError, ValueError):
                continue
            if (all(0 <= c <= 1000 for c in coords)
                    and coords[0] < coords[2] and coords[1] < coords[3]):
                boxes.append([round(c) for c in coords])
        if boxes:
            boxes_map[q] = boxes
    _log(f"Call 2 done: model returned boxes for {len(boxes_map)}/{n_q} question(s)")
    return boxes_map


def _apply_llm_results(
    llm_results: list[dict],
    ocr_result: dict,
    boxes_map: dict[int, list[list[float]]],
) -> tuple[list[_Question], list[str]]:
    """Merge Call 1 semantics + Call 2 boxes into internal _Question objects.

    ``llm_results`` must already be normalized (stable int ``q`` — see
    :func:`_normalize_llm_results`). ``boxes_map`` is Call 2's output
    (``{q: boxes}``). For any ``q`` missing from the map, deterministic
    geometry (``_blocks_to_boxes``) is used as a fallback.

    Returns ``(questions, notes)``. Each _Question has final_boxes_norm /
    final_type / final_reason set.
    """
    page = ocr_result["data_info"]["pages"][0]
    W, H = int(page["width"]), int(page["height"])
    all_elems = [Elem(b, W, H) for b in ocr_result["layout_details"][0]]

    questions: list[_Question] = []
    notes: list[str] = []
    for r in llm_results:
        if not isinstance(r, dict):
            continue
        q = r["q"]  # already normalized to a stable int

        block_refs = r.get("blocks") or []

        # --- Prefer Call 2 LLM boxes; fall back to deterministic geometry ---
        boxes = boxes_map.get(q)
        resolved: list[Elem] = []
        if boxes:
            # Still resolve elems for the q-number sanity check below.
            _, resolved, _ = _blocks_to_boxes(block_refs, all_elems, W, H, q=q)
            source = "llm"
        else:
            boxes, resolved, geom_notes = _blocks_to_boxes(
                block_refs, all_elems, W, H, q=q,
            )
            notes.extend(geom_notes)
            if boxes:
                notes.append(f"Q{q}: Call 2 omitted → deterministic geometry fallback")
                source = "geom"
            else:
                source = ""

        if not boxes:
            if block_refs:
                notes.append(f"Q{q}: no valid boxes, dropped")
            else:
                notes.append(f"Q{q}: no blocks, dropped")
            continue

        # --- q-number sanity check (cheap safety net since VERIFY is gone) ---
        if q < 9000 and resolved:
            joined = " ".join(e.content for e in resolved)
            if str(q) not in joined:
                notes.append(
                    f"Q{q}: grouped blocks do not mention question number — low confidence"
                )

        ques = _Question(q=q, groups=[], reason="")
        ques.final_boxes_norm = boxes
        ques.final_type = "multi" if len(boxes) > 1 else "single"
        ques.final_reason = (r.get("notes") or "").strip() or None
        questions.append(ques)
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
    """Run the three-stage OCR + LLM bbox pipeline.

    Stage 0: one ``layout_parsing`` call seeds OCR layout blocks. Call 1: one
    glm-5v-turbo call (GROUP_BLOCKS) groups blocks by question. Call 2: a
    second glm-5v-turbo call (EMIT_BOXES) visually verifies each group and
    emits final 0–1000 boxes. Deterministic geometry (``_blocks_to_boxes``)
    is used as a per-question fallback when Call 2 omits a question or fails.
    Returns a :class:`PipelineResult` with ``boxes`` in 0–1000 normalized space.

    ``language`` is forwarded to GLM-OCR (e.g. "MAL", "ENG"); ``None`` keeps
    the server default (CHN_ENG). ``max_workers`` is kept in the signature for
    API compatibility but is not used.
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

    # --- Call 1: LLM block-grouping -------------------------------------------
    raw_results = _group_blocks_llm(
        image_path, ocr_result, target_instruction, log=_log,
    )
    llm_results, norm_notes = _normalize_llm_results(raw_results)
    result.notes.extend(norm_notes)
    if not llm_results:
        result.notes.append("Call 1 returned no valid questions.")
        return result

    # --- Call 2: LLM box emission (visually verified) -------------------------
    boxes_map = _emit_boxes_llm(
        image_path, llm_results, ocr_result, log=_log,
    )

    # --- Merge Call 1 semantics + Call 2 boxes (geometry fallback per q) -----
    questions, validation_notes = _apply_llm_results(
        llm_results, ocr_result, boxes_map,
    )
    result.notes.extend(validation_notes)
    if not questions:
        result.notes.append("No valid questions after box emission.")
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
        qtype = ques.final_type or ("multi" if len(boxes_norm) > 1 else "single")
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
    _log(f"Pipeline done: {ok}/{len(out_questions)} question(s) boxed successfully")
    return result


# ---------------------------------------------------------------------------
# Final answer with crops — parallel per-crop calls (1 crop = 1 API call)
# ---------------------------------------------------------------------------


def answer_with_crops(
    crop_groups: list[tuple[str, list[str]]],
    question: str,
    *,
    log: Callable[[str], None] | None = None,
    max_workers: int = 4,
    on_result: Callable[[int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Feed each question's crop(s) to glm-5v-turbo in parallel (1 question = 1 call).

    Args:
        crop_groups: list of ``(label, [crop_paths])`` tuples — one entry per
            question. Cross-column questions with 2 boxes pass both crop paths
            in the same tuple so they go to the SAME call (the model needs both
            halves to answer).
        question: user's question.

    Returns a dict shaped like:
        ``{"success": bool, "content": str, "thinking": str | None,
           "results": [{q_label, success, relevant, content, thinking, error}, ...]}``.

    ``content`` concatenates per-question answers (filtered to drop "Not relevant"
    responses) so the shape stays backward-compatible with the single-call past.
    ``results`` carries the per-question breakdown for callers that want detail.
    ``on_result`` (if given) fires per-question as each call completes (streaming).
    """
    _log = log or (lambda _m: None)
    if not crop_groups:
        return {"success": False, "error": "No crop groups available; cannot answer."}

    n = len(crop_groups)
    total_imgs = sum(len(p) for _, p in crop_groups)
    _log(f"Answer stage: {n} question(s) / {total_imgs} crop(s) → {n} parallel glm-5v-turbo call(s)…")

    def _one_call(idx: int) -> tuple[int, dict[str, Any]]:
        label, paths = crop_groups[idx]
        prompt = prompts.ANSWER_SINGLE.format(q_label=label, question=question)
        res = call_glm(paths, prompt, thinking=True, timeout=240)

        # 后置置信度校验：对成功 + 相关 + 非残缺的第一轮结果，独立再看图判一次。
        if res.get("success"):
            content = (res.get("content") or "").strip()
            skip = (not content
                    or content.startswith("Not relevant to this question")
                    or (len(content) < 120 and any(
                        m in content.lower() for m in (
                            "content incomplete", "cannot answer",
                            "unable to answer", "missing information",
                            "i'm unable to answer"))))
            if not skip:
                vprompt = prompts.VERIFY.format(
                    q_label=label, question=question,
                    first_content=content,
                    first_thinking=res.get("thinking") or "",
                )
                vres = call_glm(paths, vprompt, thinking=True, timeout=240)
                if not vres.get("success"):
                    # 智谱偶发 1210 invalid input（E2E 测试确认非长度/内容触发，重试可绕过）
                    _log(f"  [!] {label} verify attempt 1 failed ({vres.get('error', '')[:120]}); retrying in 2s…")
                    time.sleep(2)
                    vres = call_glm(paths, vprompt, thinking=True, timeout=240)
                if vres.get("success"):
                    try:
                        vobj = extract_json(vres.get("content", ""))
                        final = (vobj.get("final_answer") or "").strip() or content
                        confident = bool(vobj.get("confident"))
                        res = {**res, "content": final, "confident": confident,
                               "verify_reason": vobj.get("reason") or ""}
                    except ValueError as e:
                        _log(f"  [!] {label} verify parse failed ({e}); using first-round answer")
                        res = {**res, "confident": None}
                else:
                    _log(f"  [!] {label} verify call failed: {vres.get('error')}; using first-round answer")
                    res = {**res, "confident": None}
            else:
                res = {**res, "confident": None}
        return idx, res

    # Preserve input order regardless of completion order.
    per_idx: list[dict[str, Any] | None] = [None] * n
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, n))) as ex:
        futures = [ex.submit(_one_call, i) for i in range(n)]
        for fut in as_completed(futures):
            idx, res = fut.result()
            per_idx[idx] = res
            label, paths = crop_groups[idx]
            ok = "✓" if res.get("success") else "✗"
            n_imgs = len(paths)
            suffix = f" ({n_imgs} crops)" if n_imgs > 1 else ""
            conf = res.get("confident")
            conf_tag = ""
            if conf is True:
                conf_tag = " [verify: OK]"
            elif conf is False:
                conf_tag = " [verify: LOW → 无法确认]"
            _log(f"  [{ok}] {label}{suffix}{conf_tag} done")
            if on_result:
                try:
                    on_result(idx, res)
                except Exception:
                    pass  # callback errors must not break the pipeline

    # Aggregate.
    per_q: list[dict[str, Any]] = []
    combined_parts: list[str] = []
    combined_thinking: list[str] = []
    any_success = False
    not_relevant_marker = "Not relevant to this question"

    for idx, res in enumerate(per_idx):
        res = res or {"success": False, "error": "Worker returned no result."}
        label = crop_groups[idx][0]
        content = res.get("content", "") if res.get("success") else ""
        thinking = res.get("thinking") if res.get("success") else None
        is_relevant = bool(content) and not content.strip().startswith(not_relevant_marker)

        per_q.append({
            "q_label": label,
            "success": bool(res.get("success")),
            "relevant": is_relevant,
            "content": content,
            "thinking": thinking,
            "confident": res.get("confident"),
            "error": res.get("error"),
        })

        if res.get("success") and content:
            any_success = True
            if is_relevant:
                combined_parts.append(f"### {label}\n\n{content}")
                if thinking:
                    combined_thinking.append(f"--- {label} ---\n{thinking}")

    combined_content = "\n\n---\n\n".join(combined_parts)
    if not combined_content:
        # Either all calls failed or all returned "Not relevant".
        if any_success:
            combined_content = "None of the cropped questions appear relevant to the user's question."
        else:
            errs = [f"{p['q_label']}: {p['error']}" for p in per_q if p["error"]]
            combined_content = "All answer calls failed:\n" + "\n".join(errs)

    return {
        "success": any_success,
        "content": combined_content,
        "thinking": "\n\n".join(combined_thinking) if combined_thinking else None,
        "results": per_q,
    }
