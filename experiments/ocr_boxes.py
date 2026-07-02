#!/usr/bin/env python3
"""Prototype: derive per-question bounding boxes from GLM-OCR layout_details.

Deterministic geometry over OCR blocks (no glm-5v-turbo coordinate guessing):
  1. cluster elements into columns by left-edge x
  2. anchor = block whose content starts with "N."
  3. same-column span = anchor .. next anchor in that column
       - if span has options (anchor text has A/B/C/D, or extra blocks/images
         follow in the same column) -> SINGLE, one union box
       - else (anchor alone at column bottom) -> CROSS-COLUMN: stem box +
         the option-like block sitting just above the next column's first anchor
Outputs normalized 0-1000 boxes (to match the skill / crop.py).
"""
from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from workflow.crop import crop_boxes  # noqa: E402
from workflow.glm_client import get_api_key  # noqa: E402

URL = "https://open.bigmodel.cn/api/paas/v4/layout_parsing"
# Question anchor: block starting with a number then a period OR just whitespace
# ("1. Antara" [Ekonomi]  or  "1 Antara" [Fizik/Matematik]), followed by content.
ANCHOR_RE = re.compile(r"^\s*(\d{1,2})(?:\s*[.\uff0e]\s*|\s+)\S")


def anchor_num(content: str) -> int | None:
    m = ANCHOR_RE.match(content or "")
    return int(m.group(1)) if m else None


def to_data_uri(path: str) -> str:
    b = Path(path).read_bytes()
    mime = "image/png" if path.lower().endswith(".png") else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(b).decode()}"


def call_ocr(img: str) -> dict:
    payload = {"model": "glm-ocr", "file": to_data_uri(img)}
    headers = {"Authorization": f"Bearer {get_api_key()}", "Content-Type": "application/json"}
    r = requests.post(URL, headers=headers, json=payload, timeout=180)
    r.raise_for_status()
    return r.json()


def _center_x(e: dict) -> float:
    b = e["bbox_2d"]
    return (b[0] + b[2]) / 2


def cluster_columns(els: list[dict], W: int) -> list[list[dict]]:
    """Bucket elements into columns by box center-x.

    Real multi-column layouts put columns far apart; within-column indentation
    (e.g. option lines) is small. So clustering on centers with a page-relative
    gutter (~12% of width) avoids splitting an indented option into a fake
    column. Wide full-width headers land in whichever cluster is nearest and are
    naturally excluded later because they sit above the question anchor.
    """
    if not els:
        return []
    gap = 0.12 * W
    centers = sorted({round(_center_x(e)) for e in els})
    clusters: list[list[int]] = [[centers[0]]]
    for x in centers[1:]:
        if x - clusters[-1][-1] > gap:
            clusters.append([x])
        else:
            clusters[-1].append(x)
    col_centers = [sum(c) / len(c) for c in clusters]

    def col_of(e: dict) -> int:
        cx = _center_x(e)
        return min(range(len(col_centers)), key=lambda i: abs(cx - col_centers[i]))

    cols: list[list[dict]] = [[] for _ in col_centers]
    for e in els:
        cols[col_of(e)].append(e)
    for c in cols:
        c.sort(key=lambda e: e["bbox_2d"][1])
    return cols


def has_options(text: str) -> bool:
    t = text or ""
    # Two or more option labels A/B/C/D present.
    return len(re.findall(r"(?:^|\n|\s)([ABCD])[\s.．、]", t)) >= 2


def union(boxes: list[list[float]]) -> list[float]:
    xs1 = min(b[0] for b in boxes)
    ys1 = min(b[1] for b in boxes)
    xs2 = max(b[2] for b in boxes)
    ys2 = max(b[3] for b in boxes)
    return [xs1, ys1, xs2, ys2]


def norm(box: list[float], W: int, H: int) -> list[float]:
    return [box[0] / W * 1000, box[1] / H * 1000, box[2] / W * 1000, box[3] / H * 1000]


def build_question_boxes(els: list[dict], W: int, H: int, target: int) -> dict:
    cols = cluster_columns(els, W)
    # Locate anchor + its column index + position within column.
    for ci, col in enumerate(cols):
        for pi, e in enumerate(col):
            if anchor_num(e.get("content", "")) == target:
                return _resolve(cols, ci, pi, W, H, target)
    return {"q": target, "error": "anchor not found", "boxes": []}


def _next_anchor_pos(col: list[dict], start: int) -> int:
    for j in range(start + 1, len(col)):
        if anchor_num(col[j].get("content", "")) is not None:
            return j
    return len(col)


def _resolve(cols, ci, pi, W, H, target) -> dict:
    col = cols[ci]
    anchor = col[pi]
    end = _next_anchor_pos(col, pi)
    span = col[pi:end]  # anchor + everything until next question in this column

    anchor_has_opts = has_options(anchor.get("content", ""))
    if anchor_has_opts or len(span) > 1:
        # SINGLE: options are inside the anchor or in blocks/images below it.
        box = union([e["bbox_2d"] for e in span])
        return {"q": target, "type": "single", "boxes": [norm(box, W, H)],
                "px": [box], "n_elems": len(span)}

    # CROSS-COLUMN: anchor alone at column bottom. Options sit just above the
    # first question anchor of the next column to the right.
    stem_box = anchor["bbox_2d"]
    opts_box = None
    if ci + 1 < len(cols):
        nxt = cols[ci + 1]
        first_anchor = _next_anchor_pos(nxt, -1)
        if first_anchor < len(nxt):
            above = [e for e in nxt[:first_anchor]]
            # option-like block(s) directly above the next anchor
            cand = [e for e in above if has_options(e.get("content", ""))]
            pick = cand[-1] if cand else (above[-1] if above else None)
            if pick is not None:
                opts_box = pick["bbox_2d"]
    boxes_px = [stem_box] + ([opts_box] if opts_box else [])
    return {"q": target, "type": "cross-column",
            "boxes": [norm(b, W, H) for b in boxes_px], "px": boxes_px,
            "reason": "跨栏（题干列底部，选项在右列顶部）"}


def main() -> None:
    img = sys.argv[1] if len(sys.argv) > 1 else "../testpaper_data/SPM Ekonomi MCQ (1)_p001.png"
    targets = [int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["1", "4", "9"])]
    outdir = sys.argv[3] if len(sys.argv) > 3 else "experiments/ocr_crops"

    data = call_ocr(img)
    page = data["data_info"]["pages"][0]
    W, H = page["width"], page["height"]
    els = data["layout_details"][0]
    print(f"OCR: {len(els)} elements, page {W}x{H}")

    for t in targets:
        res = build_question_boxes(els, W, H, t)
        print(json.dumps(res, ensure_ascii=False))
        if res.get("boxes"):
            saved = crop_boxes(img, res["boxes"], outdir, f"ocr_q{t}", scale=2)
            print("  crops:", [s["filename"] for s in saved])


if __name__ == "__main__":
    main()
