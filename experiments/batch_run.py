"""Batch-run the bbox pipeline over the objective test directories.

For each image: run the pipeline (question="all"), save per-image artifacts
(overlay.png, q{N}[_{0,1}].png crops, result.json) under runs/<page_name>/,
and refresh runs/_summary.json.

Usage:
    python batch_run.py
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path("/Users/zhangjun/zj_code/YTL-Simon/testpaper-ground")
sys.path.insert(0, str(ROOT / "testpaper-bbox"))

from workflow.crop import crop_boxes, denormalize  # noqa: E402
from workflow.pipeline import run_bbox_pipeline  # noqa: E402

SOURCE_DIRS = [
    ROOT / "testpaper_data" / "objective",
    ROOT / "testpaper_data" / "Test Sample 2 (2nd of June 2026)" / "objective" / "convert_to_8MB",
]
RUNS_DIR = ROOT / "runs"

# GLM-OCR language hint. Malay papers dominate the corpus; "MAL" lets the OCR
# model pick Malay-specific tokenization instead of the default CHN_ENG path.
# Valid values: AUTO, ENG, JAP, KOR, FRE, SPA, POR, GER, ITA, RUS, DAN, DUT,
# MAL, SWE, IND, POL, ROM, TUR, GRE, HUN, THA, VIE, ARA, HIN.
OCR_LANGUAGE = "MAL"

# RGBA colors for overlay boxes: cross-column = blue, single = red, error = gray.
COLOR_SINGLE = (230, 30, 30, 200)
COLOR_CROSS = (40, 110, 230, 200)
COLOR_ERR = (120, 120, 120, 200)


def _page_name(src_slug: str, img_path: Path) -> str:
    return f"{src_slug}__{img_path.stem}"


def _draw_overlay(image_path: Path, questions: list, out_path: Path) -> None:
    img = Image.open(image_path).convert("RGBA")
    W, H = img.size
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for qr in questions:
        color = COLOR_CROSS if qr.type == "cross-column" else (
            COLOR_ERR if not qr.boxes else COLOR_SINGLE
        )
        for box in qr.boxes:
            x1, y1, x2, y2 = denormalize(box, W, H)
            d.rectangle([x1, y1, x2, y2], outline=color, width=4)
            label = f"Q{qr.q}"
            d.text((x1 + 4, y1 + 2), label, fill=color)
    out = Image.alpha_composite(img, overlay).convert("RGB")
    out.save(out_path)


def _process_image(src_slug: str, img_path: Path) -> dict:
    page_name = _page_name(src_slug, img_path)
    out_dir = RUNS_DIR / page_name
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    log = lambda m: print(f"  [{page_name}] {m}", flush=True)
    try:
        result = run_bbox_pipeline(str(img_path), "all", language=OCR_LANGUAGE, log=log)
    except Exception as e:
        log(f"PIPELINE FAILED: {e}")
        traceback.print_exc()
        return {
            "page": page_name,
            "image": str(img_path),
            "error": str(e),
            "questions": 0,
            "boxes": 0,
        }

    crops_payload = []
    for qr in result.questions:
        if not qr.boxes:
            crops_payload.append({"q": qr.q, "type": qr.type, "error": qr.error, "crops": []})
            continue
        saved = crop_boxes(str(img_path), qr.boxes, str(out_dir), f"q{qr.q}")
        crops_payload.append({
            "q": qr.q,
            "type": qr.type,
            "reason": qr.reason,
            "boxes_norm": qr.boxes,
            "boxes_px": [denormalize(b, *Image.open(img_path).size) for b in qr.boxes],
            "crops": [
                {"filename": s["filename"], "box_norm": s["box_norm"], "box_px": s["box_px"]}
                for s in saved
            ],
        })

    _draw_overlay(img_path, result.questions, out_dir / "overlay.png")

    result_json = {
        "success": True,
        "image": str(img_path),
        "page": {
            "width": Image.open(img_path).size[0],
            "height": Image.open(img_path).size[1],
        },
        "column_margins": (result.questions[0].ocr.get("column_margins") if result.questions else []),
        "available_questions": (result.questions[0].ocr.get("available") if result.questions else []),
        "targets": result.targets,
        "notes": result.notes,
        "questions": crops_payload,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "result.json").write_text(json.dumps(result_json, ensure_ascii=False, indent=2))

    n_q = sum(1 for qr in result.questions if qr.boxes)
    n_box = sum(len(qr.boxes) for qr in result.questions if qr.boxes)
    cross = [qr.q for qr in result.questions if qr.type == "cross-column" and qr.boxes]
    log(f"done: {n_q} questions, {n_box} boxes, cross-column={cross}, {result_json['elapsed_sec']}s")

    return {
        "page": page_name,
        "image": str(img_path),
        "questions": n_q,
        "boxes": n_box,
        "cross_column": cross,
        "notes": result.notes,
        "elapsed_sec": result_json["elapsed_sec"],
    }


def main() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    summary: list[dict] = []

    for src in SOURCE_DIRS:
        if not src.exists():
            print(f"!! source dir missing, skipping: {src}", flush=True)
            continue
        src_slug = "objective" if src.parent.name == "testpaper_data" else "sample2"
        imgs = sorted(
            p for p in src.iterdir()
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"} and not p.name.startswith(".")
        )
        print(f"\n=== {src_slug} ({len(imgs)} images) ===", flush=True)
        for img in imgs:
            print(f"\n--- {img.name} ---", flush=True)
            entry = _process_image(src_slug, img)
            summary.append(entry)

    (RUNS_DIR / "_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nWrote {RUNS_DIR / '_summary.json'} ({len(summary)} pages)", flush=True)

    # Console summary table
    print("\n=== SUMMARY ===", flush=True)
    print(f"{'page':<55} {'q':>3} {'box':>4} {'cross':<20} {'sec':>6}", flush=True)
    for e in summary:
        cross_str = ",".join(str(q) for q in e.get("cross_column", []))
        print(f"{e['page']:<55} {e.get('questions', 0):>3} {e.get('boxes', 0):>4} "
              f"{cross_str:<20} {e.get('elapsed_sec', 0):>6}", flush=True)


if __name__ == "__main__":
    main()
