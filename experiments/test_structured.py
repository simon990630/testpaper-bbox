"""Quick test on Structured & Essay Question Samples."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path("/Users/zhangjun/zj_code/YTL-Simon/testpaper-ground")
sys.path.insert(0, str(ROOT / "testpaper-bbox"))

from workflow.crop import crop_boxes, denormalize  # noqa: E402
from workflow.glm_client import call_layout_parsing  # noqa: E402
from workflow.pipeline import run_bbox_pipeline  # noqa: E402

SRC = ROOT / "testpaper_data" / "Structured & Essay Question Samples"
OUT_DIR = ROOT / "runs_structured_v2"
LANGUAGE = "MAL"


def draw_overlay(img_path, questions, out_path):
    img = Image.open(img_path).convert("RGBA")
    W, H = img.size
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    COLOR = {1: (230, 30, 30, 200), 2: (40, 110, 230, 200),
             "group": (60, 170, 90, 200), "err": (120, 120, 120, 200)}
    for qr in questions:
        if not qr.boxes:
            color = COLOR["err"]
        elif len(qr.boxes) > 1:
            color = COLOR[2]
        elif qr.type == "group":
            color = COLOR["group"]
        else:
            color = COLOR[1]
        for box in qr.boxes:
            x1, y1, x2, y2 = denormalize(box, W, H)
            d.rectangle([x1, y1, x2, y2], outline=color, width=max(4, W // 400))
            d.text((x1 + 6, y1 + 4), f"Q{qr.q}/{qr.type}", fill=color)
    Image.alpha_composite(img, overlay).convert("RGB").save(out_path)


cases = sorted([p for p in SRC.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
print(f"Found {len(cases)} images")

for img_path in cases:
    slug = img_path.stem
    print(f"\n=== {slug} ===", flush=True)
    out = OUT_DIR / slug
    out.mkdir(parents=True, exist_ok=True)

    print(f"  OCR ...", flush=True)
    try:
        ocr = call_layout_parsing(str(img_path), language=LANGUAGE)
        n_blocks = len((ocr.get("layout_details") or [None])[0] or [])
        print(f"  OCR ok ({n_blocks} blocks)", flush=True)
    except Exception as e:
        print(f"  OCR FAILED: {e}", flush=True)
        continue

    try:
        result = run_bbox_pipeline(
            str(img_path), "all",
            language=LANGUAGE,
            ocr_result=ocr,
            log=lambda m, _s=slug: print(f"  [{_s}] {m}", flush=True),
        )
    except Exception as e:
        print(f"  PIPELINE FAILED: {e}", flush=True)
        continue

    W, H = Image.open(img_path).size
    qs_payload = []
    for qr in result.questions:
        entry = {"q": qr.q, "type": qr.type, "reason": qr.reason, "boxes_norm": qr.boxes,
                 "boxes_px": [denormalize(b, W, H) for b in qr.boxes]}
        if qr.boxes:
            saved = crop_boxes(str(img_path), qr.boxes, str(out), f"q{qr.q}")
            entry["crops"] = [{"filename": s["filename"], "box_px": s["box_px"]} for s in saved]
        qs_payload.append(entry)

    (out / "result.json").write_text(json.dumps({
        "image": str(img_path), "page": {"width": W, "height": H},
        "targets": list(result.targets), "notes": list(result.notes),
        "questions": qs_payload,
    }, ensure_ascii=False, indent=2))

    if result.questions:
        draw_overlay(img_path, result.questions, out / "overlay.png")

    n_q = sum(1 for q in qs_payload if q.get("crops"))
    multi = [q["q"] for q in qs_payload if len(q["boxes_norm"]) > 1]
    types = sorted({q["type"] for q in qs_payload if q.get("crops")})
    print(f"  -> {n_q} questions, multi={multi}, types={types}", flush=True)
    for q in qs_payload:
        print(f"     Q{q['q']} type={q['type']} #boxes={len(q['boxes_norm'])} reason={(q.get('reason') or '')[:80]}", flush=True)
