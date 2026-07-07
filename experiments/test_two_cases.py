"""Quick test on 2 cases: homework + CamScanner p003 (shared-context scenarios).

Runs each image through the full pipeline (OCR + bbox) and dumps result.json +
overlay.png to runs_v6_test/<slug>/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path("/Users/zhangjun/zj_code/YTL-Simon/testpaper-ground")
sys.path.insert(0, str(ROOT / "testpaper-bbox"))

from workflow.crop import crop_boxes, denormalize  # noqa: E402
from workflow.glm_client import call_layout_parsing  # noqa: E402
from workflow.pipeline import run_bbox_pipeline  # noqa: E402

CASES = [
    (ROOT / "testpaper_data" / "homework-1783293622.jpg", "homework"),
    (ROOT / "testpaper_data" / "subjective" / "CamScanner 19-06-2026 17.59 _1__p003.png", "camscanner_p003"),
]

OUT_DIR = ROOT / "runs_v6_test"
LANGUAGE = "MAL"


def draw_overlay(img_path: Path, questions, out_path: Path) -> None:
    from PIL import ImageDraw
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


for img_path, slug in CASES:
    print(f"\n=== {slug} ===", flush=True)
    out = OUT_DIR / slug
    out.mkdir(parents=True, exist_ok=True)

    print(f"  OCR ...", flush=True)
    ocr = call_layout_parsing(str(img_path), language=LANGUAGE)
    print(f"  OCR ok", flush=True)

    result = run_bbox_pipeline(
        str(img_path), "all",
        language=LANGUAGE,
        ocr_result=ocr,
        log=lambda m, _s=slug: print(f"  [{_s}] {m}", flush=True),
    )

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
    print(f"  -> {out}", flush=True)
