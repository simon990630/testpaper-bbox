"""Quick single-image test. Usage: python experiments/test_one.py <img_path> [slug]"""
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

img_path = Path(sys.argv[1])
slug = sys.argv[2] if len(sys.argv) > 2 else img_path.stem
LANGUAGE = "MAL"
OUT_DIR = ROOT / "runs_one"


def draw_overlay(img_path, questions, out_path):
    img = Image.open(img_path).convert("RGBA")
    W, H = img.size
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    COLOR = {1: (230, 30, 30, 200), 2: (40, 110, 230, 200),
             "err": (120, 120, 120, 200)}
    for qr in questions:
        if not qr.boxes:
            color = COLOR["err"]
        elif len(qr.boxes) > 1:
            color = COLOR[2]
        else:
            color = COLOR[1]
        for box in qr.boxes:
            x1, y1, x2, y2 = denormalize(box, W, H)
            d.rectangle([x1, y1, x2, y2], outline=color, width=max(3, W // 400))
            d.text((x1 + 4, y1 + 2), f"Q{qr.q}", fill=color)
    Image.alpha_composite(img, overlay).convert("RGB").save(out_path)


out = OUT_DIR / slug
out.mkdir(parents=True, exist_ok=True)

print(f"=== {slug} === ({img_path.name})", flush=True)
print(f"  OCR ...", flush=True)
ocr = call_layout_parsing(str(img_path), language=LANGUAGE)
n_blocks = len((ocr.get("layout_details") or [None])[0] or [])
print(f"  OCR ok ({n_blocks} blocks)", flush=True)

result = run_bbox_pipeline(
    str(img_path), "all",
    language=LANGUAGE,
    ocr_result=ocr,
    log=lambda m, _s=slug: print(f"  [{_s}] {m}", flush=True),
)

W, H = Image.open(img_path).size
qs_payload = []
for qr in result.questions:
    entry = {"q": qr.q, "boxes_norm": qr.boxes,
             "boxes_px": [denormalize(b, W, H) for b in qr.boxes],
             "reason": qr.reason}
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

print(f"\n=== RESULT ===", flush=True)
for q in qs_payload:
    print(f"  Q{q['q']} #boxes={len(q['boxes_norm'])} norm={q['boxes_norm']}", flush=True)
    print(f"    px={q['boxes_px']}", flush=True)
    print(f"    reason={(q.get('reason') or '')[:120]}", flush=True)
print(f"\n  -> {out}", flush=True)
