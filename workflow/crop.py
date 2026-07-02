"""Crop normalized (0–1000) bounding boxes out of a paper image."""

from __future__ import annotations

from pathlib import Path

from PIL import Image


def denormalize(box: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    """Convert a [x1,y1,x2,y2] box in 0–1000 space to pixel coordinates."""
    x1, y1, x2, y2 = box
    px1 = int(round(x1 / 1000 * width))
    py1 = int(round(y1 / 1000 * height))
    px2 = int(round(x2 / 1000 * width))
    py2 = int(round(y2 / 1000 * height))
    # Normalize ordering + clamp to image bounds.
    px1, px2 = sorted((px1, px2))
    py1, py2 = sorted((py1, py2))
    px1 = max(0, min(px1, width))
    px2 = max(0, min(px2, width))
    py1 = max(0, min(py1, height))
    py2 = max(0, min(py2, height))
    return px1, py1, px2, py2


def crop_boxes(
    image_path: str,
    boxes: list[list[float]],
    out_dir: str,
    prefix: str,
    *,
    scale: int = 2,
) -> list[dict]:
    """Crop each normalized box from the image.

    Returns a list of dicts: {"path", "filename", "box_norm", "box_px", "size"}.
    Multiple boxes (e.g. cross-column stem + options) are saved as separate
    files prefix_0.png, prefix_1.png, ...
    """
    img = Image.open(image_path).convert("RGB")
    width, height = img.size
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    for idx, box in enumerate(boxes):
        px1, py1, px2, py2 = denormalize(box, width, height)
        if px2 - px1 < 2 or py2 - py1 < 2:
            # Degenerate box; skip but record.
            continue
        crop = img.crop((px1, py1, px2, py2))
        w, h = crop.size
        if scale and scale != 1:
            crop = crop.resize((w * scale, h * scale))
        suffix = f"_{idx}" if len(boxes) > 1 else ""
        filename = f"{prefix}{suffix}.png"
        out_path = str(Path(out_dir) / filename)
        crop.save(out_path)
        results.append(
            {
                "path": out_path,
                "filename": filename,
                "box_norm": [round(float(v)) for v in box],
                "box_px": [px1, py1, px2, py2],
                "size": [px2 - px1, py2 - py1],
            }
        )
    return results
