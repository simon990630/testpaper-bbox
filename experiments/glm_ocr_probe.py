#!/usr/bin/env python3
"""Probe the GLM-OCR layout_parsing API: dump every layout element's
label + normalized bbox + content, so we can judge granularity and whether
those boxes can drive question cropping.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from workflow.glm_client import get_api_key  # noqa: E402

URL = "https://open.bigmodel.cn/api/paas/v4/layout_parsing"


def to_data_uri(path: str) -> str:
    b = Path(path).read_bytes()
    ext = Path(path).suffix.lower().lstrip(".")
    mime = "image/png" if ext == "png" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(b).decode()}"


def main() -> None:
    img = sys.argv[1] if len(sys.argv) > 1 else "../testpaper_data/SPM Ekonomi MCQ (1)_p001.png"
    out = sys.argv[2] if len(sys.argv) > 2 else "/tmp/glm_ocr_result.json"
    payload = {
        "model": "glm-ocr",
        "file": to_data_uri(img),
        "return_crop_images": False,
        "need_layout_visualization": True,
    }
    headers = {"Authorization": f"Bearer {get_api_key()}", "Content-Type": "application/json"}
    print(f"POST {URL}  (img={img})")
    r = requests.post(URL, headers=headers, json=payload, timeout=180)
    print("status", r.status_code)
    if r.status_code >= 400:
        print(r.text[:1000])
        sys.exit(1)
    data = r.json()
    Path(out).write_text(json.dumps(data, ensure_ascii=False, indent=2))
    print("saved full result ->", out)

    print("\nkeys:", list(data.keys()))
    print("data_info:", data.get("data_info"))
    print("layout_visualization:", data.get("layout_visualization"))

    ld = data.get("layout_details") or []
    print(f"\nlayout_details: {len(ld)} page-group(s)")
    for pi, page in enumerate(ld):
        print(f"\n=== page {pi}: {len(page)} elements ===")
        for el in page:
            bb = el.get("bbox_2d")
            content = (el.get("content") or "").replace("\n", " ")
            if len(content) > 90:
                content = content[:90] + "…"
            print(f"[{el.get('index')}] {el.get('label'):8} {bb}  {content}")


if __name__ == "__main__":
    main()
