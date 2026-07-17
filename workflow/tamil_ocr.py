"""Subprocess wrapper around the `ocr_tamil` package.

The server runs on system Python (which doesn't have ocr_tamil installed);
this module shells out to the isolated conda env where ocr_tamil lives.
Keeps server deps unchanged.

Public API: :func:`run_tamil_ocr`.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

# Conda env where `pip install ocr_tamil` was done. Override via env var for
# portability to other machines.
CONDA_PYTHON = os.getenv(
    "OCR_TAMIL_PYTHON", "/opt/anaconda3/envs/ocr_tamil/bin/python"
)

# Inline child script — runs inside the conda env. Reads image path from
# argv[1], prints one JSON line to stdout. CRAFT detect + PARSEQ recognize
# is the only useful mode (recognize-only treats the whole image as one line).
_CHILD_SCRIPT = r"""
import json
import sys

img = sys.argv[1]
try:
    from ocr_tamil.ocr import OCR
    ocr = OCR(detect=True)
    out = ocr.predict(img)
except Exception as e:
    print(json.dumps({"success": False, "error": f"{type(e).__name__}: {e}"}))
    sys.exit(0)

# ocr_tamil.predict(detect=True) returns list[list[str]] (one group with many
# detected text segments). Flatten defensively.
segments = []
for group in out if isinstance(out, list) else [out]:
    if isinstance(group, list):
        for s in group:
            if isinstance(s, str) and s.strip():
                segments.append(s)
    elif isinstance(group, str) and group.strip():
        segments.append(group)
print(json.dumps({"success": True, "segments": segments}, ensure_ascii=False))
"""


def run_tamil_ocr(image_path: str, timeout: float = 180) -> dict:
    """Run ocr_tamil on the given image via the conda env subprocess.

    Returns a dict shaped like:
        {"success": True, "segments": [...], "text": "..."}
        {"success": False, "error": "..."}

    First call after install is slow (~85s) because the package downloads
    ~270 MB of model weights. Subsequent calls run in ~10s.
    """
    if not Path(image_path).exists():
        return {"success": False, "error": f"image not found: {image_path}"}
    if not Path(CONDA_PYTHON).exists():
        return {
            "success": False,
            "error": (
                f"ocr_tamil python not found at {CONDA_PYTHON}. "
                f"Set OCR_TAMIL_PYTHON to point at the conda env's python."
            ),
        }

    try:
        result = subprocess.run(
            [CONDA_PYTHON, "-c", _CHILD_SCRIPT, image_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"success": False, "error": f"OCR timed out after {timeout}s"}
    except Exception as e:
        return {"success": False, "error": f"subprocess failed: {e}"}

    if result.returncode != 0:
        return {
            "success": False,
            "error": f"child exited {result.returncode}: {result.stderr.strip()[:400]}",
        }

    # The child always prints one JSON line on success or failure.
    stdout = (result.stdout or "").strip()
    if not stdout:
        return {
            "success": False,
            "error": f"child produced no stdout. stderr: {result.stderr.strip()[:400]}",
        }
    last_line = stdout.splitlines()[-1]
    try:
        payload = json.loads(last_line)
    except Exception as e:
        return {"success": False, "error": f"failed to parse OCR output: {e}"}

    if not payload.get("success"):
        return payload

    segments = payload.get("segments") or []
    payload["text"] = " ".join(segments)
    return payload
