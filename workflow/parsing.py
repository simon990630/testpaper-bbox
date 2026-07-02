"""Lenient extraction of JSON objects from model `content` text.

glm-5v-turbo often wraps JSON in ``` fences or adds prose around it. These
helpers strip that and pull out the outermost balanced `{ ... }` object.
"""

from __future__ import annotations

import json
import re
from typing import Any


def _strip_fences(text: str) -> str:
    text = text.strip()
    # Remove leading ```json / ``` and trailing ```
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _extract_outermost_object(text: str) -> str | None:
    """Return the substring of the first balanced top-level {...} object."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def extract_json(content: str) -> dict[str, Any]:
    """Parse a JSON object out of model content. Raises ValueError on failure."""
    if not content or not content.strip():
        raise ValueError("empty model content")
    cleaned = _strip_fences(content)
    # Fast path: whole thing is JSON.
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    candidate = _extract_outermost_object(cleaned)
    if candidate is None:
        raise ValueError(f"no JSON object found in content: {content[:200]!r}")
    try:
        obj = json.loads(candidate)
    except Exception as e:
        raise ValueError(f"failed to parse JSON: {e}; snippet={candidate[:200]!r}")
    if not isinstance(obj, dict):
        raise ValueError("parsed JSON is not an object")
    return obj
