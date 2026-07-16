"""Thin client for the Zhipu glm-5v-turbo multimodal chat endpoint.

This is the single point through which the whole workflow talks to the model.
It mirrors the behaviour of the `glm-vision` skill CLI: images may be local
file paths, http(s) URLs, or data/base64 URIs; thinking mode is ON by default.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from PIL import Image

DEFAULT_MODEL = "glm-5v-turbo"
DEFAULT_API_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
DEFAULT_OCR_URL = "https://open.bigmodel.cn/api/paas/v4/layout_parsing"
DEFAULT_OCR_MODEL = "glm-ocr"
DEFAULT_TIMEOUT = 180

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
IMAGE_MIME_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
MAX_IMAGE_SIZE_MB = 5
MAX_IMAGE_DIM = 6000  # max(width, height) in pixels


def _load_dotenv_once() -> None:
    """Populate os.environ from the nearest .env files (without overriding)."""
    candidates = [
        Path(__file__).resolve().parent.parent / ".env",
        Path(__file__).resolve().parents[2] / ".claude" / "skills" / "glm-vision" / ".env",
    ]
    for env_file in candidates:
        if not env_file.exists():
            continue
        try:
            for line in env_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip()
                if k and k not in os.environ:
                    os.environ[k] = v
        except OSError:
            continue


def get_api_key() -> str:
    """Return the Zhipu API key from env / .env, or empty string if not set.

    Callers are responsible for surfacing the missing-key error to their
    callers (raise or return an error dict). See .env.example for setup.
    """
    _load_dotenv_once()
    return os.getenv("ZHIPU_API_KEY", "").strip()


def get_api_url() -> str:
    _load_dotenv_once()
    return os.getenv("GLM_VISION_API_URL", "").strip() or DEFAULT_API_URL


def get_ocr_api_url() -> str:
    _load_dotenv_once()
    return os.getenv("GLM_OCR_API_URL", "").strip() or DEFAULT_OCR_URL


def _file_field(image_input: str) -> str:
    """Accept http(s)/data URIs or a local file path -> data URI for layout_parsing."""
    return _normalize_image(image_input)


def call_layout_parsing(
    image: str,
    *,
    model: str = DEFAULT_OCR_MODEL,
    language: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Call GLM-OCR `layout_parsing` (image-only, no prompt) and return raw JSON.

    ``language`` overrides the server default (CHN_ENG). Valid values per the
    GLM docs: AUTO, ENG, JAP, KOR, FRE, SPA, POR, GER, ITA, RUS, DAN, DUT,
    MAL, SWE, IND, POL, ROM, TUR, GRE, HUN, THA, VIE, ARA, HIN.

    Returns the parsed JSON dict from the platform. Raises RuntimeError on
    non-2xx responses so callers can surface a clear error.
    """
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError("ZHIPU_API_KEY not configured.")
    try:
        file_field = _file_field(image)
    except ValueError as e:
        raise RuntimeError(str(e))

    payload = {"model": model, "file": file_field}
    if language:
        payload["language_type"] = language
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        resp = requests.post(get_ocr_api_url(), headers=headers, json=payload, timeout=timeout)
    except requests.Timeout:
        raise RuntimeError(f"OCR request timed out after {timeout}s.")
    except requests.RequestException as e:
        raise RuntimeError(f"OCR request failed: {e}")

    if resp.status_code >= 400:
        raise RuntimeError(f"GLM-OCR error ({resp.status_code}): {resp.text[:300]}")
    try:
        return resp.json()
    except Exception:
        raise RuntimeError(f"GLM-OCR returned invalid JSON: {resp.text[:300]}")


def _is_url(s: str) -> bool:
    try:
        r = urlparse(s)
        return r.scheme in ("http", "https") and bool(r.netloc)
    except Exception:
        return False


def _fit_image_to_limits(path: str) -> tuple[bytes, str]:
    """Read image from disk; if size > MAX_IMAGE_SIZE_MB or max dimension >
    MAX_IMAGE_DIM, downscale and/or re-encode as JPEG to fit. Returns
    (image_bytes, mime_type). The returned bytes always satisfy both limits
    unless PIL cannot decode the file at all, in which case the original
    bytes are returned and the upstream API will reject them.
    """
    raw = Path(path).read_bytes()
    ext = Path(path).suffix.lower()
    mime = IMAGE_MIME_TYPES.get(ext, "image/jpeg")
    size_mb = len(raw) / (1024 * 1024)

    try:
        with Image.open(io.BytesIO(raw)) as probe:
            W, H = probe.size
    except Exception:
        return raw, mime  # let the API surface the error

    if size_mb <= MAX_IMAGE_SIZE_MB and max(W, H) <= MAX_IMAGE_DIM:
        return raw, mime

    src = Image.open(io.BytesIO(raw))
    try:
        if max(W, H) > MAX_IMAGE_DIM:
            scale = MAX_IMAGE_DIM / max(W, H)
            src = src.resize((int(W * scale), int(H * scale)), Image.LANCZOS)
        if src.mode in ("RGBA", "P", "LA", "PA"):
            src = src.convert("RGB")
        # Re-encode as JPEG, decreasing quality until under size limit.
        data = b""
        for q in (90, 85, 80, 75, 70, 60, 50):
            buf = io.BytesIO()
            src.save(buf, format="JPEG", quality=q)
            data = buf.getvalue()
            if len(data) / (1024 * 1024) <= MAX_IMAGE_SIZE_MB:
                return data, "image/jpeg"
        return data, "image/jpeg"  # best effort (lowest quality)
    finally:
        try:
            src.close()
        except Exception:
            pass


def _local_image_to_data_uri(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise ValueError(f"file not found: {path}")
    ext = p.suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTS:
        raise ValueError(f"unsupported format '{ext}'. Only {sorted(SUPPORTED_IMAGE_EXTS)}.")
    data, mime = _fit_image_to_limits(str(p))
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _normalize_image(image_input: str) -> str:
    s = image_input.strip()
    if s.startswith("data:"):
        return s
    if s.startswith("base64:"):
        return f"data:image/jpeg;base64,{s[7:]}"
    if _is_url(s):
        return s
    return _local_image_to_data_uri(s)


def call_glm(
    images: list[str],
    prompt: str,
    *,
    thinking: bool = True,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.8,
    top_p: float = 0.6,
    max_tokens: int | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Call glm-5v-turbo once and return a structured result.

    Returns a dict shaped like:
        {"success": bool, "content": str, "thinking": str | None,
         "usage": {...}, "error": str (on failure)}
    """
    api_key = get_api_key()
    if not api_key:
        return {"success": False, "error": "ZHIPU_API_KEY not configured."}
    if not images:
        return {"success": False, "error": "At least one image is required."}

    try:
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": _normalize_image(img)}}
            for img in images
        ]
    except ValueError as e:
        return {"success": False, "error": str(e)}
    content.append({"type": "text", "text": prompt})

    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": temperature,
        "top_p": top_p,
        "stream": False,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if thinking:
        payload["thinking"] = {"type": "enabled"}

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    try:
        resp = requests.post(get_api_url(), headers=headers, json=payload, timeout=timeout)
    except requests.Timeout:
        return {"success": False, "error": f"Request timed out after {timeout}s."}
    except requests.RequestException as e:
        return {"success": False, "error": f"Request failed: {e}"}

    if resp.status_code in (401, 403):
        return {"success": False, "error": f"Authentication failed ({resp.status_code}): {resp.text[:200]}"}
    if resp.status_code == 429:
        return {"success": False, "error": f"Rate limited (429): {resp.text[:200]}"}
    if resp.status_code >= 400:
        return {"success": False, "error": f"API error ({resp.status_code}): {resp.text[:200]}"}

    try:
        result = resp.json()
    except Exception:
        return {"success": False, "error": f"Invalid JSON: {resp.text[:200]}"}

    choice = (result.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    answer = message.get("content") or ""
    if isinstance(answer, list):
        answer = "".join(p.get("text", "") for p in answer if isinstance(p, dict))

    thinking_text: str | None = None
    for key in ("reasoning_content", "thinking_summary", "reasoning"):
        v = message.get(key)
        if isinstance(v, str) and v.strip():
            thinking_text = v.strip()
            break

    out: dict[str, Any] = {
        "success": True,
        "content": answer,
        "thinking": thinking_text,
        "usage": result.get("usage", {}),
    }
    if choice.get("finish_reason") == "sensitive":
        out["warning"] = "Content blocked by safety review (finish_reason: sensitive)."
    return out


def call_glm_stream(
    images: list[str],
    prompt: str,
    *,
    thinking: bool = True,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.8,
    top_p: float = 0.6,
    max_tokens: int | None = None,
    timeout: float = DEFAULT_TIMEOUT,
):
    """Stream glm-5v-turbo with SSE. Yields dict chunks:

        {"type": "thinking_delta", "text": "..."}  # reasoning_content increment
        {"type": "content_delta", "text": "..."}   # answer increment
        {"type": "done", "usage": {...}}           # stream finished
        {"type": "error", "error": "..."}          # failure
    """
    api_key = get_api_key()
    if not api_key:
        yield {"type": "error", "error": "ZHIPU_API_KEY not configured."}
        return
    if not images:
        yield {"type": "error", "error": "At least one image is required."}
        return

    try:
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": _normalize_image(img)}}
            for img in images
        ]
    except ValueError as e:
        yield {"type": "error", "error": str(e)}
        return
    content.append({"type": "text", "text": prompt})

    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if thinking:
        payload["thinking"] = {"type": "enabled"}

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        resp = requests.post(
            get_api_url(), headers=headers, json=payload, timeout=timeout, stream=True
        )
    except requests.Timeout:
        yield {"type": "error", "error": f"Request timed out after {timeout}s."}
        return
    except requests.RequestException as e:
        yield {"type": "error", "error": f"Request failed: {e}"}
        return

    if resp.status_code in (401, 403):
        yield {"type": "error", "error": f"Authentication failed ({resp.status_code})."}
        return
    if resp.status_code == 429:
        yield {"type": "error", "error": "Rate limited (429)."}
        return
    if resp.status_code >= 400:
        yield {"type": "error", "error": f"API error ({resp.status_code}): {resp.text[:200]}"}
        return

    usage: dict[str, Any] = {}
    try:
        for raw in resp.iter_lines(decode_unicode=True):
            if not raw:
                continue
            line = raw.strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if delta.get("reasoning_content"):
                yield {"type": "thinking_delta", "text": delta["reasoning_content"]}
            if delta.get("content"):
                yield {"type": "content_delta", "text": delta["content"]}
    except Exception as e:
        yield {"type": "error", "error": f"Stream read failed: {e}"}
        return
    finally:
        try:
            resp.close()
        except Exception:
            pass

    yield {"type": "done", "usage": usage}
