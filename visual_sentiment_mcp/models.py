"""Local vision model cache (MediaPipe Face Landmarker + AffectNet-8 VA ONNX) & VLM nuance pass.

Models are downloaded lazily into `%LOCALAPPDATA%\\TWiN\\Roshi-MCP\\visual-sentiment\\models\\`
(never committed into source repositories). Optional deep VLM nuance reasoning delegates
strictly through `roshi-model-manager-mcp` (`https://roshi.models.local/`) or
`roshi-environment-mcp` (`https://roshi.env.local/`) — never spawning unmanaged GPU runtimes.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import urllib.request
from pathlib import Path
from typing import Any

from .config import ensure_private_dir, get_default_models_dir

MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "face_landmarker": {
        "filename": "face_landmarker.task",
        "url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "size_hint_bytes": 3_758_596,
        "description": "Google MediaPipe Face Landmarker float16 (478 3D landmarks + 52 ARKit/FACS blendshapes + head pose matrix)",
        "license": "Apache-2.0",
    },
    "affectnet8_va": {
        "filename": "enet_b0_8_va_mtl.onnx",
        "url": "https://raw.githubusercontent.com/av-savchenko/face-emotion-recognition/main/models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx",
        "size_hint_bytes": 16_049_834,
        "description": "HSEmotion EfficientNet-B0 AffectNet-8 + Valence/Arousal Multi-Task ONNX (~0 MB VRAM on CPU)",
        "license": "Apache-2.0",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def get_model_path(model_key: str, models_dir: Path | None = None) -> Path:
    spec = MODEL_CATALOG[model_key]
    base = ensure_private_dir(models_dir or get_default_models_dir())
    return base / spec["filename"]


def get_models_status(models_dir: Path | None = None) -> dict[str, Any]:
    base = ensure_private_dir(models_dir or get_default_models_dir())
    items: dict[str, Any] = {}
    for key, spec in MODEL_CATALOG.items():
        p = base / spec["filename"]
        exists = p.is_file() and p.stat().st_size > 100_000
        items[key] = {
            "key": key,
            "filename": spec["filename"],
            "path": str(p),
            "downloaded": exists,
            "size_bytes": p.stat().st_size if exists else 0,
            "size_hint_bytes": spec["size_hint_bytes"],
            "description": spec["description"],
            "license": spec["license"],
        }
    return {"models_dir": str(base), "models": items}


def ensure_model_downloaded(
    model_key: str,
    *,
    models_dir: Path | None = None,
    timeout: float = 45.0,
) -> Path:
    """Download a local model weight atomically if not already cached."""
    spec = MODEL_CATALOG[model_key]
    target = get_model_path(model_key, models_dir)
    if target.is_file() and target.stat().st_size > 100_000:
        return target

    tmp = target.with_suffix(target.suffix + f".{os.getpid()}.part")
    req = urllib.request.Request(
        spec["url"],
        headers={"User-Agent": "roshi-visual-sentiment-mcp/0.1.0"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
            while True:
                buf = resp.read(1 << 16)
                if not buf:
                    break
                out.write(buf)
        if tmp.stat().st_size < 100_000:
            raise RuntimeError(f"Downloaded model {model_key} is unexpectedly small ({tmp.stat().st_size} bytes).")
        os.replace(tmp, target)
        return target
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def ensure_all_local_models(models_dir: Path | None = None) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for key in MODEL_CATALOG:
        try:
            p = ensure_model_downloaded(key, models_dir=models_dir)
            results[key] = {"status": "ready", "path": str(p), "size_bytes": p.stat().st_size}
        except Exception as exc:
            results[key] = {"status": "error", "error": str(exc)}
    return results


def analyze_jpeg_with_local_vlm(
    jpeg_bytes: bytes,
    *,
    prompt: str = "",
    prior_affect: dict[str, Any] | None = None,
    timeout: float = 35.0,
) -> dict[str, Any]:
    """Run an optional on-demand nuance pass via a running VLM in Roshi Model Manager.

    Never spawns unmanaged GPU processes or falls back to cloud APIs.
    """
    from .roshi_ecosystem import discover_running_local_vlm_endpoint

    endpoint_info = discover_running_local_vlm_endpoint()
    if not endpoint_info:
        return {
            "status": "no_local_vlm_running",
            "message": (
                "No running local vision-capable model was found in Roshi Model Manager "
                "(https://roshi.models.local/). Start a local VLM (e.g., Gemma 4 or Qwen VL) "
                "via `roshi-environment-mcp` (`manage_models`) or `roshi-model-manager-mcp` to enable deep VLM nuance passes."
            ),
        }

    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    prior_hint = ""
    if prior_affect:
        dom = prior_affect.get("dominant_emotion", "neutral")
        val = prior_affect.get("valence", 0.0)
        aro = prior_affect.get("arousal", 0.0)
        prior_hint = f" Real-time ONNX/MediaPipe baseline reads: dominant={dom}, valence={val}, arousal={aro}."

    user_prompt = (prompt or "").strip() or (
        "Analyze the facial expression, micro-expressions, posture, and apparent emotional nuance in this webcam frame. "
        "Be grounded, respectful, and concise (avoid overclaiming mental states or diagnoses)."
    )
    system_prompt = (
        "You are a local facial-expression nuance analyzer inside Roshi's Visual Sentiment MCP. "
        "Return strict JSON with keys: `nuance_summary` (1-2 crisp sentences), `apparent_emotions` (list of 1-3 words), "
        "`micro_cues` (list of 2-4 observable facial cues), `engagement_note` (short phrase), and `confidence` (0..1)."
        + prior_hint
    )

    payload = {
        "model": endpoint_info["model"],
        "temperature": 0.2,
        "max_tokens": 280,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            },
        ],
    }

    url = f"{endpoint_info['endpoint'].rstrip('/')}/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        content = str((((raw.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()
        parsed: dict[str, Any] | None = None
        if content:
            cleaned = content
            if "```" in cleaned:
                for block in cleaned.split("```"):
                    block_s = block.strip()
                    if block_s.startswith("json"):
                        block_s = block_s[4:].strip()
                    if block_s.startswith("{") and block_s.endswith("}"):
                        cleaned = block_s
                        break
            try:
                cand = json.loads(cleaned)
                if isinstance(cand, dict):
                    parsed = cand
            except Exception:
                parsed = None
        return {
            "status": "ok",
            "model": endpoint_info["model"],
            "source": endpoint_info["source"],
            "parsed": parsed,
            "raw_text": content,
        }
    except Exception as exc:
        return {
            "status": "vlm_error",
            "model": endpoint_info["model"],
            "source": endpoint_info["source"],
            "error": str(exc),
        }
