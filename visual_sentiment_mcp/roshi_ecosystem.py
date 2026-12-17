"""Zero-dependency Roshi / TWiN ecosystem discovery & sibling MCP integration for Visual Sentiment MCP.

Behavior:
  - Auto-detects `roshi-server-manager-mcp` (https://roshi.servers.local) and registers
    `roshi-visual-sentiment-mcp` under canonical URL `https://roshi.visual-sentiment.local`
    on port `8814` with `auto_start=False` (on-demand per Core Boot Quartet policy).
  - Delegates optional deep VLM nuance analysis strictly through `roshi-model-manager-mcp`
    (https://roshi.models.local) or `roshi-environment-mcp` (https://roshi.env.local).
  - Publishes `sentiment.visual.{update,shift,alert}` events to `roshi-agent-board-mcp`
    (https://roshi.board.local) using the shared `roshi.sentiment.v1` multimodal envelope
    aligned with sibling `roshi-audio-sentiment-mcp` (https://roshi.audio-sentiment.local).
  - Sends optional gentle check-ins via `roshi-speech-mcp` (https://roshi.speech.local).
"""

from __future__ import annotations

import json
import os
import socket
import ssl
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from . import CANONICAL_HOSTNAME, CANONICAL_URL, DEFAULT_DASHBOARD_PORT, SERVICE_ID, SERVICE_NAME

SERVER_MANAGER_URL = os.environ.get("ROSHI_SERVER_MANAGER_URL", "https://roshi.servers.local").rstrip("/")
MODEL_MANAGER_URL = os.environ.get("ROSHI_MODEL_MANAGER_URL", "https://roshi.models.local").rstrip("/")
SPEECH_DAEMON_URL = os.environ.get("ROSHI_SPEECH_DAEMON_URL", "https://roshi.speech.local").rstrip("/")
AGENT_BOARD_URL = os.environ.get("ROSHI_AGENT_BOARD_URL", "https://roshi.board.local").rstrip("/")
ENVIRONMENT_URL = os.environ.get("ROSHI_ENVIRONMENT_URL", "https://roshi.env.local").rstrip("/")
AUDIO_SENTIMENT_URL = os.environ.get("ROSHI_AUDIO_SENTIMENT_URL", "https://roshi.audio-sentiment.local").rstrip("/")

ROSHI_LOCAL_CA_PATH = Path.home() / ".roshi-server-manager-mcp" / "certs" / "roshi-local-ca.crt"

_INTERNAL_FALLBACK_PORTS: dict[str, int] = {
    "roshi.servers.local": 8790,
    "roshi.models.local": 8780,
    "roshi.board.local": 8785,
    "roshi.speech.local": 8765,
    "roshi.env.local": 8795,
    "roshi.visual-sentiment.local": DEFAULT_DASHBOARD_PORT,
    "roshi.audio-sentiment.local": 8815,
}

_LOCAL_OPENER_CACHE: tuple[float | None, urllib.request.OpenerDirector] | None = None


def _build_local_ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    if ROSHI_LOCAL_CA_PATH.exists():
        try:
            ctx.load_verify_locations(cafile=str(ROSHI_LOCAL_CA_PATH))
        except Exception:
            pass
    return ctx


def get_local_opener() -> urllib.request.OpenerDirector:
    global _LOCAL_OPENER_CACHE
    try:
        mtime: float | None = ROSHI_LOCAL_CA_PATH.stat().st_mtime if ROSHI_LOCAL_CA_PATH.exists() else None
    except OSError:
        mtime = None
    if _LOCAL_OPENER_CACHE is None or _LOCAL_OPENER_CACHE[0] != mtime:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            urllib.request.HTTPSHandler(context=_build_local_ssl_context()),
        )
        _LOCAL_OPENER_CACHE = (mtime, opener)
    return _LOCAL_OPENER_CACHE[1]


def _fallback_loopback_url(url: str) -> str | None:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or host not in _INTERNAL_FALLBACK_PORTS:
        return None
    port = _INTERNAL_FALLBACK_PORTS[host]
    path = parsed.path or ""
    query = f"?{parsed.query}" if parsed.query else ""
    return f"http://127.0.0.1:{port}{path}{query}"


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 0.7,
) -> dict[str, Any] | None:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    opener = get_local_opener()
    urls = [url]
    fallback = _fallback_loopback_url(url)
    if fallback:
        urls.append(fallback)
    for target in urls:
        req = urllib.request.Request(target, data=data, headers=headers, method=method)
        try:
            with opener.open(req, timeout=timeout) as resp:
                if 200 <= resp.status < 300:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue
    return None


def is_server_manager_running() -> bool:
    res = _http_json("GET", f"{SERVER_MANAGER_URL}/api/v1/health", timeout=0.45)
    return bool(isinstance(res, dict) and res.get("status") == "ok")


def is_model_manager_running() -> bool:
    res = _http_json("GET", f"{MODEL_MANAGER_URL}/api/v1/health", timeout=0.45)
    return bool(isinstance(res, dict) and res.get("status") == "ok")


def is_environment_running() -> bool:
    res = _http_json("GET", f"{ENVIRONMENT_URL}/api/v1/health", timeout=0.45)
    return bool(isinstance(res, dict) and res.get("status") == "ok")


def is_agent_board_running() -> bool:
    res = _http_json("GET", f"{AGENT_BOARD_URL}/api/health", timeout=0.45)
    return bool(isinstance(res, dict) and (res.get("status") == "ok" or res.get("ok") is True))


def is_speech_daemon_running() -> bool:
    res = _http_json("GET", f"{SPEECH_DAEMON_URL}/health", timeout=0.45)
    return bool(isinstance(res, dict) and (res.get("status") == "ok" or res.get("ok") is True))


def is_audio_sentiment_running() -> bool:
    res = _http_json("GET", f"{AUDIO_SENTIMENT_URL}/api/v1/health", timeout=0.45)
    return bool(isinstance(res, dict) and res.get("status") == "ok")


def discover_running_local_vlm_endpoint() -> dict[str, Any] | None:
    """Discover a running local vision-capable VLM via Roshi Model Manager / Environment."""
    # 1. Preferred: Model Manager task resolver (`task=vlm`) returns verified running VLMs
    resolved = _http_json("GET", f"{MODEL_MANAGER_URL}/api/v1/tasks/resolve?task=vlm", timeout=1.2)
    if isinstance(resolved, dict):
        for bucket in ("running_managed_models", "running_external_matches"):
            for inst in resolved.get(bucket) or []:
                if not isinstance(inst, dict):
                    continue
                endpoint = str(
                    inst.get("openai_base_url") or inst.get("endpoint_url") or inst.get("base_url") or ""
                ).rstrip("/")
                if not endpoint and inst.get("port"):
                    endpoint = f"http://127.0.0.1:{int(inst['port'])}/v1"
                if not endpoint:
                    continue
                if not endpoint.endswith("/v1") and "/v1/" not in endpoint:
                    endpoint = f"{endpoint}/v1"
                return {
                    "endpoint": endpoint,
                    "model": str(inst.get("model_name") or inst.get("display_name") or inst.get("model_id") or "local-vlm"),
                    "instance_id": str(inst.get("instance_id") or ""),
                    "source": "roshi-model-manager-mcp",
                    "vision_hint": True,
                }

    # 2. Fallback: inspect live managed_instances from Model Manager / Environment
    for url in (f"{MODEL_MANAGER_URL}/api/v1/status", f"{ENVIRONMENT_URL}/api/v1/models/status"):
        data = _http_json("GET", url, timeout=1.0)
        if not isinstance(data, dict):
            continue
        instances = (
            data.get("managed_instances")
            or data.get("instances")
            or data.get("running")
            or (data.get("model_manager") or {}).get("managed_instances")
            or []
        )
        if not isinstance(instances, list):
            continue
        for inst in instances:
            if not isinstance(inst, dict):
                continue
            status = str(inst.get("status") or "").lower()
            if status not in ("running", "ready", "healthy", "active", ""):
                continue
            modality = str(inst.get("modality") or "").lower()
            cmd_str = " ".join(str(x) for x in (inst.get("command") or [])).lower()
            model_name = str(inst.get("model_name") or inst.get("model_id") or inst.get("name") or "local")
            low = model_name.lower()
            has_vision = (
                modality == "vlm"
                or "--mmproj" in cmd_str
                or any(tok in low for tok in ("-vl", "vl-", "vision", "llava", "pixtral", "minicpm-v", "internvl"))
            )
            if not has_vision:
                continue
            endpoint = str(
                inst.get("openai_base_url") or inst.get("endpoint_url") or inst.get("base_url") or ""
            ).rstrip("/")
            if not endpoint and inst.get("port"):
                endpoint = f"http://127.0.0.1:{int(inst['port'])}/v1"
            if not endpoint:
                continue
            if not endpoint.endswith("/v1") and "/v1/" not in endpoint:
                endpoint = f"{endpoint}/v1"
            return {
                "endpoint": endpoint,
                "model": model_name,
                "instance_id": str(inst.get("instance_id") or ""),
                "source": "roshi-model-manager-mcp",
                "vision_hint": True,
            }
    return None


_VLM_JOB_STATE: dict[str, Any] = {
    "active": False,
    "phase": "idle",
    "model_name": "",
    "source_uri": "",
    "message": "",
    "result": None,
}


def _extract_running_vlm(resolved: dict[str, Any], mm_status: dict[str, Any]) -> dict[str, Any] | None:
    """Extract a running vision-capable VLM directly from already-fetched Model Manager payloads."""
    for bucket in ("running_managed_models", "running_external_matches"):
        for inst in resolved.get(bucket) or []:
            if not isinstance(inst, dict):
                continue
            endpoint = str(
                inst.get("openai_base_url") or inst.get("endpoint_url") or inst.get("base_url") or ""
            ).rstrip("/")
            if not endpoint and inst.get("port"):
                endpoint = f"http://127.0.0.1:{int(inst['port'])}/v1"
            if not endpoint:
                continue
            if not endpoint.endswith("/v1") and "/v1/" not in endpoint:
                endpoint = f"{endpoint}/v1"
            return {
                "endpoint": endpoint,
                "model": str(inst.get("model_name") or inst.get("display_name") or inst.get("model_id") or "local-vlm"),
                "instance_id": str(inst.get("instance_id") or ""),
                "source": "roshi-model-manager-mcp",
                "vision_hint": True,
            }
    for inst in mm_status.get("managed_instances") or []:
        if not isinstance(inst, dict):
            continue
        if str(inst.get("status") or "").lower() not in ("running", "ready", "healthy", "active", ""):
            continue
        modality = str(inst.get("modality") or "").lower()
        cmd_str = " ".join(str(x) for x in (inst.get("command") or [])).lower()
        model_name = str(inst.get("model_name") or inst.get("model_id") or inst.get("name") or "local")
        low = model_name.lower()
        if not (
            modality == "vlm"
            or "--mmproj" in cmd_str
            or any(tok in low for tok in ("-vl", "vl-", "vision", "llava", "pixtral", "minicpm-v", "internvl"))
        ):
            continue
        endpoint = str(
            inst.get("openai_base_url") or inst.get("endpoint_url") or inst.get("base_url") or ""
        ).rstrip("/")
        if not endpoint and inst.get("port"):
            endpoint = f"http://127.0.0.1:{int(inst['port'])}/v1"
        if not endpoint:
            continue
        if not endpoint.endswith("/v1") and "/v1/" not in endpoint:
            endpoint = f"{endpoint}/v1"
        return {
            "endpoint": endpoint,
            "model": model_name,
            "instance_id": str(inst.get("instance_id") or ""),
            "source": "roshi-model-manager-mcp",
            "vision_hint": True,
        }
    return None


def get_vlm_management_status() -> dict[str, Any]:
    """Return complete, transparent local VLM readiness, installed models, GPU usage, and 1-click install options."""
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_res = pool.submit(_http_json, "GET", f"{MODEL_MANAGER_URL}/api/v1/tasks/resolve?task=vlm", None, 2.0)
        f_st = pool.submit(_http_json, "GET", f"{MODEL_MANAGER_URL}/api/v1/status", None, 2.0)
        resolved = f_res.result()
        mm_status = f_st.result()

    if not isinstance(resolved, dict) and not isinstance(mm_status, dict):
        return {
            "model_manager_online": False,
            "availability": "model_manager_offline",
            "running_vlm": None,
            "installed_vlms": [],
            "recommended_vlms": [],
            "active_gpu_models": [],
            "install_job": dict(_VLM_JOB_STATE),
            "message": "Roshi Model Manager is offline. Start it from Roshi Environment or Server Manager to manage local VLMs.",
        }

    resolved = resolved if isinstance(resolved, dict) else {}
    mm_status = mm_status if isinstance(mm_status, dict) else {}
    running_vlm = _extract_running_vlm(resolved, mm_status)

    active_gpu_models: list[dict[str, Any]] = []
    for inst in mm_status.get("managed_instances") or []:
        if isinstance(inst, dict) and str(inst.get("status", "")).lower() == "running":
            active_gpu_models.append(
                {
                    "instance_id": inst.get("instance_id", ""),
                    "model_name": inst.get("model_name") or inst.get("model_id", ""),
                    "modality": inst.get("modality", ""),
                    "vram_mb": inst.get("measured_vram_mb") or inst.get("estimated_vram_mb") or 0,
                    "owners": sorted({str(l.get("owner") or "") for l in (inst.get("leases") or []) if l.get("owner")}),
                }
            )

    installed = []
    for m in resolved.get("installed_candidates") or []:
        if isinstance(m, dict):
            installed.append(
                {
                    "model_id": m.get("model_id", ""),
                    "display_name": m.get("display_name") or m.get("model_id", ""),
                    "modality": m.get("modality", "vlm"),
                    "estimated_vram_mb": m.get("estimated_vram_mb") or 0,
                    "preferred_runner": m.get("preferred_runner", "llama.cpp"),
                }
            )

    recommended = []
    for r in (resolved.get("recommended_to_install") or [])[:5]:
        if isinstance(r, dict):
            recommended.append(
                {
                    "curated_id": r.get("curated_id", ""),
                    "display_name": r.get("display_name", ""),
                    "source_uri": r.get("source_uri", ""),
                    "modality": r.get("modality", "vlm"),
                    "disk_gb": r.get("disk_gb"),
                    "estimated_vram_mb": r.get("estimated_vram_mb"),
                    "preferred_runner": r.get("preferred_runner", "llama.cpp"),
                    "fits_total_gpu_vram": r.get("fits_total_gpu_vram"),
                    "fits_current_free_vram": r.get("fits_current_free_vram"),
                    "notes": r.get("notes", ""),
                }
            )

    availability = (
        "running"
        if running_vlm
        else ("installed_stopped" if installed else str(resolved.get("availability") or "not_installed"))
    )
    return {
        "model_manager_online": True,
        "availability": availability,
        "running_vlm": running_vlm,
        "installed_vlms": installed,
        "recommended_vlms": recommended,
        "active_gpu_models": active_gpu_models,
        "install_job": dict(_VLM_JOB_STATE),
    }


def start_local_vlm(model_id_or_name: str) -> dict[str, Any]:
    """Start an already-installed local VLM via Roshi Model Manager (returns memory_plan if VRAM is busy)."""
    res = _http_json(
        "POST",
        f"{MODEL_MANAGER_URL}/api/v1/models/start",
        payload={
            "model_id_or_name": model_id_or_name,
            "owner": SERVICE_ID,
            "purpose": "visual_sentiment_vlm_nuance",
        },
        timeout=45.0,
    )
    if res is None:
        return {"status": "error", "error": "Could not reach Roshi Model Manager to start the VLM."}
    return res


def stop_local_vlm(instance_id: str) -> dict[str, Any]:
    """Stop a running local VLM instance via Roshi Model Manager."""
    res = _http_json(
        "POST",
        f"{MODEL_MANAGER_URL}/api/v1/models/stop",
        payload={"instance_id": instance_id, "reason": "visual_sentiment_studio_stop", "force": False},
        timeout=15.0,
    )
    if res is None:
        return {"status": "error", "error": "Could not reach Roshi Model Manager to stop the VLM."}
    return res


def start_vlm_install_job(source_uri: str, *, display_name: str = "", auto_start: bool = True) -> dict[str, Any]:
    """Kick off a background local VLM download (+ optional start) directly via Roshi Model Manager."""
    import threading

    if _VLM_JOB_STATE.get("active"):
        return {"status": "already_running", "install_job": dict(_VLM_JOB_STATE)}

    clean_uri = (source_uri or "").strip()
    if not clean_uri:
        return {"status": "error", "error": "source_uri is required."}

    _VLM_JOB_STATE.update(
        {
            "active": True,
            "phase": "downloading",
            "model_name": display_name or clean_uri,
            "source_uri": clean_uri,
            "message": f"Downloading {display_name or clean_uri} into ~/RoshiModels/ via Roshi Model Manager…",
            "result": None,
        }
    )

    def _worker() -> None:
        try:
            pull_res = _http_json(
                "POST",
                f"{MODEL_MANAGER_URL}/api/v1/models/pull",
                payload={"source_uri": clean_uri, "modality": "vlm", "dry_run": False},
                timeout=1800.0,
            )
            if not isinstance(pull_res, dict) or pull_res.get("error"):
                _VLM_JOB_STATE.update(
                    {
                        "active": False,
                        "phase": "error",
                        "message": (pull_res or {}).get("error") or "Model pull failed in Roshi Model Manager.",
                        "result": pull_res,
                    }
                )
                return

            model_id = (
                pull_res.get("model_id")
                or (pull_res.get("model") or {}).get("model_id")
                or clean_uri
            )
            if auto_start and model_id:
                _VLM_JOB_STATE.update(
                    {
                        "phase": "starting",
                        "message": f"Download complete! Starting {display_name or model_id} on Roshi Model Manager…",
                    }
                )
                start_res = start_local_vlm(str(model_id))
                st = str((start_res or {}).get("status") or "")
                if st == "insufficient_vram":
                    _VLM_JOB_STATE.update(
                        {
                            "active": False,
                            "phase": "installed_vram_busy",
                            "message": (
                                f"Downloaded {display_name or model_id} successfully! "
                                "GPU VRAM is currently in use by another model — you can start it here once VRAM is free."
                            ),
                            "result": {"pull": pull_res, "start": start_res},
                        }
                    )
                    return
                _VLM_JOB_STATE.update(
                    {
                        "active": False,
                        "phase": "ready" if st in ("ok", "running", "started", "reused") else "installed",
                        "message": (
                            f"{display_name or model_id} is installed and ready for VLM Nuance!"
                            if st in ("ok", "running", "started", "reused")
                            else f"Downloaded {display_name or model_id}. Start status: {st or 'installed'}."
                        ),
                        "result": {"pull": pull_res, "start": start_res},
                    }
                )
                return

            _VLM_JOB_STATE.update(
                {
                    "active": False,
                    "phase": "installed",
                    "message": f"Downloaded {display_name or model_id} into local Roshi Model Manager! Click Start whenever you want to run it.",
                    "result": pull_res,
                }
            )
        except Exception as exc:
            _VLM_JOB_STATE.update({"active": False, "phase": "error", "message": str(exc), "result": None})

    threading.Thread(target=_worker, name="roshi-vlm-install", daemon=True).start()
    return {"status": "started", "install_job": dict(_VLM_JOB_STATE)}


def _resolve_managed_launch_spec(port: int = DEFAULT_DASHBOARD_PORT) -> dict[str, Any]:
    pkg_root = Path(__file__).resolve().parent.parent
    installed_plugin = Path.home() / ".gemini" / "config" / "plugins" / SERVICE_ID
    cwd = installed_plugin if installed_plugin.exists() else pkg_root

    venv_dir = Path.home() / ".cache" / SERVICE_ID / "venv"
    branded_exe: Path | None = None
    extra_env: dict[str, str] = {}
    if venv_dir.exists():
        try:
            from .process_identity import ensure_branded_launcher

            logo_png = cwd / "assets" / "logo.png"
            cand, extra = ensure_branded_launcher(
                plugin_id=SERVICE_ID,
                display_name=SERVICE_NAME,
                venv_dir=venv_dir,
                logo_png_path=logo_png if logo_png.exists() else None,
            )
            if cand.exists():
                branded_exe = cand
                extra_env.update(extra)
        except Exception:
            pass

    cmd = str(branded_exe) if branded_exe else sys.executable
    env = {"PYTHONPATH": str(cwd), **extra_env}
    return {
        "command": cmd,
        "args": ["-m", "visual_sentiment_mcp.cli", "hosting", "start", "--port", str(int(port))],
        "cwd": str(cwd),
        "env": env,
    }


def register_with_server_manager(
    *,
    port: int = DEFAULT_DASHBOARD_PORT,
    expected_exposure: str = "local_only",
    local_hostname: str = CANONICAL_HOSTNAME,
) -> dict[str, Any]:
    """Register Roshi's Visual Sentiment MCP with Server Manager (`managed=True`, `auto_start=False`)."""
    canonical_url = f"https://{local_hostname}"
    if not is_server_manager_running():
        return {"registered": False, "server_manager_online": False, "opted_out_ok": True, "url": canonical_url}

    launch = _resolve_managed_launch_spec(port=port)
    payload: dict[str, Any] = {
        "server_id": SERVICE_ID,
        "name": SERVICE_NAME,
        "blurb": (
            "100% local webcam & media facial emotion analysis MCP — Hybrid MediaPipe 52 FACS Blendshapes + "
            "AffectNet-8 VA ONNX (~0 MB VRAM), optional Roshi Model Manager VLM nuance pass, "
            "roshi.sentiment.v1 multimodal schema, Agent Board watch rules, SQLite FTS5 session vault, and live Studio."
        ),
        "local_hostname": local_hostname,
        "port": int(port),
        "bind_host": "127.0.0.1",
        "expected_exposure": expected_exposure,
        "category": "ai-vision",
        "avatar_kind": "preset",
        "avatar_value": "ai-core",
        "health_url": f"{canonical_url}/api/v1/health",
        "command": launch["command"],
        "args": launch["args"],
        "cwd": launch["cwd"],
        "env": launch["env"],
        "tags": [
            "roshi-mcp",
            "twin",
            "visual-sentiment",
            "facial-emotion",
            "webcam",
            "affectnet",
            "mediapipe",
            "multimodal",
            "on-demand-wake",
        ],
        "managed": True,
        "auto_start": False,
        "auto_restart": False,
        "allow_port_conflict": True,
    }
    res = _http_json("POST", f"{SERVER_MANAGER_URL}/api/v1/servers", payload=payload, timeout=1.5)
    return {
        "registered": bool(res and (res.get("status") == "ok" or res.get("ok") is True)),
        "server_manager_online": True,
        "url": canonical_url,
        "local_hostname": local_hostname,
        "response": res,
    }


def is_local_dashboard_healthy(port: int = DEFAULT_DASHBOARD_PORT, timeout: float = 0.6) -> bool:
    res = _http_json("GET", f"http://127.0.0.1:{int(port)}/api/v1/health", timeout=timeout)
    return bool(isinstance(res, dict) and res.get("status") == "ok")


def ensure_service_started_via_server_manager(
    *,
    port: int = DEFAULT_DASHBOARD_PORT,
    expected_exposure: str = "local_only",
    wait_seconds: float = 8.0,
) -> dict[str, Any]:
    import time

    if is_local_dashboard_healthy(port=port):
        register_with_server_manager(port=port, expected_exposure=expected_exposure)
        return {
            "started": False,
            "already_running": True,
            "managed_by": "server_manager" if is_server_manager_running() else "standalone",
            "canonical_url": f"{CANONICAL_URL}/",
        }

    if not is_server_manager_running():
        return {
            "started": False,
            "already_running": False,
            "server_manager_online": False,
            "canonical_url": f"{CANONICAL_URL}/",
        }

    register_with_server_manager(port=port, expected_exposure=expected_exposure)
    start_res = _http_json(
        "POST",
        f"{SERVER_MANAGER_URL}/api/v1/servers/{SERVICE_ID}/start",
        payload={},
        timeout=3.0,
    )
    deadline = time.monotonic() + max(1.0, float(wait_seconds))
    while time.monotonic() < deadline:
        if is_local_dashboard_healthy(port=port, timeout=0.5):
            return {
                "started": True,
                "already_running": False,
                "managed_by": "server_manager",
                "canonical_url": f"{CANONICAL_URL}/",
                "server_manager_response": start_res,
            }
        time.sleep(0.25)

    return {
        "started": False,
        "already_running": False,
        "server_manager_online": True,
        "managed_by": "server_manager",
        "canonical_url": f"{CANONICAL_URL}/",
        "server_manager_response": start_res,
    }


def ensure_canonical_hostname_viable(
    *,
    hostname: str = CANONICAL_HOSTNAME,
    port: int = DEFAULT_DASHBOARD_PORT,
    health_path: str = "/api/v1/health",
    timeout: float = 1.5,
) -> dict[str, Any]:
    url = f"https://{hostname}{health_path}"
    dns_ok = False
    try:
        socket.getaddrinfo(hostname, 443)
        dns_ok = True
    except OSError:
        dns_ok = False

    if not dns_ok:
        register_with_server_manager(port=port, local_hostname=hostname)
        try:
            socket.getaddrinfo(hostname, 443)
            dns_ok = True
        except OSError:
            dns_ok = False

    https_ok = False
    error = ""
    if dns_ok:
        try:
            req = urllib.request.Request(url, method="GET")
            with get_local_opener().open(req, timeout=timeout) as resp:
                https_ok = 200 <= resp.status < 300
        except Exception as exc:
            error = str(exc)

    return {
        "viable": bool(dns_ok and https_ok),
        "hostname": hostname,
        "canonical_url": f"https://{hostname}/",
        "dns_resolved": dns_ok,
        "https_healthy": https_ok,
        "error": error,
    }


def notify_speech(text: str, *, priority: str = "normal", title: str = SERVICE_NAME) -> dict[str, Any]:
    if not is_speech_daemon_running():
        return {"spoken": False, "speech_online": False}
    res = _http_json(
        "POST",
        f"{SPEECH_DAEMON_URL}/notify",
        payload={"message": text, "title": title, "priority": priority},
        timeout=1.2,
    )
    return {"spoken": bool(res), "speech_online": True}


def publish_agent_board_event(
    *,
    subject: str,
    body: str,
    topic: str = "sentiment.visual.alert",
    channel_name: str = "announcements",
    priority: str = "normal",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not is_agent_board_running():
        return {"published": False, "agent_board_online": False}
    payload: dict[str, Any] = {
        "scope": "channel",
        "channel_name": channel_name,
        "topic": topic,
        "priority": priority,
        "subject": subject,
        "body": body,
    }
    if metadata:
        payload["metadata"] = metadata
    res = _http_json(
        "POST",
        f"{AGENT_BOARD_URL}/api/messages",
        payload=payload,
        timeout=1.2,
    )
    return {"published": bool(res), "agent_board_online": True}


_ECO_CACHE: tuple[float, dict[str, Any]] | None = None


def get_ecosystem_status(*, max_age_sec: float = 5.0) -> dict[str, Any]:
    global _ECO_CACHE
    import concurrent.futures
    import time

    now = time.monotonic()
    if _ECO_CACHE is not None and (now - _ECO_CACHE[0]) < max_age_sec:
        return dict(_ECO_CACHE[1])

    with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool:
        f_sm = pool.submit(is_server_manager_running)
        f_env = pool.submit(is_environment_running)
        f_mm = pool.submit(is_model_manager_running)
        f_ab = pool.submit(is_agent_board_running)
        f_sp = pool.submit(is_speech_daemon_running)
        f_au = pool.submit(is_audio_sentiment_running)
        f_vlm = pool.submit(discover_running_local_vlm_endpoint)
        vlm = f_vlm.result()
        out = {
            "service_id": SERVICE_ID,
            "canonical_url": f"{CANONICAL_URL}/",
            "auto_start": False,
            "server_manager_online": f_sm.result(),
            "environment_online": f_env.result(),
            "model_manager_online": f_mm.result(),
            "local_vlm_ready": bool(vlm),
            "local_vlm_model": (vlm or {}).get("model", ""),
            "agent_board_online": f_ab.result(),
            "speech_daemon_online": f_sp.result(),
            "audio_sentiment_sibling_online": f_au.result(),
        }
    _ECO_CACHE = (now, out)
    return dict(out)
