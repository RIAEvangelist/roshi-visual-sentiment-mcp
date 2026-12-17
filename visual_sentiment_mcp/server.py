"""MCP 2.x Server for Roshi's Visual Sentiment MCP (`stdio` and Streamable HTTP).

First-class support for Antigravity, Hermes, OpenClaw, goose, Cline, Continue, Codex,
Claude Code, VS Code, and custom local AI scripts.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from . import CANONICAL_HOSTNAME, CANONICAL_URL, DEFAULT_DASHBOARD_PORT, SCHEMA_VERSION, SERVICE_ID, SERVICE_NAME, __version__
from .config import DEFAULT_PORT
from .desktop_app import open_dashboard_window
from .hosting import disable_intranet, enable_intranet, get_hosting_status, rotate_token
from .models import ensure_all_local_models, get_models_status
from .monitor import get_monitor
from .policy import PolicyLockedError, load_policy, save_policy
from .process_identity import apply_current_process_identity
from .roshi_ecosystem import (
    ensure_service_started_via_server_manager,
    get_ecosystem_status,
    register_with_server_manager,
)
from .vision_engine import list_available_cameras

mcp = FastMCP(
    SERVICE_ID,
    instructions=(
        "100% local facial emotional & visual sentiment analysis MCP using Hybrid MediaPipe 52 FACS "
        "Blendshapes + AffectNet-8 VA ONNX (~0 MB VRAM), optional Roshi Model Manager VLM nuance, "
        "roshi.sentiment.v1 multimodal envelopes aligned with roshi-audio-sentiment-mcp, Agent Board "
        "watch rules, offline image/video analysis, SQLite FTS5 session vault, and Studio Dashboard "
        f"at {CANONICAL_URL}/."
    ),
)


def _dump(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False)


@mcp.tool()
def visual_sentiment_doctor() -> str:
    """Diagnose local camera availability, MediaPipe + AffectNet-8 ONNX models, vault stats, hosting, and Roshi ecosystem connectivity."""
    mon = get_monitor()
    return _dump(
        {
            "service_id": SERVICE_ID,
            "service_name": SERVICE_NAME,
            "version": __version__,
            "schema_version": SCHEMA_VERSION,
            "canonical_url": f"{CANONICAL_URL}/",
            "cameras": list_available_cameras(),
            "engine": mon.engine.get_engine_status(),
            "monitor": mon.get_status(),
            "vault": mon.vault.get_stats(),
            "hosting": get_hosting_status(port=DEFAULT_PORT),
            "ecosystem": get_ecosystem_status(),
        }
    )


@mcp.tool()
def list_cameras() -> str:
    """List local webcams available for facial emotional analysis."""
    return _dump({"cameras": list_available_cameras()})


@mcp.tool()
def get_current_sentiment(camera_index: int | None = None) -> str:
    """Read the current live facial emotion & visual sentiment envelope (`roshi.sentiment.v1`).

    Auto-starts the local webcam on demand unless `require_explicit_camera_start=True` is set in policy.
    """
    return _dump(get_monitor().get_current_sentiment(camera_index=camera_index))


@mcp.tool()
def sample_expression(duration_seconds: float = 3.0, camera_index: int | None = None) -> str:
    """Sample live facial expressions over `duration_seconds` (0.5–30s) and return averaged emotions, valence/arousal trajectory, derived states, and shift sequence."""
    return _dump(get_monitor().sample_expression(duration_seconds=duration_seconds, camera_index=camera_index))


@mcp.tool()
def analyze_nuance_vlm(prompt: str = "", camera_index: int | None = None) -> str:
    """Run an optional on-demand deep micro-expression & contextual nuance pass via a running local VLM in Roshi Model Manager (`https://roshi.models.local/`)."""
    return _dump(get_monitor().analyze_nuance_vlm(prompt=prompt, camera_index=camera_index))


@mcp.tool()
def manage_monitoring(
    action: str = "status",
    camera_index: int | None = None,
    preview_mode: str = "",
    subject_id: str = "face-1",
    subject_label: str = "",
    snapshot_label: str = "agent",
    end_session: bool = False,
) -> str:
    """Control live webcam monitoring.

    Actions: `status`, `start`, `stop`, `pause`, `resume`, `set_preview_mode` (`overlay`|`mesh_only`|`privacy_blur`|`raw`),
    `label_subject`, `capture_snapshot`, `download_models`.
    """
    mon = get_monitor()
    act = (action or "status").strip().lower()
    if act == "status":
        return _dump(mon.get_status())
    if act == "start":
        return _dump(mon.start(camera_index=camera_index, preview_mode=preview_mode or None))
    if act == "stop":
        return _dump(mon.stop(end_active_session=end_session))
    if act == "pause":
        return _dump(mon.pause())
    if act == "resume":
        return _dump(mon.resume())
    if act == "set_preview_mode":
        return _dump(mon.set_preview_mode(preview_mode or "overlay"))
    if act == "label_subject":
        return _dump({"subject_labels": mon.set_subject_label(subject_id, subject_label)})
    if act == "capture_snapshot":
        return _dump(mon.capture_snapshot(mode=preview_mode or None, label=snapshot_label))
    if act == "download_models":
        return _dump({"models": ensure_all_local_models(), "status": get_models_status()})
    return _dump({"error": f"Unknown action: {action}"})


@mcp.tool()
def analyze_media_file(
    file_path: str,
    sample_fps: float = 2.0,
    max_seconds: float = 600.0,
    save_session: bool = True,
    session_name: str = "",
) -> str:
    """Analyze facial emotions in an offline image (`.jpg`, `.png`, `.webp`) or video (`.mp4`, `.mov`, `.mkv`, `.avi`) file into `roshi.sentiment.v1` timelines (`start_ms`/`end_ms`)."""
    mon = get_monitor()
    p = Path(file_path).expanduser().resolve()
    ext = p.suffix.lower()
    is_img = ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    sess = (
        mon.vault.create_session(
            name=session_name or f"Media: {p.name}",
            source="image" if is_img else "video",
            source_path=str(p),
        )
        if save_session
        else None
    )
    sid = sess["session_id"] if sess else ""
    if is_img:
        res = mon.engine.analyze_image_file(p, session_id=sid)
        if sid:
            for env in res.get("faces", []):
                mon.vault.record_sample(env)
            mon.vault.end_session(sid)
    else:
        res = mon.engine.analyze_video_file(p, sample_fps=sample_fps, max_seconds=max_seconds, session_id=sid)
        if sid:
            for env in res.get("timeline", []):
                mon.vault.record_sample(env)
            mon.vault.end_session(sid)
    if sid:
        res["session_id"] = sid
    return _dump(res)


@mcp.tool()
def manage_sessions(
    action: str = "list",
    session_id: str = "",
    name: str = "",
    tags: list[str] | None = None,
    notes: str = "",
    export_format: str = "json",
    include_samples: bool = False,
    limit: int = 40,
) -> str:
    """Manage named visual sentiment sessions in the local SQLite FTS5 vault.

    Actions: `list`, `start`, `stop`, `get`, `annotate`, `delete`, `export` (`json`|`csv`|`md`).
    """
    mon = get_monitor()
    act = (action or "list").strip().lower()
    if act == "list":
        return _dump({"sessions": mon.vault.list_sessions(limit=limit)})
    if act == "start":
        return _dump({"status": "started", "session": mon.start_named_session(name=name, tags=tags, notes=notes)})
    if act == "stop":
        return _dump({"status": "stopped", "session": mon.stop_named_session()})
    if act == "get":
        return _dump({"session": mon.vault.get_session(session_id, include_samples=include_samples)})
    if act == "annotate":
        return _dump({"session": mon.vault.annotate_session(session_id, name=name or None, notes=notes or None, tags=tags)})
    if act == "delete":
        return _dump({"deleted": mon.vault.delete_session(session_id), "session_id": session_id})
    if act == "export":
        return _dump(mon.vault.export_session(session_id, fmt=export_format))
    return _dump({"error": f"Unknown session action: {action}"})


@mcp.tool()
def search_sentiment_vault(
    query: str = "",
    session_id: str = "",
    dominant_emotion: str = "",
    min_valence: float | None = None,
    max_valence: float | None = None,
    limit: int = 50,
) -> str:
    """Search sessions, notes, and alerts via SQLite FTS5 or filter recorded emotion samples by emotion and valence."""
    vault = get_monitor().vault
    out: dict[str, Any] = {"stats": vault.get_stats()}
    if query.strip():
        out["fts_results"] = vault.search(query, limit=limit)
    if session_id or dominant_emotion or min_valence is not None or max_valence is not None or not query.strip():
        out["samples"] = vault.get_recent_samples(
            session_id=session_id,
            dominant_emotion=dominant_emotion,
            min_valence=min_valence,
            max_valence=max_valence,
            limit=limit,
        )
    return _dump(out)


@mcp.tool()
def manage_watch_rules(
    action: str = "list",
    rule_id: str = "",
    name: str = "",
    metric: str = "emotion",
    target: str = "happy",
    operator: str = ">=",
    threshold: float = 0.65,
    min_duration_seconds: float = 3.0,
    cooldown_seconds: float = 60.0,
    actions: list[str] | None = None,
    agent_board_channel: str = "announcements",
    agent_board_topic: str = "sentiment.visual.alert",
    speech_message: str = "",
    enabled: bool = True,
    limit: int = 40,
) -> str:
    """Configure automated facial emotion watch rules publishing to Agent Board (`sentiment.visual.*`) or Speech MCP.

    Actions: `list`, `add`, `toggle`, `delete`, `events`.
    """
    vault = get_monitor().vault
    act = (action or "list").strip().lower()
    if act == "list":
        return _dump({"rules": vault.list_watch_rules()})
    if act == "add":
        rule = vault.upsert_watch_rule(
            rule_id=rule_id or None,
            name=name or f"{metric}.{target} {operator} {threshold}",
            metric=metric,
            target=target,
            operator=operator,
            threshold=threshold,
            min_duration_seconds=min_duration_seconds,
            cooldown_seconds=cooldown_seconds,
            actions=actions or ["agent_board"],
            agent_board_channel=agent_board_channel,
            agent_board_topic=agent_board_topic,
            speech_message=speech_message,
            enabled=enabled,
        )
        return _dump({"status": "saved", "rule": rule})
    if act == "toggle":
        return _dump({"rule": vault.toggle_watch_rule(rule_id, enabled)})
    if act == "delete":
        return _dump({"deleted": vault.delete_watch_rule(rule_id), "rule_id": rule_id})
    if act == "events":
        return _dump({"events": vault.list_watch_events(limit=limit)})
    return _dump({"error": f"Unknown watch action: {action}"})


@mcp.tool()
def manage_privacy_policy(action: str = "get", updates: dict[str, Any] | None = None) -> str:
    """Inspect or update the camera & frame privacy policy (respects CLI-locked policy)."""
    act = (action or "get").strip().lower()
    if act == "get":
        return _dump(load_policy())
    if act == "update":
        try:
            return _dump(save_policy(updates or {}))
        except PolicyLockedError as exc:
            return _dump({"status": "policy_locked", "error": str(exc)})
    return _dump({"error": f"Unknown policy action: {action}"})


@mcp.tool()
def manage_hosting(action: str = "status", require_auth: bool = True, port: int = DEFAULT_DASHBOARD_PORT) -> str:
    """Manage Local-Only / Intranet (LAN) hosting and Studio daemon lifecycle.

    Actions: `status`, `enable_intranet`, `disable_intranet`, `rotate_token`, `start`, `register`.
    """
    act = (action or "status").strip().lower()
    if act == "status":
        return _dump(get_hosting_status(port=port))
    if act == "enable_intranet":
        return _dump(enable_intranet(require_auth=require_auth, port=port))
    if act == "disable_intranet":
        return _dump(disable_intranet(port=port))
    if act == "rotate_token":
        return _dump(rotate_token(port=port))
    if act == "start":
        return _dump(ensure_service_started_via_server_manager(port=port))
    if act == "register":
        return _dump(register_with_server_manager(port=port))
    return _dump({"error": f"Unknown hosting action: {action}"})


@mcp.tool()
def open_dashboard(url_path: str = "/") -> str:
    """Open Roshi's Visual Sentiment Studio (`https://roshi.visual-sentiment.local/`) as a standalone desktop app window."""
    return _dump(open_dashboard_window(port=DEFAULT_PORT, url_path=url_path))


def main() -> None:
    apply_current_process_identity(SERVICE_ID, SERVICE_NAME)
    transport = os.environ.get("ROSHI_VISUAL_SENTIMENT_TRANSPORT", "stdio").strip().lower()
    if transport in ("streamable-http", "http"):
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
