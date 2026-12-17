"""Standalone cross-platform CLI for Roshi's Visual Sentiment MCP.

Built as a first-class interface for Hermes, OpenClaw, goose, Cline, Continue,
Antigravity, Codex, Claude Code, and local automation scripts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import CANONICAL_URL, DEFAULT_DASHBOARD_PORT, SCHEMA_VERSION, SERVICE_ID, SERVICE_NAME, __version__
from .dashboard import run_dashboard_daemon
from .desktop_app import open_dashboard_window
from .hosting import disable_intranet, enable_intranet, get_hosting_status, rotate_token
from .models import ensure_all_local_models, get_models_status
from .monitor import get_monitor
from .policy import load_policy, save_policy
from .process_identity import apply_current_process_identity
from .roshi_ecosystem import get_ecosystem_status, register_with_server_manager
from .vision_engine import list_available_cameras


def _out(obj: Any) -> int:
    print(json.dumps(obj, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="roshi-visual-sentiment-cli", description=SERVICE_NAME)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Inspect cameras, models, vault, hosting, and Roshi ecosystem")
    sub.add_parser("cameras", help="List available local webcams")

    p_models = sub.add_parser("models", help="Inspect or download local MediaPipe + AffectNet-8 ONNX weights")
    p_models.add_argument("action", choices=["status", "download"], default="status", nargs="?")

    p_sample = sub.add_parser("sample", help="Sample live webcam facial emotions")
    p_sample.add_argument("--seconds", type=float, default=3.0, help="Sampling window in seconds")
    p_sample.add_argument("--camera", type=int, default=None, help="Camera index")

    p_analyze = sub.add_parser("analyze", help="Analyze an offline image or video file")
    p_analyze.add_argument("path", help="Path to local image or video file")
    p_analyze.add_argument("--fps", type=float, default=2.0, help="Video sampling FPS")
    p_analyze.add_argument("--no-save", action="store_true", help="Do not save into vault session")

    p_sess = sub.add_parser("sessions", help="List or export vault sessions")
    p_sess.add_argument("action", choices=["list", "export", "search"], default="list", nargs="?")
    p_sess.add_argument("--id", dest="session_id", default="")
    p_sess.add_argument("--format", dest="fmt", default="json", choices=["json", "csv", "md"])
    p_sess.add_argument("--query", default="")

    p_pol = sub.add_parser("policy", help="Inspect, lock, or unlock privacy policy")
    p_pol.add_argument("action", choices=["get", "lock", "unlock", "require-explicit", "auto-start"], default="get", nargs="?")

    p_host = sub.add_parser("hosting", help="Manage Studio daemon, Intranet (LAN) access, and desktop app")
    p_host.add_argument(
        "action",
        choices=["status", "start", "enable-intranet", "disable-intranet", "rotate-token", "open-dashboard", "register"],
        default="status",
        nargs="?",
    )
    p_host.add_argument("--port", type=int, default=DEFAULT_DASHBOARD_PORT)

    return p


def main(argv: list[str] | None = None) -> int:
    apply_current_process_identity(SERVICE_ID, SERVICE_NAME)
    args = build_parser().parse_args(argv)

    if args.cmd == "doctor":
        mon = get_monitor()
        return _out(
            {
                "service_id": SERVICE_ID,
                "version": __version__,
                "schema_version": SCHEMA_VERSION,
                "canonical_url": f"{CANONICAL_URL}/",
                "cameras": list_available_cameras(),
                "engine": mon.engine.get_engine_status(),
                "vault": mon.vault.get_stats(),
                "hosting": get_hosting_status(),
                "ecosystem": get_ecosystem_status(),
            }
        )

    if args.cmd == "cameras":
        return _out({"cameras": list_available_cameras()})

    if args.cmd == "models":
        if args.action == "download":
            return _out(ensure_all_local_models())
        return _out(get_models_status())

    if args.cmd == "sample":
        mon = get_monitor()
        try:
            res = mon.sample_expression(duration_seconds=args.seconds, camera_index=args.camera)
            return _out(res)
        finally:
            mon.stop()

    if args.cmd == "analyze":
        mon = get_monitor()
        p = Path(args.path).expanduser().resolve()
        is_img = p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        sid = ""
        if not args.no_save:
            sess = mon.vault.create_session(name=f"Media: {p.name}", source="image" if is_img else "video", source_path=str(p))
            sid = sess["session_id"]
        if is_img:
            res = mon.engine.analyze_image_file(p, session_id=sid)
            if sid:
                for env in res.get("faces", []):
                    mon.vault.record_sample(env)
                mon.vault.end_session(sid)
        else:
            res = mon.engine.analyze_video_file(p, sample_fps=args.fps, session_id=sid)
            if sid:
                for env in res.get("timeline", []):
                    mon.vault.record_sample(env)
                mon.vault.end_session(sid)
        return _out(res)

    if args.cmd == "sessions":
        vault = get_monitor().vault
        if args.action == "export":
            return _out(vault.export_session(args.session_id, fmt=args.fmt))
        if args.action == "search":
            return _out({"results": vault.search(args.query)})
        return _out({"sessions": vault.list_sessions()})

    if args.cmd == "policy":
        if args.action == "lock":
            return _out(save_policy({"locked": True}, bypass_lock=True))
        if args.action == "unlock":
            return _out(save_policy({"locked": False}, bypass_lock=True))
        if args.action == "require-explicit":
            return _out(save_policy({"require_explicit_camera_start": True, "auto_start_camera": False}, bypass_lock=True))
        if args.action == "auto-start":
            return _out(save_policy({"require_explicit_camera_start": False, "auto_start_camera": True}, bypass_lock=True))
        return _out(load_policy())

    if args.cmd == "hosting":
        if args.action == "start":
            run_dashboard_daemon(port=args.port)
            return 0
        if args.action == "enable-intranet":
            return _out(enable_intranet(port=args.port))
        if args.action == "disable-intranet":
            return _out(disable_intranet(port=args.port))
        if args.action == "rotate-token":
            return _out(rotate_token(port=args.port))
        if args.action == "open-dashboard":
            return _out(open_dashboard_window(port=args.port))
        if args.action == "register":
            return _out(register_with_server_manager(port=args.port))
        return _out(get_hosting_status(port=args.port))

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
