"""Privacy & Camera Policy for Roshi's Visual Sentiment MCP.

Defaults (honoring Roshi's explicit preference):
  - `auto_start_camera = True`: automatically opens the webcam on-demand when an MCP sampling
    tool or live Studio view is used (unless `require_explicit_camera_start = True` is set for
    restricted environments, or the OS denies camera permission).
  - `idle_release_seconds = 300`: auto-releases the webcam cleanly when idle so the camera LED
    never stays stuck on forever.
  - `save_raw_frames = False`: ephemeral in-RAM frame analysis by default — only anonymized
    numeric `roshi.sentiment.v1` telemetry is persisted in the local SQLite FTS5 vault unless
    snapshots/keyframes are explicitly opted in.
  - CLI-lockable policy (`locked = True`) so external agents cannot weaken privacy settings.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import threading
from pathlib import Path
from typing import Any

from .config import ensure_private_dir, get_default_config_dir, tighten_file_permissions

_LOCK = threading.Lock()


class PolicyLockedError(PermissionError):
    """Raised when an agent attempts to modify a CLI-locked privacy policy."""


DEFAULT_POLICY: dict[str, Any] = {
    "auto_start_camera": True,
    "require_explicit_camera_start": False,
    "idle_release_seconds": 300,
    "preferred_camera_index": 0,
    "save_raw_frames": False,
    "allow_opt_in_snapshots": True,
    "default_preview_mode": "overlay",  # overlay | mesh_only | privacy_blur | raw
    "max_faces": 4,
    "fps_cap": 10.0,
    "resource_profile": "balanced",  # gentle | balanced | max
    "vlm_nuance_enabled": True,
    "publish_agent_board_events": True,
    "allow_speech_alerts": True,
    "locked": False,
    "updated_at": "",
}


def policy_path(state_dir: Path | None = None) -> Path:
    base = ensure_private_dir(state_dir or get_default_config_dir())
    return base / "privacy_policy.json"


def load_policy(state_dir: Path | None = None) -> dict[str, Any]:
    p = policy_path(state_dir)
    with _LOCK:
        cfg = dict(DEFAULT_POLICY)
        if p.is_file():
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cfg.update(raw)
            except Exception:
                pass
        return cfg


def save_policy(updates: dict[str, Any], *, state_dir: Path | None = None, bypass_lock: bool = False) -> dict[str, Any]:
    p = policy_path(state_dir)
    with _LOCK:
        cur = dict(DEFAULT_POLICY)
        if p.is_file():
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cur.update(raw)
            except Exception:
                pass
        if cur.get("locked") and not bypass_lock:
            raise PolicyLockedError(
                "Privacy policy is CLI-locked. Unlock it locally via `roshi-visual-sentiment-cli policy unlock`."
            )
        allowed_preview = {"overlay", "mesh_only", "privacy_blur", "raw"}
        allowed_profiles = {"gentle", "balanced", "max"}
        for k, v in updates.items():
            if k not in DEFAULT_POLICY or k == "updated_at":
                continue
            if k == "locked" and not bypass_lock:
                continue
            if k == "default_preview_mode" and str(v) not in allowed_preview:
                continue
            if k == "resource_profile" and str(v) not in allowed_profiles:
                continue
            if k == "fps_cap":
                v = max(1.0, min(30.0, float(v)))
            if k == "max_faces":
                v = max(1, min(8, int(v)))
            if k == "idle_release_seconds":
                v = max(0, min(86400, int(v)))
            if k == "preferred_camera_index":
                v = max(0, min(16, int(v)))
            cur[k] = v

        cur["updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        tmp = p.with_suffix(f".json.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
        tighten_file_permissions(tmp)
        os.replace(tmp, p)
        tighten_file_permissions(p)
        return cur
