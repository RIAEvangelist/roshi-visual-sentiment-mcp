"""Configuration, OS-native TWiN/Roshi storage paths, and resource guardrails for Roshi's Visual Sentiment MCP.

Storage Standard (`TWiN/Roshi-MCP`):
  - Windows: `%LOCALAPPDATA%\\TWiN\\Roshi-MCP\\visual-sentiment\\`
  - macOS:   `~/Library/Application Support/TWiN/Roshi-MCP/visual-sentiment/`
  - Linux:   `${XDG_DATA_HOME:-~/.local/share}/TWiN/Roshi-MCP/visual-sentiment/`
  - Overridable via `TWIN_ROSHI_HOME` or `ROSHI_VISUAL_SENTIMENT_HOME`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from . import CANONICAL_HOSTNAME, DEFAULT_DASHBOARD_PORT, DEFAULT_MCP_HTTP_PORT


def get_twin_roshi_root() -> Path:
    """Return the unified OS-native TWiN/Roshi-MCP shared storage root."""
    override = os.environ.get("TWIN_ROSHI_HOME", "").strip()
    if override:
        return Path(os.path.expanduser(override)).resolve()
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return (Path(local_app) / "TWiN" / "Roshi-MCP").resolve()
    if sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" / "TWiN" / "Roshi-MCP").resolve()
    xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return (Path(xdg) / "TWiN" / "Roshi-MCP").resolve()


def get_shared_dir() -> Path:
    return get_twin_roshi_root() / "shared"


def get_service_root() -> Path:
    override = os.environ.get("ROSHI_VISUAL_SENTIMENT_HOME", "").strip()
    if override:
        return Path(os.path.expanduser(override)).resolve()
    return get_twin_roshi_root() / "visual-sentiment"


def get_default_config_dir() -> Path:
    override = os.environ.get("ROSHI_VISUAL_SENTIMENT_CONFIG_DIR", "").strip()
    if override:
        return Path(os.path.expanduser(override)).resolve()
    return get_service_root() / "state"


def get_default_vault_dir() -> Path:
    override = os.environ.get("ROSHI_VISUAL_SENTIMENT_VAULT_DIR", "").strip()
    if override:
        return Path(os.path.expanduser(override)).resolve()
    return get_service_root() / "vault"


def get_default_models_dir() -> Path:
    override = os.environ.get("ROSHI_VISUAL_SENTIMENT_MODELS_DIR", "").strip()
    if override:
        return Path(os.path.expanduser(override)).resolve()
    return get_service_root() / "models"


def get_default_exports_dir() -> Path:
    override = os.environ.get("ROSHI_VISUAL_SENTIMENT_EXPORTS_DIR", "").strip()
    if override:
        return Path(os.path.expanduser(override)).resolve()
    return get_service_root() / "exports"


def get_default_snapshots_dir() -> Path:
    override = os.environ.get("ROSHI_VISUAL_SENTIMENT_SNAPSHOTS_DIR", "").strip()
    if override:
        return Path(os.path.expanduser(override)).resolve()
    return get_service_root() / "snapshots"


def get_default_logs_dir() -> Path:
    override = os.environ.get("ROSHI_VISUAL_SENTIMENT_LOGS_DIR", "").strip()
    if override:
        return Path(os.path.expanduser(override)).resolve()
    return get_service_root() / "logs"


DEFAULT_PORT = int(os.environ.get("ROSHI_VISUAL_SENTIMENT_PORT") or DEFAULT_DASHBOARD_PORT)
DEFAULT_MCP_PORT = int(os.environ.get("ROSHI_VISUAL_SENTIMENT_MCP_PORT") or DEFAULT_MCP_HTTP_PORT)
DEFAULT_HOSTNAME = CANONICAL_HOSTNAME


def ensure_private_dir(path: Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        try:
            os.chmod(resolved, 0o700)
        except OSError:
            pass
    return resolved


def tighten_file_permissions(path: Path) -> None:
    if os.name != "nt":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def compute_safe_thread_cap(profile: str = "balanced") -> int:
    """Compute a responsive CPU thread cap (never saturating the host)."""
    cpus = max(1, os.cpu_count() or 4)
    p = (profile or "balanced").strip().lower()
    if p == "gentle":
        return max(1, min(2, cpus // 4))
    if p == "max":
        return max(2, min(8, int(cpus * 0.75)))
    return max(2, min(4, cpus // 2))


def apply_resource_caps(profile: str = "balanced") -> int:
    """Cap native OpenMP / BLAS / OpenCV / ONNX threads so webcam vision stays feather-light."""
    cap = compute_safe_thread_cap(profile)
    cap_str = str(cap)
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OPENCV_FOR_THREADS_NUM",
    ):
        os.environ.setdefault(var, cap_str)
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("KMP_BLOCKTIME", "0")
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import cv2  # type: ignore[import-not-found]

        cv2.setNumThreads(cap)
    except Exception:
        pass
    return cap
