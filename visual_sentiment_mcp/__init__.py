"""Roshi's Visual Sentiment MCP — 100% local webcam & media facial emotion analysis."""

from __future__ import annotations

__version__ = "0.1.0"

SERVICE_ID = "roshi-visual-sentiment-mcp"
SERVICE_NAME = "Roshi's Visual Sentiment MCP"
CANONICAL_HOSTNAME = "roshi.visual-sentiment.local"
CANONICAL_URL = f"https://{CANONICAL_HOSTNAME}"
DEFAULT_DASHBOARD_PORT = 8816
DEFAULT_MCP_HTTP_PORT = 8916

SCHEMA_VERSION = "roshi.sentiment.v1"
CANONICAL_EMOTIONS: tuple[str, ...] = (
    "neutral",
    "happy",
    "sad",
    "angry",
    "fear",
    "disgust",
    "surprise",
    "contempt",
)
