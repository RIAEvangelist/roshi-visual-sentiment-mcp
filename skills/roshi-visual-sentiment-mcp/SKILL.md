---
name: roshi-visual-sentiment-mcp
description: 100% local webcam & media facial emotional analysis MCP using Hybrid MediaPipe 52 FACS Blendshapes + AffectNet-8 VA ONNX (~0 MB VRAM), optional Roshi Model Manager VLM nuance, shared roshi.sentiment.v1 multimodal schema aligned with roshi-audio-sentiment-mcp, Agent Board watch rules, offline image/video analysis, SQLite FTS5 session vault, and Studio Dashboard (`https://roshi.visual-sentiment.local/`). Use when analyzing live webcam facial emotions, valence/arousal/dominance, fatigue/stress/confusion cues, recorded video/photo expressions, or opening Visual Sentiment Studio.
---

# Roshi's Visual Sentiment MCP

100% local facial emotional & visual sentiment analysis server, standalone CLI, and live Studio Dashboard (`https://roshi.visual-sentiment.local/`, internal port `8816`, on-demand via Roshi Server Manager).

## 1. Quick Start & Live Webcam Reading

- Call `visual_sentiment_doctor()` to inspect cameras, MediaPipe + AffectNet-8 ONNX model cache, vault stats, and sibling Roshi MCPs.
- Call `get_current_sentiment()` for an instant `roshi.sentiment.v1` reading (auto-starts the webcam on demand unless `require_explicit_camera_start=True` is set in policy).
- Call `sample_expression(duration_seconds=5)` to capture a multi-second expression window with averaged 8-class emotions, Valence/Arousal/Dominance trajectory, derived states (`engaged`, `focused`, `stressed`, `fatigued`, `confused`), and shift sequence.
- Call `analyze_nuance_vlm(prompt="...")` for an optional on-demand local VLM micro-expression check via `roshi-model-manager-mcp` (`https://roshi.models.local/`).

## 2. Offline Media Analysis & Named Session Vault

- Call `analyze_media_file(file_path="...", sample_fps=2.0, save_session=True)` to analyze any local `.jpg`/`.png`/`.mp4`/`.mov`/`.mkv` file into a timestamped (`start_ms`/`end_ms`) `roshi.sentiment.v1` timeline saved in the SQLite FTS5 vault.
- Call `manage_sessions(action="start"|"stop"|"list"|"get"|"annotate"|"export", export_format="json"|"csv"|"md")` for named monitoring sessions and SHA-256 verified exports.
- Call `search_sentiment_vault(query="...", dominant_emotion="...", min_valence=...)` for FTS5 search and telemetry filtering.

## 3. Watch Rules, Multimodal Fusion & Studio Dashboard

- Call `manage_watch_rules(action="list"|"add"|"toggle"|"delete"|"events", ...)` to trigger sustained-duration alerts publishing to **`roshi-agent-board-mcp`** (`sentiment.visual.alert` / `sentiment.visual.shift`, matching `sentiment.*` alongside sibling `roshi-audio-sentiment-mcp`) and optional **`roshi-speech-mcp`** check-ins.
- Call `manage_monitoring(action="set_preview_mode", preview_mode="overlay"|"mesh_only"|"privacy_blur"|"raw")` to switch visual privacy modes (including zero-raw-face 3D mesh-only rendering).
- Call `open_dashboard()` to open **Roshi's Visual Sentiment Studio** at `https://roshi.visual-sentiment.local/`.
- Call `manage_hosting(action="status"|"enable_intranet"|"disable_intranet"|"rotate_token")` for Local-Only vs Bearer-authenticated Intranet (LAN) hosting with offline QR phone pairing.

## 4. First-Class Local & Open-Source AI Hosts

Works seamlessly across **Hermes**, **OpenClaw**, **goose**, **Cline**, **Continue**, **VS Code / GitHub Copilot**, **Antigravity**, **Codex**, **Claude Code**, and standalone scripts via MCP (`stdio` / Streamable HTTP), CLI (`roshi-visual-sentiment-cli`), and local REST + SSE (`https://roshi.visual-sentiment.local/api/v1/*`).
