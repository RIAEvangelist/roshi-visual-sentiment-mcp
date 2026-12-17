<!-- mcp-name: io.github.RIAEvangelist/roshi-visual-sentiment-mcp -->

<p align="center">
  <a href="https://riaevangelist.github.io/roshi-visual-sentiment-mcp/">
    <img src="assets/roshi-visual-sentiment-mcp-header.png" alt="Roshi's Visual Sentiment MCP — 100% Local Facial Emotion & Webcam Affect Studio" width="100%" />
  </a>
</p>

<h1 align="center">Roshi's Visual Sentiment MCP</h1>

<p align="center">
  <strong>100% Local Webcam &amp; Media Facial Emotion Analysis · Hybrid MediaPipe 52 FACS Blendshapes + AffectNet-8 VA ONNX (~0 MB VRAM) · Optional Local VLM Nuance · Shared <code>roshi.sentiment.v1</code> Multimodal Schema</strong>
</p>

<p align="center">
  <a href="https://riaevangelist.github.io/roshi-visual-sentiment-mcp/">Documentation Site</a> ·
  <a href="https://riaevangelist.github.io/roshi-visual-sentiment-mcp/architecture.html">Hybrid Engine &amp; Schema</a> ·
  <a href="https://riaevangelist.github.io/roshi-visual-sentiment-mcp/tools.html">MCP Tools &amp; CLI</a> ·
  <a href="https://riaevangelist.github.io/roshi-visual-sentiment-mcp/privacy.html">Privacy &amp; Hosting</a> ·
  <a href="https://github.com/RIAEvangelist/roshi-visual-sentiment-mcp">GitHub Repository</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-0.1.0-d4a853?style=flat-square" alt="Version 0.1.0" />
  <img src="https://img.shields.io/badge/python-%3E%3D3.10-38bdf8?style=flat-square" alt="Python >= 3.10" />
  <img src="https://img.shields.io/badge/MCP-2.x-d4a853?style=flat-square" alt="MCP 2.x" />
  <img src="https://img.shields.io/badge/AI%20Hosts-Hermes%20%7C%20Antigravity%20%7C%20Claude%20%7C%20Codex%20%7C%20VS%20Code-38bdf8?style=flat-square" alt="Multi-AI Hosts" />
  <img src="https://img.shields.io/badge/platforms-Windows%20%7C%20macOS%20%7C%20Linux-22c55e?style=flat-square" alt="Windows | macOS | Linux" />
  <img src="https://img.shields.io/badge/license-MIT-94a3b8?style=flat-square" alt="MIT License" />
</p>

<p align="center">
  <strong>Available On:</strong>
  <a href="https://github.com/RIAEvangelist/roshi-visual-sentiment-mcp">GitHub</a> ·
  <a href="https://riaevangelist.github.io/roshi-visual-sentiment-mcp/">GitHub Pages Docs</a> ·
  <a href="https://registry.modelcontextprotocol.io/">Official MCP Registry</a> ·
  <a href="https://glama.ai/mcp/servers/@RIAEvangelist/roshi-visual-sentiment-mcp">Glama Directory</a>
</p>

> **100% Local-First Notice:** **Roshi's Visual Sentiment MCP** is designed to be **installed and run locally on your own machine, device, or private server** — never a cloud SaaS. Your webcam feed, facial landmark vectors, emotion timelines, and SQLite FTS5 vault stay exclusively on hardware you control. Optional Intranet (LAN) dashboard sharing is strictly opt-in and Bearer-token authenticated.

---

## Why Roshi's Visual Sentiment MCP?

Give **Hermes**, **Antigravity**, **OpenClaw**, **goose**, **Cline**, **Continue**, **Claude Code**, **Codex**, **VS Code**, and custom local AI scripts real-time emotional & engagement awareness from your local webcam or recorded media — while using **~0 MB of GPU VRAM**:

- **Hybrid Local Inference (~0 MB VRAM, 10–30 FPS on CPU):**
  - **Google MediaPipe Face Landmarker (`face_landmarker.task`, 3.7 MB):** 478 3D face landmarks, **52 ARKit/FACS facial blendshapes**, 4×4 head-pose matrix (`yaw`/`pitch`/`roll`), gaze-on-screen tracking, blink-rate fatigue estimation, and multi-face tracking (`face-1`, `face-2`, …).
  - **HSEmotion AffectNet-8 + VA Multi-Task ONNX (`enet_b0_8_va_mtl.onnx`, 16 MB):** Direct 8-class facial emotion probabilities (`neutral`, `happy`, `sad`, `angry`, `fear`, `disgust`, `surprise`, `contempt`) plus continuous **Valence** (`-1..+1`) & **Arousal** (`0..1`) regression fused with EMA hysteresis smoothing.
  - **Optional On-Demand VLM Nuance Pass:** Delegates cleanly to any running local vision LLM (e.g., Gemma 4 or Qwen VL) managed by **`roshi-model-manager-mcp`** (`https://roshi.models.local/`) or **`roshi-environment-mcp`** (`https://roshi.env.local/`) — never spawning unmanaged GPU processes.
- **Shared Multimodal Schema (`roshi.sentiment.v1`):** 100% aligned with sibling **`roshi-audio-sentiment-mcp`** (`https://roshi.audio-sentiment.local/`, port `8815`) across 8 emotions, Valence/Arousal/Dominance (VAD), derived cognitive/wellness states (`engaged`, `focused`, `stressed`, `fatigued`, `confused`), `start_ms`/`end_ms` recording alignment, and `sentiment.*` Agent Board pub/sub topics.
- **Live Studio Dashboard (`https://roshi.visual-sentiment.local/`):**
  - Multi-column resizable/minimizable layout, **Theater Mode (`T`)**, **Immersive Fullscreen (`F`)**, and animated Zen Mokugyo loader.
  - 4 instant privacy preview modes: **`Overlay`**, **`Mesh Only`** (100% zero raw face pixels!), **`Privacy Blur`**, and **`Raw`**.
  - Live Valence–Arousal Circumplex Radar, 8-emotion probability bars, derived wellness gauges, top FACS blendshapes, rolling timeline chart, Offline Image/Video Analyzer, Watch Rules editor, and Session Vault replay + SHA-256 exports (`JSON`, `CSV`, `Markdown`).
- **Camera Intent & Ephemeral Frames:** Auto-starts the webcam on demand when tools or the Studio open (unless `require_explicit_camera_start=True` is set in policy), auto-releases when idle, and keeps raw video frames ephemeral in RAM (`save_raw_frames=False` by default).

---

## Quick Install & Connect

### Zero-Touch Bootstrap (Antigravity, Hermes, Claude Code, Codex, OpenClaw, VS Code)

```json
{
  "mcpServers": {
    "roshi-visual-sentiment-mcp": {
      "command": "python",
      "args": ["/path/to/roshi-visual-sentiment-mcp/bootstrap_mcp.py"]
    }
  }
}
```

### Standalone CLI & Local REST/SSE (First-Class for Hermes & Open-Source Agents)

```bash
pip install -e .
roshi-visual-sentiment-cli doctor
roshi-visual-sentiment-cli sample --seconds 5
roshi-visual-sentiment-cli analyze path/to/meeting.mp4 --fps 2
roshi-visual-sentiment-cli hosting start
roshi-visual-sentiment-cli hosting open-dashboard
```

---

## MCP Tools Overview

| Tool | Purpose |
|---|---|
| `visual_sentiment_doctor` | Inspect cameras, MediaPipe + AffectNet-8 ONNX cache, vault stats, hosting, and Roshi ecosystem |
| `list_cameras` | Enumerate available local webcams |
| `get_current_sentiment` | Instant `roshi.sentiment.v1` reading (auto-starts camera as permitted by policy) |
| `sample_expression` | Sample a 0.5–30s window for averaged emotions, VAD trajectory, derived states, and shift sequence |
| `analyze_nuance_vlm` | Optional on-demand local VLM micro-expression check via `roshi-model-manager-mcp` |
| `manage_monitoring` | Start/stop/pause/resume camera, switch preview modes (`mesh_only`, `privacy_blur`), capture opt-in snapshots |
| `analyze_media_file` | Offline image & video facial emotion timeline analysis (`start_ms`/`end_ms`) |
| `manage_sessions` | Named sessions (`start`, `stop`, `list`, `get`, `annotate`, `delete`, SHA-256 `export` JSON/CSV/MD) |
| `search_sentiment_vault` | SQLite FTS5 search + emotion/valence telemetry filtering |
| `manage_watch_rules` | Sustained-duration rules publishing to `roshi-agent-board-mcp` (`sentiment.visual.*`) & `roshi-speech-mcp` |
| `manage_privacy_policy` | Inspect or update camera & frame privacy rules (respects CLI lock) |
| `manage_hosting` | Local-Only / Intranet (LAN) hosting, Bearer token rotation, Server Manager sync |
| `open_dashboard` | Launch **Roshi's Visual Sentiment Studio** (`https://roshi.visual-sentiment.local/`) |

---

## License

MIT License — see [LICENSE](LICENSE).
