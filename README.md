<!-- mcp-name: io.github.RIAEvangelist/roshi-visual-sentiment-mcp -->

<p align="center">
  <a href="https://riaevangelist.github.io/roshi-visual-sentiment-mcp/">
    <img src="assets/roshi-visual-sentiment-mcp-header.png" alt="Roshi's Visual Sentiment MCP — 100% Local Facial Emotion & Webcam Affect Studio" width="100%" />
  </a>
</p>

<h1 align="center">Roshi's Visual Sentiment MCP</h1>

<p align="center">
  <strong>100% Local-First Webcam &amp; Media Facial Emotion Analysis MCP</strong><br/>
  Hybrid MediaPipe 52 FACS Blendshapes + AffectNet-8 VA ONNX (~0 MB VRAM) · Optional Roshi Model Manager VLM Nuance · Shared <code>roshi.sentiment.v1</code> Multimodal Schema · Agent Board Watch Rules · SQLite FTS5 Session Vault · Live Studio Dashboard
</p>

<p align="center">
  <a href="https://riaevangelist.github.io/roshi-visual-sentiment-mcp/"><strong>Documentation Site</strong></a> ·
  <a href="https://riaevangelist.github.io/roshi-visual-sentiment-mcp/architecture.html">Hybrid Engine &amp; Schema</a> ·
  <a href="https://riaevangelist.github.io/roshi-visual-sentiment-mcp/tools.html">MCP Tools &amp; CLI</a> ·
  <a href="https://riaevangelist.github.io/roshi-visual-sentiment-mcp/privacy.html">Privacy &amp; Hosting</a> ·
  <a href="https://roshi.thewizardnexus.com/"><strong>Roshi MCP Storefront</strong></a> ·
  <a href="https://thewizardnexus.com/"><strong>TWiN Hub</strong></a> ·
  <a href="https://github.com/RIAEvangelist/roshi-visual-sentiment-mcp"><strong>GitHub Repository</strong></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-0.1.0-d4a853?style=flat-square" alt="Version 0.1.0" />
  <img src="https://img.shields.io/badge/python-%3E%3D3.10-38bdf8?style=flat-square" alt="Python >=3.10" />
  <img src="https://img.shields.io/badge/MCP-2.x-d4a853?style=flat-square" alt="MCP 2.x" />
  <img src="https://img.shields.io/badge/AI%20Hosts-Hermes%20%7C%20Antigravity%20%7C%20Claude%20%7C%20Codex%20%7C%20OpenClaw%20%7C%20VS%20Code-0e192c?style=flat-square" alt="Multi-AI Hosts" />
  <img src="https://img.shields.io/badge/platforms-Windows%20%7C%20macOS%20%7C%20Linux-34d399?style=flat-square" alt="Windows | macOS | Linux" />
  <img src="https://img.shields.io/badge/license-MIT-94a3b8?style=flat-square" alt="MIT License" />
</p>

<p align="center">
  <strong>Available On:</strong>
  <a href="https://github.com/RIAEvangelist/roshi-visual-sentiment-mcp">GitHub</a> ·
  <a href="https://riaevangelist.github.io/roshi-visual-sentiment-mcp/">GitHub Pages Docs</a> ·
  <a href="https://pypi.org/project/roshi-visual-sentiment-mcp/">PyPI</a> ·
  <a href="https://registry.modelcontextprotocol.io/v0.1/servers?search=io.github.RIAEvangelist/roshi-visual-sentiment-mcp">Official MCP Registry</a> ·
  <a href="https://glama.ai/mcp/servers/@RIAEvangelist/roshi-visual-sentiment-mcp">Glama Directory</a>
</p>

> **100% Local-First Notice:** `roshi-visual-sentiment-mcp` is designed to be **installed and run locally on your own machine, device, or private server** — never a cloud SaaS. All webcam inference (~0 MB GPU VRAM), downloaded ONNX/MediaPipe weights, SQLite FTS5 session vaults, watch events, opt-in snapshots, and SHA-256 exports stay strictly on hardware you control (`%LOCALAPPDATA%\TWiN\Roshi-MCP\visual-sentiment\` on Windows, `~/Library/Application Support/TWiN/Roshi-MCP/visual-sentiment/` on macOS, `${XDG_DATA_HOME:-~/.local/share}/TWiN/Roshi-MCP/visual-sentiment/` on Linux). Raw frames remain ephemeral in RAM by default (`save_raw_frames=False`), and optional Intranet (LAN) Studio access is strictly opt-in with Bearer authentication, offline QR pairing, and host-only camera/policy guards.

---

## Capability & Privacy Coverage

| Capability | Local Engine / Modality | Privacy & Safety Guardrails |
|---|---|---|
| **Live Facial Emotion & VAD** | Hybrid **MediaPipe Face Landmarker** (478 landmarks + 52 ARKit/FACS blendshapes + head pose + blink BPM) + **HSEmotion AffectNet-8 VA ONNX** (~0 MB VRAM, CPU thread-capped) | Auto-starts on demand (`auto_start_camera=True`), auto-releases when idle (`idle_release_seconds=300`), CLI-lockable `require_explicit_camera_start` override |
| **Deep Micro-Expression Nuance** | Optional on-demand local VLM pass via **`roshi-model-manager-mcp`** (`https://roshi.models.local/`) | Strictly local running VLM only — zero third-party cloud uploads, never spawns unmanaged GPU processes |
| **Multimodal Audio+Visual Fusion** | Canonical **`roshi.sentiment.v1`** schema + `GET /api/v1/live/latest` + `sentiment.visual.*` Agent Board topics | 100% aligned with sibling **`roshi-audio-sentiment-mcp`** (`https://roshi.audio-sentiment.local/`) across 8 emotions, VAD, derived states & `start_ms`/`end_ms` |
| **Offline Image & Video Analysis** | Analyze `.jpg`/`.png`/`.webp`/`.mp4`/`.mov`/`.mkv` into timestamped emotion timelines | Runs offline with resource-safe FPS sampling & stores structured telemetry in local SQLite FTS5 vault |
| **Studio Dashboard (`https://roshi.visual-sentiment.local/`)** | 3-column resizable/minimizable Studio, Theater (`T`) & Fullscreen (`F`) modes, Circumplex Radar, 8-emotion bars, timeline chart, Watch Rules & Vault | 4 instant privacy preview modes: **`Overlay`**, **`Mesh Only`** (zero raw face visible!), **`Privacy Blur`**, **`Raw`**; Local-Only by default + opt-in Intranet QR |
| **Watch Rules & Alerts** | Sustained-duration triggers with per-rule cooldowns (`stressed`, `fatigued`, `confused`, any emotion or VAD threshold) | Coalesced alerts dispatched to **`roshi-agent-board-mcp`** (`sentiment.visual.*`) & optional **`roshi-speech-mcp`** check-ins |

---

## Quick Start

### 1. Install Locally

```bash
git clone https://github.com/RIAEvangelist/roshi-visual-sentiment-mcp.git
cd roshi-visual-sentiment-mcp
pip install -e .
```

### 2. Connect to Any AI Host (Hermes, Antigravity, Claude Code, Codex, OpenClaw, goose, Cline, Continue, VS Code)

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

### 3. Standalone CLI & Local REST/SSE (First-Class for Hermes & Open-Source Agents)

```bash
roshi-visual-sentiment-cli doctor
roshi-visual-sentiment-cli cameras
roshi-visual-sentiment-cli models download
roshi-visual-sentiment-cli sample --seconds 5
roshi-visual-sentiment-cli analyze path/to/meeting.mp4 --fps 2
roshi-visual-sentiment-cli sessions export --id vsess_abc123 --format md
roshi-visual-sentiment-cli hosting start
roshi-visual-sentiment-cli hosting open-dashboard
roshi-visual-sentiment-cli policy lock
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
| `manage_monitoring` | Start/stop/pause/resume camera, switch preview modes (`overlay`, `mesh_only`, `privacy_blur`, `raw`), capture opt-in snapshots |
| `analyze_media_file` | Offline image & video facial emotion timeline analysis (`start_ms`/`end_ms`) |
| `manage_sessions` | Named sessions (`start`, `stop`, `list`, `get`, `annotate`, `delete`, SHA-256 `export` JSON/CSV/MD) |
| `search_sentiment_vault` | SQLite FTS5 search + emotion/valence telemetry filtering |
| `manage_watch_rules` | Sustained-duration rules publishing to `roshi-agent-board-mcp` (`sentiment.visual.*`) & `roshi-speech-mcp` |
| `manage_privacy_policy` | Inspect or update camera & frame privacy rules (respects CLI lock) |
| `manage_hosting` | Local-Only / Intranet (LAN) hosting, Bearer token rotation, Server Manager sync |
| `open_dashboard` | Launch **Roshi's Visual Sentiment Studio** (`https://roshi.visual-sentiment.local/`) |

---

## Accessibility & Internationalization (WAI-ARIA 1.2 + 10 Locales)

- **WAI-ARIA 1.2 & Keyboard Ergonomics:** Semantic landmarks, skip-to-content navigation, accessible labels and live status regions across [`site/i18n.js`](site/i18n.js) and [`visual_sentiment_mcp/dashboard.py`](visual_sentiment_mcp/dashboard.py).
- **10 Languages with RTL Support (`Intl.Locale`):** Browser auto-detection and switcher support for `en`, `es`, `fr`, `de`, `ja`, `ko`, `zh`, `ar` (RTL `dir="rtl"`), `pt`, and `hi`.

## The Wizard Nexus (TWiN) & Roshi Ecosystem

- **TWiN Hub & Architecture:** [thewizardnexus.com](https://thewizardnexus.com/) · [Technology Overview](https://thewizardnexus.com/technology.html)
- **Roshi MCP Storefront:** [roshi.thewizardnexus.com](https://roshi.thewizardnexus.com/) (a la carte & suite bundles)
- **Connected TWiN Platforms:** [PreCrisis AI](https://precrisis.ai/) · [Redress](https://redress.thewizardnexus.com/) · [Sentinel](https://sentinel.thewizardnexus.com/)

## Roshi & TWiN Local MCP Ecosystem

- **Canonical Local URL:** `https://roshi.visual-sentiment.local/` (internal port `8816`, registered on-demand with `auto_start=False` via `roshi-server-manager-mcp` at `https://roshi.servers.local/`)
- **Multimodal Sibling:** `roshi-audio-sentiment-mcp` (`https://roshi.audio-sentiment.local/`, port `8815`) sharing `roshi.sentiment.v1` and `sentiment.*` Agent Board topics
- **Optional Local VLM Delegation:** `roshi-model-manager-mcp` (`https://roshi.models.local/`) & `roshi-environment-mcp` (`https://roshi.env.local/`)
- **Cross-AI Bus & Spoken Alerts:** `roshi-agent-board-mcp` (`https://roshi.board.local/`) & `roshi-speech-mcp` (`https://roshi.speech.local/`)
- **Honest Affect Disclosure:** Outputs probabilistic facial expression & affect signals — never medical, psychological, or lie-detection diagnoses.

---

## License

MIT License — see [LICENSE](LICENSE).
