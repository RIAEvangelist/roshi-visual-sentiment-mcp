"""Roshi's Visual Sentiment Studio — Local HTTP/SSE/MJPEG Dashboard & REST API.

Canonical URL: `https://roshi.visual-sentiment.local/` (internal port 8814 behind Server Manager).
Features:
  - 3-column resizable/minimizable Studio layout + Theater Mode (`T`) + Fullscreen Mode (`F`)
  - Live webcam MJPEG feed (`overlay` | `mesh_only` | `privacy_blur` | `raw`)
  - Live Valence–Arousal Circumplex Radar, 8-emotion probability bars, derived wellness gauges,
    top 52-FACS blendshapes, head-pose & blink-rate telemetry, and rolling timeline chart
  - On-demand local VLM Nuance Check via Roshi Model Manager
  - Offline Image & Video Analyzer, Named Sessions & SQLite FTS5 Vault + SHA-256 Exports
  - Watch Rules editor + live SSE feed, Zen Mokugyo loader, PWA manifest/SW, and Offline QR Intranet Share.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import CANONICAL_EMOTIONS, CANONICAL_HOSTNAME, CANONICAL_URL, DEFAULT_DASHBOARD_PORT, SCHEMA_VERSION, SERVICE_ID, SERVICE_NAME, __version__
from .desktop_app import SERVICE_WORKER_JS, build_web_manifest, get_app_install_status, mark_app_install_state, open_dashboard_window
from .hosting import (
    authorize_request,
    disable_intranet,
    enable_intranet,
    get_hosting_status,
    is_loopback_request,
    load_hosting_config,
    rotate_token,
)
from .lan_share import (
    LAN_SHARE_WIDGET_SCRIPT,
    bind_http_server_with_fallback,
    wrap_handler_with_lan_share,
)
from .monitor import VisualSentimentMonitor, get_monitor
from .policy import PolicyLockedError, load_policy, save_policy
from .process_identity import apply_current_process_identity
from .roshi_ecosystem import (
    get_ecosystem_status,
    get_vlm_management_status,
    register_with_server_manager,
    start_local_vlm,
    start_vlm_install_job,
    stop_local_vlm,
)
from .vision_engine import list_available_cameras

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".webmanifest": "application/manifest+json",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
}

_STUDIO_HTML = """<!DOCTYPE html>
<html lang="en" dir="ltr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Roshi's Visual Sentiment Studio</title>
<link rel="manifest" href="/manifest.webmanifest" />
<link rel="icon" type="image/png" href="/assets/logo.png" />
<meta name="theme-color" content="#08101c" />
<style>
  :root {
    --bg: #08101c;
    --bg2: #0d1728;
    --panel: rgba(13, 23, 40, 0.92);
    --panel-alt: rgba(18, 31, 52, 0.78);
    --border: rgba(212, 168, 83, 0.24);
    --border-soft: rgba(148, 163, 184, 0.16);
    --gold: #d4a853;
    --gold-hi: #f0cc7c;
    --cyan: #38bdf8;
    --emerald: #34d399;
    --rose: #f87171;
    --amber: #fbbf24;
    --text: #eef4fb;
    --muted: #a6b7cc;
    --left-pane-w: 290px;
    --right-pane-w: 360px;
    --hdr-h: 54px;
  }
  * { box-sizing: border-box; }
  html { color-scheme: dark; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    background: radial-gradient(circle at 20% 0%, #12213a 0%, var(--bg) 55%);
    color: var(--text);
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13px;
  }
  .sr-only {
    position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
    overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0;
  }
  .skip-link {
    position: absolute; inset-inline-start: 12px; top: -120px; z-index: 200;
    padding: 9px 14px; border-radius: 9px; background: var(--gold-hi); color: #08101c;
    font-weight: 800; text-decoration: none; box-shadow: 0 10px 28px rgba(0, 0, 0, 0.65);
  }
  .skip-link:focus, .skip-link:focus-visible { top: 10px; }
  body.is-resizing { user-select: none; cursor: col-resize; }
  a { color: var(--cyan); text-decoration: none; }
  a:hover { text-decoration: underline; }
  a:focus-visible, button:focus-visible, input:focus-visible, select:focus-visible, textarea:focus-visible, [tabindex]:focus-visible {
    outline: 3px solid var(--gold-hi); outline-offset: 2px;
  }
  .lang-select {
    width: auto; min-width: 96px; padding: 4px 8px; font-size: 12px;
    background: #0a1424; color: var(--text); border: 1px solid var(--border); border-radius: 8px;
  }
  button {
    font: inherit; cursor: pointer; border-radius: 8px;
    border: 1px solid var(--border-soft); background: rgba(20, 34, 56, 0.85); color: var(--text);
    padding: 6px 10px; transition: all .15s ease;
  }
  button:hover { border-color: var(--gold); color: #fff; }
  button.primary {
    background: linear-gradient(135deg, #d4a853, #e6c278); color: #08101c;
    border: none; font-weight: 700;
  }
  button.primary:hover { filter: brightness(1.07); }
  button.danger { border-color: rgba(248, 113, 113, 0.5); color: #fecaca; }
  button.danger:hover { background: rgba(248, 113, 113, 0.18); }
  button.active-pill {
    border-color: var(--gold); background: rgba(212, 168, 83, 0.18); color: var(--gold-hi);
  }
  input, select, textarea {
    font: inherit; color: var(--text); background: #08101c;
    border: 1px solid var(--border-soft); border-radius: 8px; padding: 6px 8px; width: 100%;
  }
  input:focus, select:focus, textarea:focus { outline: none; border-color: var(--gold); }

  /* Top Studio Bar */
  .topbar {
    height: var(--hdr-h); display: flex; align-items: center; justify-content: space-between;
    padding: 0 14px; border-bottom: 1px solid var(--border);
    background: rgba(8, 16, 28, 0.94); backdrop-filter: blur(10px);
    gap: 10px; position: relative; z-index: 20;
  }
  .brand { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .brand img { width: 32px; height: 32px; object-fit: contain; flex-shrink: 0; }
  .brand-title { font-weight: 700; font-size: 14.5px; color: #f8fafc; white-space: nowrap; }
  .brand-sub { font-size: 11px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .top-controls { display: flex; align-items: center; gap: 6px; flex-wrap: nowrap; }
  .badge {
    display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px;
    border-radius: 999px; font-size: 11px; font-weight: 700; letter-spacing: .02em;
    border: 1px solid var(--border); background: rgba(212, 168, 83, 0.10); color: var(--gold-hi);
    white-space: nowrap;
  }
  .badge .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--muted); }
  .badge.live { border-color: rgba(52, 211, 153, 0.5); background: rgba(52, 211, 153, 0.14); color: #a7f3d0; }
  .badge.live .dot { background: var(--emerald); box-shadow: 0 0 8px var(--emerald); }
  .badge.paused { border-color: rgba(251, 191, 36, 0.45); background: rgba(251, 191, 36, 0.14); color: #fde68a; }
  .badge.paused .dot { background: var(--amber); }

  /* 3-Column Resizable Workspace */
  .workspace {
    display: grid;
    grid-template-columns: var(--left-pane-w) 6px 1fr 6px var(--right-pane-w);
    height: calc(100vh - var(--hdr-h));
    width: 100%; overflow: hidden;
  }
  .workspace[data-left-collapsed="true"] {
    grid-template-columns: 0px 0px 1fr 6px var(--right-pane-w);
  }
  .workspace[data-right-collapsed="true"] {
    grid-template-columns: var(--left-pane-w) 6px 1fr 0px 0px;
  }
  .workspace[data-left-collapsed="true"][data-right-collapsed="true"],
  .workspace[data-view-mode="theater"],
  .workspace[data-view-mode="immersive"] {
    grid-template-columns: 0px 0px 1fr 0px 0px;
  }
  .workspace[data-left-collapsed="true"] #left-pane,
  .workspace[data-left-collapsed="true"] #resizer-left,
  .workspace[data-right-collapsed="true"] #right-pane,
  .workspace[data-right-collapsed="true"] #resizer-right,
  .workspace[data-view-mode="theater"] #left-pane,
  .workspace[data-view-mode="theater"] #right-pane,
  .workspace[data-view-mode="theater"] .pane-resizer,
  .workspace[data-view-mode="immersive"] #left-pane,
  .workspace[data-view-mode="immersive"] #right-pane,
  .workspace[data-view-mode="immersive"] .pane-resizer {
    display: none;
  }
  body[data-immersive="true"] .topbar { display: none; }
  body[data-immersive="true"] .workspace { height: 100vh; }
  #exit-immersive-btn {
    display: none; position: fixed; top: 12px; right: 14px; z-index: 60;
    background: rgba(8, 16, 28, 0.92); border: 1px solid var(--gold); color: var(--gold-hi);
    padding: 7px 14px; font-weight: 700; box-shadow: 0 10px 28px rgba(0,0,0,0.6);
  }
  body[data-immersive="true"] #exit-immersive-btn { display: inline-flex; align-items: center; gap: 6px; }

  .pane {
    overflow-y: auto; overflow-x: hidden; padding: 12px; background: var(--panel);
    display: flex; flex-direction: column; gap: 12px;
  }
  .pane-center {
    overflow-y: auto; overflow-x: hidden; padding: 12px 14px;
    display: flex; flex-direction: column; gap: 12px; background: rgba(8, 16, 28, 0.52);
  }
  .pane-resizer {
    width: 6px; cursor: col-resize; background: rgba(212, 168, 83, 0.08);
    transition: background .15s ease; position: relative;
  }
  .pane-resizer:hover, .pane-resizer:focus { background: rgba(212, 168, 83, 0.48); outline: none; }

  .card {
    background: var(--panel-alt); border: 1px solid var(--border-soft);
    border-radius: 12px; padding: 12px; display: flex; flex-direction: column; gap: 9px;
  }
  .card-hdr {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; color: var(--gold);
  }
  .btn-row { display: flex; gap: 6px; flex-wrap: wrap; }
  .btn-row button { flex: 1 1 auto; }
  .pill-group { display: flex; gap: 4px; flex-wrap: wrap; }
  .pill-group button { padding: 4px 8px; font-size: 11.5px; }

  /* Live Video Stage */
  .stage-card {
    background: var(--panel-alt); border: 1px solid var(--border);
    border-radius: 14px; overflow: hidden; display: flex; flex-direction: column;
  }
  .stage-hdr {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 8px 12px; background: rgba(8, 16, 28, 0.88); border-bottom: 1px solid var(--border-soft);
    flex-wrap: wrap;
  }
  .stage-title { font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; color: var(--gold); display:flex; align-items:center; gap:8px; }
  .stage-wrap {
    position: relative; width: 100%; min-height: 290px; max-height: 440px; aspect-ratio: 4 / 3;
    background: radial-gradient(circle at 50% 42%, #13233d 0%, #070e19 72%);
    overflow: hidden; display: flex; align-items: center; justify-content: center;
  }
  #live-video { width: 100%; height: 100%; object-fit: contain; display: none; }
  .stage-overlay-stats {
    position: absolute; bottom: 10px; left: 10px; right: 10px;
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    pointer-events: none;
  }
  .stat-chip {
    background: rgba(8, 16, 28, 0.86); border: 1px solid var(--border);
    padding: 4px 10px; border-radius: 999px; font-size: 11.5px; color: #f8fafc;
    backdrop-filter: blur(6px);
  }

  /* Zen Mokugyo Loader */
  .mokugyo-loader {
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    gap: 10px; padding: 18px; text-align: center;
  }
  .mokugyo-stage { position: relative; width: 96px; height: 76px; }
  .mokugyo-body {
    position: absolute; bottom: 4px; left: 10px; width: 64px; height: 64px; object-fit: contain;
    animation: mokuPulse 1.4s ease-in-out infinite;
  }
  .mokugyo-mallet {
    position: absolute; top: 2px; right: 4px; width: 50px; height: 50px; object-fit: contain;
    transform-origin: 85% 75%; animation: malletTap 1.4s ease-in-out infinite;
  }
  .mokugyo-ripple {
    position: absolute; top: 14px; left: 26px; width: 32px; height: 32px; border-radius: 50%;
    border: 2px solid rgba(212, 168, 83, 0.7); opacity: 0;
    animation: mokuRipple 1.4s ease-out infinite;
  }
  @keyframes malletTap {
    0%, 100% { transform: rotate(22deg); }
    42% { transform: rotate(-10deg); }
    56% { transform: rotate(16deg); }
  }
  @keyframes mokuPulse {
    0%, 38%, 100% { transform: scale(1); }
    46% { transform: scale(1.04, 0.97); }
  }
  @keyframes mokuRipple {
    0%, 40% { opacity: 0; transform: scale(0.5); }
    48% { opacity: 0.85; transform: scale(0.9); }
    100% { opacity: 0; transform: scale(2.1); border-color: rgba(56, 189, 248, 0.6); }
  }

  /* Emotion Bars & Gauges */
  .emo-row { display: grid; grid-template-columns: 74px 1fr 42px; align-items: center; gap: 8px; font-size: 12px; }
  .bar-track { height: 8px; border-radius: 999px; background: rgba(148, 163, 184, 0.14); overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 999px; transition: width .2s ease; background: linear-gradient(90deg, var(--cyan), var(--gold)); }
  .bar-fill.emo-happy { background: linear-gradient(90deg, #10b981, #34d399); }
  .bar-fill.emo-angry { background: linear-gradient(90deg, #ef4444, #f87171); }
  .bar-fill.emo-sad { background: linear-gradient(90deg, #3b82f6, #60a5fa); }
  .bar-fill.emo-fear { background: linear-gradient(90deg, #a855f7, #c084fc); }
  .bar-fill.emo-disgust { background: linear-gradient(90deg, #14b8a6, #2dd4bf); }
  .bar-fill.emo-surprise { background: linear-gradient(90deg, #f59e0b, #fbbf24); }
  .bar-fill.emo-contempt { background: linear-gradient(90deg, #ec4899, #f472b6); }

  .kpi-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
  .kpi {
    background: rgba(8, 16, 28, 0.72); border: 1px solid var(--border-soft);
    border-radius: 10px; padding: 8px; text-align: center;
  }
  .kpi-val { font-size: 15px; font-weight: 800; color: #f8fafc; }
  .kpi-lbl { font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }

  /* Tabs */
  .tab-bar { display: flex; gap: 4px; border-bottom: 1px solid var(--border-soft); padding-bottom: 6px; }
  .tab-btn { flex: 1; padding: 5px 8px; font-size: 11.5px; border-radius: 7px; }
  .tab-panel { display: none; flex-direction: column; gap: 10px; }
  .tab-panel.active { display: flex; }

  .list-item {
    padding: 8px 10px; border-radius: 9px; background: rgba(8, 16, 28, 0.65);
    border: 1px solid var(--border-soft); display: flex; flex-direction: column; gap: 4px;
  }
  .list-item-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
  .muted { color: var(--muted); font-size: 11.5px; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11.5px; }

  canvas.chart { width: 100%; border-radius: 10px; background: rgba(6, 12, 22, 0.85); border: 1px solid var(--border-soft); display: block; }

  .wr-form-grid {
    display: grid; grid-template-columns: 1.3fr .9fr .9fr .6fr .7fr auto; gap: 6px;
  }
  .table-wrap {
    width: 100%; max-width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch;
  }

  /* Modal */
  .modal-backdrop {
    display: none; position: fixed; inset: 0; z-index: 80;
    background: rgba(4, 9, 18, 0.76); backdrop-filter: blur(5px);
    align-items: center; justify-content: center; padding: 16px;
  }
  .modal-backdrop.open { display: flex; }
  .modal-card {
    width: 100%; max-width: 440px; background: #0d1728;
    border: 1px solid var(--gold); border-radius: 16px; padding: 22px;
    box-shadow: 0 24px 64px rgba(0,0,0,0.65); display: flex; flex-direction: column; gap: 12px;
  }

  @media (max-width: 960px) {
    html, body { height: auto; min-height: 100%; overflow-y: auto; overflow-x: hidden; }
    .topbar { height: auto; flex-wrap: wrap; padding: 8px 10px; gap: 8px; }
    .brand-title { font-size: 13.5px; }
    .top-controls { flex-wrap: wrap; width: 100%; justify-content: flex-start; gap: 6px; }
    .workspace,
    .workspace[data-left-collapsed="true"],
    .workspace[data-right-collapsed="true"],
    .workspace[data-view-mode="theater"],
    .workspace[data-view-mode="immersive"] {
      display: flex; flex-direction: column; height: auto; overflow: visible;
    }
    .pane, .pane-center { width: 100%; overflow: visible; padding: 10px; }
    .pane-resizer { display: none; }
    .stage-wrap { min-height: 210px; }
    .stage-overlay-stats { flex-wrap: wrap; gap: 4px; }
    .wr-form-grid { grid-template-columns: 1fr 1fr; }
  }
  @media (max-width: 520px) {
    .wr-form-grid { grid-template-columns: 1fr; }
    .tab-bar { flex-wrap: wrap; }
    .tab-btn { flex: 1 1 45%; }
  }
  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
      animation-duration: 0.01ms !important;
      animation-iteration-count: 1 !important;
      transition-duration: 0.01ms !important;
    }
  }
</style>
</head>
<body>
<a class="skip-link" href="#center-pane" id="skip-to-main" data-i18n="skip_main">Skip to live studio stage</a>
<div id="studio-live-status" class="sr-only" role="status" aria-live="polite"></div>
<button id="exit-immersive-btn" type="button" onclick="toggleImmersive()">⤡ Exit Fullscreen (Esc)</button>

<header class="topbar" role="banner">
  <div class="brand">
    <img src="/assets/logo.png" alt="Roshi Visual Sentiment Logo" />
    <div>
      <h1 class="brand-title" style="margin:0;" data-i18n="studio_title">Roshi's Visual Sentiment Studio</h1>
      <div class="brand-sub" data-i18n="studio_sub">Hybrid MediaPipe 52 FACS + AffectNet-8 ONNX · roshi.sentiment.v1</div>
    </div>
  </div>
  <div class="top-controls">
    <span id="cam-badge" class="badge"><span class="dot"></span><span id="cam-badge-txt">IDLE</span></span>
    <span id="host-badge" class="badge">LOCAL ONLY</span>
    <label for="studio-lang-select" class="sr-only">Language</label>
    <select id="studio-lang-select" class="lang-select" aria-label="Select studio language">
      <option value="en">English</option>
      <option value="es">Español</option>
      <option value="fr">Français</option>
      <option value="de">Deutsch</option>
      <option value="ja">日本語</option>
      <option value="ko">한국어</option>
      <option value="zh">中文</option>
      <option value="ar">العربية</option>
      <option value="pt">Português</option>
      <option value="hi">हिन्दी</option>
    </select>
    <button id="btn-toggle-left" type="button" aria-expanded="true" aria-controls="left-pane" title="Toggle Left Controls Panel" onclick="toggleRail('left')" data-i18n="btn_controls">◧ Controls</button>
    <button id="btn-toggle-right" type="button" aria-expanded="true" aria-controls="right-pane" title="Toggle Right Telemetry Panel" onclick="toggleRail('right')" data-i18n="btn_telemetry">◨ Telemetry</button>
    <button id="btn-theater" type="button" aria-pressed="false" title="Theater Mode (T)" onclick="toggleTheater()" data-i18n="btn_theater">⛶ Theater</button>
    <button id="btn-immersive" type="button" aria-pressed="false" title="Immersive Fullscreen (F)" onclick="toggleImmersive()" data-i18n="btn_fullscreen">⤢ Fullscreen</button>
    <button id="btn-install-app" type="button" style="display:none;" class="primary" onclick="openInstallModal()">Install App</button>
  </div>
</header>

<main id="workspace" class="workspace" data-left-collapsed="false" data-right-collapsed="false" data-view-mode="normal">
  <!-- LEFT RAIL: Camera, Sessions, Media Analyzer, Ecosystem -->
  <aside id="left-pane" class="pane" aria-label="Camera, session, and media controls">
    <div class="card">
      <div class="card-hdr">
        <span data-i18n="camera_control">Camera Control</span>
        <button type="button" aria-label="Refresh cameras" style="padding:2px 7px;font-size:11px;" onclick="refreshCameras()">↻</button>
      </div>
      <label for="camera-select" class="sr-only">Camera device</label>
      <select id="camera-select" aria-label="Camera device"></select>
      <div class="btn-row">
        <button type="button" class="primary" onclick="camAction('start')">▶ Start</button>
        <button type="button" onclick="camAction('pause')">⏸ Pause</button>
        <button type="button" class="danger" onclick="camAction('stop')">■ Stop</button>
      </div>
      <div class="muted">Preview Mode (zero raw storage by default):</div>
      <div class="pill-group" id="preview-modes" role="group" aria-label="Preview modes">
        <button type="button" data-mode="overlay" class="active-pill" aria-pressed="true" onclick="setPreviewMode('overlay')">Overlay</button>
        <button type="button" data-mode="mesh_only" aria-pressed="false" onclick="setPreviewMode('mesh_only')">Mesh Only</button>
        <button type="button" data-mode="privacy_blur" aria-pressed="false" onclick="setPreviewMode('privacy_blur')">Privacy Blur</button>
        <button type="button" data-mode="raw" aria-pressed="false" onclick="setPreviewMode('raw')">Raw</button>
      </div>
      <div class="btn-row">
        <button type="button" onclick="captureSnapshot()">📷 Save Snapshot</button>
      </div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <span>Deep VLM Nuance (Optional)</span>
        <span id="vlm-status-pill" class="muted">Checking…</span>
      </div>
      <div class="muted" style="line-height:1.45;">
        Real-time facial emotions run at <b>~0 MB VRAM</b> (Tier 1). Add an optional local Vision LLM (Tier 2) for deeper micro-expression context — install or start it right here.
      </div>
      <div id="vlm-inline-actions" class="btn-row">
        <button type="button" class="primary" onclick="openVlmModal()">Manage / Install VLM</button>
      </div>
      <div id="vlm-box" class="list-item" style="display:none;"></div>
    </div>

    <div class="card">
      <div class="card-hdr"><span>Named Session Vault</span><span id="sess-state-lbl" class="muted">None</span></div>
      <label for="sess-name-input" class="sr-only">Session name</label>
      <input id="sess-name-input" placeholder="Session name (e.g., Demo Review)" />
      <label for="sess-tags-input" class="sr-only">Session tags</label>
      <input id="sess-tags-input" placeholder="Tags (comma-separated)" />
      <div class="btn-row">
        <button type="button" class="primary" onclick="startNamedSession()">● Start Session</button>
        <button type="button" onclick="stopNamedSession()">■ End Session</button>
      </div>
    </div>

    <div class="card">
      <div class="card-hdr"><span>Offline Image / Video Analyzer</span></div>
      <label for="media-path-input" class="sr-only">Media file path</label>
      <input id="media-path-input" placeholder="Local path to .mp4, .mov, .jpg, .png" />
      <div style="display:flex;gap:6px;align-items:center;">
        <label for="media-fps-input" class="sr-only">Sample FPS</label>
        <input id="media-fps-input" type="number" step="0.5" min="0.5" max="10" value="2" style="width:82px;" aria-label="Sample FPS" />
        <span class="muted">sample FPS</span>
        <button type="button" class="primary" style="flex:1;" onclick="analyzeMediaPath()">Analyze</button>
      </div>
      <div id="media-result" class="muted">Analyze recorded clips or portraits into roshi.sentiment.v1 timelines.</div>
    </div>

    <div class="card">
      <div class="card-hdr"><span>Roshi Ecosystem</span></div>
      <div id="eco-status" class="muted">Checking sibling Roshi MCPs…</div>
    </div>
  </aside>

  <div id="resizer-left" class="pane-resizer" role="separator" aria-orientation="vertical" aria-label="Resize left controls panel" tabindex="0"></div>

  <!-- CENTER STAGE: Live Preview + Timeline + Bottom Vault/Watch/Hosting Tabs -->
  <section id="center-pane" class="pane-center" aria-label="Live webcam stage and workspace tabs" tabindex="-1">
    <div class="stage-card">
      <div class="stage-hdr">
        <div class="stage-title">
          <span data-i18n="live_monitor">Live Webcam Monitor</span>
          <span id="stage-mode-lbl" class="muted" style="text-transform:none;font-weight:600;">Overlay Mode · Ephemeral RAM</span>
        </div>
        <div class="pill-group" id="stage-quick-modes" role="group" aria-label="Quick preview modes">
          <button type="button" data-mode="overlay" class="active-pill" aria-pressed="true" onclick="setPreviewMode('overlay')">Overlay</button>
          <button type="button" data-mode="mesh_only" aria-pressed="false" onclick="setPreviewMode('mesh_only')">Mesh Only</button>
          <button type="button" data-mode="privacy_blur" aria-pressed="false" onclick="setPreviewMode('privacy_blur')">Blur</button>
          <button type="button" data-mode="raw" aria-pressed="false" onclick="setPreviewMode('raw')">Raw</button>
        </div>
      </div>
      <div class="stage-wrap">
        <img id="live-video" alt="Live Visual Sentiment Webcam Preview" />
        <div id="mokugyo-wrap" class="mokugyo-loader">
          <div class="mokugyo-stage">
            <div class="mokugyo-ripple"></div>
            <img class="mokugyo-body" src="/assets/mokugyo.png" alt="Mokugyo" />
            <img class="mokugyo-mallet" src="/assets/mokugyo-mallet.png" alt="Mallet" />
          </div>
          <div id="loader-msg" style="font-weight:700;color:var(--gold-hi);">Starting Live Webcam Preview…</div>
          <div id="loader-sub" class="muted">Real-time facial emotions run locally via MediaPipe 52 FACS + AffectNet-8 ONNX (~0 MB VRAM).</div>
          <button id="loader-start-btn" class="primary" style="display:none;margin-top:4px;" onclick="camAction('start')">▶ Start Live Webcam</button>
        </div>
        <div class="stage-overlay-stats">
          <span id="stat-dominant" class="stat-chip">Dominant: —</span>
          <span id="stat-vad" class="stat-chip">V: +0.00 · A: 0.00 · D: 0.50</span>
          <span id="stat-perf" class="stat-chip">0 faces · 0 ms</span>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <span>Real-Time Valence &amp; Arousal Trajectory</span>
        <span class="muted">Gold = Valence (-1..+1) · Cyan = Arousal (0..1)</span>
      </div>
      <canvas id="timeline-canvas" class="chart" width="840" height="145"></canvas>
    </div>

    <div class="card">
      <div class="tab-bar" role="tablist" aria-label="Studio workspace views">
        <button id="tab-btn-sessions" type="button" role="tab" aria-selected="true" aria-controls="btab-sessions" tabindex="0" class="tab-btn active-pill" data-tab="sessions" onclick="switchBottomTab('sessions', this)" data-i18n="tab_sessions">Sessions &amp; Search</button>
        <button id="tab-btn-watch" type="button" role="tab" aria-selected="false" aria-controls="btab-watch" tabindex="-1" class="tab-btn" data-tab="watch" onclick="switchBottomTab('watch', this)" data-i18n="tab_watch">Watch Rules &amp; Alerts</button>
        <button id="tab-btn-hosting" type="button" role="tab" aria-selected="false" aria-controls="btab-hosting" tabindex="-1" class="tab-btn" data-tab="hosting" onclick="switchBottomTab('hosting', this)" data-i18n="tab_hosting">Hosting &amp; Connect AI</button>
      </div>

      <div id="btab-sessions" class="tab-panel active" role="tabpanel" aria-labelledby="tab-btn-sessions">
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <label for="vault-search-q" class="sr-only">Search sentiment vault</label>
          <input id="vault-search-q" style="flex:1 1 180px;" placeholder="Full-text search sessions, notes, tags, or alerts…" onkeydown="if(event.key==='Enter')searchVault()" />
          <button type="button" onclick="searchVault()">Search</button>
          <button type="button" onclick="loadSessions()">Refresh</button>
        </div>
        <div id="sessions-list" style="display:flex;flex-direction:column;gap:6px;"></div>
      </div>

      <div id="btab-watch" class="tab-panel" role="tabpanel" aria-labelledby="tab-btn-watch" hidden>
        <div class="wr-form-grid">
          <label for="wr-name" class="sr-only">Watch rule name</label>
          <input id="wr-name" placeholder="Rule name" aria-label="Rule name" />
          <label for="wr-metric" class="sr-only">Watch rule metric</label>
          <select id="wr-metric" aria-label="Watch rule metric">
            <option value="emotion">emotion</option>
            <option value="derived">derived</option>
            <option value="valence">valence</option>
            <option value="arousal">arousal</option>
          </select>
          <label for="wr-target" class="sr-only">Watch rule target</label>
          <input id="wr-target" placeholder="target (e.g. happy, stressed)" value="happy" aria-label="Watch rule target" />
          <label for="wr-op" class="sr-only">Comparator</label>
          <select id="wr-op" aria-label="Comparator"><option value=">=">&gt;=</option><option value="<=">&lt;=</option></select>
          <label for="wr-thresh" class="sr-only">Threshold</label>
          <input id="wr-thresh" type="number" step="0.05" value="0.65" aria-label="Threshold" />
          <button type="button" class="primary" onclick="addWatchRule()">+ Rule</button>
        </div>
        <div id="watch-rules-list" style="display:flex;flex-direction:column;gap:6px;"></div>
        <div class="card-hdr" style="margin-top:4px;"><span>Recent Fired Alerts</span></div>
        <div id="watch-events-list" style="display:flex;flex-direction:column;gap:6px;"></div>
      </div>

      <div id="btab-hosting" class="tab-panel" role="tabpanel" aria-labelledby="tab-btn-hosting" hidden>
        <div class="list-item">
          <div class="list-item-top" style="flex-wrap:wrap;">
            <strong id="hosting-mode-title">Local Only (127.0.0.1)</strong>
            <div class="btn-row" style="flex:0;">
              <button type="button" onclick="toggleIntranet()">Toggle Intranet (LAN)</button>
              <button type="button" onclick="rotateHostToken()">Rotate Token</button>
            </div>
          </div>
          <div class="muted">Canonical HTTPS URL: <a href="https://roshi.visual-sentiment.local/" target="_blank">https://roshi.visual-sentiment.local/</a></div>
          <div id="hosting-meta" class="mono muted"></div>
        </div>
        <div id="roshi-lan-share-mount"></div>
        <div class="list-item">
          <strong>Connect Any Local AI (Hermes, Antigravity, Codex, Claude Code, Scripts)</strong>
          <div class="mono muted">REST Live Sample: GET https://roshi.visual-sentiment.local/api/v1/sentiment/current</div>
          <div class="mono muted">SSE Event Stream: GET https://roshi.visual-sentiment.local/api/v1/stream/events</div>
          <div class="mono muted">CLI Sample: roshi-visual-sentiment-cli sample --seconds 3</div>
        </div>
      </div>
    </div>
  </section>

  <div id="resizer-right" class="pane-resizer" role="separator" aria-orientation="vertical" aria-label="Resize right telemetry panel" tabindex="0"></div>

  <!-- RIGHT RAIL: Circumplex Radar, 8 Emotions, Derived Wellness, FACS Blendshapes & Pose -->
  <aside id="right-pane" class="pane" aria-label="Live emotion telemetry">
    <div class="card">
      <div class="card-hdr">
        <span>Valence–Arousal Circumplex</span>
        <span id="polarity-pill" class="muted">neutral</span>
      </div>
      <canvas id="radar-canvas" class="chart" width="320" height="220"></canvas>
      <div class="kpi-grid">
        <div class="kpi"><div id="kpi-val" class="kpi-val">+0.00</div><div class="kpi-lbl">Valence</div></div>
        <div class="kpi"><div id="kpi-aro" class="kpi-val">0.00</div><div class="kpi-lbl">Arousal</div></div>
        <div class="kpi"><div id="kpi-dom" class="kpi-val">0.50</div><div class="kpi-lbl">Dominance</div></div>
      </div>
    </div>

    <div class="card">
      <div class="card-hdr"><span>8-Class Emotion Probabilities</span><span id="engine-tag" class="muted">hybrid</span></div>
      <div id="emotion-bars" style="display:flex;flex-direction:column;gap:6px;"></div>
    </div>

    <div class="card">
      <div class="card-hdr"><span>Derived Cognitive &amp; Wellness</span></div>
      <div id="derived-bars" style="display:flex;flex-direction:column;gap:6px;"></div>
    </div>

    <div class="card">
      <div class="card-hdr"><span>Head Pose, Gaze &amp; Top FACS Cues</span></div>
      <div id="pose-summary" class="mono muted">Yaw 0.0° · Pitch 0.0° · Roll 0.0° · Gaze: — · Blinks: — bpm</div>
      <div id="blendshapes-list" style="display:flex;flex-direction:column;gap:5px;"></div>
    </div>
  </aside>
</main>

<!-- Inline Local Vision LLM (VLM) Installer & Manager Modal -->
<div id="vlm-modal" class="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="vlm-modal-title" hidden onclick="if(event.target===this)closeVlmModal()">
  <div class="modal-card" style="max-width:560px;max-height:86vh;overflow-y:auto;">
    <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;">
      <div>
        <div id="vlm-modal-title" style="font-weight:800;font-size:16px;color:#fff;">Local Vision LLM (Optional Tier 2 Nuance)</div>
        <div class="muted">Managed directly here via Roshi Model Manager — 100% local, zero cloud uploads.</div>
      </div>
      <button type="button" id="vlm-close-x" aria-label="Close Local Vision LLM dialog" onclick="closeVlmModal()">✕</button>
    </div>
    <div id="vlm-modal-job" class="list-item" style="display:none;border-color:var(--gold);"></div>
    <div id="vlm-modal-gpu" class="list-item" style="display:none;"></div>
    <div id="vlm-modal-body" style="display:flex;flex-direction:column;gap:8px;">
      <div class="muted">Loading local VLM options…</div>
    </div>
    <div class="btn-row">
      <button type="button" onclick="refreshVlmStatus()">↻ Refresh</button>
      <button type="button" onclick="closeVlmModal()">Close</button>
    </div>
  </div>
</div>

<!-- Origin-Guarded PWA Install Modal -->
<div id="install-modal" class="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="install-modal-title" hidden onclick="if(event.target===this)dismissInstallModal()">
  <div class="modal-card">
    <div style="display:flex;align-items:center;gap:10px;">
      <img src="/assets/logo.png" style="width:42px;height:42px;object-fit:contain;" alt="Roshi Visual Sentiment logo" />
      <div>
        <div id="install-modal-title" style="font-weight:800;font-size:16px;color:#fff;">Install Roshi's Visual Sentiment Studio</div>
        <div class="muted">Standalone Local Desktop App (https://roshi.visual-sentiment.local/)</div>
      </div>
    </div>
    <div class="muted" style="line-height:1.5;">
      Launch Visual Sentiment Studio in its own clean chromeless window with instant webcam access, circumplex telemetry, and zero browser tab clutter.
    </div>
    <div class="btn-row">
      <button type="button" class="primary" onclick="confirmInstallApp()">Install Desktop App</button>
      <button type="button" onclick="dismissInstallModal()">Not now</button>
    </div>
  </div>
</div>

__LAN_PAIR_SCRIPT__
<script>
const EMOTIONS = ['neutral','happy','sad','angry','fear','disgust','surprise','contempt'];
const DERIVED = ['engaged','focused','stressed','fatigued','confused'];
const CANONICAL_HOST = 'roshi.visual-sentiment.local';
let timelineHistory = [];
let radarTrail = [];
let deferredPrompt = null;
let preTheaterState = { left: false, right: false };
let sseSource = null;
let framePumpTimer = null;
let framePumpBusy = false;
let currentFrameUrl = null;
let cameraWantFrames = false;
let vlmStateCache = null;
let vlmPollTimer = null;

function esc(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

async function api(path, opts) {
  const res = await fetch(path, Object.assign({ headers: {'Content-Type':'application/json'} }, opts || {}));
  return await res.json();
}

function initBars() {
  const eb = document.getElementById('emotion-bars');
  eb.innerHTML = EMOTIONS.map(e => `
    <div class="emo-row">
      <span style="text-transform:capitalize;">${e}</span>
      <div class="bar-track"><div id="eb-${e}" class="bar-fill emo-${e}" style="width:0%"></div></div>
      <span id="ev-${e}" class="mono" style="text-align:right;">0%</span>
    </div>`).join('');
  const db = document.getElementById('derived-bars');
  db.innerHTML = DERIVED.map(d => `
    <div class="emo-row">
      <span style="text-transform:capitalize;">${d}</span>
      <div class="bar-track"><div id="db-${d}" class="bar-fill" style="width:0%"></div></div>
      <span id="dv-${d}" class="mono" style="text-align:right;">0%</span>
    </div>`).join('');
}

function startFramePump() {
  cameraWantFrames = true;
  if (framePumpTimer) return;
  const tick = async () => {
    framePumpTimer = null;
    if (!cameraWantFrames) return;
    if (document.hidden || framePumpBusy) {
      framePumpTimer = setTimeout(tick, 220);
      return;
    }
    framePumpBusy = true;
    try {
      const resp = await fetch('/api/v1/stream/frame.jpg?t=' + Date.now(), { cache: 'no-store' });
      if (resp.status === 200) {
        const blob = await resp.blob();
        if (blob && blob.size > 100 && cameraWantFrames) {
          const nextUrl = URL.createObjectURL(blob);
          const img = document.getElementById('live-video');
          const loader = document.getElementById('mokugyo-wrap');
          img.onload = () => {
            if (currentFrameUrl && currentFrameUrl !== nextUrl) {
              try { URL.revokeObjectURL(currentFrameUrl); } catch (_) {}
            }
            currentFrameUrl = nextUrl;
          };
          img.src = nextUrl;
          img.style.display = 'block';
          loader.style.display = 'none';
        }
      }
    } catch (_) {
    } finally {
      framePumpBusy = false;
      if (cameraWantFrames) framePumpTimer = setTimeout(tick, 85);
    }
  };
  tick();
}

function stopFramePump() {
  cameraWantFrames = false;
  if (framePumpTimer) { clearTimeout(framePumpTimer); framePumpTimer = null; }
  const img = document.getElementById('live-video');
  if (img) {
    img.style.display = 'none';
    img.removeAttribute('src');
  }
  if (currentFrameUrl) {
    try { URL.revokeObjectURL(currentFrameUrl); } catch (_) {}
    currentFrameUrl = null;
  }
}

function renderTelemetry(payload) {
  const status = payload.camera_status || 'idle';
  const badge = document.getElementById('cam-badge');
  const txt = document.getElementById('cam-badge-txt');
  badge.className = 'badge' + (status === 'active' ? ' live' : (status === 'paused' ? ' paused' : ''));
  txt.textContent = status.toUpperCase();

  if (payload.preview_mode) {
    const modeNames = { overlay: 'Overlay Mode', mesh_only: '3D Mesh-Only (Zero Raw Face)', privacy_blur: 'Privacy Blur', raw: 'Raw Feed' };
    const lbl = document.getElementById('stage-mode-lbl');
    if (lbl) lbl.textContent = (modeNames[payload.preview_mode] || payload.preview_mode) + ' · Ephemeral RAM';
    document.querySelectorAll('#preview-modes button, #stage-quick-modes button').forEach(b => {
      b.classList.toggle('active-pill', b.dataset.mode === payload.preview_mode);
    });
  }

  const loader = document.getElementById('mokugyo-wrap');
  const startBtn = document.getElementById('loader-start-btn');
  if (status === 'active' || status === 'paused') {
    startBtn.style.display = 'none';
    startFramePump();
  } else {
    stopFramePump();
    loader.style.display = 'flex';
    const isStarting = status === 'starting';
    document.getElementById('loader-msg').textContent =
      isStarting ? 'Starting Live Webcam Preview…' :
      (status === 'idle' ? 'Live Webcam Feed is Paused / Idle' : (payload.last_error || ('Camera status: ' + status)));
    startBtn.style.display = isStarting ? 'none' : 'inline-block';
  }

  document.getElementById('stat-perf').textContent =
    `${payload.face_count || 0} face${payload.face_count === 1 ? '' : 's'} · ${Math.round(payload.inference_ms || 0)} ms`;

  const primary = payload.primary;
  if (!primary || !primary.affect) return;
  const aff = primary.affect;
  const sig = primary.modality_signals || {};

  document.getElementById('stat-dominant').textContent =
    `Dominant: ${aff.dominant_emotion.toUpperCase()} (${Math.round((aff.confidence || 0) * 100)}%)`;
  document.getElementById('stat-vad').textContent =
    `V: ${(aff.valence >= 0 ? '+' : '') + Number(aff.valence).toFixed(2)} · A: ${Number(aff.arousal).toFixed(2)} · D: ${Number(aff.dominance).toFixed(2)}`;

  document.getElementById('kpi-val').textContent = (aff.valence >= 0 ? '+' : '') + Number(aff.valence).toFixed(2);
  document.getElementById('kpi-aro').textContent = Number(aff.arousal).toFixed(2);
  document.getElementById('kpi-dom').textContent = Number(aff.dominance).toFixed(2);
  document.getElementById('polarity-pill').textContent = aff.sentiment_polarity || 'neutral';
  document.getElementById('engine-tag').textContent = sig.engine || 'hybrid';

  for (const e of EMOTIONS) {
    const pct = Math.round(((aff.emotions && aff.emotions[e]) || 0) * 100);
    const bar = document.getElementById('eb-' + e);
    const val = document.getElementById('ev-' + e);
    if (bar) bar.style.width = pct + '%';
    if (val) val.textContent = pct + '%';
  }
  for (const d of DERIVED) {
    const pct = Math.round(((aff.derived_states && aff.derived_states[d]) || 0) * 100);
    const bar = document.getElementById('db-' + d);
    const val = document.getElementById('dv-' + d);
    if (bar) bar.style.width = pct + '%';
    if (val) val.textContent = pct + '%';
  }

  const hp = sig.head_pose || {yaw:0, pitch:0, roll:0};
  const gaze = sig.gaze_on_screen ? 'On-Screen' : 'Away';
  const bpm = sig.blink_rate_bpm != null ? `${sig.blink_rate_bpm} bpm` : '—';
  document.getElementById('pose-summary').textContent =
    `Yaw ${hp.yaw}° · Pitch ${hp.pitch}° · Roll ${hp.roll}° · Gaze: ${gaze} · Blinks: ${bpm}`;

  const bs = sig.blendshapes_top || {};
  const bsKeys = Object.keys(bs).slice(0, 6);
  document.getElementById('blendshapes-list').innerHTML = bsKeys.length
    ? bsKeys.map(k => {
        const pct = Math.round((bs[k] || 0) * 100);
        return `<div class="emo-row"><span class="mono" style="overflow:hidden;text-overflow:ellipsis;">${esc(k)}</span><div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div><span class="mono" style="text-align:right;">${pct}%</span></div>`;
      }).join('')
    : '<div class="muted">No blendshapes active yet.</div>';

  timelineHistory.push({ v: Number(aff.valence || 0), a: Number(aff.arousal || 0), e: aff.dominant_emotion });
  if (timelineHistory.length > 140) timelineHistory.shift();
  radarTrail.push({ v: Number(aff.valence || 0), a: Number(aff.arousal || 0) });
  if (radarTrail.length > 24) radarTrail.shift();
  drawTimeline();
  drawRadar(Number(aff.valence || 0), Number(aff.arousal || 0), aff.dominant_emotion);
}

function drawRadar(valence, arousal, emotion) {
  const c = document.getElementById('radar-canvas');
  if (!c) return;
  const ctx = c.getContext('2d');
  const w = c.width, h = c.height;
  const cx = w / 2, cy = h / 2, r = Math.min(w, h) * 0.40;
  ctx.clearRect(0, 0, w, h);

  // Concentric rings
  ctx.strokeStyle = 'rgba(148,163,184,0.16)';
  ctx.lineWidth = 1;
  for (const frac of [0.33, 0.66, 1.0]) {
    ctx.beginPath(); ctx.arc(cx, cy, r * frac, 0, Math.PI * 2); ctx.stroke();
  }
  // Crosshair axes
  ctx.beginPath();
  ctx.moveTo(cx - r - 8, cy); ctx.lineTo(cx + r + 8, cy);
  ctx.moveTo(cx, cy - r - 8); ctx.lineTo(cx, cy + r + 8);
  ctx.stroke();

  ctx.fillStyle = '#8ea1b8';
  ctx.font = '10px system-ui';
  ctx.textAlign = 'center';
  ctx.fillText('HIGH AROUSAL', cx, cy - r - 10);
  ctx.fillText('CALM / LOW', cx, cy + r + 16);
  ctx.textAlign = 'left'; ctx.fillText('+POS', cx + r + 6, cy + 3);
  ctx.textAlign = 'right'; ctx.fillText('-NEG', cx - r - 6, cy + 3);

  // Trail
  if (radarTrail.length > 1) {
    ctx.beginPath();
    radarTrail.forEach((pt, idx) => {
      const px = cx + pt.v * r;
      const py = cy - ((pt.a * 2 - 1) * r);
      if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.48)';
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  // Current affect dot
  const dx = cx + valence * r;
  const dy = cy - ((arousal * 2 - 1) * r);
  const grd = ctx.createRadialGradient(dx, dy, 2, dx, dy, 16);
  grd.addColorStop(0, 'rgba(240, 204, 124, 0.95)');
  grd.addColorStop(1, 'rgba(212, 168, 83, 0)');
  ctx.fillStyle = grd;
  ctx.beginPath(); ctx.arc(dx, dy, 16, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#f0cc7c';
  ctx.beginPath(); ctx.arc(dx, dy, 5, 0, Math.PI * 2); ctx.fill();
}

function drawTimeline() {
  const c = document.getElementById('timeline-canvas');
  if (!c) return;
  const ctx = c.getContext('2d');
  const w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);

  // Baseline zero-valence line
  ctx.strokeStyle = 'rgba(148,163,184,0.18)';
  ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();
  ctx.setLineDash([]);

  if (timelineHistory.length < 2) return;
  const stepX = w / Math.max(1, timelineHistory.length - 1);

  // Valence curve (-1..1 -> bottom..top)
  ctx.beginPath();
  timelineHistory.forEach((pt, i) => {
    const x = i * stepX;
    const y = h * (0.5 - pt.v * 0.44);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = '#d4a853'; ctx.lineWidth = 2.2; ctx.stroke();

  // Arousal curve (0..1 -> bottom..top)
  ctx.beginPath();
  timelineHistory.forEach((pt, i) => {
    const x = i * stepX;
    const y = h * (0.92 - pt.a * 0.84);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 1.8; ctx.stroke();
}

async function refreshCameras() {
  const res = await api('/api/v1/cameras');
  const sel = document.getElementById('camera-select');
  const cams = res.cameras || [];
  sel.innerHTML = cams.length
    ? cams.map(c => `<option value="${c.index}">${esc(c.name)} (#${c.index})</option>`).join('')
    : '<option value="0">Default Camera (#0)</option>';
}

async function camAction(action) {
  const idx = Number(document.getElementById('camera-select').value || 0);
  const res = await api('/api/v1/monitor/' + action, { method: 'POST', body: JSON.stringify({ camera_index: idx }) });
  if (action === 'stop') stopFramePump();
  renderTelemetry(res);
}

async function setPreviewMode(mode) {
  document.querySelectorAll('#preview-modes button, #stage-quick-modes button').forEach(b => {
    const active = b.dataset.mode === mode;
    b.classList.toggle('active-pill', active);
    b.setAttribute('aria-pressed', active ? 'true' : 'false');
  });
  const res = await api('/api/v1/monitor/preview-mode', { method: 'POST', body: JSON.stringify({ mode }) });
  renderTelemetry(res);
}

let modalLastFocus = null;
function openModalEl(id) {
  const el = document.getElementById(id);
  if (!el) return;
  modalLastFocus = document.activeElement;
  el.hidden = false;
  el.classList.add('open');
  const firstFocusable = el.querySelector('button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])');
  if (firstFocusable) firstFocusable.focus();
}
function closeModalEl(id) {
  const el = document.getElementById(id);
  if (!el) return;
  el.classList.remove('open');
  el.hidden = true;
  if (modalLastFocus && typeof modalLastFocus.focus === 'function') {
    try { modalLastFocus.focus(); } catch (_) {}
  }
  modalLastFocus = null;
}

async function captureSnapshot() {
  const res = await api('/api/v1/monitor/snapshot', { method: 'POST', body: JSON.stringify({ label: 'studio' }) });
  alert(res.status === 'saved' ? ('Snapshot saved locally:\\n' + res.path) : (res.message || res.error || 'Snapshot failed'));
}

function openVlmModal() {
  openModalEl('vlm-modal');
  refreshVlmStatus();
}
function closeVlmModal() {
  closeModalEl('vlm-modal');
}

async function refreshVlmStatus() {
  const st = await api('/api/v1/vlm/status');
  vlmStateCache = st;
  const pill = document.getElementById('vlm-status-pill');
  const actions = document.getElementById('vlm-inline-actions');
  const job = st.install_job || {};

  if (job.active) {
    pill.textContent = job.phase === 'starting' ? 'Starting…' : 'Downloading…';
    pill.style.color = 'var(--gold-hi)';
    actions.innerHTML = `<button class="primary" onclick="openVlmModal()">⏳ View Install Progress</button>`;
    if (!vlmPollTimer) vlmPollTimer = setInterval(refreshVlmStatus, 2500);
  } else {
    if (vlmPollTimer) { clearInterval(vlmPollTimer); vlmPollTimer = null; }
    if (st.running_vlm) {
      pill.textContent = '● Ready';
      pill.style.color = '#34d399';
      actions.innerHTML = `
        <button class="primary" onclick="runVlmNuance()">✨ Analyze Frame</button>
        <button onclick="openVlmModal()">⚙ Manage</button>`;
    } else if ((st.installed_vlms || []).length > 0) {
      const first = st.installed_vlms[0];
      pill.textContent = '○ Installed';
      pill.style.color = 'var(--cyan)';
      actions.innerHTML = `
        <button class="primary" onclick="startLocalVlm('${esc(first.model_id)}')">▶ Start VLM</button>
        <button onclick="openVlmModal()">⚙ Manage</button>`;
    } else if (!st.model_manager_online) {
      pill.textContent = 'Mgr Offline';
      pill.style.color = 'var(--muted)';
      actions.innerHTML = `<button onclick="openVlmModal()">Setup Details</button>`;
    } else {
      pill.textContent = 'Not Installed';
      pill.style.color = 'var(--muted)';
      actions.innerHTML = `<button class="primary" onclick="openVlmModal()">⬇ Install Local VLM</button>`;
    }
  }

  // Render modal body
  const jobBox = document.getElementById('vlm-modal-job');
  if (job.phase && job.phase !== 'idle') {
    jobBox.style.display = 'flex';
    jobBox.innerHTML = `<strong>${job.active ? '⏳ Installing Local VLM…' : (job.phase === 'error' ? '⚠ Install Error' : '✓ Install Status')}</strong><div class="muted">${esc(job.message || '')}</div>`;
  } else {
    jobBox.style.display = 'none';
  }

  const gpuBox = document.getElementById('vlm-modal-gpu');
  const gpuModels = st.active_gpu_models || [];
  if (gpuModels.length) {
    gpuBox.style.display = 'flex';
    gpuBox.innerHTML = `<strong>Currently Running on Your GPU</strong>` + gpuModels.map(g =>
      `<div class="muted">• <b>${esc(g.model_name)}</b> (${Math.round((g.vram_mb || 0) / 102.4) / 10} GB VRAM${g.owners && g.owners.length ? ' · used by ' + esc(g.owners.join(', ')) : ''})</div>`
    ).join('');
  } else {
    gpuBox.style.display = 'none';
  }

  const body = document.getElementById('vlm-modal-body');
  let html = '';
  if (st.running_vlm) {
    html += `
      <div class="list-item" style="border-color:rgba(52,211,153,0.45);">
        <div class="list-item-top">
          <strong>● Running: ${esc(st.running_vlm.model)}</strong>
          <div style="display:flex;gap:6px;">
            <button class="primary" onclick="closeVlmModal();runVlmNuance()">✨ Analyze Now</button>
            ${st.running_vlm.instance_id ? `<button class="danger" onclick="stopLocalVlm('${esc(st.running_vlm.instance_id)}')">■ Stop</button>` : ''}
          </div>
        </div>
        <div class="muted">Connected via Roshi Model Manager (${esc(st.running_vlm.endpoint)})</div>
      </div>`;
  }
  if ((st.installed_vlms || []).length) {
    html += `<div class="card-hdr" style="margin-top:4px;"><span>Installed Local VLMs (Ready to Start)</span></div>`;
    html += st.installed_vlms.map(m => `
      <div class="list-item">
        <div class="list-item-top">
          <strong>${esc(m.display_name)}</strong>
          <button class="primary" onclick="startLocalVlm('${esc(m.model_id)}')">▶ Start</button>
        </div>
        <div class="muted">Runner: ${esc(m.preferred_runner)} · Est. VRAM: ${Math.round((m.estimated_vram_mb || 0) / 102.4) / 10} GB</div>
      </div>`).join('');
  }
  if ((st.recommended_vlms || []).length) {
    html += `<div class="card-hdr" style="margin-top:4px;"><span>Install a Local Vision LLM Directly Here</span></div>`;
    html += st.recommended_vlms.map(r => {
      const vramGb = r.estimated_vram_mb ? (Math.round(r.estimated_vram_mb / 102.4) / 10) + ' GB VRAM' : '';
      const diskGb = r.disk_gb ? (r.disk_gb + ' GB disk') : '';
      const fitTxt = r.fits_current_free_vram ? '✓ Fits free VRAM now' : (r.fits_total_gpu_vram ? 'Fits GPU (VRAM currently busy)' : 'Large model');
      return `
        <div class="list-item">
          <div class="list-item-top">
            <strong>${esc(r.display_name)}</strong>
            <span class="muted">${esc(fitTxt)}</span>
          </div>
          <div class="muted">${esc(r.notes || '')}</div>
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-top:4px;">
            <span class="mono muted">${esc([diskGb, vramGb, r.preferred_runner].filter(Boolean).join(' · '))}</span>
            <div style="display:flex;gap:6px;">
              <button onclick="installLocalVlm('${esc(r.source_uri)}','${esc(r.display_name)}', false)" ${job.active ? 'disabled' : ''}>⬇ Download</button>
              <button class="primary" onclick="installLocalVlm('${esc(r.source_uri)}','${esc(r.display_name)}', true)" ${job.active ? 'disabled' : ''}>⬇ Install &amp; Start</button>
            </div>
          </div>
        </div>`;
    }).join('');
  } else if (!st.model_manager_online) {
    html += `<div class="list-item"><strong>Roshi Model Manager is offline</strong><div class="muted">${esc(st.message || '')}</div></div>`;
  }
  body.innerHTML = html || '<div class="muted">No VLM catalog entries returned.</div>';
}

async function installLocalVlm(sourceUri, displayName, autoStart) {
  await api('/api/v1/vlm/install', { method: 'POST', body: JSON.stringify({ source_uri: sourceUri, display_name: displayName, auto_start: autoStart }) });
  refreshVlmStatus();
}

async function startLocalVlm(modelId) {
  const jobBox = document.getElementById('vlm-modal-job');
  jobBox.style.display = 'flex';
  jobBox.innerHTML = '<strong>⏳ Starting Local VLM…</strong><div class="muted">Requesting GPU lease from Roshi Model Manager…</div>';
  const res = await api('/api/v1/vlm/start', { method: 'POST', body: JSON.stringify({ model_id_or_name: modelId }) });
  if (res.status === 'insufficient_vram') {
    const plan = res.memory_plan || {};
    jobBox.innerHTML = `<strong>⚠ GPU VRAM Currently Busy</strong><div class="muted">${esc(plan.summary || res.message || 'Another model is currently using your GPU VRAM. Stop that model first or wait for it to finish, then click Start.')}</div>`;
  } else if (res.error) {
    jobBox.innerHTML = `<strong>⚠ Could Not Start VLM</strong><div class="muted">${esc(res.error)}</div>`;
  } else {
    jobBox.innerHTML = `<strong>✓ Local VLM Started</strong><div class="muted">Ready for deep facial nuance analysis!</div>`;
  }
  await refreshVlmStatus();
  loadHostingAndEco();
}

async function stopLocalVlm(instanceId) {
  await api('/api/v1/vlm/stop', { method: 'POST', body: JSON.stringify({ instance_id: instanceId }) });
  await refreshVlmStatus();
  loadHostingAndEco();
}

async function runVlmNuance() {
  const box = document.getElementById('vlm-box');
  box.style.display = 'flex';
  box.innerHTML = '<span class="muted">Analyzing current frame with local VLM…</span>';
  const res = await api('/api/v1/sentiment/nuance', { method: 'POST', body: JSON.stringify({}) });
  const v = res.vlm || res;
  if (v.status === 'ok' && v.parsed) {
    box.innerHTML = `<strong>VLM Nuance (${esc(v.model)})</strong><div>${esc(v.parsed.nuance_summary || '')}</div><div class="muted">Cues: ${esc((v.parsed.micro_cues || []).join(', '))}</div>`;
  } else if (v.status === 'no_local_vlm_running') {
    box.innerHTML = `<strong>No Local VLM Running Yet</strong><div class="muted">Install or start one right here with one click.</div><button class="primary" style="margin-top:4px;" onclick="openVlmModal()">⬇ Install / Start Local VLM</button>`;
  } else {
    box.innerHTML = `<strong>VLM Nuance</strong><div class="muted">${esc(v.message || v.raw_text || v.error || 'Unavailable')}</div>`;
  }
}

async function startNamedSession() {
  const name = document.getElementById('sess-name-input').value.trim();
  const tags = document.getElementById('sess-tags-input').value.split(',').map(s => s.trim()).filter(Boolean);
  const res = await api('/api/v1/sessions/start', { method: 'POST', body: JSON.stringify({ name, tags }) });
  document.getElementById('sess-state-lbl').textContent = res.session ? res.session.name : 'Active';
  loadSessions();
}

async function stopNamedSession() {
  await api('/api/v1/sessions/stop', { method: 'POST', body: '{}' });
  document.getElementById('sess-state-lbl').textContent = 'None';
  loadSessions();
}

async function loadSessions() {
  const res = await api('/api/v1/sessions');
  const list = document.getElementById('sessions-list');
  const items = res.sessions || [];
  list.innerHTML = items.length ? items.map(s => `
    <div class="list-item">
      <div class="list-item-top">
        <strong>${esc(s.name)} <span class="muted">(${esc(s.source)})</span></strong>
        <div style="display:flex;gap:4px;">
          <button style="padding:2px 7px;font-size:11px;" onclick="exportSession('${esc(s.session_id)}','json')">JSON</button>
          <button style="padding:2px 7px;font-size:11px;" onclick="exportSession('${esc(s.session_id)}','csv')">CSV</button>
          <button style="padding:2px 7px;font-size:11px;" onclick="exportSession('${esc(s.session_id)}','md')">MD</button>
        </div>
      </div>
      <div class="muted">${esc(s.started_at)} · ${s.sample_count} samples · Dominant: <b>${esc(s.dominant_emotion)}</b> · Mean V: ${Number(s.mean_valence).toFixed(2)}</div>
    </div>`).join('') : '<div class="muted">No saved sessions yet. Start a named session or analyze a media file!</div>';
}

async function searchVault() {
  const q = document.getElementById('vault-search-q').value.trim();
  if (!q) return loadSessions();
  const res = await api('/api/v1/vault/search?q=' + encodeURIComponent(q));
  const items = res.results || [];
  document.getElementById('sessions-list').innerHTML = items.length ? items.map(r => `
    <div class="list-item">
      <div class="list-item-top"><strong>${esc(r.title)}</strong><span class="muted">${esc(r.entity_type)}</span></div>
      <div class="muted">${esc(r.body)}</div>
    </div>`).join('') : '<div class="muted">No vault matches for "' + esc(q) + '".</div>';
}

async function exportSession(sid, fmt) {
  const res = await api('/api/v1/sessions/export', { method: 'POST', body: JSON.stringify({ session_id: sid, format: fmt }) });
  alert(res.status === 'exported' ? `Exported (${fmt.toUpperCase()}):\\n${res.path}\\nSHA-256: ${res.sha256}` : (res.error || 'Export failed'));
}

async function analyzeMediaPath() {
  const path = document.getElementById('media-path-input').value.trim();
  const fps = Number(document.getElementById('media-fps-input').value || 2);
  if (!path) return;
  const out = document.getElementById('media-result');
  out.textContent = 'Analyzing local media file…';
  const res = await api('/api/v1/media/analyze', { method: 'POST', body: JSON.stringify({ path, sample_fps: fps, save_session: true }) });
  if (res.status === 'ok') {
    const dom = res.media_type === 'video' ? (res.summary && res.summary.dominant_emotion) : (res.primary && res.primary.affect && res.primary.affect.dominant_emotion);
    out.innerHTML = `Done (${esc(res.media_type)}): Dominant <b>${esc(dom || 'none')}</b> · ${res.detections != null ? res.detections + ' detections' : (res.face_count + ' faces')}`;
    loadSessions();
  } else {
    out.textContent = 'Error: ' + (res.error || 'Analysis failed');
  }
}

async function loadWatchRules() {
  const [rr, er] = await Promise.all([api('/api/v1/watch/rules'), api('/api/v1/watch/events')]);
  const rlist = document.getElementById('watch-rules-list');
  rlist.innerHTML = (rr.rules || []).map(r => `
    <div class="list-item">
      <div class="list-item-top">
        <strong>${esc(r.name)}</strong>
        <div style="display:flex;gap:4px;">
          <button style="padding:2px 8px;font-size:11px;" class="${r.enabled ? 'active-pill' : ''}" onclick="toggleRule('${esc(r.rule_id)}', ${!r.enabled})">${r.enabled ? 'Enabled' : 'Paused'}</button>
          <button style="padding:2px 7px;font-size:11px;" class="danger" onclick="deleteRule('${esc(r.rule_id)}')">✕</button>
        </div>
      </div>
      <div class="muted">${esc(r.metric)}.${esc(r.target)} ${esc(r.operator)} ${r.threshold} for ${r.min_duration_seconds}s · cooldown ${r.cooldown_seconds}s · fired ${r.trigger_count}x</div>
    </div>`).join('');
  const elist = document.getElementById('watch-events-list');
  elist.innerHTML = (er.events || []).length ? (er.events || []).slice(0, 12).map(ev => `
    <div class="list-item">
      <div class="list-item-top"><strong>${esc(ev.rule_name)}</strong><span class="muted">${esc(ev.timestamp_utc)}</span></div>
      <div class="muted">${esc(ev.summary)}</div>
    </div>`).join('') : '<div class="muted">No watch alerts fired yet.</div>';
}

async function addWatchRule() {
  const name = document.getElementById('wr-name').value.trim();
  const metric = document.getElementById('wr-metric').value;
  const target = document.getElementById('wr-target').value.trim();
  const operator = document.getElementById('wr-op').value;
  const threshold = Number(document.getElementById('wr-thresh').value || 0.65);
  if (!name || !target) return;
  await api('/api/v1/watch/rules', { method: 'POST', body: JSON.stringify({ name, metric, target, operator, threshold }) });
  document.getElementById('wr-name').value = '';
  loadWatchRules();
}

async function toggleRule(rid, enabled) {
  await api('/api/v1/watch/rules/toggle', { method: 'POST', body: JSON.stringify({ rule_id: rid, enabled }) });
  loadWatchRules();
}

async function deleteRule(rid) {
  await api('/api/v1/watch/rules/delete', { method: 'POST', body: JSON.stringify({ rule_id: rid }) });
  loadWatchRules();
}

async function loadHostingAndEco() {
  const [h, eco] = await Promise.all([api('/api/v1/hosting'), api('/api/v1/ecosystem')]);
  const isLan = h.mode === 'intranet';
  document.getElementById('host-badge').textContent = isLan ? 'INTRANET (LAN)' : 'LOCAL ONLY';
  document.getElementById('hosting-mode-title').textContent = isLan ? 'Intranet (LAN) Sharing Enabled' : 'Local Only (127.0.0.1)';
  document.getElementById('hosting-meta').textContent = `Token: ${h.token_preview || 'not set'} · Port: ${h.port}`;

  const pill = (ok, label) => `<span style="display:inline-block;margin:2px 4px 2px 0;padding:2px 7px;border-radius:999px;font-size:11px;border:1px solid ${ok?'rgba(52,211,153,0.45)':'rgba(148,163,184,0.2)'};color:${ok?'#a7f3d0':'#8ea1b8'};">${ok?'●':'○'} ${label}</span>`;
  document.getElementById('eco-status').innerHTML =
    pill(eco.server_manager_online, 'Server Mgr') +
    pill(eco.model_manager_online, 'Model Mgr') +
    pill(eco.local_vlm_ready, eco.local_vlm_ready ? ('VLM: ' + esc(eco.local_vlm_model.slice(0,18))) : 'No VLM') +
    pill(eco.agent_board_online, 'Agent Board') +
    pill(eco.speech_daemon_online, 'Speech') +
    pill(eco.audio_sentiment_sibling_online, 'Audio Sentiment');
}

async function toggleIntranet() {
  const cur = await api('/api/v1/hosting');
  const action = cur.mode === 'intranet' ? 'disable_intranet' : 'enable_intranet';
  await api('/api/v1/hosting', { method: 'POST', body: JSON.stringify({ action }) });
  loadHostingAndEco();
}

async function rotateHostToken() {
  await api('/api/v1/hosting', { method: 'POST', body: JSON.stringify({ action: 'rotate_token' }) });
  loadHostingAndEco();
}

function switchBottomTab(name, btn, focusTab) {
  document.querySelectorAll('.tab-bar .tab-btn').forEach(b => {
    const isSel = b === btn || b.dataset.tab === name;
    b.classList.toggle('active-pill', isSel);
    b.setAttribute('aria-selected', isSel ? 'true' : 'false');
    b.setAttribute('tabindex', isSel ? '0' : '-1');
    if (isSel && focusTab) b.focus();
  });
  document.querySelectorAll('.tab-panel').forEach(p => {
    const isAct = p.id === 'btab-' + name;
    p.classList.toggle('active', isAct);
    p.hidden = !isAct;
  });
}

(function wireBottomTabKeyboard() {
  const bar = document.querySelector('.tab-bar[role="tablist"]');
  if (!bar) return;
  bar.addEventListener('keydown', (ev) => {
    const tabs = Array.from(bar.querySelectorAll('[role="tab"]'));
    const idx = tabs.indexOf(document.activeElement);
    if (idx === -1) return;
    const isRtl = document.documentElement.dir === 'rtl';
    let nextIdx = -1;
    if (ev.key === 'ArrowRight') nextIdx = (idx + (isRtl ? -1 : 1) + tabs.length) % tabs.length;
    else if (ev.key === 'ArrowLeft') nextIdx = (idx + (isRtl ? 1 : -1) + tabs.length) % tabs.length;
    else if (ev.key === 'Home') nextIdx = 0;
    else if (ev.key === 'End') nextIdx = tabs.length - 1;
    if (nextIdx >= 0) {
      ev.preventDefault();
      const target = tabs[nextIdx];
      switchBottomTab(target.dataset.tab, target, true);
    }
  });
})();

// ── Studio Multi-Column Resizers, Collapse, Theater & Immersive Fullscreen ──
function applyLayoutFromStorage() {
  const lw = localStorage.getItem('rvs_left_w');
  const rw = localStorage.getItem('rvs_right_w');
  if (lw) document.documentElement.style.setProperty('--left-pane-w', lw + 'px');
  if (rw) document.documentElement.style.setProperty('--right-pane-w', rw + 'px');
  const ws = document.getElementById('workspace');
  const lc = localStorage.getItem('rvs_left_c') === '1';
  const rc = localStorage.getItem('rvs_right_c') === '1';
  ws.dataset.leftCollapsed = lc ? 'true' : 'false';
  ws.dataset.rightCollapsed = rc ? 'true' : 'false';
  const bl = document.getElementById('btn-toggle-left');
  const br = document.getElementById('btn-toggle-right');
  if (bl) bl.setAttribute('aria-expanded', lc ? 'false' : 'true');
  if (br) br.setAttribute('aria-expanded', rc ? 'false' : 'true');
}

function toggleRail(side) {
  const ws = document.getElementById('workspace');
  ws.dataset.viewMode = 'normal';
  const key = side === 'left' ? 'leftCollapsed' : 'rightCollapsed';
  const next = ws.dataset[key] !== 'true';
  ws.dataset[key] = next ? 'true' : 'false';
  localStorage.setItem(side === 'left' ? 'rvs_left_c' : 'rvs_right_c', next ? '1' : '0');
  const btn = document.getElementById(side === 'left' ? 'btn-toggle-left' : 'btn-toggle-right');
  if (btn) btn.setAttribute('aria-expanded', next ? 'false' : 'true');
}

function toggleTheater() {
  const ws = document.getElementById('workspace');
  const bt = document.getElementById('btn-theater');
  if (ws.dataset.viewMode === 'theater') {
    ws.dataset.viewMode = 'normal';
    ws.dataset.leftCollapsed = preTheaterState.left ? 'true' : 'false';
    ws.dataset.rightCollapsed = preTheaterState.right ? 'true' : 'false';
    if (bt) bt.setAttribute('aria-pressed', 'false');
  } else {
    preTheaterState = { left: ws.dataset.leftCollapsed === 'true', right: ws.dataset.rightCollapsed === 'true' };
    ws.dataset.viewMode = 'theater';
    if (bt) bt.setAttribute('aria-pressed', 'true');
  }
}

function toggleImmersive() {
  const ws = document.getElementById('workspace');
  const bi = document.getElementById('btn-immersive');
  if (document.fullscreenElement || document.body.dataset.immersive === 'true') {
    if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
    document.body.dataset.immersive = 'false';
    ws.dataset.viewMode = 'normal';
    if (bi) bi.setAttribute('aria-pressed', 'false');
  } else {
    document.body.dataset.immersive = 'true';
    ws.dataset.viewMode = 'immersive';
    if (bi) bi.setAttribute('aria-pressed', 'true');
    if (document.documentElement.requestFullscreen) {
      document.documentElement.requestFullscreen().catch(() => {});
    }
  }
}

document.addEventListener('fullscreenchange', () => {
  if (!document.fullscreenElement && document.body.dataset.immersive === 'true') {
    document.body.dataset.immersive = 'false';
    document.getElementById('workspace').dataset.viewMode = 'normal';
    const bi = document.getElementById('btn-immersive');
    if (bi) bi.setAttribute('aria-pressed', 'false');
  }
});

document.addEventListener('keydown', (ev) => {
  const openDialog = document.querySelector('.modal-backdrop.open');
  if (openDialog) {
    if (ev.key === 'Escape') {
      ev.preventDefault();
      if (openDialog.id === 'vlm-modal') closeVlmModal();
      else if (openDialog.id === 'install-modal') dismissInstallModal();
      return;
    }
    if (ev.key === 'Tab') {
      const focusables = Array.from(openDialog.querySelectorAll('button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'));
      if (focusables.length) {
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (ev.shiftKey && document.activeElement === first) {
          ev.preventDefault();
          last.focus();
        } else if (!ev.shiftKey && document.activeElement === last) {
          ev.preventDefault();
          first.focus();
        }
      }
      return;
    }
  }
  if (ev.key === 'Escape' && document.body.dataset.immersive === 'true') {
    toggleImmersive();
    return;
  }
  if (['INPUT','TEXTAREA','SELECT'].includes((ev.target && ev.target.tagName) || '')) return;
  if (ev.key === 't' || ev.key === 'T') toggleTheater();
  if (ev.key === 'f' || ev.key === 'F') toggleImmersive();
});

function setupResizer(id, side) {
  const el = document.getElementById(id);
  if (!el) return;
  el.addEventListener('dblclick', () => {
    const def = side === 'left' ? 290 : 360;
    document.documentElement.style.setProperty(side === 'left' ? '--left-pane-w' : '--right-pane-w', def + 'px');
    localStorage.setItem(side === 'left' ? 'rvs_left_w' : 'rvs_right_w', String(def));
  });
  el.addEventListener('mousedown', (e) => {
    e.preventDefault();
    document.body.classList.add('is-resizing');
    const onMove = (mv) => {
      const w = side === 'left' ? mv.clientX : (window.innerWidth - mv.clientX);
      const clamped = Math.max(220, Math.min(480, Math.round(w)));
      document.documentElement.style.setProperty(side === 'left' ? '--left-pane-w' : '--right-pane-w', clamped + 'px');
      localStorage.setItem(side === 'left' ? 'rvs_left_w' : 'rvs_right_w', String(clamped));
    };
    const onUp = () => {
      document.body.classList.remove('is-resizing');
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  });
}

// ── Origin-Guarded PWA Install Modal ──
function isCanonicalOrigin() {
  return window.location.protocol === 'https:' && window.location.hostname.toLowerCase() === CANONICAL_HOST;
}
function openInstallModal() {
  if (isCanonicalOrigin()) openModalEl('install-modal');
}
async function dismissInstallModal() {
  closeModalEl('install-modal');
  await api('/api/v1/app/dismiss-install', { method: 'POST', body: '{}' });
}
async function confirmInstallApp() {
  if (deferredPrompt) {
    deferredPrompt.prompt();
    await deferredPrompt.userChoice.catch(() => {});
    deferredPrompt = null;
  }
  await api('/api/v1/app/install', { method: 'POST', body: '{}' });
  closeModalEl('install-modal');
  document.getElementById('btn-install-app').style.display = 'none';
}

const STUDIO_LOCALES = ['en','es','fr','de','ja','ko','zh','ar','pt','hi'];
const STUDIO_I18N = {
  en: { skip_main: 'Skip to live studio stage', studio_title: "Roshi's Visual Sentiment Studio", studio_sub: 'Hybrid MediaPipe 52 FACS + AffectNet-8 ONNX · roshi.sentiment.v1', btn_controls: '◧ Controls', btn_telemetry: '◨ Telemetry', btn_theater: '⛶ Theater', btn_fullscreen: '⤢ Fullscreen', camera_control: 'Camera Control', live_monitor: 'Live Webcam Monitor', tab_sessions: 'Sessions & Search', tab_watch: 'Watch Rules & Alerts', tab_hosting: 'Hosting & Connect AI' },
  es: { skip_main: 'Saltar al escenario del estudio en vivo', studio_title: 'Estudio Visual Sentiment de Roshi', studio_sub: 'MediaPipe 52 FACS + AffectNet-8 ONNX · roshi.sentiment.v1', btn_controls: '◧ Controles', btn_telemetry: '◨ Telemetría', btn_theater: '⛶ Teatro', btn_fullscreen: '⤢ Pantalla completa', camera_control: 'Control de cámara', live_monitor: 'Monitor de cámara en vivo', tab_sessions: 'Sesiones y búsqueda', tab_watch: 'Reglas y alertas', tab_hosting: 'Alojamiento y conectar IA' },
  fr: { skip_main: 'Aller à la scène du studio en direct', studio_title: 'Studio Visual Sentiment de Roshi', studio_sub: 'MediaPipe 52 FACS + AffectNet-8 ONNX · roshi.sentiment.v1', btn_controls: '◧ Contrôles', btn_telemetry: '◨ Télémétrie', btn_theater: '⛶ Théâtre', btn_fullscreen: '⤢ Plein écran', camera_control: 'Contrôle caméra', live_monitor: 'Moniteur webcam en direct', tab_sessions: 'Sessions et recherche', tab_watch: 'Règles et alertes', tab_hosting: 'Hébergement et IA' },
  de: { skip_main: 'Zur Live-Studio-Bühne springen', studio_title: 'Roshis Visual Sentiment Studio', studio_sub: 'MediaPipe 52 FACS + AffectNet-8 ONNX · roshi.sentiment.v1', btn_controls: '◧ Steuerung', btn_telemetry: '◨ Telemetrie', btn_theater: '⛶ Theater', btn_fullscreen: '⤢ Vollbild', camera_control: 'Kamerasteuerung', live_monitor: 'Live-Webcam-Monitor', tab_sessions: 'Sitzungen & Suche', tab_watch: 'Regeln & Alarme', tab_hosting: 'Hosting & KI verbinden' },
  ja: { skip_main: 'ライブスタジオステージへ移動', studio_title: 'Roshi Visual Sentiment スタジオ', studio_sub: 'MediaPipe 52 FACS + AffectNet-8 ONNX · roshi.sentiment.v1', btn_controls: '◧ 操作', btn_telemetry: '◨ テレメトリ', btn_theater: '⛶ シアター', btn_fullscreen: '⤢ 全画面', camera_control: 'カメラ制御', live_monitor: 'ライブWebカメラモニター', tab_sessions: 'セッションと検索', tab_watch: '監視ルールとアラート', tab_hosting: 'ホスティングとAI接続' },
  ko: { skip_main: '라이브 스튜디오 무대로 건너뛰기', studio_title: 'Roshi Visual Sentiment 스튜디오', studio_sub: 'MediaPipe 52 FACS + AffectNet-8 ONNX · roshi.sentiment.v1', btn_controls: '◧ 제어', btn_telemetry: '◨ 원격 측정', btn_theater: '⛶ 극장 모드', btn_fullscreen: '⤢ 전체 화면', camera_control: '카메라 제어', live_monitor: '라이브 웹캠 모니터', tab_sessions: '세션 및 검색', tab_watch: '감시 규칙 및 알림', tab_hosting: '호스팅 및 AI 연결' },
  zh: { skip_main: '跳到实时工作室舞台', studio_title: 'Roshi 视觉情感工作室', studio_sub: 'MediaPipe 52 FACS + AffectNet-8 ONNX · roshi.sentiment.v1', btn_controls: '◧ 控制', btn_telemetry: '◨ 遥测', btn_theater: '⛶ 影院模式', btn_fullscreen: '⤢ 全屏', camera_control: '摄像头控制', live_monitor: '实时摄像头监视器', tab_sessions: '会话与搜索', tab_watch: '监控规则与警报', tab_hosting: '托管与连接 AI' },
  ar: { skip_main: 'تخطي إلى منصة الاستوديو المباشر', studio_title: 'استوديو المشاعر البصرية من Roshi', studio_sub: 'MediaPipe 52 FACS + AffectNet-8 ONNX · roshi.sentiment.v1', btn_controls: '◧ عناصر التحكم', btn_telemetry: '◨ القياس', btn_theater: '⛶ وضع المسرح', btn_fullscreen: '⤢ ملء الشاشة', camera_control: 'التحكم بالكاميرا', live_monitor: 'مراقبة الكاميرا المباشرة', tab_sessions: 'الجلسات والبحث', tab_watch: 'قواعد المراقبة والتنبيهات', tab_hosting: 'الاستضافة وربط الذكاء الاصطناعي' },
  pt: { skip_main: 'Ir para o palco do estúdio ao vivo', studio_title: 'Estúdio Visual Sentiment da Roshi', studio_sub: 'MediaPipe 52 FACS + AffectNet-8 ONNX · roshi.sentiment.v1', btn_controls: '◧ Controles', btn_telemetry: '◨ Telemetria', btn_theater: '⛶ Teatro', btn_fullscreen: '⤢ Tela cheia', camera_control: 'Controle da câmera', live_monitor: 'Monitor de webcam ao vivo', tab_sessions: 'Sessões e busca', tab_watch: 'Regras e alertas', tab_hosting: 'Hospedagem e conectar IA' },
  hi: { skip_main: 'लाइव स्टूडियो मंच पर जाएं', studio_title: 'Roshi विज़ुअल सेंटीमेंट स्टूडियो', studio_sub: 'MediaPipe 52 FACS + AffectNet-8 ONNX · roshi.sentiment.v1', btn_controls: '◧ नियंत्रण', btn_telemetry: '◨ टेलीमेट्री', btn_theater: '⛶ थिएटर', btn_fullscreen: '⤢ पूर्ण स्क्रीन', camera_control: 'कैमरा नियंत्रण', live_monitor: 'लाइव वेबकैम मॉनिटर', tab_sessions: 'सत्र और खोज', tab_watch: 'वॉच नियम और अलर्ट', tab_hosting: 'होस्टिंग और AI कनेक्ट' }
};
function normalizeStudioLocale(tag) {
  if (!tag) return '';
  const raw = String(tag).trim().replace(/_/g, '-');
  if (!raw) return '';
  try {
    if (typeof Intl !== 'undefined' && typeof Intl.Locale === 'function') {
      const base = (new Intl.Locale(raw)).language.toLowerCase();
      if (STUDIO_LOCALES.includes(base)) return base;
    }
  } catch (_) {}
  const sub = raw.split('-')[0].toLowerCase();
  return STUDIO_LOCALES.includes(sub) ? sub : '';
}
function resolveStudioLocale() {
  try {
    const q = normalizeStudioLocale(new URLSearchParams(window.location.search || '').get('lang'));
    if (q) return q;
  } catch (_) {}
  try {
    const saved = normalizeStudioLocale(localStorage.getItem('roshi_locale'));
    if (saved) return saved;
  } catch (_) {}
  const list = [...(Array.isArray(navigator.languages) ? navigator.languages : []), navigator.language].filter(Boolean);
  for (const tag of list) {
    const hit = normalizeStudioLocale(tag);
    if (hit) return hit;
  }
  return 'en';
}
function applyStudioLocale(code, announce) {
  const loc = normalizeStudioLocale(code) || 'en';
  const dict = STUDIO_I18N[loc] || STUDIO_I18N.en;
  document.documentElement.lang = loc;
  document.documentElement.dir = loc === 'ar' ? 'rtl' : 'ltr';
  document.querySelectorAll('[data-i18n]').forEach(el => {
    const k = el.getAttribute('data-i18n');
    if (k && dict[k]) el.textContent = dict[k];
  });
  const sel = document.getElementById('studio-lang-select');
  if (sel) sel.value = loc;
  if (announce) {
    const live = document.getElementById('studio-live-status');
    if (live) live.textContent = 'Language switched to ' + loc;
  }
}

window.addEventListener('beforeinstallprompt', (e) => {
  if (!isCanonicalOrigin()) return;
  e.preventDefault();
  deferredPrompt = e;
  document.getElementById('btn-install-app').style.display = 'inline-block';
});

function connectSSE() {
  if (sseSource) sseSource.close();
  sseSource = new EventSource('/api/v1/stream/events');
  sseSource.addEventListener('sentiment', (ev) => {
    try { renderTelemetry(JSON.parse(ev.data)); } catch (_) {}
  });
  sseSource.addEventListener('watch_event', () => loadWatchRules());
  sseSource.onerror = () => { setTimeout(connectSSE, 2500); };
}

(async function boot() {
  applyStudioLocale(resolveStudioLocale(), false);
  const langSel = document.getElementById('studio-lang-select');
  if (langSel) {
    langSel.addEventListener('change', () => {
      applyStudioLocale(langSel.value, true);
      try { localStorage.setItem('roshi_locale', langSel.value); } catch (_) {}
    });
  }
  initBars();
  applyLayoutFromStorage();
  setupResizer('resizer-left', 'left');
  setupResizer('resizer-right', 'right');
  drawRadar(0, 0.25, 'neutral');
  drawTimeline();
  if ('serviceWorker' in navigator && isCanonicalOrigin()) {
    navigator.serviceWorker.register('/sw.js').catch(() => {});
  }
  await Promise.all([refreshCameras(), loadSessions(), loadWatchRules(), loadHostingAndEco(), refreshVlmStatus()]);
  const st = await api('/api/v1/monitor/status');
  if (st.policy && st.policy.auto_start_camera && !st.policy.require_explicit_camera_start && !st.running) {
    await camAction('start');
  } else {
    renderTelemetry(st);
  }
  if (isCanonicalOrigin()) {
    const appSt = await api('/api/v1/app/status');
    if (!appSt.installed) {
      document.getElementById('btn-install-app').style.display = 'inline-block';
      if (!appSt.dismissed) openInstallModal();
    }
  }
  connectSSE();
})();
</script>
</body>
</html>
"""


def render_studio_html() -> bytes:
    return _STUDIO_HTML.replace("__LAN_PAIR_SCRIPT__", LAN_SHARE_WIDGET_SCRIPT).encode("utf-8")


class VisualSentimentRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    monitor: VisualSentimentMonitor
    server_port: int = DEFAULT_DASHBOARD_PORT

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_bytes(self, status: int, content_type: str, body: bytes, extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(min(length, 2 * 1024 * 1024))
        try:
            obj = json.loads(raw.decode("utf-8"))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

    def _is_loopback(self) -> bool:
        return is_loopback_request(self.client_address[0], self.headers)

    def _check_auth(self) -> bool:
        ok, reason = authorize_request(self.client_address[0], self.headers)
        if not ok:
            self._send_json(401, {"error": reason})
            return False
        return True

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path or "/"
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/api/v1/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "service_id": SERVICE_ID,
                    "service_name": SERVICE_NAME,
                    "version": __version__,
                    "schema_version": SCHEMA_VERSION,
                    "canonical_url": f"{CANONICAL_URL}/",
                    "port": self.server_port,
                    "monitor": self.monitor.get_status(),
                },
            )
            return

        if path == "/manifest.webmanifest":
            self._send_bytes(200, "application/manifest+json", json.dumps(build_web_manifest()).encode("utf-8"))
            return
        if path == "/sw.js":
            self._send_bytes(200, "application/javascript; charset=utf-8", SERVICE_WORKER_JS.encode("utf-8"))
            return
        if path.startswith("/assets/"):
            rel = path[len("/assets/") :].strip("/")
            target = (ASSETS_DIR / rel).resolve()
            if target.is_file() and ASSETS_DIR.resolve() in target.parents:
                mime = _MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
                self._send_bytes(200, mime, target.read_bytes())
                return
            self._send_json(404, {"error": "Asset not found"})
            return

        if not self._check_auth():
            return

        if path in ("/", "/index.html"):
            self._send_bytes(200, "text/html; charset=utf-8", render_studio_html())
            return

        if path == "/api/v1/monitor/status":
            self._send_json(200, self.monitor.get_status())
            return
        if path == "/api/v1/cameras":
            self._send_json(200, {"cameras": list_available_cameras()})
            return
        if path == "/api/v1/sentiment/current":
            self._send_json(200, self.monitor.get_current_sentiment())
            return
        if path == "/api/v1/live/latest":
            st = self.monitor.get_status()
            primary = st.get("latest_primary")
            if primary is None:
                cur = self.monitor.get_current_sentiment()
                primary = cur.get("primary")
            self._send_json(
                200,
                {
                    "status": "ok" if primary else "no_face",
                    "envelope": primary,
                    "primary": primary,
                    "camera_status": st.get("camera_status"),
                },
            )
            return
        if path == "/api/v1/sentiment/history":
            lim = int((qs.get("limit") or ["120"])[0])
            self._send_json(200, {"history": self.monitor.get_live_history(limit=lim)})
            return
        if path == "/api/v1/sessions":
            lim = int((qs.get("limit") or ["40"])[0])
            self._send_json(200, {"sessions": self.monitor.vault.list_sessions(limit=lim)})
            return
        if path == "/api/v1/vault/search":
            q = (qs.get("q") or [""])[0]
            self._send_json(200, {"query": q, "results": self.monitor.vault.search(q)})
            return
        if path == "/api/v1/vault/stats":
            self._send_json(200, self.monitor.vault.get_stats())
            return
        if path == "/api/v1/watch/rules":
            self._send_json(200, {"rules": self.monitor.vault.list_watch_rules()})
            return
        if path == "/api/v1/watch/events":
            lim = int((qs.get("limit") or ["40"])[0])
            self._send_json(200, {"events": self.monitor.vault.list_watch_events(limit=lim)})
            return
        if path == "/api/v1/policy":
            self._send_json(200, load_policy())
            return
        if path == "/api/v1/hosting":
            st = get_hosting_status(port=self.server_port)
            if (qs.get("reveal_token") or ["0"])[0] == "1" and self._is_loopback():
                st["bearer_token"] = load_hosting_config().get("bearer_token", "")
            self._send_json(200, st)
            return
        if path == "/api/v1/ecosystem":
            self._send_json(200, get_ecosystem_status())
            return
        if path == "/api/v1/vlm/status":
            self._send_json(200, get_vlm_management_status())
            return
        if path == "/api/v1/app/status":
            self._send_json(200, get_app_install_status())
            return
        if path == "/api/v1/stream/frame.jpg":
            jpeg = self.monitor.get_latest_preview_jpeg()
            if not jpeg:
                self.send_response(204)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            self._send_bytes(200, "image/jpeg", jpeg)
            return
        if path == "/api/v1/stream/mjpeg":
            self._serve_mjpeg()
            return
        if path == "/api/v1/stream/events":
            self._serve_sse()
            return

        self._send_json(404, {"error": f"Unknown endpoint: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = urllib.parse.urlparse(self.path).path or "/"
        if not self._check_auth():
            return
        body = self._read_json_body()

        # Host-only protection for mutating camera/policy/hosting actions from LAN
        host_only_paths = {
            "/api/v1/monitor/start",
            "/api/v1/monitor/stop",
            "/api/v1/monitor/pause",
            "/api/v1/monitor/resume",
            "/api/v1/monitor/snapshot",
            "/api/v1/policy",
            "/api/v1/hosting",
            "/api/v1/vlm/install",
            "/api/v1/vlm/start",
            "/api/v1/vlm/stop",
            "/api/v1/app/open",
            "/api/v1/app/install",
            "/api/v1/app/dismiss-install",
        }
        if path in host_only_paths and not self._is_loopback():
            self._send_json(403, {"error": "This action is restricted to the host computer (loopback only)."})
            return

        try:
            if path == "/api/v1/monitor/start":
                self._send_json(200, self.monitor.start(camera_index=body.get("camera_index"), preview_mode=body.get("preview_mode")))
                return
            if path == "/api/v1/monitor/stop":
                self._send_json(200, self.monitor.stop(end_active_session=bool(body.get("end_session", False))))
                return
            if path == "/api/v1/monitor/pause":
                self._send_json(200, self.monitor.pause())
                return
            if path == "/api/v1/monitor/resume":
                self._send_json(200, self.monitor.resume())
                return
            if path == "/api/v1/monitor/preview-mode":
                self._send_json(200, self.monitor.set_preview_mode(str(body.get("mode", "overlay"))))
                return
            if path == "/api/v1/monitor/snapshot":
                self._send_json(200, self.monitor.capture_snapshot(mode=body.get("mode"), label=str(body.get("label", "studio"))))
                return
            if path == "/api/v1/sentiment/sample":
                self._send_json(
                    200,
                    self.monitor.sample_expression(
                        duration_seconds=float(body.get("duration_seconds", 3.0)),
                        camera_index=body.get("camera_index"),
                    ),
                )
                return
            if path == "/api/v1/sentiment/nuance":
                self._send_json(
                    200,
                    self.monitor.analyze_nuance_vlm(
                        prompt=str(body.get("prompt", "")),
                        camera_index=body.get("camera_index"),
                    ),
                )
                return
            if path == "/api/v1/vlm/install":
                self._send_json(
                    200,
                    start_vlm_install_job(
                        source_uri=str(body.get("source_uri", "")),
                        display_name=str(body.get("display_name", "")),
                        auto_start=bool(body.get("auto_start", True)),
                    ),
                )
                return
            if path == "/api/v1/vlm/start":
                self._send_json(200, start_local_vlm(str(body.get("model_id_or_name", ""))))
                return
            if path == "/api/v1/vlm/stop":
                self._send_json(200, stop_local_vlm(str(body.get("instance_id", ""))))
                return
            if path == "/api/v1/media/analyze":
                p = Path(str(body.get("path", ""))).expanduser().resolve()
                ext = p.suffix.lower()
                is_img = ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
                save_sess = bool(body.get("save_session", True))
                sess = (
                    self.monitor.vault.create_session(name=f"Media: {p.name}", source="image" if is_img else "video", source_path=str(p))
                    if save_sess
                    else None
                )
                sid = sess["session_id"] if sess else ""
                if is_img:
                    res = self.monitor.engine.analyze_image_file(p, session_id=sid)
                    if sid:
                        for env in res.get("faces", []):
                            self.monitor.vault.record_sample(env)
                        self.monitor.vault.end_session(sid)
                else:
                    res = self.monitor.engine.analyze_video_file(
                        p,
                        sample_fps=float(body.get("sample_fps", 2.0)),
                        max_seconds=float(body.get("max_seconds", 600.0)),
                        session_id=sid,
                    )
                    if sid:
                        for env in res.get("timeline", []):
                            self.monitor.vault.record_sample(env)
                        self.monitor.vault.end_session(sid)
                if sid:
                    res["session_id"] = sid
                self._send_json(200, res)
                return
            if path == "/api/v1/sessions/start":
                sess = self.monitor.start_named_session(
                    name=str(body.get("name", "")),
                    tags=body.get("tags") or [],
                    notes=str(body.get("notes", "")),
                )
                self._send_json(200, {"status": "started", "session": sess})
                return
            if path == "/api/v1/sessions/stop":
                sess = self.monitor.stop_named_session()
                self._send_json(200, {"status": "stopped", "session": sess})
                return
            if path == "/api/v1/sessions/export":
                res = self.monitor.vault.export_session(str(body.get("session_id", "")), fmt=str(body.get("format", "json")))
                self._send_json(200, res)
                return
            if path == "/api/v1/watch/rules":
                rule = self.monitor.vault.upsert_watch_rule(
                    name=str(body.get("name", "")),
                    metric=str(body.get("metric", "emotion")),
                    target=str(body.get("target", "happy")),
                    operator=str(body.get("operator", ">=")),
                    threshold=float(body.get("threshold", 0.65)),
                    min_duration_seconds=float(body.get("min_duration_seconds", 3.0)),
                    cooldown_seconds=float(body.get("cooldown_seconds", 60.0)),
                    actions=body.get("actions") or ["agent_board"],
                    speech_message=str(body.get("speech_message", "")),
                )
                self._send_json(200, {"status": "ok", "rule": rule})
                return
            if path == "/api/v1/watch/rules/toggle":
                rule = self.monitor.vault.toggle_watch_rule(str(body.get("rule_id", "")), bool(body.get("enabled", True)))
                self._send_json(200, {"status": "ok", "rule": rule})
                return
            if path == "/api/v1/watch/rules/delete":
                ok = self.monitor.vault.delete_watch_rule(str(body.get("rule_id", "")))
                self._send_json(200, {"status": "deleted" if ok else "not_found"})
                return
            if path == "/api/v1/policy":
                pol = save_policy(body)
                self._send_json(200, pol)
                return
            if path == "/api/v1/hosting":
                act = str(body.get("action", "status")).strip().lower()
                if act == "enable_intranet":
                    self._send_json(200, enable_intranet(port=self.server_port))
                elif act == "disable_intranet":
                    self._send_json(200, disable_intranet(port=self.server_port))
                elif act == "rotate_token":
                    self._send_json(200, rotate_token(port=self.server_port))
                else:
                    self._send_json(200, get_hosting_status(port=self.server_port))
                return
            if path == "/api/v1/app/open":
                self._send_json(200, open_dashboard_window(port=self.server_port))
                return
            if path == "/api/v1/app/install":
                self._send_json(200, mark_app_install_state(installed=True))
                return
            if path == "/api/v1/app/dismiss-install":
                self._send_json(200, mark_app_install_state(dismissed=True))
                return
            self._send_json(404, {"error": f"Unknown endpoint: {path}"})
        except PolicyLockedError as exc:
            self._send_json(403, {"error": str(exc)})
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})

    def _serve_mjpeg(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            while True:
                jpeg = self.monitor.get_latest_preview_jpeg()
                if jpeg:
                    hdr = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                    )
                    self.wfile.write(hdr + jpeg + b"\r\n")
                    self.wfile.flush()
                time.sleep(0.09)
        except Exception:
            return

    def _serve_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        q = self.monitor.subscribe_sse()
        try:
            init_payload = self.monitor.get_status()
            self.wfile.write(f"event: sentiment\ndata: {json.dumps(init_payload)}\n\n".encode("utf-8"))
            self.wfile.flush()
            while True:
                try:
                    msg = q.get(timeout=15.0)
                    ev_name = msg.get("event", "sentiment")
                    data_str = json.dumps(msg.get("data") or {})
                    self.wfile.write(f"event: {ev_name}\ndata: {data_str}\n\n".encode("utf-8"))
                    self.wfile.flush()
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
        except Exception:
            return
        finally:
            self.monitor.unsubscribe_sse(q)


def create_dashboard_server(
    *,
    port: int = DEFAULT_DASHBOARD_PORT,
    monitor: VisualSentimentMonitor | None = None,
) -> tuple[ThreadingHTTPServer, int]:
    mon = monitor or get_monitor()
    cfg = load_hosting_config()
    bind_host = "0.0.0.0" if cfg.get("mode") == "intranet" else "127.0.0.1"

    class _BoundHandler(VisualSentimentRequestHandler):
        pass

    _BoundHandler.monitor = mon
    _BoundHandler.server_port = int(port)

    def _lan_state(_handler: Any) -> dict[str, Any]:
        c = load_hosting_config()
        return {
            "intranet_enabled": c.get("mode") == "intranet",
            "require_auth": bool(c.get("require_auth", True)),
            "bearer_token": str(c.get("bearer_token") or ""),
            "port": _BoundHandler.server_port,
        }

    wrapped = wrap_handler_with_lan_share(
        _BoundHandler,
        service_name=SERVICE_NAME,
        local_hostname=CANONICAL_HOSTNAME,
        get_state_fn=_lan_state,
    )

    srv, actual_port, _fell_back = bind_http_server_with_fallback(
        ThreadingHTTPServer,
        bind_host,
        int(port),
        wrapped,
    )
    _BoundHandler.server_port = actual_port
    return srv, actual_port


def run_dashboard_daemon(*, port: int = DEFAULT_DASHBOARD_PORT) -> None:
    apply_current_process_identity(SERVICE_ID, SERVICE_NAME)
    srv, actual_port = create_dashboard_server(port=port)
    cfg = load_hosting_config()
    expected_exposure = "intranet" if cfg.get("mode") == "intranet" else "local_only"
    threading.Thread(
        target=register_with_server_manager,
        kwargs={"port": actual_port, "expected_exposure": expected_exposure},
        daemon=True,
    ).start()
    try:
        srv.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        get_monitor().stop()
        srv.server_close()
