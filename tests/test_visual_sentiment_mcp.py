"""Comprehensive unit tests for Roshi's Visual Sentiment MCP (zero webcam required in CI)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from visual_sentiment_mcp import CANONICAL_EMOTIONS, SCHEMA_VERSION, SERVICE_ID
from visual_sentiment_mcp.hosting import authorize_request, disable_intranet, enable_intranet, get_hosting_status, rotate_token
from visual_sentiment_mcp.policy import PolicyLockedError, load_policy, save_policy
from visual_sentiment_mcp.schema import (
    ExponentialAffectSmoother,
    blendshapes_to_emotions,
    build_sentiment_envelope,
    compute_polarity,
    fuse_affect_predictions,
    normalize_emotion_scores,
)
from visual_sentiment_mcp.vault import SentimentVault
from visual_sentiment_mcp.vision_engine import HybridVisionEngine, _BlinkTracker, _FaceTracker


def test_canonical_schema_envelope_and_normalization():
    scores = normalize_emotion_scores({"happy": 3.0, "neutral": 1.0})
    assert set(scores.keys()) == set(CANONICAL_EMOTIONS)
    assert abs(sum(scores.values()) - 1.0) < 1e-3
    assert scores["happy"] == pytest.approx(0.75, abs=1e-3)

    affect = fuse_affect_predictions(
        onnx_emotions=scores,
        onnx_valence=0.8,
        onnx_arousal=0.4,
        blendshapes={"mouthSmileLeft": 0.85, "mouthSmileRight": 0.82, "cheekSquintLeft": 0.5, "cheekSquintRight": 0.5},
        head_pose={"yaw": 2.0, "pitch": -3.0, "roll": 0.5},
        blink_rate_bpm=14.0,
        gaze_on_screen=True,
    )
    assert affect["dominant_emotion"] == "happy"
    assert affect["sentiment_polarity"] == "positive"
    assert -1.0 <= affect["valence"] <= 1.0
    assert 0.0 <= affect["arousal"] <= 1.0
    assert 0.0 <= affect["dominance"] <= 1.0
    assert affect["derived_states"]["engaged"] > 0.5

    env = build_sentiment_envelope(affect=affect, session_id="vsess_test", start_ms=0, end_ms=500)
    assert env["schema_version"] == SCHEMA_VERSION
    assert env["modality"] == "visual"
    assert env["source"] == SERVICE_ID
    assert env["start_ms"] == 0
    assert env["end_ms"] == 500
    assert env["affect"]["dominant_emotion"] == "happy"


def test_blendshapes_to_emotions_discriminates_expressions():
    happy = blendshapes_to_emotions({"mouthSmileLeft": 0.9, "mouthSmileRight": 0.9, "cheekSquintLeft": 0.6, "cheekSquintRight": 0.6})
    assert max(happy, key=happy.get) == "happy"

    surprised = blendshapes_to_emotions({"eyeWideLeft": 0.9, "eyeWideRight": 0.9, "jawOpen": 0.85, "browOuterUpLeft": 0.8, "browOuterUpRight": 0.8})
    assert max(surprised, key=surprised.get) == "surprise"

    angry = blendshapes_to_emotions({"browDownLeft": 0.9, "browDownRight": 0.9, "mouthPressLeft": 0.7, "mouthPressRight": 0.7, "eyeSquintLeft": 0.5})
    assert max(angry, key=angry.get) == "angry"

    assert compute_polarity(0.0, {"happy": 0.35, "sad": 0.35, "neutral": 0.3}) == "mixed"


def test_exponential_smoother_and_trackers():
    sm = ExponentialAffectSmoother(alpha=0.5, hysteresis_margin=0.05)
    a1 = fuse_affect_predictions(onnx_emotions={"happy": 0.9, "neutral": 0.1})
    a2 = fuse_affect_predictions(onnx_emotions={"neutral": 0.55, "happy": 0.45})
    s1 = sm.smooth("face-1", a1)
    s2 = sm.smooth("face-1", a2)
    assert s1["dominant_emotion"] == "happy"
    assert s2["dominant_emotion"] == "happy"  # hysteresis holds against tiny flip

    bt = _BlinkTracker()
    assert bt.update("face-1", {"eyeBlinkLeft": 0.8, "eyeBlinkRight": 0.8}, now_ts=10.0) == 1.0
    assert bt.update("face-1", {"eyeBlinkLeft": 0.1, "eyeBlinkRight": 0.1}, now_ts=10.5) == 1.0
    assert bt.update("face-1", {"eyeBlinkLeft": 0.85, "eyeBlinkRight": 0.85}, now_ts=12.0) == 2.0

    ft = _FaceTracker()
    ids1 = ft.assign([(0.2, 0.2, 0.3, 0.3)], now=1.0)
    ids2 = ft.assign([(0.21, 0.21, 0.3, 0.3)], now=1.2)
    assert ids1 == ["face-1"]
    assert ids2 == ["face-1"]


def test_vault_sessions_samples_watch_rules_fts_and_exports(tmp_path: Path):
    vault = SentimentVault(vault_dir=tmp_path / "vault")
    rules = vault.list_watch_rules()
    assert len(rules) >= 3

    sess = vault.create_session(name="Sprint Demo Review", source="webcam", tags=["demo", "ux"], notes="Checking engagement cues")
    sid = sess["session_id"]

    aff = fuse_affect_predictions(onnx_emotions={"happy": 0.8, "neutral": 0.2})
    env = build_sentiment_envelope(affect=aff, session_id=sid)
    row_id = vault.record_sample(env)
    assert row_id > 0

    ended = vault.end_session(sid)
    assert ended is not None
    assert ended["status"] == "completed"
    assert ended["sample_count"] == 1
    assert ended["dominant_emotion"] == "happy"

    hits = vault.search("Sprint Demo")
    assert any(h["entity_id"] == sid for h in hits)

    for fmt in ("json", "csv", "md"):
        exp = vault.export_session(sid, fmt=fmt, exports_dir=tmp_path / "exports")
        assert exp["status"] == "exported"
        assert Path(exp["path"]).is_file()
        assert len(exp["sha256"]) == 64

    custom = vault.upsert_watch_rule(name="Joy Spike", metric="emotion", target="happy", threshold=0.7)
    assert custom["enabled"] is True
    toggled = vault.toggle_watch_rule(custom["rule_id"], False)
    assert toggled is not None and toggled["enabled"] is False
    assert vault.delete_watch_rule(custom["rule_id"]) is True


def test_policy_defaults_and_cli_lock(tmp_path: Path):
    state = tmp_path / "state"
    pol = load_policy(state)
    assert pol["auto_start_camera"] is True
    assert pol["save_raw_frames"] is False

    updated = save_policy({"fps_cap": 15.0, "default_preview_mode": "mesh_only"}, state_dir=state)
    assert updated["fps_cap"] == 15.0
    assert updated["default_preview_mode"] == "mesh_only"

    save_policy({"locked": True}, state_dir=state, bypass_lock=True)
    with pytest.raises(PolicyLockedError):
        save_policy({"save_raw_frames": True}, state_dir=state)

    save_policy({"locked": False}, state_dir=state, bypass_lock=True)
    unlocked = save_policy({"fps_cap": 8.0}, state_dir=state)
    assert unlocked["fps_cap"] == 8.0


def test_hosting_local_only_and_intranet_auth(tmp_path: Path):
    state = tmp_path / "state"
    st = get_hosting_status(state_dir=state)
    assert st["mode"] == "local_only"

    ok, why = authorize_request("127.0.0.1", {}, state_dir=state)
    assert ok and why == "loopback"
    ok_lan, _ = authorize_request("192.168.1.44", {}, state_dir=state)
    assert not ok_lan

    lan = enable_intranet(state_dir=state)
    assert lan["mode"] == "intranet"
    assert lan["token_configured"] is True
    raw_cfg = json.loads((state / "hosting.json").read_text(encoding="utf-8"))
    tok = raw_cfg["bearer_token"]

    ok_lan2, why2 = authorize_request("192.168.1.44", {"Authorization": f"Bearer {tok}"}, state_dir=state)
    assert ok_lan2 and why2 == "bearer"

    rotate_token(state_dir=state)
    ok_old, _ = authorize_request("192.168.1.44", {"Authorization": f"Bearer {tok}"}, state_dir=state)
    assert not ok_old

    off = disable_intranet(state_dir=state)
    assert off["mode"] == "local_only"


def test_preview_renderer_all_modes(tmp_path: Path):
    eng = HybridVisionEngine(models_dir=tmp_path / "models", auto_download=False)
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    fake_faces = [
        {
            "subject_id": "face-1",
            "subject_label": "Demo",
            "box_px": (80, 40, 220, 200),
            "landmarks": [],
            "dominant_emotion": "happy",
            "confidence": 0.91,
            "valence": 0.72,
            "arousal": 0.61,
            "head_pose": {"yaw": 0.0, "pitch": 0.0, "roll": 0.0},
        }
    ]
    for mode in ("overlay", "mesh_only", "privacy_blur", "raw"):
        jpg = eng.render_preview_jpeg(blank, fake_faces, mode=mode)
        assert jpg.startswith(b"\xff\xd8")


def test_dashboard_http_api_and_js_syntax(tmp_path: Path):
    import threading
    import urllib.request

    from visual_sentiment_mcp.dashboard import create_dashboard_server, render_studio_html
    from visual_sentiment_mcp.monitor import VisualSentimentMonitor

    html = render_studio_html().decode("utf-8")
    assert "Roshi's Visual Sentiment Studio" in html
    assert "roshi.visual-sentiment.local" in html

    vault = SentimentVault(vault_dir=tmp_path / "vault")
    eng = HybridVisionEngine(models_dir=tmp_path / "models", auto_download=False)
    mon = VisualSentimentMonitor(vault=vault, engine=eng, state_dir=tmp_path / "state", snapshots_dir=tmp_path / "snaps")
    srv, actual_port = create_dashboard_server(port=0, monitor=mon)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{actual_port}"
        with urllib.request.urlopen(f"{base}/api/v1/health", timeout=3.0) as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["status"] == "ok"
        assert health["service_id"] == SERVICE_ID

        with urllib.request.urlopen(f"{base}/manifest.webmanifest", timeout=3.0) as r:
            man = json.loads(r.read().decode("utf-8"))
        assert man["display"] == "standalone"

        with urllib.request.urlopen(f"{base}/api/v1/watch/rules", timeout=3.0) as r:
            wr = json.loads(r.read().decode("utf-8"))
        assert len(wr["rules"]) >= 3

        with urllib.request.urlopen(f"{base}/api/v1/stream/frame.jpg", timeout=3.0) as r:
            assert r.status in (200, 204)

        with urllib.request.urlopen(f"{base}/api/v1/vlm/status", timeout=5.0) as r:
            vs = json.loads(r.read().decode("utf-8"))
        assert "availability" in vs
        assert "recommended_vlms" in vs
    finally:
        srv.shutdown()
        srv.server_close()

