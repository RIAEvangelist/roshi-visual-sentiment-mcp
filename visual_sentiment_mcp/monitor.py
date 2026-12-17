"""Live Webcam Monitoring Loop, Watch-Rule Engine, Opt-In Snapshots, and SSE Broadcaster.

Key Design:
  - **Auto-start as needed (Roshi A3 Policy)**: Calling `get_current_sentiment`, `sample_expression`,
    or opening the live Studio automatically activates the webcam when `auto_start_camera=True`
    (unless `require_explicit_camera_start=True` is set in policy for restricted environments).
  - **Clean idle auto-release**: If no Studio preview or active session is running and the camera
    has been idle longer than `idle_release_seconds`, the capture handle is cleanly released so
    the webcam LED turns off automatically.
  - **Zero raw frame persistence by default**: Frames remain ephemeral in RAM unless `save_raw_frames`
    is enabled or the user/tool explicitly captures a snapshot.
  - **Watch Rules + Sibling Integration**: Evaluates sustained duration + per-rule cooldowns,
    publishes `sentiment.visual.{update,shift,alert}` to `roshi-agent-board-mcp`, and optionally
    triggers gentle spoken alerts via `roshi-speech-mcp`.
"""

from __future__ import annotations

import datetime as dt
import queue
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

from . import CANONICAL_EMOTIONS
from .config import ensure_private_dir, get_default_snapshots_dir
from .models import analyze_jpeg_with_local_vlm
from .policy import load_policy
from .roshi_ecosystem import notify_speech, publish_agent_board_event
from .schema import clamp, utc_now_iso
from .vault import SentimentVault
from .vision_engine import HybridVisionEngine, list_available_cameras


def _eval_op(observed: float, op: str, threshold: float) -> bool:
    if op == ">=":
        return observed >= threshold
    if op == ">":
        return observed > threshold
    if op == "<=":
        return observed <= threshold
    if op == "<":
        return observed < threshold
    return False


def _extract_rule_metric(envelope: dict[str, Any], metric: str, target: str) -> float | None:
    aff = envelope.get("affect") or {}
    m = (metric or "emotion").strip().lower()
    t = (target or "").strip().lower()
    if m == "emotion":
        emos = aff.get("emotions") or {}
        if t in emos:
            return float(emos[t])
        return None
    if m == "derived":
        der = aff.get("derived_states") or {}
        if t in der:
            return float(der[t])
        return None
    if m == "valence":
        return float(aff.get("valence", 0.0))
    if m == "arousal":
        return float(aff.get("arousal", 0.0))
    if m == "dominance":
        return float(aff.get("dominance", 0.5))
    return None


class VisualSentimentMonitor:
    """Singleton-friendly live monitoring coordinator for webcam + vault + watch rules + SSE."""

    def __init__(
        self,
        *,
        vault: SentimentVault | None = None,
        engine: HybridVisionEngine | None = None,
        state_dir: Path | None = None,
        snapshots_dir: Path | None = None,
    ) -> None:
        self.state_dir = state_dir
        self.snapshots_dir = snapshots_dir or get_default_snapshots_dir()
        self.vault = vault or SentimentVault()
        pol = load_policy(state_dir)
        self.engine = engine or HybridVisionEngine(
            max_faces=int(pol.get("max_faces", 4)),
            resource_profile=str(pol.get("resource_profile", "balanced")),
        )

        self._lock = threading.RLock()
        self._running = False
        self._paused = False
        self._camera_index = int(pol.get("preferred_camera_index", 0))
        self._preview_mode = str(pol.get("default_preview_mode", "overlay"))
        self._active_session_id: str = ""
        self._subject_labels: dict[str, str] = {}
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()

        self._last_touch_mono: float = 0.0
        self._last_frame_bgr: Any = None
        self._last_preview_jpeg: bytes = b""
        self._last_analysis: dict[str, Any] | None = None
        self._last_error: str = ""
        self._camera_status: str = "idle"  # idle | active | paused | permission_required | unavailable
        self._frames_processed: int = 0
        self._recent_history: deque[dict[str, Any]] = deque(maxlen=240)
        self._last_dominant_by_subject: dict[str, str] = {}

        # Watch rule state trackers
        self._rule_active_since: dict[str, float] = {}
        self._rule_last_fired: dict[str, float] = {}

        # SSE subscribers
        self._sse_lock = threading.Lock()
        self._sse_queues: set[queue.Queue[dict[str, Any]]] = set()

    # ── Lifecycle & Camera Control ────────────────────────────────────────────

    def touch(self) -> None:
        self._last_touch_mono = time.monotonic()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            pol = load_policy(self.state_dir)
            return {
                "running": self._running,
                "paused": self._paused,
                "camera_status": self._camera_status,
                "camera_index": self._camera_index,
                "preview_mode": self._preview_mode,
                "active_session_id": self._active_session_id,
                "frames_processed": self._frames_processed,
                "last_error": self._last_error,
                "has_latest": self._last_analysis is not None,
                "latest_primary": (self._last_analysis or {}).get("primary"),
                "latest_face_count": (self._last_analysis or {}).get("face_count", 0),
                "latest_inference_ms": (self._last_analysis or {}).get("inference_ms", 0.0),
                "history_len": len(self._recent_history),
                "policy": pol,
            }

    def start(
        self,
        *,
        camera_index: int | None = None,
        session_name: str = "",
        session_tags: list[str] | None = None,
        preview_mode: str | None = None,
        start_session: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            pol = load_policy(self.state_dir)
            if camera_index is not None:
                self._camera_index = max(0, int(camera_index))
            else:
                self._camera_index = int(pol.get("preferred_camera_index", self._camera_index))
            if preview_mode and preview_mode in ("overlay", "mesh_only", "privacy_blur", "raw"):
                self._preview_mode = preview_mode
            self._paused = False
            self._last_error = ""
            self.touch()

            if start_session and not self._active_session_id:
                sess = self.vault.create_session(name=session_name, source="webcam", tags=session_tags or [])
                self._active_session_id = sess["session_id"]

            if self._running and self._thread and self._thread.is_alive():
                return self.get_status()

            self._stop_evt.clear()
            self._running = True
            self._camera_status = "starting"
            self._thread = threading.Thread(target=self._capture_loop, name="roshi-visual-sentiment-cam", daemon=True)
            self._thread.start()
            return self.get_status()

    def stop(self, *, end_active_session: bool = False) -> dict[str, Any]:
        t: threading.Thread | None = None
        with self._lock:
            self._running = False
            self._paused = False
            self._stop_evt.set()
            t = self._thread
            if end_active_session and self._active_session_id:
                self.vault.end_session(self._active_session_id)
                self._active_session_id = ""
        if t and t.is_alive():
            t.join(timeout=3.5)
        with self._lock:
            self._camera_status = "idle"
            self._last_frame_bgr = None
            return self.get_status()

    def pause(self) -> dict[str, Any]:
        with self._lock:
            self._paused = True
            if self._running:
                self._camera_status = "paused"
            return self.get_status()

    def resume(self) -> dict[str, Any]:
        with self._lock:
            self._paused = False
            self.touch()
            if self._running:
                self._camera_status = "active"
            return self.get_status()

    def set_preview_mode(self, mode: str) -> dict[str, Any]:
        clean = (mode or "overlay").strip().lower()
        if clean not in ("overlay", "mesh_only", "privacy_blur", "raw"):
            raise ValueError(f"Unsupported preview mode: {mode}")
        with self._lock:
            self._preview_mode = clean
            if self._last_frame_bgr is not None and self._last_analysis is not None:
                self._last_preview_jpeg = self.engine.render_preview_jpeg(
                    self._last_frame_bgr,
                    self._last_analysis.get("render_faces") or [],
                    mode=clean,
                )
            return self.get_status()

    def set_subject_label(self, subject_id: str, label: str) -> dict[str, str]:
        with self._lock:
            clean_id = (subject_id or "face-1").strip()
            clean_lbl = (label or "").strip()
            if clean_lbl:
                self._subject_labels[clean_id] = clean_lbl
            else:
                self._subject_labels.pop(clean_id, None)
            return dict(self._subject_labels)

    def start_named_session(self, name: str = "", tags: list[str] | None = None, notes: str = "") -> dict[str, Any]:
        with self._lock:
            if self._active_session_id:
                self.vault.end_session(self._active_session_id)
            sess = self.vault.create_session(name=name, source="webcam", tags=tags or [], notes=notes)
            self._active_session_id = sess["session_id"]
            if not self._running:
                pol = load_policy(self.state_dir)
                if pol.get("auto_start_camera", True) and not pol.get("require_explicit_camera_start", False):
                    self.start(start_session=False)
            return sess

    def stop_named_session(self) -> dict[str, Any] | None:
        with self._lock:
            if not self._active_session_id:
                return None
            sid = self._active_session_id
            self._active_session_id = ""
        return self.vault.end_session(sid)

    def ensure_camera_ready_for_request(self, *, camera_index: int | None = None, wait_seconds: float = 5.0) -> dict[str, Any]:
        """Auto-start camera when permitted by policy, or return an explicit permission/status notice."""
        self.touch()
        pol = load_policy(self.state_dir)
        if not self._running:
            if pol.get("require_explicit_camera_start", False) or not pol.get("auto_start_camera", True):
                return {
                    "ready": False,
                    "status": "explicit_permission_required",
                    "message": (
                        "Camera auto-start is disabled by privacy policy (`require_explicit_camera_start=True`). "
                        "Call `manage_monitoring(action='start')` or enable camera start in the Studio Dashboard."
                    ),
                }
            self.start(camera_index=camera_index)
        elif self._paused:
            self.resume()

        deadline = time.monotonic() + max(0.5, float(wait_seconds))
        while time.monotonic() < deadline:
            with self._lock:
                if self._camera_status in ("permission_required", "unavailable"):
                    return {
                        "ready": False,
                        "status": self._camera_status,
                        "error": self._last_error,
                    }
                if self._last_analysis is not None:
                    return {"ready": True, "status": "active"}
            time.sleep(0.08)

        with self._lock:
            return {
                "ready": self._last_analysis is not None,
                "status": self._camera_status,
                "error": self._last_error or "Camera initialized but no frame has been processed yet.",
            }

    # ── On-Demand Sampling & VLM Nuance ───────────────────────────────────────

    def get_current_sentiment(self, *, camera_index: int | None = None) -> dict[str, Any]:
        chk = self.ensure_camera_ready_for_request(camera_index=camera_index, wait_seconds=5.5)
        if not chk.get("ready"):
            return chk
        with self._lock:
            ana = dict(self._last_analysis or {})
            ana.pop("render_faces", None)
            return {
                "status": "ok",
                "camera_index": self._camera_index,
                "active_session_id": self._active_session_id,
                **ana,
            }

    def sample_expression(
        self,
        *,
        duration_seconds: float = 3.0,
        camera_index: int | None = None,
    ) -> dict[str, Any]:
        """Sample live expressions across a short time window and aggregate trajectory + shifts."""
        chk = self.ensure_camera_ready_for_request(camera_index=camera_index, wait_seconds=5.5)
        if not chk.get("ready"):
            return chk
        dur = clamp(float(duration_seconds or 3.0), 0.5, 30.0)
        end_at = time.monotonic() + dur
        collected: list[dict[str, Any]] = []
        last_ts = ""

        while time.monotonic() < end_at:
            self.touch()
            with self._lock:
                ana = self._last_analysis
                if ana and ana.get("timestamp_utc") != last_ts:
                    last_ts = str(ana["timestamp_utc"])
                    if ana.get("primary"):
                        collected.append(ana["primary"])
            time.sleep(0.12)

        if not collected:
            return {
                "status": "no_face_detected",
                "duration_seconds": dur,
                "samples_collected": 0,
                "message": "Camera was active, but no face was detected during the sampling window.",
            }

        emo_means = {
            e: round(sum(float(s["affect"]["emotions"].get(e, 0.0)) for s in collected) / len(collected), 4)
            for e in CANONICAL_EMOTIONS
        }
        dom = max(CANONICAL_EMOTIONS, key=lambda e: emo_means[e])
        vals = [float(s["affect"]["valence"]) for s in collected]
        aros = [float(s["affect"]["arousal"]) for s in collected]
        doms = [float(s["affect"]["dominance"]) for s in collected]
        derived_keys = list((collected[-1]["affect"].get("derived_states") or {}).keys())
        derived_means = {
            k: round(sum(float((s["affect"].get("derived_states") or {}).get(k, 0.0)) for s in collected) / len(collected), 4)
            for k in derived_keys
        }
        shifts: list[str] = []
        for s in collected:
            de = s["affect"]["dominant_emotion"]
            if not shifts or shifts[-1] != de:
                shifts.append(de)

        return {
            "status": "ok",
            "duration_seconds": dur,
            "samples_collected": len(collected),
            "dominant_emotion": dom,
            "confidence": emo_means[dom],
            "mean_emotions": emo_means,
            "mean_valence": round(sum(vals) / len(vals), 4),
            "mean_arousal": round(sum(aros) / len(aros), 4),
            "mean_dominance": round(sum(doms) / len(doms), 4),
            "valence_delta": round(vals[-1] - vals[0], 4),
            "emotion_sequence": shifts,
            "derived_means": derived_means,
            "latest_envelope": collected[-1],
        }

    def analyze_nuance_vlm(self, *, prompt: str = "", camera_index: int | None = None) -> dict[str, Any]:
        """Run optional on-demand local VLM nuance check via Roshi Model Manager on live frame."""
        pol = load_policy(self.state_dir)
        if not pol.get("vlm_nuance_enabled", True):
            return {"status": "disabled_by_policy", "message": "VLM nuance pass is disabled in privacy policy."}
        chk = self.ensure_camera_ready_for_request(camera_index=camera_index, wait_seconds=5.5)
        if not chk.get("ready"):
            return chk
        import cv2  # type: ignore[import-not-found]

        with self._lock:
            frame = self._last_frame_bgr.copy() if self._last_frame_bgr is not None else None
            prior = ((self._last_analysis or {}).get("primary") or {}).get("affect")
        if frame is None:
            return {"status": "no_frame", "message": "No webcam frame currently available."}
        ok, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return {"status": "encode_error", "message": "Failed to encode webcam frame."}
        vlm = analyze_jpeg_with_local_vlm(bytes(enc), prompt=prompt, prior_affect=prior)
        return {
            "status": vlm.get("status", "ok"),
            "baseline_affect": prior,
            "vlm": vlm,
        }

    def capture_snapshot(self, *, mode: str | None = None, label: str = "") -> dict[str, Any]:
        pol = load_policy(self.state_dir)
        if not pol.get("allow_opt_in_snapshots", True):
            return {"status": "disabled_by_policy", "message": "Opt-in snapshots are disabled by privacy policy."}
        chk = self.ensure_camera_ready_for_request(wait_seconds=4.5)
        if not chk.get("ready"):
            return chk
        with self._lock:
            if self._last_frame_bgr is None or self._last_analysis is None:
                return {"status": "no_frame", "message": "No active frame to snapshot."}
            use_mode = mode or self._preview_mode
            jpeg = self.engine.render_preview_jpeg(
                self._last_frame_bgr,
                self._last_analysis.get("render_faces") or [],
                mode=use_mode,
                quality=88,
            )
            primary = self._last_analysis.get("primary")
        out_dir = ensure_private_dir(self.snapshots_dir)
        ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
        slug = "".join(c for c in (label or "snap") if c.isalnum() or c in ("-", "_"))[:24] or "snap"
        path = out_dir / f"{ts}_{slug}_{uuid.uuid4().hex[:6]}.jpg"
        path.write_bytes(jpeg)
        if primary:
            self.vault.record_sample(primary, snapshot_path=str(path))
        return {
            "status": "saved",
            "path": str(path),
            "mode": use_mode,
            "size_bytes": len(jpeg),
            "primary": primary,
        }

    def get_latest_preview_jpeg(self) -> bytes:
        self.touch()
        with self._lock:
            return self._last_preview_jpeg

    def get_live_history(self, limit: int = 120) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._recent_history)
        return items[-int(max(1, min(240, limit))):]

    # ── SSE Pub/Sub ───────────────────────────────────────────────────────────

    def subscribe_sse(self) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=32)
        with self._sse_lock:
            self._sse_queues.add(q)
        return q

    def unsubscribe_sse(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._sse_lock:
            self._sse_queues.discard(q)

    def _broadcast_sse(self, event_type: str, payload: dict[str, Any]) -> None:
        msg = {"event": event_type, "data": payload}
        with self._sse_lock:
            dead: list[queue.Queue[dict[str, Any]]] = []
            for q in self._sse_queues:
                try:
                    if q.full():
                        try:
                            q.get_nowait()
                        except queue.Empty:
                            pass
                    q.put_nowait(msg)
                except Exception:
                    dead.append(q)
            for q in dead:
                self._sse_queues.discard(q)

    # ── Background Capture & Watch Evaluation Loop ────────────────────────────

    def _open_capture(self, idx: int) -> Any:
        import cv2  # type: ignore[import-not-found]

        try:
            cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
        except Exception:
            pass

        backend = getattr(cv2, "CAP_DSHOW", 0) if sys.platform == "win32" else getattr(cv2, "CAP_ANY", 0)
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened() and backend != 0:
            cap.release()
            cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _capture_loop(self) -> None:
        cap = None
        last_record_mono = 0.0
        try:
            self.engine.ensure_loaded()
            cap = self._open_capture(self._camera_index)
            if not cap or not cap.isOpened():
                with self._lock:
                    self._camera_status = "permission_required" if sys.platform == "darwin" else "unavailable"
                    self._last_error = (
                        f"Could not open camera index {self._camera_index}. "
                        "Check OS camera permissions or whether another application holds exclusive access."
                    )
                    self._running = False
                return

            with self._lock:
                self._camera_status = "active"
                self._last_error = ""

            while not self._stop_evt.is_set():
                pol = load_policy(self.state_dir)
                fps_cap = clamp(float(pol.get("fps_cap", 10.0)), 1.0, 30.0)
                frame_interval = 1.0 / fps_cap
                idle_limit = int(pol.get("idle_release_seconds", 300))

                with self._sse_lock:
                    has_viewers = len(self._sse_queues) > 0

                if (
                    idle_limit > 0
                    and not self._active_session_id
                    and not has_viewers
                    and self._last_touch_mono > 0
                    and (time.monotonic() - self._last_touch_mono) > idle_limit
                ):
                    with self._lock:
                        self._running = False
                        self._camera_status = "idle"
                    break

                if self._paused:
                    time.sleep(0.15)
                    continue

                loop_t0 = time.monotonic()
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.1)
                    continue

                with self._lock:
                    sid = self._active_session_id
                    labels = dict(self._subject_labels)
                    pmode = self._preview_mode

                res = self.engine.analyze_bgr_frame(
                    frame,
                    session_id=sid,
                    window_ms=int(round(frame_interval * 1000.0)),
                    smooth=True,
                    subject_labels=labels,
                )
                jpeg = self.engine.render_preview_jpeg(frame, res.get("render_faces") or [], mode=pmode)

                with self._lock:
                    self._last_frame_bgr = frame
                    self._last_preview_jpeg = jpeg
                    self._last_analysis = res
                    self._frames_processed += 1
                    if res.get("primary"):
                        self._recent_history.append(res["primary"])

                # Record numeric telemetry at <= 2 Hz (every 0.5s) when a named session is active
                now_mono = time.monotonic()
                if sid and res.get("faces") and (now_mono - last_record_mono) >= 0.5:
                    last_record_mono = now_mono
                    for env in res["faces"]:
                        self.vault.record_sample(env)

                # Evaluate watch rules & significant mood shifts
                if res.get("primary"):
                    self._evaluate_shifts_and_rules(res["primary"], pol, now_mono)

                # Push lightweight SSE update (never raw frame bytes)
                sse_payload = {
                    "timestamp_utc": res["timestamp_utc"],
                    "face_count": res["face_count"],
                    "inference_ms": res["inference_ms"],
                    "primary": res["primary"],
                    "faces": res["faces"],
                    "camera_status": self._camera_status,
                    "preview_mode": pmode,
                    "active_session_id": sid,
                }
                self._broadcast_sse("sentiment", sse_payload)

                sleep_for = frame_interval - (time.monotonic() - loop_t0)
                if sleep_for > 0.005:
                    self._stop_evt.wait(sleep_for)
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
                self._camera_status = "unavailable"
                self._running = False
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

    def _evaluate_shifts_and_rules(self, envelope: dict[str, Any], policy: dict[str, Any], now_mono: float) -> None:
        subj = str(envelope.get("subject_id") or "face-1")
        aff = envelope.get("affect") or {}
        dom = str(aff.get("dominant_emotion", "neutral"))
        prev_dom = self._last_dominant_by_subject.get(subj)
        if prev_dom is not None and dom != prev_dom and float(aff.get("confidence", 0.0)) >= 0.55:
            self._broadcast_sse(
                "shift",
                {"subject_id": subj, "from": prev_dom, "to": dom, "envelope": envelope},
            )
        self._last_dominant_by_subject[subj] = dom

        rules = self.vault.list_watch_rules()
        for rule in rules:
            if not rule.get("enabled"):
                continue
            rid = rule["rule_id"]
            observed = _extract_rule_metric(envelope, rule["metric"], rule["target"])
            if observed is None:
                self._rule_active_since.pop(rid, None)
                continue
            matched = _eval_op(observed, rule["operator"], float(rule["threshold"]))
            if not matched:
                self._rule_active_since.pop(rid, None)
                continue

            since = self._rule_active_since.setdefault(rid, now_mono)
            held_sec = now_mono - since
            if held_sec < float(rule.get("min_duration_seconds", 0.0)):
                continue

            last_fired = self._rule_last_fired.get(rid, 0.0)
            if (now_mono - last_fired) < float(rule.get("cooldown_seconds", 60.0)):
                continue

            # Rule triggered!
            self._rule_last_fired[rid] = now_mono
            self._rule_active_since.pop(rid, None)
            summary = (
                f"{rule['name']}: {rule['metric']}.{rule['target']}={observed:.2f} "
                f"{rule['operator']} {float(rule['threshold']):.2f} for {held_sec:.1f}s "
                f"(dominant={dom}, valence={float(aff.get('valence', 0.0)):+.2f})"
            )
            actions_taken: list[str] = []
            for act in rule.get("actions") or []:
                if act == "agent_board" and policy.get("publish_agent_board_events", True):
                    res = publish_agent_board_event(
                        subject=f"[Visual Sentiment] {rule['name']}",
                        body=summary,
                        topic=rule.get("agent_board_topic") or "sentiment.visual.alert",
                        channel_name=rule.get("agent_board_channel") or "announcements",
                        metadata={"envelope": envelope, "rule_id": rid},
                    )
                    if res.get("published"):
                        actions_taken.append("agent_board")
                elif act == "speech" and policy.get("allow_speech_alerts", True):
                    msg = rule.get("speech_message") or summary
                    sp = notify_speech(msg, priority="normal")
                    if sp.get("spoken"):
                        actions_taken.append("speech")
                elif act == "snapshot" and policy.get("allow_opt_in_snapshots", True):
                    snap = self.capture_snapshot(label=rid)
                    if snap.get("status") == "saved":
                        actions_taken.append(f"snapshot:{snap['path']}")
                elif act == "sse":
                    actions_taken.append("sse")

            ev = self.vault.record_watch_event(
                rule=rule,
                observed_value=observed,
                summary=summary,
                actions_taken=actions_taken,
                envelope=envelope,
            )
            self._broadcast_sse("watch_event", ev)


_GLOBAL_MONITOR: VisualSentimentMonitor | None = None
_GLOBAL_LOCK = threading.Lock()


def get_monitor() -> VisualSentimentMonitor:
    global _GLOBAL_MONITOR
    with _GLOBAL_LOCK:
        if _GLOBAL_MONITOR is None:
            _GLOBAL_MONITOR = VisualSentimentMonitor()
        return _GLOBAL_MONITOR
