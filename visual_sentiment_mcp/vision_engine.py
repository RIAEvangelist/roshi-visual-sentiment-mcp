"""Hybrid Local Facial Emotion & Visual Sentiment Engine.

Architecture:
  - Tier 1a: Google MediaPipe Face Landmarker (`face_landmarker.task`)
      -> 478 3D face landmarks, 52 ARKit/FACS facial blendshapes, 4x4 head-pose matrix,
         gaze-on-screen estimation, blink detector + rolling blink rate (BPM), multi-face tracking.
  - Tier 1b: HSEmotion EfficientNet-B0 AffectNet-8 + VA Multi-Task ONNX (`enet_b0_8_va_mtl.onnx`)
      -> 8-class facial emotion probabilities + continuous Valence & Arousal regression on CPU
         (~0 MB GPU VRAM, ~8-15 ms/frame, resource-capped via `onnxruntime` SessionOptions).
  - Tier 1 Fusion: Combines AffectNet-8 ONNX + MediaPipe 52 blendshapes + EMA temporal smoother.
  - Tier 2 (Optional): On-demand VLM nuance pass via `roshi-model-manager-mcp`.
  - Preview Modes: `overlay`, `mesh_only` (zero raw face visible), `privacy_blur`, `raw`.
  - Offline Analysis: Image & video file facial emotion timelines (`start_ms`/`end_ms`).
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from .config import apply_resource_caps, compute_safe_thread_cap, get_default_models_dir
from .models import ensure_model_downloaded, get_models_status
from .schema import (
    CANONICAL_EMOTIONS,
    HSEMOTION_INDEX_TO_CANONICAL,
    ExponentialAffectSmoother,
    build_sentiment_envelope,
    clamp,
    fuse_affect_predictions,
    normalize_emotion_scores,
    softmax,
    utc_now_iso,
)

# ImageNet normalization constants expected by EfficientNet-B0 (HSEmotion)
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

# MediaPipe canonical face oval contour indices for crisp gold/cyan studio rendering
_FACE_OVAL_IDX = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10,
)
_LEFT_EYE_IDX = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 33)
_RIGHT_EYE_IDX = (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466, 263)
_LEFT_BROW_IDX = (70, 63, 105, 66, 107)
_RIGHT_BROW_IDX = (300, 293, 334, 296, 336)
_LIPS_OUTER_IDX = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61)

_EMOTION_BGR_COLORS: dict[str, tuple[int, int, int]] = {
    "happy": (110, 224, 120),
    "neutral": (248, 189, 56),
    "surprise": (83, 168, 212),
    "sad": (220, 140, 90),
    "angry": (90, 95, 240),
    "fear": (210, 110, 210),
    "disgust": (90, 190, 165),
    "contempt": (110, 145, 225),
}


def _rotation_matrix_to_euler_deg(mat: Any) -> dict[str, float]:
    """Extract head pose (yaw, pitch, roll in degrees) from a 4x4 transformation matrix."""
    try:
        r00, r01, r02 = float(mat[0][0]), float(mat[0][1]), float(mat[0][2])
        r10, r11, r12 = float(mat[1][0]), float(mat[1][1]), float(mat[1][2])
        r20, r21, r22 = float(mat[2][0]), float(mat[2][1]), float(mat[2][2])
        sy = math.sqrt(r00 * r00 + r10 * r10)
        if sy > 1e-6:
            pitch = math.degrees(math.atan2(r21, r22))
            yaw = math.degrees(math.atan2(-r20, sy))
            roll = math.degrees(math.atan2(r10, r00))
        else:
            pitch = math.degrees(math.atan2(-r12, r11))
            yaw = math.degrees(math.atan2(-r20, sy))
            roll = 0.0
        # Keep angles centered smoothly around 0 deg
        if pitch > 90:
            pitch -= 180
        elif pitch < -90:
            pitch += 180
        return {
            "yaw": round(clamp(yaw, -90.0, 90.0), 2),
            "pitch": round(clamp(pitch, -90.0, 90.0), 2),
            "roll": round(clamp(roll, -90.0, 90.0), 2),
        }
    except Exception:
        return {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}


class _BlinkTracker:
    """Rolling 60-second blink rate estimator per tracked face."""

    def __init__(self, window_sec: float = 60.0) -> None:
        self.window_sec = window_sec
        self._closed: dict[str, bool] = {}
        self._events: dict[str, deque[float]] = {}

    def update(self, subject_id: str, blendshapes: dict[str, float], now_ts: float | None = None) -> float:
        now = now_ts if now_ts is not None else time.monotonic()
        blink = 0.5 * (float(blendshapes.get("eyeBlinkLeft", 0.0)) + float(blendshapes.get("eyeBlinkRight", 0.0)))
        was_closed = self._closed.get(subject_id, False)
        q = self._events.setdefault(subject_id, deque())
        if blink >= 0.52 and not was_closed:
            self._closed[subject_id] = True
            q.append(now)
        elif blink <= 0.30 and was_closed:
            self._closed[subject_id] = False
        cutoff = now - self.window_sec
        while q and q[0] < cutoff:
            q.popleft()
        return round(len(q) * (60.0 / self.window_sec), 1)


class _FaceTracker:
    """Lightweight centroid tracker assigning stable `face-1`, `face-2`, ... IDs across frames."""

    def __init__(self, max_dist: float = 0.22, ttl_sec: float = 3.0) -> None:
        self.max_dist = max_dist
        self.ttl_sec = ttl_sec
        self._tracks: dict[str, tuple[float, float, float]] = {}
        self._next_id = 1

    def assign(self, boxes_norm: list[tuple[float, float, float, float]], now: float | None = None) -> list[str]:
        ts = now if now is not None else time.monotonic()
        # Expire stale tracks
        for tid in [k for k, v in self._tracks.items() if (ts - v[2]) > self.ttl_sec]:
            del self._tracks[tid]
        if not self._tracks:
            self._next_id = 1

        used: set[str] = set()
        assigned: list[str] = []
        for x, y, w, h in boxes_norm:
            cx, cy = x + w * 0.5, y + h * 0.5
            best_id = ""
            best_d = self.max_dist
            for tid, (tx, ty, _seen) in self._tracks.items():
                if tid in used:
                    continue
                d = math.hypot(cx - tx, cy - ty)
                if d < best_d:
                    best_d = d
                    best_id = tid
            if not best_id:
                best_id = f"face-{self._next_id}"
                self._next_id += 1
            used.add(best_id)
            self._tracks[best_id] = (cx, cy, ts)
            assigned.append(best_id)
        return assigned

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1


def list_available_cameras(max_index: int = 6) -> list[dict[str, Any]]:
    """Enumerate available local webcams safely across Windows, macOS, and Linux."""
    cameras: list[dict[str, Any]] = []
    friendly_names: list[str] = []

    if sys.platform == "win32":
        try:
            import subprocess

            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-PnpDevice -Class Camera -Status OK -ErrorAction SilentlyContinue | Select-Object -ExpandProperty FriendlyName",
                ],
                timeout=3.5,
                text=True,
                stderr=subprocess.DEVNULL,
            )
            friendly_names = [line.strip() for line in out.splitlines() if line.strip()]
        except Exception:
            friendly_names = []

    try:
        import cv2  # type: ignore[import-not-found]
    except Exception:
        return [
            {"index": i, "name": name, "available": None, "note": "opencv-python not installed"}
            for i, name in enumerate(friendly_names)
        ]

    # Quiet OpenCV camera probe noise
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except Exception:
        pass

    backend = getattr(cv2, "CAP_DSHOW", 0) if sys.platform == "win32" else getattr(cv2, "CAP_ANY", 0)
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened() and backend != 0:
            cap.release()
            cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            name = friendly_names[idx] if idx < len(friendly_names) else f"Camera {idx}"
            cameras.append(
                {
                    "index": idx,
                    "name": name,
                    "width": w,
                    "height": h,
                    "fps": round(fps, 1),
                    "available": True,
                    "is_ir_candidate": "ir" in name.lower(),
                }
            )
            cap.release()
        else:
            cap.release()
            # Stop probing after 2 consecutive misses once we've found at least 1 camera
            if idx >= 1 and cameras:
                break
    return cameras


class HybridVisionEngine:
    """Thread-safe Hybrid MediaPipe + AffectNet-8 ONNX facial emotion engine."""

    def __init__(
        self,
        *,
        models_dir: Path | None = None,
        max_faces: int = 4,
        resource_profile: str = "balanced",
        auto_download: bool = True,
    ) -> None:
        self.models_dir = models_dir or get_default_models_dir()
        self.max_faces = max(1, min(8, int(max_faces)))
        self.resource_profile = resource_profile
        self.auto_download = auto_download
        self._lock = threading.RLock()
        self._landmarker: Any = None
        self._onnx_session: Any = None
        self._onnx_input_name: str = ""
        self._onnx_input_size: int = 224
        self._onnx_ready = False
        self._mp_ready = False
        self._haar_cascade: Any = None
        self._init_errors: list[str] = []
        self._smoother = ExponentialAffectSmoother(alpha=0.38, hysteresis_margin=0.05)
        self._blinks = _BlinkTracker()
        self._tracker = _FaceTracker()

    def get_engine_status(self) -> dict[str, Any]:
        deps: dict[str, bool] = {}
        for mod in ("cv2", "mediapipe", "onnxruntime", "numpy", "PIL"):
            try:
                __import__(mod)
                deps[mod] = True
            except Exception:
                deps[mod] = False
        return {
            "dependencies": deps,
            "mediapipe_loaded": self._mp_ready,
            "affectnet8_onnx_loaded": self._onnx_ready,
            "onnx_input_size": self._onnx_input_size,
            "max_faces": self.max_faces,
            "resource_profile": self.resource_profile,
            "thread_cap": compute_safe_thread_cap(self.resource_profile),
            "models": get_models_status(self.models_dir),
            "init_errors": list(self._init_errors[-5:]),
        }

    def ensure_loaded(self) -> dict[str, Any]:
        with self._lock:
            apply_resource_caps(self.resource_profile)
            if not self._mp_ready:
                self._init_mediapipe()
            if not self._onnx_ready:
                self._init_onnx()
            if not self._mp_ready and self._haar_cascade is None:
                self._init_haar_fallback()
            return self.get_engine_status()

    def _init_mediapipe(self) -> None:
        try:
            import mediapipe as mp  # type: ignore[import-not-found]

            model_path = (
                ensure_model_downloaded("face_landmarker", models_dir=self.models_dir)
                if self.auto_download
                else (self.models_dir / "face_landmarker.task")
            )
            if not model_path.is_file():
                self._init_errors.append(f"MediaPipe model missing: {model_path}")
                return

            BaseOptions = mp.tasks.BaseOptions
            FaceLandmarker = mp.tasks.vision.FaceLandmarker
            FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
            VisionRunningMode = mp.tasks.vision.RunningMode

            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=VisionRunningMode.IMAGE,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
                num_faces=self.max_faces,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            self._landmarker = FaceLandmarker.create_from_options(options)
            self._mp_ready = True
        except Exception as exc:
            self._init_errors.append(f"MediaPipe init error: {exc}")
            self._mp_ready = False

    def _init_onnx(self) -> None:
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]

            model_path = (
                ensure_model_downloaded("affectnet8_va", models_dir=self.models_dir)
                if self.auto_download
                else (self.models_dir / "enet_b0_8_va_mtl.onnx")
            )
            if not model_path.is_file():
                self._init_errors.append(f"ONNX model missing: {model_path}")
                return

            opts = ort.SessionOptions()
            cap = compute_safe_thread_cap(self.resource_profile)
            opts.intra_op_num_threads = cap
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            # Keep ~0 MB GPU VRAM in real-time mode by defaulting to CPUExecutionProvider
            self._onnx_session = ort.InferenceSession(
                str(model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            inp = self._onnx_session.get_inputs()[0]
            self._onnx_input_name = inp.name
            shape = inp.shape
            if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 32:
                self._onnx_input_size = int(shape[2])
            self._onnx_ready = True
        except Exception as exc:
            self._init_errors.append(f"AffectNet-8 ONNX init error: {exc}")
            self._onnx_ready = False

    def _init_haar_fallback(self) -> None:
        try:
            import cv2  # type: ignore[import-not-found]

            xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if xml.is_file():
                self._haar_cascade = cv2.CascadeClassifier(str(xml))
        except Exception:
            self._haar_cascade = None

    def _predict_onnx_crop(self, face_rgb: Any) -> tuple[dict[str, float] | None, float | None, float | None]:
        if not self._onnx_ready or self._onnx_session is None:
            return None, None, None
        try:
            import cv2  # type: ignore[import-not-found]
            import numpy as np  # type: ignore[import-not-found]

            if face_rgb is None or face_rgb.size == 0:
                return None, None, None
            sz = self._onnx_input_size
            resized = cv2.resize(face_rgb, (sz, sz), interpolation=cv2.INTER_AREA)
            arr = resized.astype(np.float32) / 255.0
            arr = (arr - np.array(_IMAGENET_MEAN, dtype=np.float32)) / np.array(_IMAGENET_STD, dtype=np.float32)
            tensor = np.transpose(arr, (2, 0, 1))[None, :, :, :]
            outputs = self._onnx_session.run(None, {self._onnx_input_name: tensor})
            flat = np.asarray(outputs[0]).reshape(-1).astype(float).tolist()
            if len(flat) < 8:
                return None, None, None
            probs = softmax(flat[:8])
            emo_map = {HSEMOTION_INDEX_TO_CANONICAL[i]: probs[i] for i in range(8)}
            valence = float(flat[8]) if len(flat) >= 9 else None
            arousal = float(flat[9]) if len(flat) >= 10 else None
            return normalize_emotion_scores(emo_map), valence, arousal
        except Exception:
            return None, None, None

    def analyze_bgr_frame(
        self,
        frame_bgr: Any,
        *,
        session_id: str = "",
        window_ms: int = 250,
        smooth: bool = True,
        subject_labels: dict[str, str] | None = None,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> dict[str, Any]:
        """Analyze a single BGR OpenCV image frame and return `roshi.sentiment.v1` envelopes + render metadata."""
        import cv2  # type: ignore[import-not-found]

        t0 = time.monotonic()
        self.ensure_loaded()
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ts_iso = utc_now_iso()
        now_mono = time.monotonic()

        raw_faces: list[dict[str, Any]] = []

        if self._mp_ready and self._landmarker is not None:
            import mediapipe as mp  # type: ignore[import-not-found]

            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            with self._lock:
                mp_res = self._landmarker.detect(mp_img)

            landmarks_list = getattr(mp_res, "face_landmarks", None) or []
            blendshapes_list = getattr(mp_res, "face_blendshapes", None) or []
            matrices_list = getattr(mp_res, "facial_transformation_matrixes", None) or []

            for i, lms in enumerate(landmarks_list):
                xs = [clamp(lm.x, 0.0, 1.0) for lm in lms]
                ys = [clamp(lm.y, 0.0, 1.0) for lm in lms]
                x0, x1 = min(xs), max(xs)
                y0, y1 = min(ys), max(ys)
                bw, bh = max(0.02, x1 - x0), max(0.02, y1 - y0)

                # Expand slightly for EfficientNet-B0 AffectNet face crop
                pad_x, pad_y = bw * 0.14, bh * 0.16
                cx0 = max(0, int((x0 - pad_x) * w))
                cy0 = max(0, int((y0 - pad_y) * h))
                cx1 = min(w, int((x1 + pad_x) * w))
                cy1 = min(h, int((y1 + pad_y) * h))

                bs_dict: dict[str, float] = {}
                if i < len(blendshapes_list):
                    for cat in blendshapes_list[i]:
                        cname = getattr(cat, "category_name", "")
                        if cname and cname != "_neutral":
                            bs_dict[cname] = round(float(getattr(cat, "score", 0.0)), 4)

                head_pose = (
                    _rotation_matrix_to_euler_deg(matrices_list[i])
                    if i < len(matrices_list)
                    else {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
                )
                gaze_on_screen = abs(head_pose["yaw"]) <= 28.0 and abs(head_pose["pitch"]) <= 24.0
                raw_faces.append(
                    {
                        "box_norm": (x0, y0, bw, bh),
                        "crop_px": (cx0, cy0, cx1, cy1),
                        "blendshapes": bs_dict,
                        "head_pose": head_pose,
                        "gaze_on_screen": gaze_on_screen,
                        "landmarks": [(lm.x, lm.y) for lm in lms],
                    }
                )
        elif self._haar_cascade is not None:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            rects = self._haar_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(48, 48))
            for rx, ry, rw, rh in rects[: self.max_faces]:
                raw_faces.append(
                    {
                        "box_norm": (rx / w, ry / h, rw / w, rh / h),
                        "crop_px": (int(rx), int(ry), int(rx + rw), int(ry + rh)),
                        "blendshapes": {},
                        "head_pose": {"yaw": 0.0, "pitch": 0.0, "roll": 0.0},
                        "gaze_on_screen": True,
                        "landmarks": [],
                    }
                )

        track_ids = self._tracker.assign([f["box_norm"] for f in raw_faces], now=now_mono)
        envelopes: list[dict[str, Any]] = []
        render_faces: list[dict[str, Any]] = []

        for fdata, sid in zip(raw_faces, track_ids):
            cx0, cy0, cx1, cy1 = fdata["crop_px"]
            face_crop = rgb[cy0:cy1, cx0:cx1]
            onnx_emos, onnx_val, onnx_aro = self._predict_onnx_crop(face_crop)
            blink_bpm = self._blinks.update(sid, fdata["blendshapes"], now_ts=now_mono) if fdata["blendshapes"] else None

            affect = fuse_affect_predictions(
                onnx_emotions=onnx_emos,
                onnx_valence=onnx_val,
                onnx_arousal=onnx_aro,
                blendshapes=fdata["blendshapes"] or None,
                head_pose=fdata["head_pose"],
                blink_rate_bpm=blink_bpm,
                gaze_on_screen=fdata["gaze_on_screen"],
            )
            if smooth:
                affect = self._smoother.smooth(sid, affect)

            top_bs = dict(
                sorted(fdata["blendshapes"].items(), key=lambda kv: kv[1], reverse=True)[:10]
            )
            x0, y0, bw, bh = fdata["box_norm"]
            signals: dict[str, Any] = {
                "engine": affect.get("engine", "hybrid"),
                "face_bbox_norm": {"x": round(x0, 4), "y": round(y0, 4), "w": round(bw, 4), "h": round(bh, 4)},
                "head_pose": fdata["head_pose"],
                "gaze_on_screen": fdata["gaze_on_screen"],
                "blink_rate_bpm": blink_bpm,
                "blendshapes_top": top_bs,
                "onnx_active": bool(onnx_emos),
                "mediapipe_active": bool(fdata["blendshapes"]),
            }
            lbl = (subject_labels or {}).get(sid, "")
            env = build_sentiment_envelope(
                affect=affect,
                session_id=session_id,
                subject_id=sid,
                subject_label=lbl,
                window_ms=window_ms,
                modality_signals=signals,
                timestamp_utc=ts_iso,
                start_ms=start_ms,
                end_ms=end_ms,
            )
            envelopes.append(env)
            render_faces.append(
                {
                    "subject_id": sid,
                    "subject_label": lbl,
                    "box_px": (int(x0 * w), int(y0 * h), int((x0 + bw) * w), int((y0 + bh) * h)),
                    "landmarks": fdata["landmarks"],
                    "dominant_emotion": env["affect"]["dominant_emotion"],
                    "confidence": env["affect"]["confidence"],
                    "valence": env["affect"]["valence"],
                    "arousal": env["affect"]["arousal"],
                    "head_pose": fdata["head_pose"],
                }
            )

        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return {
            "timestamp_utc": ts_iso,
            "frame_size": {"width": int(w), "height": int(h)},
            "face_count": len(envelopes),
            "inference_ms": elapsed_ms,
            "primary": envelopes[0] if envelopes else None,
            "faces": envelopes,
            "render_faces": render_faces,
        }

    def render_preview_jpeg(
        self,
        frame_bgr: Any,
        render_faces: list[dict[str, Any]],
        *,
        mode: str = "overlay",
        quality: int = 80,
    ) -> bytes:
        """Render live Studio preview frame in `overlay`, `mesh_only`, `privacy_blur`, or `raw` mode."""
        import cv2  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]

        m = (mode or "overlay").strip().lower()
        h, w = frame_bgr.shape[:2]

        if m == "raw":
            canvas = frame_bgr.copy()
        elif m == "mesh_only":
            # Midnight-navy privacy sanctuary canvas — ZERO raw camera pixels!
            canvas = np.full((h, w, 3), (28, 16, 8), dtype=np.uint8)
            # Subtle radar grid
            step = max(32, min(w, h) // 10)
            for gx in range(0, w, step):
                cv2.line(canvas, (gx, 0), (gx, h), (42, 26, 16), 1)
            for gy in range(0, h, step):
                cv2.line(canvas, (0, gy), (w, gy), (42, 26, 16), 1)
        elif m == "privacy_blur":
            k = max(31, (min(w, h) // 10) | 1)
            canvas = cv2.GaussianBlur(frame_bgr, (k, k), 0)
        else:
            canvas = frame_bgr.copy()

        if m != "raw":
            for face in render_faces:
                dom = str(face.get("dominant_emotion", "neutral"))
                conf = float(face.get("confidence", 0.0))
                val = float(face.get("valence", 0.0))
                color = _EMOTION_BGR_COLORS.get(dom, (83, 168, 212))
                x0, y0, x1, y1 = face["box_px"]

                # Draw crisp facial contours if MediaPipe landmarks are available
                lms = face.get("landmarks") or []
                if lms and len(lms) >= 468:
                    pts = [(int(px * w), int(py * h)) for px, py in lms]
                    for contour, col, thick in (
                        (_FACE_OVAL_IDX, (83, 168, 212), 2 if m == "mesh_only" else 1),
                        (_LEFT_EYE_IDX, (248, 189, 56), 2 if m == "mesh_only" else 1),
                        (_RIGHT_EYE_IDX, (248, 189, 56), 2 if m == "mesh_only" else 1),
                        (_LEFT_BROW_IDX, color, 2),
                        (_RIGHT_BROW_IDX, color, 2),
                        (_LIPS_OUTER_IDX, color, 2 if m == "mesh_only" else 1),
                    ):
                        c_pts = np.array([pts[idx] for idx in contour if idx < len(pts)], dtype=np.int32)
                        if len(c_pts) >= 2:
                            cv2.polylines(canvas, [c_pts], isClosed=False, color=col, thickness=thick, lineType=cv2.LINE_AA)
                    if m == "mesh_only":
                        for idx in range(0, len(pts), 4):
                            cv2.circle(canvas, pts[idx], 1, (180, 140, 70), -1, cv2.LINE_AA)

                # Corner-accented Roshi bounding frame
                corner = max(12, min(28, (x1 - x0) // 5))
                for (px, py, dx, dy) in (
                    (x0, y0, corner, corner),
                    (x1, y0, -corner, corner),
                    (x0, y1, corner, -corner),
                    (x1, y1, -corner, -corner),
                ):
                    cv2.line(canvas, (px, py), (px + dx, py), color, 2, cv2.LINE_AA)
                    cv2.line(canvas, (px, py), (px, py + dy), color, 2, cv2.LINE_AA)

                label_txt = f"{face.get('subject_label') or face['subject_id']} | {dom.upper()} {int(conf * 100)}% | V:{val:+.2f}"
                (tw, th), _ = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
                ly = max(th + 10, y0 - 8)
                cv2.rectangle(canvas, (x0, ly - th - 8), (min(w - 2, x0 + tw + 14), ly + 4), (16, 12, 8), -1)
                cv2.rectangle(canvas, (x0, ly - th - 8), (min(w - 2, x0 + tw + 14), ly + 4), color, 1)
                cv2.putText(
                    canvas,
                    label_txt,
                    (x0 + 7, ly - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (242, 245, 250),
                    1,
                    cv2.LINE_AA,
                )

            # Subtle mode pill top-left
            badge = f"ROSHI VISUAL SENTIMENT | {m.upper()}"
            cv2.rectangle(canvas, (10, 10), (290, 34), (18, 12, 8), -1)
            cv2.rectangle(canvas, (10, 10), (290, 34), (83, 168, 212), 1)
            cv2.putText(canvas, badge, (18, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (238, 242, 248), 1, cv2.LINE_AA)

        ok, enc = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), int(clamp(quality, 40, 95))])
        return bytes(enc) if ok else b""

    def analyze_image_file(self, image_path: str | Path, *, session_id: str = "") -> dict[str, Any]:
        import cv2  # type: ignore[import-not-found]

        p = Path(image_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Image file not found: {p}")
        frame = cv2.imread(str(p))
        if frame is None:
            raise ValueError(f"Unable to decode image file: {p}")
        res = self.analyze_bgr_frame(frame, session_id=session_id, window_ms=1, smooth=False)
        res.pop("render_faces", None)
        return {
            "status": "ok",
            "file_path": str(p),
            "media_type": "image",
            **res,
        }

    def analyze_video_file(
        self,
        video_path: str | Path,
        *,
        sample_fps: float = 2.0,
        max_seconds: float = 600.0,
        session_id: str = "",
    ) -> dict[str, Any]:
        """Analyze facial emotions across a recorded video file with `start_ms` / `end_ms` timestamps."""
        import cv2  # type: ignore[import-not-found]

        p = Path(video_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Video file not found: {p}")
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise ValueError(f"Unable to open video file: {p}")

        try:
            native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if native_fps <= 0.1 or native_fps > 240.0:
                native_fps = 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            target_fps = clamp(float(sample_fps or 2.0), 0.2, 15.0)
            step = max(1, int(round(native_fps / target_fps)))
            window_ms = int(round(1000.0 / target_fps))
            max_frames = int(native_fps * max(1.0, float(max_seconds)))

            self._smoother.reset()
            self._tracker.reset()

            timeline: list[dict[str, Any]] = []
            emotion_counts: dict[str, int] = {e: 0 for e in CANONICAL_EMOTIONS}
            valences: list[float] = []
            arousals: list[float] = []
            frame_idx = 0
            sampled_frames = 0

            while frame_idx < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % step == 0:
                    start_ms = int(round((frame_idx / native_fps) * 1000.0))
                    end_ms = start_ms + window_ms
                    res = self.analyze_bgr_frame(
                        frame,
                        session_id=session_id,
                        window_ms=window_ms,
                        smooth=True,
                        start_ms=start_ms,
                        end_ms=end_ms,
                    )
                    sampled_frames += 1
                    for env in res["faces"]:
                        timeline.append(env)
                        dom = env["affect"]["dominant_emotion"]
                        emotion_counts[dom] = emotion_counts.get(dom, 0) + 1
                        valences.append(float(env["affect"]["valence"]))
                        arousals.append(float(env["affect"]["arousal"]))
                frame_idx += 1

            duration_ms = int(round((frame_idx / native_fps) * 1000.0))
            dom_overall = max(emotion_counts, key=lambda k: emotion_counts[k]) if timeline else "neutral"
            return {
                "status": "ok",
                "file_path": str(p),
                "media_type": "video",
                "native_fps": round(native_fps, 2),
                "sample_fps": round(target_fps, 2),
                "total_frames_hint": total_frames,
                "frames_read": frame_idx,
                "frames_sampled": sampled_frames,
                "duration_ms": duration_ms,
                "detections": len(timeline),
                "summary": {
                    "dominant_emotion": dom_overall,
                    "emotion_counts": emotion_counts,
                    "mean_valence": round(sum(valences) / len(valences), 4) if valences else 0.0,
                    "mean_arousal": round(sum(arousals) / len(arousals), 4) if arousals else 0.0,
                    "min_valence": round(min(valences), 4) if valences else 0.0,
                    "max_valence": round(max(valences), 4) if valences else 0.0,
                },
                "timeline": timeline,
            }
        finally:
            cap.release()
