"""Canonical `roshi.sentiment.v1` multimodal emotion & affect schema + FACS/Blendshape mapping.

Aligned 100% with sibling `roshi-audio-sentiment-mcp` so visual + audio affect streams fuse seamlessly:
  - 8 canonical discrete emotions: neutral, happy, sad, angry, fear, disgust, surprise, contempt
  - Dimensional affect (VAD):
      * valence:   [-1.0, +1.0] (negative <-> positive)
      * arousal:   [ 0.0,  1.0] (calm <-> high activation)
      * dominance: [ 0.0,  1.0] (yielding/uncertain <-> assertive/in-control)
  - Sentiment polarity: "positive" | "neutral" | "negative" | "mixed"
  - Derived cognitive/wellness states: engaged, focused, stressed, fatigued, confused
  - Optional `start_ms` / `end_ms` offsets for offline video/recording timeline alignment.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

from . import CANONICAL_EMOTIONS, SCHEMA_VERSION, SERVICE_ID

# Prior dimensional coordinates (valence in [-1, 1], arousal in [0, 1], dominance in [0, 1])
# derived from Russell's circumplex & Mehrabian PAD affect norms.
EMOTION_VAD_PRIORS: dict[str, tuple[float, float, float]] = {
    "neutral": (0.00, 0.22, 0.52),
    "happy": (0.86, 0.66, 0.72),
    "sad": (-0.72, 0.24, 0.26),
    "angry": (-0.78, 0.84, 0.78),
    "fear": (-0.76, 0.86, 0.18),
    "disgust": (-0.68, 0.56, 0.56),
    "surprise": (0.22, 0.88, 0.42),
    "contempt": (-0.48, 0.44, 0.74),
}

# HSEmotion / AffectNet-8 alphabetical output order -> canonical Roshi labels
HSEMOTION_INDEX_TO_CANONICAL: tuple[str, ...] = (
    "angry",     # 0: Anger
    "contempt",  # 1: Contempt
    "disgust",   # 2: Disgust
    "fear",      # 3: Fear
    "happy",     # 4: Happiness
    "neutral",   # 5: Neutral
    "sad",       # 6: Sadness
    "surprise",  # 7: Surprise
)


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def normalize_emotion_scores(raw_scores: dict[str, float]) -> dict[str, float]:
    """Normalize any emotion dict onto the 8 canonical emotions summing to 1.0."""
    cleaned: dict[str, float] = {}
    for emo in CANONICAL_EMOTIONS:
        v = float(raw_scores.get(emo, 0.0) or 0.0)
        cleaned[emo] = max(0.0, v) if math.isfinite(v) else 0.0
    total = sum(cleaned.values())
    if total <= 1e-9:
        cleaned = {e: (1.0 if e == "neutral" else 0.0) for e in CANONICAL_EMOTIONS}
        return cleaned
    return {e: round(v / total, 4) for e, v in cleaned.items()}


def softmax(logits: list[float]) -> list[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(max(-40.0, min(40.0, x - m))) for x in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def compute_vad_from_emotions(
    emotions: dict[str, float],
    *,
    direct_valence: float | None = None,
    direct_arousal: float | None = None,
    blendshapes: dict[str, float] | None = None,
) -> tuple[float, float, float]:
    """Compute calibrated (valence [-1,1], arousal [0,1], dominance [0,1])."""
    norm = normalize_emotion_scores(emotions)
    v_prior = sum(norm[e] * EMOTION_VAD_PRIORS[e][0] for e in CANONICAL_EMOTIONS)
    a_prior = sum(norm[e] * EMOTION_VAD_PRIORS[e][1] for e in CANONICAL_EMOTIONS)
    d_prior = sum(norm[e] * EMOTION_VAD_PRIORS[e][2] for e in CANONICAL_EMOTIONS)

    if direct_valence is not None and math.isfinite(direct_valence):
        dv = clamp(direct_valence, -1.0, 1.0)
        valence = 0.60 * dv + 0.40 * v_prior
    else:
        valence = v_prior

    if direct_arousal is not None and math.isfinite(direct_arousal):
        # AffectNet VA regression outputs arousal in [-1, 1] -> map smoothly to [0, 1]
        da = clamp((direct_arousal + 1.0) * 0.5, 0.0, 1.0)
        arousal = 0.55 * da + 0.45 * a_prior
    else:
        arousal = a_prior

    dominance = d_prior
    if blendshapes:
        bs = blendshapes
        jaw_open = float(bs.get("jawOpen", 0.0))
        brow_down = 0.5 * (float(bs.get("browDownLeft", 0.0)) + float(bs.get("browDownRight", 0.0)))
        brow_inner_up = float(bs.get("browInnerUp", 0.0))
        eye_wide = 0.5 * (float(bs.get("eyeWideLeft", 0.0)) + float(bs.get("eyeWideRight", 0.0)))
        arousal = clamp(arousal + 0.12 * jaw_open + 0.10 * eye_wide, 0.0, 1.0)
        dominance = clamp(dominance + 0.10 * brow_down - 0.12 * brow_inner_up, 0.0, 1.0)

    return (
        round(clamp(valence, -1.0, 1.0), 4),
        round(clamp(arousal, 0.0, 1.0), 4),
        round(clamp(dominance, 0.0, 1.0), 4),
    )


def compute_polarity(valence: float, emotions: dict[str, float]) -> str:
    pos_mass = float(emotions.get("happy", 0.0)) + 0.35 * float(emotions.get("surprise", 0.0))
    neg_mass = (
        float(emotions.get("sad", 0.0))
        + float(emotions.get("angry", 0.0))
        + float(emotions.get("fear", 0.0))
        + float(emotions.get("disgust", 0.0))
        + float(emotions.get("contempt", 0.0))
    )
    if pos_mass >= 0.25 and neg_mass >= 0.25:
        return "mixed"
    if valence >= 0.18:
        return "positive"
    if valence <= -0.18:
        return "negative"
    return "neutral"


def blendshapes_to_emotions(blendshapes: dict[str, float]) -> dict[str, float]:
    """Map MediaPipe's 52 ARKit/FACS facial blendshapes onto calibrated 8-emotion scores.

    Used both as a fast zero-download fallback AND fused softly with AffectNet-8 ONNX
    for crisp micro-expression sensitivity (e.g., subtle smiles, brow furrowing, sneers).
    """
    bs = {k: clamp(float(v or 0.0), 0.0, 1.0) for k, v in (blendshapes or {}).items()}
    smile_l = bs.get("mouthSmileLeft", 0.0)
    smile_r = bs.get("mouthSmileRight", 0.0)
    smile = 0.5 * (smile_l + smile_r)
    cheek_squint = 0.5 * (bs.get("cheekSquintLeft", 0.0) + bs.get("cheekSquintRight", 0.0))

    frown = 0.5 * (bs.get("mouthFrownLeft", 0.0) + bs.get("mouthFrownRight", 0.0))
    brow_inner_up = bs.get("browInnerUp", 0.0)
    brow_down = 0.5 * (bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0))
    brow_outer_up = 0.5 * (bs.get("browOuterUpLeft", 0.0) + bs.get("browOuterUpRight", 0.0))

    eye_wide = 0.5 * (bs.get("eyeWideLeft", 0.0) + bs.get("eyeWideRight", 0.0))
    eye_squint = 0.5 * (bs.get("eyeSquintLeft", 0.0) + bs.get("eyeSquintRight", 0.0))
    jaw_open = bs.get("jawOpen", 0.0)
    mouth_press = 0.5 * (bs.get("mouthPressLeft", 0.0) + bs.get("mouthPressRight", 0.0))
    mouth_stretch = 0.5 * (bs.get("mouthStretchLeft", 0.0) + bs.get("mouthStretchRight", 0.0))
    nose_sneer = 0.5 * (bs.get("noseSneerLeft", 0.0) + bs.get("noseSneerRight", 0.0))
    upper_lip_up = 0.5 * (bs.get("mouthUpperUpLeft", 0.0) + bs.get("mouthUpperUpRight", 0.0))
    dimple_asym = abs(bs.get("mouthDimpleLeft", 0.0) - bs.get("mouthDimpleRight", 0.0))
    smile_asym = abs(smile_l - smile_r)
    mouth_shrug = bs.get("mouthShrugLower", 0.0)

    happy = 1.15 * smile + 0.45 * cheek_squint
    sad = 0.95 * frown + 0.70 * brow_inner_up + 0.25 * mouth_shrug - 0.50 * smile
    angry = 1.05 * brow_down + 0.45 * mouth_press + 0.35 * eye_squint + 0.25 * nose_sneer - 0.40 * smile
    fear = 0.75 * eye_wide + 0.65 * brow_inner_up + 0.55 * mouth_stretch + 0.25 * jaw_open
    disgust = 1.25 * nose_sneer + 0.50 * upper_lip_up + 0.25 * brow_down - 0.30 * smile
    surprise = 0.90 * eye_wide + 0.85 * jaw_open + 0.65 * brow_outer_up + 0.35 * brow_inner_up
    contempt = 0.95 * smile_asym + 0.85 * dimple_asym + 0.25 * nose_sneer

    active_max = max(0.0, happy, sad, angry, fear, disgust, surprise, contempt)
    neutral = max(0.18, 0.92 - active_max * 1.05)

    logits = {
        "neutral": neutral * 3.0,
        "happy": max(0.0, happy) * 3.4,
        "sad": max(0.0, sad) * 3.2,
        "angry": max(0.0, angry) * 3.2,
        "fear": max(0.0, fear) * 3.1,
        "disgust": max(0.0, disgust) * 3.2,
        "surprise": max(0.0, surprise) * 3.2,
        "contempt": max(0.0, contempt) * 3.0,
    }
    probs = softmax([logits[e] for e in CANONICAL_EMOTIONS])
    return normalize_emotion_scores({e: p for e, p in zip(CANONICAL_EMOTIONS, probs)})


def compute_derived_states(
    emotions: dict[str, float],
    *,
    valence: float,
    arousal: float,
    blendshapes: dict[str, float] | None = None,
    head_pose: dict[str, float] | None = None,
    blink_rate_bpm: float | None = None,
    gaze_on_screen: bool = True,
) -> dict[str, float]:
    """Derive practical cognitive/wellness states aligned with `roshi.sentiment.v1`."""
    bs = blendshapes or {}
    brow_down = 0.5 * (float(bs.get("browDownLeft", 0.0)) + float(bs.get("browDownRight", 0.0)))
    brow_inner_up = float(bs.get("browInnerUp", 0.0))
    eye_blink = 0.5 * (float(bs.get("eyeBlinkLeft", 0.0)) + float(bs.get("eyeBlinkRight", 0.0)))
    eye_squint = 0.5 * (float(bs.get("eyeSquintLeft", 0.0)) + float(bs.get("eyeSquintRight", 0.0)))
    jaw_open = float(bs.get("jawOpen", 0.0))
    mouth_press = 0.5 * (float(bs.get("mouthPressLeft", 0.0)) + float(bs.get("mouthPressRight", 0.0)))

    yaw = abs(float((head_pose or {}).get("yaw", 0.0)))
    pitch = abs(float((head_pose or {}).get("pitch", 0.0)))
    head_attention = clamp(1.0 - max(yaw - 12.0, 0.0) / 45.0 - max(pitch - 14.0, 0.0) / 45.0, 0.0, 1.0)
    if not gaze_on_screen:
        head_attention *= 0.45

    engaged = clamp(
        0.55 * head_attention
        + 0.25 * arousal
        + 0.20 * (emotions.get("happy", 0.0) + emotions.get("surprise", 0.0) + 0.5 * emotions.get("neutral", 0.0)),
        0.0,
        1.0,
    )
    focused = clamp(
        0.55 * head_attention
        + 0.25 * emotions.get("neutral", 0.0)
        + 0.20 * min(1.0, brow_down * 0.5 + eye_squint * 0.4 + 0.35)
        - 0.25 * (emotions.get("surprise", 0.0) + emotions.get("fear", 0.0)),
        0.0,
        1.0,
    )
    stressed = clamp(
        0.40 * (emotions.get("angry", 0.0) + emotions.get("fear", 0.0))
        + 0.25 * max(0.0, -valence) * arousal
        + 0.20 * brow_down
        + 0.15 * mouth_press,
        0.0,
        1.0,
    )
    blink_fatigue = 0.0
    if blink_rate_bpm is not None:
        # Normal blink rate ~12-18 bpm; heavy blinking >24 or eye droop signals fatigue
        blink_fatigue = clamp((float(blink_rate_bpm) - 18.0) / 22.0, 0.0, 1.0)
    fatigued = clamp(
        0.35 * eye_blink
        + 0.25 * (1.0 - arousal)
        + 0.20 * blink_fatigue
        + 0.12 * emotions.get("sad", 0.0)
        + 0.08 * (1.0 if jaw_open > 0.55 and emotions.get("surprise", 0.0) < 0.25 else 0.0),
        0.0,
        1.0,
    )
    confused = clamp(
        0.40 * brow_down * (0.4 + brow_inner_up)
        + 0.25 * brow_inner_up
        + 0.20 * eye_squint
        + 0.15 * (emotions.get("fear", 0.0) + emotions.get("surprise", 0.0) + emotions.get("contempt", 0.0)) * 0.6,
        0.0,
        1.0,
    )
    return {
        "engaged": round(engaged, 4),
        "focused": round(focused, 4),
        "stressed": round(stressed, 4),
        "fatigued": round(fatigued, 4),
        "confused": round(confused, 4),
    }


def fuse_affect_predictions(
    *,
    onnx_emotions: dict[str, float] | None = None,
    onnx_valence: float | None = None,
    onnx_arousal: float | None = None,
    blendshapes: dict[str, float] | None = None,
    head_pose: dict[str, float] | None = None,
    blink_rate_bpm: float | None = None,
    gaze_on_screen: bool = True,
    onnx_weight: float = 0.78,
) -> dict[str, Any]:
    """Fuse AffectNet-8 ONNX predictions with MediaPipe 52 blendshapes into canonical `affect` dict."""
    bs_emotions = blendshapes_to_emotions(blendshapes) if blendshapes else None

    if onnx_emotions and bs_emotions:
        o_norm = normalize_emotion_scores(onnx_emotions)
        w = clamp(onnx_weight, 0.0, 1.0)
        fused = {e: w * o_norm[e] + (1.0 - w) * bs_emotions[e] for e in CANONICAL_EMOTIONS}
        emotions = normalize_emotion_scores(fused)
        engine_used = "hybrid_affectnet8_mediapipe"
    elif onnx_emotions:
        emotions = normalize_emotion_scores(onnx_emotions)
        engine_used = "affectnet8_onnx"
    elif bs_emotions:
        emotions = bs_emotions
        engine_used = "mediapipe_blendshapes"
    else:
        emotions = normalize_emotion_scores({"neutral": 1.0})
        engine_used = "fallback_neutral"

    dominant = max(CANONICAL_EMOTIONS, key=lambda e: emotions[e])
    confidence = round(float(emotions[dominant]), 4)
    valence, arousal, dominance = compute_vad_from_emotions(
        emotions,
        direct_valence=onnx_valence,
        direct_arousal=onnx_arousal,
        blendshapes=blendshapes,
    )
    polarity = compute_polarity(valence, emotions)
    derived = compute_derived_states(
        emotions,
        valence=valence,
        arousal=arousal,
        blendshapes=blendshapes,
        head_pose=head_pose,
        blink_rate_bpm=blink_rate_bpm,
        gaze_on_screen=gaze_on_screen,
    )
    return {
        "dominant_emotion": dominant,
        "confidence": confidence,
        "emotions": emotions,
        "valence": valence,
        "arousal": arousal,
        "dominance": dominance,
        "sentiment_polarity": polarity,
        "derived_states": derived,
        "engine": engine_used,
    }


def build_sentiment_envelope(
    *,
    affect: dict[str, Any],
    session_id: str = "",
    subject_id: str = "face-1",
    subject_label: str = "",
    window_ms: int = 250,
    modality_signals: dict[str, Any] | None = None,
    timestamp_utc: str | None = None,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> dict[str, Any]:
    """Build a canonical `roshi.sentiment.v1` JSON envelope."""
    env: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "modality": "visual",
        "source": SERVICE_ID,
        "timestamp_utc": timestamp_utc or utc_now_iso(),
        "window_ms": int(max(1, window_ms)),
        "session_id": session_id,
        "subject_id": subject_id or "face-1",
        "subject_label": subject_label,
        "affect": {
            "dominant_emotion": str(affect.get("dominant_emotion", "neutral")),
            "confidence": round(float(affect.get("confidence", 0.0)), 4),
            "emotions": normalize_emotion_scores(affect.get("emotions") or {}),
            "valence": round(clamp(float(affect.get("valence", 0.0)), -1.0, 1.0), 4),
            "arousal": round(clamp(float(affect.get("arousal", 0.25)), 0.0, 1.0), 4),
            "dominance": round(clamp(float(affect.get("dominance", 0.5)), 0.0, 1.0), 4),
            "sentiment_polarity": str(affect.get("sentiment_polarity", "neutral")),
            "derived_states": dict(affect.get("derived_states") or {}),
        },
        "modality_signals": dict(modality_signals or {}),
    }
    if affect.get("engine"):
        env["modality_signals"].setdefault("engine", affect["engine"])
    if start_ms is not None:
        env["start_ms"] = int(start_ms)
    if end_ms is not None:
        env["end_ms"] = int(end_ms)
    return env


class ExponentialAffectSmoother:
    """Per-subject exponential moving average (EMA) smoother with dominant-emotion hysteresis."""

    def __init__(self, alpha: float = 0.35, hysteresis_margin: float = 0.06) -> None:
        self.alpha = clamp(alpha, 0.05, 1.0)
        self.hysteresis_margin = clamp(hysteresis_margin, 0.0, 0.25)
        self._state: dict[str, dict[str, Any]] = {}

    def reset(self, subject_id: str | None = None) -> None:
        if subject_id is None:
            self._state.clear()
        else:
            self._state.pop(subject_id, None)

    def smooth(self, subject_id: str, affect: dict[str, Any]) -> dict[str, Any]:
        prev = self._state.get(subject_id)
        if prev is None:
            out = {
                **affect,
                "emotions": normalize_emotion_scores(affect.get("emotions") or {}),
                "derived_states": dict(affect.get("derived_states") or {}),
            }
            self._state[subject_id] = out
            return out

        a = self.alpha
        prev_e = prev["emotions"]
        cur_e = normalize_emotion_scores(affect.get("emotions") or {})
        blended_e = normalize_emotion_scores({e: a * cur_e[e] + (1.0 - a) * prev_e[e] for e in CANONICAL_EMOTIONS})

        prev_dom = prev["dominant_emotion"]
        best_dom = max(CANONICAL_EMOTIONS, key=lambda e: blended_e[e])
        if best_dom != prev_dom and (blended_e[best_dom] - blended_e[prev_dom]) < self.hysteresis_margin:
            dom = prev_dom
        else:
            dom = best_dom

        val = round(clamp(a * float(affect["valence"]) + (1.0 - a) * float(prev["valence"]), -1.0, 1.0), 4)
        aro = round(clamp(a * float(affect["arousal"]) + (1.0 - a) * float(prev["arousal"]), 0.0, 1.0), 4)
        dom_score = round(clamp(a * float(affect["dominance"]) + (1.0 - a) * float(prev["dominance"]), 0.0, 1.0), 4)

        prev_d = prev.get("derived_states") or {}
        cur_d = affect.get("derived_states") or {}
        derived = {
            k: round(clamp(a * float(cur_d.get(k, 0.0)) + (1.0 - a) * float(prev_d.get(k, 0.0)), 0.0, 1.0), 4)
            for k in set(prev_d) | set(cur_d)
        }
        out = {
            **affect,
            "dominant_emotion": dom,
            "confidence": round(float(blended_e[dom]), 4),
            "emotions": blended_e,
            "valence": val,
            "arousal": aro,
            "dominance": dom_score,
            "sentiment_polarity": compute_polarity(val, blended_e),
            "derived_states": derived,
        }
        self._state[subject_id] = out
        return out
