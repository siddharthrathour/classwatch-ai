"""
activity.py – Activity classification and state tracking per face.

Rule-based classifier.  When labelled training data becomes available,
the train.py pipeline can produce an ML model that replaces the rule-based
fallback; the classifier here will load that model if it exists, otherwise
it falls back to rules transparently.

NOTE: This system observes behaviour only.  It cannot determine intent or
      reliably diagnose medical states.  Labels like "Possible drowsiness"
      are engineering heuristics, not clinical assessments.
"""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import yaml

# ── Config ────────────────────────────────────────────────────────────────────

def _load_cfg() -> dict:
    cfg_path = Path(__file__).parent / "config.yaml"
    if cfg_path.exists():
        with open(cfg_path) as f:
            return yaml.safe_load(f) or {}
    return {}

CFG = _load_cfg()
_T = CFG.get("activity_thresholds", {})
OBS_SEC  = _T.get("head_down_observation_sec", 30)
WARN_SEC = _T.get("head_down_warning_sec", 90)
SUST_SEC = _T.get("head_down_sustained_sec", 180)
_E = CFG.get("eye", {})
EAR_THRESH = _E.get("ear_threshold", 0.20)

# ── Activity labels ───────────────────────────────────────────────────────────

ACTIVITY_LABELS = [
    "Active-looking",
    "Looking away",
    "Head down",
    "Possible drowsiness",
    "Unknown",
]


# ── Per-face state ────────────────────────────────────────────────────────────

@dataclass
class FaceState:
    tracking_id: str
    # Timing
    first_seen: float          = field(default_factory=time.monotonic)
    last_seen:  float          = field(default_factory=time.monotonic)
    head_down_start: Optional[float] = None
    head_down_total_sec: float = 0.0
    # Eye closure counting for drowsiness heuristic
    eye_close_count:   int   = 0
    last_eye_close:    float = 0.0
    eye_close_window_sec: float = 60.0   # rolling window
    # Last known values
    head_direction: str = "Unknown"
    eye_state:      str = "Unknown"
    activity:       str = "Unknown"
    confidence:     float = 0.0
    # Duration of current activity
    activity_start: float = field(default_factory=time.monotonic)

    @property
    def presence_sec(self) -> float:
        return self.last_seen - self.first_seen

    @property
    def head_down_level(self) -> str:
        d = self.head_down_total_sec
        if d >= SUST_SEC:
            return "Teacher review recommended"
        if d >= WARN_SEC:
            return "Sustained inactivity"
        if d >= OBS_SEC:
            return "Warning"
        if d > 0:
            return "Observation"
        return "None"

    @property
    def current_activity_duration(self) -> float:
        return time.monotonic() - self.activity_start


# ── Classifier ────────────────────────────────────────────────────────────────

class ActivityClassifier:
    """
    Rule-based activity classifier.
    If a trained MLflow model exists at models/activity_model, loads it
    and uses it for classification instead (feature vector must match train.py).
    """

    def __init__(self):
        self._ml_model = None
        self._try_load_ml_model()

    def _try_load_ml_model(self):
        model_path = Path(__file__).parent / "models" / "activity_model"
        if model_path.exists():
            try:
                import mlflow.sklearn
                self._ml_model = mlflow.sklearn.load_model(str(model_path))
            except Exception:
                self._ml_model = None

    def classify(
        self,
        head_direction: str,
        eye_state: str,
        confidence: float,
        ear: float,
        head_down_sec: float,
    ) -> tuple:
        """
        Returns (activity_label: str, confidence_score: float).
        Uses ML model when available, otherwise rule-based.
        """
        if self._ml_model is not None:
            return self._ml_classify(head_direction, eye_state, ear, head_down_sec)
        return self._rule_classify(head_direction, eye_state, confidence, ear, head_down_sec)

    def _rule_classify(
        self,
        head_direction: str,
        eye_state: str,
        confidence: float,
        ear: float,
        head_down_sec: float,
    ) -> tuple:
        # Low detection confidence
        if confidence < 0.3:
            return "Unknown", confidence

        # Eyes possibly closed combined with head-down heuristic → drowsiness indicator
        # This is a heuristic only.  Head-down may also mean reading or note-taking.
        if eye_state == "Possibly closed" and head_direction == "Head down":
            return "Possible drowsiness", 0.6

        if head_direction == "Head down":
            return "Head down", 0.75

        if eye_state == "Possibly closed":
            return "Possible drowsiness", 0.55

        if head_direction in ("Left", "Right"):
            return "Looking away", 0.70

        if head_direction == "Front" and eye_state == "Open":
            return "Active-looking", 0.85

        if head_direction in ("Head up",):
            return "Looking away", 0.60

        return "Unknown", 0.40

    def _ml_classify(
        self,
        head_direction: str,
        eye_state: str,
        ear: float,
        head_down_sec: float,
    ) -> tuple:
        # Feature vector must match what train.py produces
        head_map = {
            "Front": 0, "Left": 1, "Right": 2,
            "Head down": 3, "Head up": 4, "Unknown": 5,
        }
        eye_map = {"Open": 0, "Possibly closed": 1, "Unknown": 2}
        feat = np.array([[
            head_map.get(head_direction, 5),
            eye_map.get(eye_state, 2),
            float(ear),
            float(head_down_sec),
        ]])
        try:
            pred = self._ml_model.predict(feat)[0]
            prob = self._ml_model.predict_proba(feat)[0]
            conf = float(np.max(prob))
            return pred, conf
        except Exception:
            return self._rule_classify(head_direction, eye_state, 0.5, ear, head_down_sec)


# ── State manager ─────────────────────────────────────────────────────────────

class ActivityMonitor:
    """Maintains per-face state and runs the classifier each frame."""

    def __init__(self):
        self._states: Dict[str, FaceState] = {}
        self._classifier = ActivityClassifier()

    @property
    def states(self) -> Dict[str, FaceState]:
        return self._states

    def update(
        self,
        tracking_id: str,
        head_direction: str,
        eye_state: str,
        confidence: float,
        ear: float,
    ) -> FaceState:
        now = time.monotonic()
        state = self._states.get(tracking_id)
        if state is None:
            state = FaceState(tracking_id=tracking_id)
            self._states[tracking_id] = state

        state.last_seen      = now
        state.head_direction = head_direction
        state.eye_state      = eye_state
        state.confidence     = confidence

        # Head-down duration tracking
        if head_direction == "Head down":
            if state.head_down_start is None:
                state.head_down_start = now
            else:
                state.head_down_total_sec = now - state.head_down_start
        else:
            if state.head_down_start is not None:
                state.head_down_total_sec = 0.0
                state.head_down_start = None

        # Eye closure counting (rolling window)
        if eye_state == "Possibly closed":
            if now - state.last_eye_close > 1.0:   # de-bounce 1 s
                state.eye_close_count += 1
                state.last_eye_close = now
        # Decay old close events outside rolling window
        # (simple approximation: reset counter if no close in window)
        if now - state.last_eye_close > state.eye_close_window_sec:
            state.eye_close_count = 0

        # Classify
        activity, conf = self._classifier.classify(
            head_direction, eye_state, confidence, ear,
            state.head_down_total_sec,
        )
        if activity != state.activity:
            state.activity_start = now
        state.activity    = activity
        state.confidence  = conf

        return state

    def remove_lost(self, active_ids: set):
        """Remove tracking states for IDs no longer active."""
        for tid in list(self._states.keys()):
            if tid not in active_ids:
                del self._states[tid]

    def reset(self):
        self._states.clear()
