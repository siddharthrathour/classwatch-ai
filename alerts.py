"""
alerts.py – Teacher recommendation alert generation.

Alerts are recommendations only.  They do not constitute proof of any
behaviour and must not be used for disciplinary action without teacher
review and confirmation.
"""

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

def _now_str() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S")

import yaml

# ── Config ────────────────────────────────────────────────────────────────────

def _load_cfg() -> dict:
    cfg_path = Path(__file__).parent / "config.yaml"
    if cfg_path.exists():
        with open(cfg_path) as f:
            return yaml.safe_load(f) or {}
    return {}

CFG = _load_cfg()
_AL = CFG.get("alerts", {})
COOLDOWN_SEC       = _AL.get("cooldown_sec", 60)
HEAD_DOWN_TRIG_SEC = _AL.get("head_down_trigger_sec", 90)
DROWSY_TRIG_SEC    = _AL.get("drowsy_trigger_sec", 30)
_T  = CFG.get("activity_thresholds", {})
WARN_SEC           = _T.get("head_down_warning_sec", 90)
SUST_SEC           = _T.get("head_down_sustained_sec", 180)
REVIEW_SEC         = 180   # teacher review threshold

ALERT_TYPES = {
    "head_down_warning":    "Head-down posture: Warning",
    "head_down_sustained":  "Head-down posture: Sustained inactivity",
    "head_down_review":     "Head-down posture: Teacher review recommended",
    "possible_drowsiness":  "Possible drowsiness indicator",
    "prolonged_away":       "Prolonged looking away",
}


# ── Alert record ──────────────────────────────────────────────────────────────

@dataclass
class Alert:
    alert_id: int
    tracking_id: str
    alert_type: str
    message: str
    triggered_at: float          = field(default_factory=time.monotonic)
    triggered_at_str: str        = field(default="")
    duration_sec: float          = 0.0
    acknowledged: bool           = False
    db_id: Optional[int]         = None

    def __post_init__(self):
        if not self.triggered_at_str:
            self.triggered_at_str = _now_str()


# ── Alert manager ─────────────────────────────────────────────────────────────

class AlertManager:
    """
    Generates, stores and manages teacher recommendation alerts.
    Applies per-(tracking_id, alert_type) cooldowns.
    """

    def __init__(self):
        self._alerts: List[Alert] = []
        self._next_id: int = 1
        # (tracking_id, alert_type) → last triggered monotonic time
        self._last_triggered: Dict[Tuple[str, str], float] = {}
        # Away duration tracker: tracking_id → start time
        self._away_start: Dict[str, Optional[float]] = {}

    @property
    def alerts(self) -> List[Alert]:
        return self._alerts

    @property
    def active_alerts(self) -> List[Alert]:
        return [a for a in self._alerts if not a.acknowledged]

    def _can_trigger(self, tracking_id: str, alert_type: str) -> bool:
        key = (tracking_id, alert_type)
        last = self._last_triggered.get(key, 0.0)
        return (time.monotonic() - last) >= COOLDOWN_SEC

    def _add_alert(
        self,
        tracking_id: str,
        alert_type: str,
        message: str,
        duration_sec: float,
        db_insert_fn=None,
        session_id: Optional[int] = None,
    ) -> Optional[Alert]:
        if not self._can_trigger(tracking_id, alert_type):
            return None
        alert = Alert(
            alert_id=self._next_id,
            tracking_id=tracking_id,
            alert_type=alert_type,
            message=message,
            duration_sec=duration_sec,
        )
        self._next_id += 1
        self._alerts.append(alert)
        self._last_triggered[(tracking_id, alert_type)] = time.monotonic()
        if db_insert_fn and session_id is not None:
            try:
                db_id = db_insert_fn(
                    session_id=session_id,
                    tracking_id=tracking_id,
                    alert_type=alert_type,
                    duration_sec=duration_sec,
                    message=message,
                )
                alert.db_id = db_id
            except Exception:
                pass
        return alert

    def evaluate(
        self,
        tracking_id: str,
        head_direction: str,
        eye_state: str,
        activity: str,
        head_down_sec: float,
        eye_close_count: int,
        db_insert_fn=None,
        session_id: Optional[int] = None,
    ) -> List[Alert]:
        """
        Evaluate the current state and generate alerts if thresholds are met.
        Returns list of newly generated alerts.
        """
        new_alerts = []

        # Head-down alerts (escalating levels)
        if head_direction == "Head down":
            if head_down_sec >= REVIEW_SEC:
                a = self._add_alert(
                    tracking_id, "head_down_review",
                    f"[{tracking_id}] Head-down posture for {int(head_down_sec)}s. "
                    f"Teacher review recommended. (This may indicate reading, note-taking or disengagement.)",
                    head_down_sec, db_insert_fn, session_id,
                )
                if a: new_alerts.append(a)
            elif head_down_sec >= WARN_SEC:
                a = self._add_alert(
                    tracking_id, "head_down_sustained",
                    f"[{tracking_id}] Sustained head-down posture for {int(head_down_sec)}s.",
                    head_down_sec, db_insert_fn, session_id,
                )
                if a: new_alerts.append(a)
            elif head_down_sec >= HEAD_DOWN_TRIG_SEC:
                a = self._add_alert(
                    tracking_id, "head_down_warning",
                    f"[{tracking_id}] Head-down posture detected for {int(head_down_sec)}s.",
                    head_down_sec, db_insert_fn, session_id,
                )
                if a: new_alerts.append(a)

        # Possible drowsiness (eye closure indicator)
        if activity == "Possible drowsiness":
            a = self._add_alert(
                tracking_id, "possible_drowsiness",
                f"[{tracking_id}] Possible drowsiness indicator. Eye closure events: {eye_close_count}. "
                f"Recommend teacher observation.",
                0.0, db_insert_fn, session_id,
            )
            if a: new_alerts.append(a)

        # Prolonged looking away
        now = time.monotonic()
        if head_direction in ("Left", "Right"):
            if tracking_id not in self._away_start or self._away_start[tracking_id] is None:
                self._away_start[tracking_id] = now
            elif now - self._away_start[tracking_id] >= 60.0:
                away_sec = now - self._away_start[tracking_id]
                a = self._add_alert(
                    tracking_id, "prolonged_away",
                    f"[{tracking_id}] Looking away for {int(away_sec)}s.",
                    away_sec, db_insert_fn, session_id,
                )
                if a: new_alerts.append(a)
        else:
            self._away_start[tracking_id] = None

        return new_alerts

    def acknowledge(self, alert_id: int, db_ack_fn=None):
        for a in self._alerts:
            if a.alert_id == alert_id:
                a.acknowledged = True
                if db_ack_fn and a.db_id:
                    try:
                        db_ack_fn(a.db_id)
                    except Exception:
                        pass
                return

    def acknowledge_all(self, db_ack_fn=None):
        for a in self._alerts:
            if not a.acknowledged:
                self.acknowledge(a.alert_id, db_ack_fn)

    def reset(self):
        self._alerts.clear()
        self._last_triggered.clear()
        self._away_start.clear()
        self._next_id = 1
