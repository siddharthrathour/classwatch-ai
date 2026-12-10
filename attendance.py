"""
attendance.py – Attendance tracking and CSV export.

Design decisions:
- Anonymous tracking IDs only; no face recognition by default.
- A face temporarily leaving the frame does NOT mark the student absent.
- Teacher must confirm attendance suggestions manually.
- Minimum presence threshold before suggesting "Present".
"""

import csv
import io
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import yaml

# ── Config ────────────────────────────────────────────────────────────────────

def _load_cfg() -> dict:
    cfg_path = Path(__file__).parent / "config.yaml"
    if cfg_path.exists():
        with open(cfg_path) as f:
            return yaml.safe_load(f) or {}
    return {}

CFG = _load_cfg()
_A = CFG.get("attendance", {})
MIN_PRESENCE_SEC  = _A.get("min_presence_sec", 10)
REAPPEAR_WIN_SEC  = _A.get("reappearance_window_sec", 120)

STATUSES = {
    "Present":                "Sufficient presence observed",
    "Attendance review":      "Intermittent or borderline presence",
    "Insufficient observation": "Too little time observed to suggest attendance",
}

# ── Participant record ────────────────────────────────────────────────────────

@dataclass
class Participant:
    tracking_id: str
    first_seen: float          = field(default_factory=time.monotonic)
    last_seen:  float          = field(default_factory=time.monotonic)
    presence_sec: float        = 0.0          # accumulated visible time
    _last_active_start: float  = field(default_factory=time.monotonic, repr=False)
    status:    str             = "Insufficient observation"
    teacher_confirmed: bool    = False
    teacher_override: Optional[str] = None    # manual override by teacher

    def mark_seen(self, now: Optional[float] = None):
        now = now or time.monotonic()
        interval = now - self.last_seen
        # Only accumulate presence if interval is plausible (< 10 s gap)
        if interval < 10.0:
            self.presence_sec += interval
        else:
            # Reappearance after gap: accumulate only continuation
            pass
        self.last_seen = now

    def effective_status(self) -> str:
        if self.teacher_override:
            return self.teacher_override
        return self.status


# ── Attendance manager ────────────────────────────────────────────────────────

class AttendanceManager:
    """
    Tracks all participants across a session.
    Suggests attendance statuses without automatic marking.
    """

    def __init__(self, session_start: Optional[float] = None):
        self._participants: Dict[str, Participant] = {}
        self._session_start: float = session_start or time.monotonic()
        self._session_end: Optional[float] = None

    @property
    def participants(self) -> Dict[str, Participant]:
        return self._participants

    @property
    def session_duration_sec(self) -> float:
        end = self._session_end or time.monotonic()
        return end - self._session_start

    def update(self, active_ids: List[str]):
        """Call once per frame with the list of currently visible tracking IDs."""
        now = time.monotonic()
        for tid in active_ids:
            if tid not in self._participants:
                self._participants[tid] = Participant(tracking_id=tid, first_seen=now, last_seen=now)
            else:
                self._participants[tid].mark_seen(now)
            self._update_status(self._participants[tid])

    def _update_status(self, p: Participant):
        if p.teacher_override:
            p.status = p.teacher_override
            return
        session_dur = self.session_duration_sec
        if session_dur < 1:
            return
        ratio = p.presence_sec / session_dur
        if p.presence_sec >= MIN_PRESENCE_SEC and ratio >= 0.5:
            p.status = "Present"
        elif p.presence_sec >= MIN_PRESENCE_SEC:
            p.status = "Attendance review"
        else:
            p.status = "Insufficient observation"

    def confirm_attendance(self, tracking_id: str, confirmed_status: str):
        """Teacher manually confirms or overrides a suggestion."""
        if tracking_id in self._participants:
            p = self._participants[tracking_id]
            p.teacher_confirmed = True
            p.teacher_override  = confirmed_status
            p.status = confirmed_status

    def end_session(self):
        self._session_end = time.monotonic()

    def get_summary(self) -> List[dict]:
        rows = []
        for tid, p in self._participants.items():
            rows.append({
                "tracking_id":        tid,
                "presence_sec":       round(p.presence_sec, 1),
                "presence_min":       round(p.presence_sec / 60, 2),
                "suggested_status":   p.status,
                "teacher_confirmed":  p.teacher_confirmed,
                "effective_status":   p.effective_status(),
            })
        rows.sort(key=lambda r: r["tracking_id"])
        return rows

    def export_csv(self, session_label: str = "") -> str:
        """Return attendance summary as a CSV string."""
        summary = self.get_summary()
        buf = io.StringIO()
        fieldnames = [
            "tracking_id", "presence_sec", "presence_min",
            "suggested_status", "teacher_confirmed", "effective_status",
        ]
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary:
            writer.writerow(row)
        return buf.getvalue()

    def reset(self):
        self._participants.clear()
        self._session_start = time.monotonic()
        self._session_end   = None


# ── Duration formatting helper ────────────────────────────────────────────────

def fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s   = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"
