"""
database.py – SQLite persistence for ClassWatch AI.
All personally identifiable information is excluded by default.
Only anonymous tracking IDs and behavioural observations are stored.
"""

import sqlite3
import threading
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

import yaml

_lock = threading.Lock()

def _load_db_path() -> str:
    cfg_path = Path(__file__).parent / "config.yaml"
    if cfg_path.exists():
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        return cfg.get("database", {}).get("path", "data/classwatch.db")
    return "data/classwatch.db"


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    if db_path is None:
        db_path = _load_db_path()
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    """Create all tables if they do not exist."""
    conn = get_connection(db_path)
    with _lock, conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at  TEXT NOT NULL,
            ended_at    TEXT,
            label       TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS participants (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id      INTEGER NOT NULL REFERENCES sessions(id),
            tracking_id     TEXT NOT NULL,
            first_seen_at   TEXT NOT NULL,
            last_seen_at    TEXT NOT NULL,
            total_present_sec REAL DEFAULT 0,
            attendance_status TEXT DEFAULT 'Insufficient observation'
        );

        CREATE TABLE IF NOT EXISTS activity_observations (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id      INTEGER NOT NULL REFERENCES sessions(id),
            tracking_id     TEXT NOT NULL,
            observed_at     TEXT NOT NULL,
            head_direction  TEXT,
            eye_state       TEXT,
            activity        TEXT,
            confidence      REAL
        );

        CREATE TABLE IF NOT EXISTS alerts (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id      INTEGER NOT NULL REFERENCES sessions(id),
            tracking_id     TEXT NOT NULL,
            alert_type      TEXT NOT NULL,
            triggered_at    TEXT NOT NULL,
            duration_sec    REAL,
            message         TEXT,
            acknowledged    INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS attendance_summaries (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id      INTEGER NOT NULL REFERENCES sessions(id),
            tracking_id     TEXT NOT NULL,
            present_sec     REAL,
            status          TEXT,
            teacher_confirmed INTEGER DEFAULT 0,
            exported_at     TEXT
        );

        CREATE TABLE IF NOT EXISTS students (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            name            TEXT NOT NULL,
            roll_number     TEXT NOT NULL UNIQUE,
            enrolled_at     TEXT NOT NULL,
            face_encoding   TEXT NOT NULL,
            photo           BLOB
        );

        CREATE TABLE IF NOT EXISTS recognition_events (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id      INTEGER NOT NULL,
            student_id      INTEGER NOT NULL,
            name            TEXT NOT NULL,
            roll_number     TEXT NOT NULL,
            first_seen_at   TEXT NOT NULL,
            last_seen_at    TEXT NOT NULL,
            duration_sec    REAL DEFAULT 0,
            status          TEXT DEFAULT 'In Progress'
        );
        """)
    conn.close()


# ── Session helpers ──────────────────────────────────────────────────────────

def start_session(label: str = "", db_path: Optional[str] = None) -> int:
    conn = get_connection(db_path)
    with _lock, conn:
        cur = conn.execute(
            "INSERT INTO sessions (started_at, label) VALUES (?, ?)",
            (_now_iso(), label),
        )
        return cur.lastrowid


def end_session(session_id: int, db_path: Optional[str] = None) -> None:
    conn = get_connection(db_path)
    with _lock, conn:
        conn.execute(
            "UPDATE sessions SET ended_at=? WHERE id=?",
            (_now_iso(), session_id),
        )


def get_sessions(db_path: Optional[str] = None):
    conn = get_connection(db_path)
    rows = conn.execute(
        "SELECT * FROM sessions ORDER BY started_at DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── Participant helpers ───────────────────────────────────────────────────────

def upsert_participant(
    session_id: int,
    tracking_id: str,
    total_present_sec: float,
    attendance_status: str,
    db_path: Optional[str] = None,
) -> None:
    conn = get_connection(db_path)
    now = _now_iso()
    with _lock, conn:
        existing = conn.execute(
            "SELECT id FROM participants WHERE session_id=? AND tracking_id=?",
            (session_id, tracking_id),
        ).fetchone()
        if existing:
            conn.execute(
                """UPDATE participants
                   SET last_seen_at=?, total_present_sec=?, attendance_status=?
                   WHERE session_id=? AND tracking_id=?""",
                (now, total_present_sec, attendance_status, session_id, tracking_id),
            )
        else:
            conn.execute(
                """INSERT INTO participants
                   (session_id, tracking_id, first_seen_at, last_seen_at,
                    total_present_sec, attendance_status)
                   VALUES (?,?,?,?,?,?)""",
                (session_id, tracking_id, now, now, total_present_sec, attendance_status),
            )


def get_participants(session_id: int, db_path: Optional[str] = None):
    conn = get_connection(db_path)
    rows = conn.execute(
        "SELECT * FROM participants WHERE session_id=?", (session_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── Activity observation helpers ─────────────────────────────────────────────

def insert_observation(
    session_id: int,
    tracking_id: str,
    head_direction: str,
    eye_state: str,
    activity: str,
    confidence: float,
    db_path: Optional[str] = None,
) -> None:
    conn = get_connection(db_path)
    with _lock, conn:
        conn.execute(
            """INSERT INTO activity_observations
               (session_id, tracking_id, observed_at, head_direction, eye_state, activity, confidence)
               VALUES (?,?,?,?,?,?,?)""",
            (
                session_id,
                tracking_id,
                _now_iso(),
                head_direction,
                eye_state,
                activity,
                confidence,
            ),
        )


def get_observations(session_id: int, db_path: Optional[str] = None):
    conn = get_connection(db_path)
    rows = conn.execute(
        "SELECT * FROM activity_observations WHERE session_id=? ORDER BY observed_at DESC LIMIT 500",
        (session_id,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── Alert helpers ─────────────────────────────────────────────────────────────

def insert_alert(
    session_id: int,
    tracking_id: str,
    alert_type: str,
    duration_sec: float,
    message: str,
    db_path: Optional[str] = None,
) -> int:
    conn = get_connection(db_path)
    with _lock, conn:
        cur = conn.execute(
            """INSERT INTO alerts
               (session_id, tracking_id, alert_type, triggered_at, duration_sec, message)
               VALUES (?,?,?,?,?,?)""",
            (
                session_id,
                tracking_id,
                alert_type,
                _now_iso(),
                duration_sec,
                message,
            ),
        )
        return cur.lastrowid


def acknowledge_alert(alert_id: int, db_path: Optional[str] = None) -> None:
    conn = get_connection(db_path)
    with _lock, conn:
        conn.execute(
            "UPDATE alerts SET acknowledged=1 WHERE id=?", (alert_id,)
        )


def get_alerts(session_id: int, db_path: Optional[str] = None):
    conn = get_connection(db_path)
    rows = conn.execute(
        "SELECT * FROM alerts WHERE session_id=? ORDER BY triggered_at DESC",
        (session_id,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── Attendance summary helpers ────────────────────────────────────────────────

def save_attendance_summary(
    session_id: int,
    tracking_id: str,
    present_sec: float,
    status: str,
    teacher_confirmed: bool = False,
    db_path: Optional[str] = None,
) -> None:
    conn = get_connection(db_path)
    with _lock, conn:
        existing = conn.execute(
            "SELECT id FROM attendance_summaries WHERE session_id=? AND tracking_id=?",
            (session_id, tracking_id),
        ).fetchone()
        if existing:
            conn.execute(
                """UPDATE attendance_summaries
                   SET present_sec=?, status=?, teacher_confirmed=?
                   WHERE session_id=? AND tracking_id=?""",
                (present_sec, status, int(teacher_confirmed), session_id, tracking_id),
            )
        else:
            conn.execute(
                """INSERT INTO attendance_summaries
                   (session_id, tracking_id, present_sec, status, teacher_confirmed)
                   VALUES (?,?,?,?,?)""",
                (session_id, tracking_id, present_sec, status, int(teacher_confirmed)),
            )


def get_attendance_summary(session_id: int, db_path: Optional[str] = None):
    conn = get_connection(db_path)
    rows = conn.execute(
        "SELECT * FROM attendance_summaries WHERE session_id=?", (session_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── Student / face-recognition helpers ───────────────────────────────────────

def enroll_student(
    name: str,
    roll_number: str,
    face_encoding,          # list[float] or JSON string
    photo_bytes: Optional[bytes] = None,
    db_path: Optional[str] = None,
) -> int:
    """Insert or replace a student record. Returns the student row id."""
    import json as _json
    if not isinstance(face_encoding, str):
        encoding_json = _json.dumps(face_encoding)
    else:
        encoding_json = face_encoding

    conn = get_connection(db_path)
    with _lock, conn:
        # Check if roll_number already exists; update instead of insert.
        existing = conn.execute(
            "SELECT id FROM students WHERE roll_number=?", (roll_number,)
        ).fetchone()
        if existing:
            conn.execute(
                """UPDATE students
                   SET name=?, enrolled_at=?, face_encoding=?, photo=?
                   WHERE roll_number=?""",
                (name, _now_iso(), encoding_json, photo_bytes, roll_number),
            )
            return existing["id"]
        cur = conn.execute(
            """INSERT INTO students (name, roll_number, enrolled_at, face_encoding, photo)
               VALUES (?, ?, ?, ?, ?)""",
            (name, roll_number, _now_iso(), encoding_json, photo_bytes),
        )
        return cur.lastrowid


def get_all_students(db_path: Optional[str] = None):
    """Return all enrolled students as a list of dicts (without photo blob)."""
    conn = get_connection(db_path)
    rows = conn.execute(
        "SELECT id, name, roll_number, enrolled_at, face_encoding FROM students"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_student(student_id: int, db_path: Optional[str] = None) -> None:
    conn = get_connection(db_path)
    with _lock, conn:
        conn.execute("DELETE FROM students WHERE id=?", (student_id,))


def upsert_recognition_event(
    session_id: int,
    student_id: int,
    name: str,
    roll_number: str,
    status: str,
    duration_sec: float,
    db_path: Optional[str] = None,
) -> None:
    """Insert or update a recognition event for the given student in this session."""
    now = _now_iso()
    conn = get_connection(db_path)
    with _lock, conn:
        existing = conn.execute(
            "SELECT id, first_seen_at FROM recognition_events WHERE session_id=? AND student_id=?",
            (session_id, student_id),
        ).fetchone()
        if existing:
            conn.execute(
                """UPDATE recognition_events
                   SET last_seen_at=?, duration_sec=?, status=?, name=?, roll_number=?
                   WHERE session_id=? AND student_id=?""",
                (now, duration_sec, status, name, roll_number, session_id, student_id),
            )
        else:
            conn.execute(
                """INSERT INTO recognition_events
                   (session_id, student_id, name, roll_number, first_seen_at, last_seen_at, duration_sec, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (session_id, student_id, name, roll_number, now, now, duration_sec, status),
            )


def get_recognition_events(session_id: int, db_path: Optional[str] = None):
    conn = get_connection(db_path)
    rows = conn.execute(
        "SELECT * FROM recognition_events WHERE session_id=? ORDER BY first_seen_at",
        (session_id,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]
