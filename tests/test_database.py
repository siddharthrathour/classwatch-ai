"""Tests for database operations."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import os
import tempfile
import pytest
import database as db


@pytest.fixture
def tmp_db(tmp_path):
    p = str(tmp_path / "test.db")
    db.init_db(p)
    return p


def test_init_creates_tables(tmp_db):
    conn = db.get_connection(tmp_db)
    tables = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()
    names = {r[0] for r in tables}
    expected = {"sessions", "participants", "activity_observations", "alerts", "attendance_summaries"}
    assert expected.issubset(names)


def test_start_and_end_session(tmp_db):
    sid = db.start_session(label="Test", db_path=tmp_db)
    assert isinstance(sid, int)
    db.end_session(sid, db_path=tmp_db)
    sessions = db.get_sessions(tmp_db)
    s = next(x for x in sessions if x["id"] == sid)
    assert s["ended_at"] is not None


def test_upsert_and_get_participant(tmp_db):
    sid = db.start_session(db_path=tmp_db)
    db.upsert_participant(sid, "P001", 120.0, "Present", db_path=tmp_db)
    participants = db.get_participants(sid, tmp_db)
    assert len(participants) == 1
    assert participants[0]["tracking_id"] == "P001"


def test_upsert_participant_updates(tmp_db):
    sid = db.start_session(db_path=tmp_db)
    db.upsert_participant(sid, "P001", 60.0, "Insufficient observation", db_path=tmp_db)
    db.upsert_participant(sid, "P001", 300.0, "Present", db_path=tmp_db)
    participants = db.get_participants(sid, tmp_db)
    assert len(participants) == 1
    assert participants[0]["attendance_status"] == "Present"


def test_insert_and_get_observation(tmp_db):
    sid = db.start_session(db_path=tmp_db)
    db.insert_observation(sid, "P001", "Front", "Open", "Active-looking", 0.9, db_path=tmp_db)
    obs = db.get_observations(sid, tmp_db)
    assert len(obs) >= 1
    assert obs[0]["activity"] == "Active-looking"


def test_insert_and_get_alert(tmp_db):
    sid = db.start_session(db_path=tmp_db)
    aid = db.insert_alert(sid, "P001", "head_down_warning", 95.0, "Test alert", db_path=tmp_db)
    assert isinstance(aid, int)
    alerts = db.get_alerts(sid, tmp_db)
    assert any(a["id"] == aid for a in alerts)


def test_acknowledge_alert(tmp_db):
    sid = db.start_session(db_path=tmp_db)
    aid = db.insert_alert(sid, "P001", "head_down_warning", 95.0, "Test", db_path=tmp_db)
    db.acknowledge_alert(aid, db_path=tmp_db)
    alerts = db.get_alerts(sid, tmp_db)
    a = next(x for x in alerts if x["id"] == aid)
    assert a["acknowledged"] == 1


def test_save_and_get_attendance_summary(tmp_db):
    sid = db.start_session(db_path=tmp_db)
    db.save_attendance_summary(sid, "P001", 300.0, "Present", True, db_path=tmp_db)
    summaries = db.get_attendance_summary(sid, tmp_db)
    assert len(summaries) == 1
    assert summaries[0]["status"] == "Present"
    assert summaries[0]["teacher_confirmed"] == 1
