"""Tests for attendance tracking and CSV export."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import csv
import io
import pytest
from attendance import AttendanceManager, fmt_duration


def _make_mgr():
    return AttendanceManager(session_start=time.monotonic())


def test_first_appearance_creates_participant():
    mgr = _make_mgr()
    mgr.update(["P001"])
    assert "P001" in mgr.participants


def test_presence_accumulates():
    mgr = _make_mgr()
    mgr.update(["P001"])
    time.sleep(0.12)
    mgr.update(["P001"])
    assert mgr.participants["P001"].presence_sec > 0


def test_multiple_participants():
    mgr = _make_mgr()
    mgr.update(["PA", "PB", "PC"])
    assert len(mgr.participants) == 3


def test_status_insufficient_for_new_participant():
    mgr = _make_mgr()
    mgr.update(["P001"])
    p = mgr.participants["P001"]
    # Presence is well below minimum → Insufficient observation
    assert p.status == "Insufficient observation"


def test_teacher_override():
    mgr = _make_mgr()
    mgr.update(["P001"])
    mgr.confirm_attendance("P001", "Present")
    p = mgr.participants["P001"]
    assert p.teacher_confirmed is True
    assert p.effective_status() == "Present"


def test_csv_export_columns():
    mgr = _make_mgr()
    mgr.update(["P001", "P002"])
    csv_str = mgr.export_csv()
    reader = csv.DictReader(io.StringIO(csv_str))
    rows = list(reader)
    assert len(rows) == 2
    expected_cols = {"tracking_id", "presence_sec", "presence_min",
                     "suggested_status", "teacher_confirmed", "effective_status"}
    assert expected_cols.issubset(set(reader.fieldnames))


def test_csv_export_tracking_ids():
    mgr = _make_mgr()
    mgr.update(["PABC", "PXYZ"])
    csv_str = mgr.export_csv()
    assert "PABC" in csv_str
    assert "PXYZ" in csv_str


def test_fmt_duration():
    assert fmt_duration(0) == "0m 00s"
    assert fmt_duration(61) == "1m 01s"
    assert fmt_duration(3661) == "1h 01m 01s"


def test_session_duration():
    mgr = _make_mgr()
    time.sleep(0.05)
    assert mgr.session_duration_sec >= 0.04


def test_end_session_freezes_duration():
    mgr = _make_mgr()
    time.sleep(0.05)
    mgr.end_session()
    d1 = mgr.session_duration_sec
    time.sleep(0.05)
    d2 = mgr.session_duration_sec
    assert abs(d1 - d2) < 0.01
