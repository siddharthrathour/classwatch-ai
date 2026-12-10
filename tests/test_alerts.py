"""Tests for alert generation and cooldown."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import pytest
from alerts import AlertManager


@pytest.fixture
def mgr():
    return AlertManager()


def _trigger_head_down(mgr, tid="P001", head_down_sec=100.0):
    return mgr.evaluate(
        tracking_id=tid,
        head_direction="Head down",
        eye_state="Open",
        activity="Head down",
        head_down_sec=head_down_sec,
        eye_close_count=0,
    )


def test_head_down_warning_triggers(mgr):
    alerts = _trigger_head_down(mgr, head_down_sec=95.0)
    types = [a.alert_type for a in alerts]
    assert any("head_down" in t for t in types)


def test_no_alert_below_threshold(mgr):
    alerts = _trigger_head_down(mgr, head_down_sec=20.0)
    assert len(alerts) == 0


def test_cooldown_prevents_duplicate(mgr):
    alerts1 = _trigger_head_down(mgr, head_down_sec=95.0)
    alerts2 = _trigger_head_down(mgr, head_down_sec=95.0)
    assert len(alerts1) > 0
    assert len(alerts2) == 0  # cooldown active


def test_drowsiness_alert(mgr):
    alerts = mgr.evaluate(
        tracking_id="P001",
        head_direction="Head down",
        eye_state="Possibly closed",
        activity="Possible drowsiness",
        head_down_sec=10.0,
        eye_close_count=5,
    )
    types = [a.alert_type for a in alerts]
    assert "possible_drowsiness" in types


def test_acknowledge_alert(mgr):
    alerts = _trigger_head_down(mgr, head_down_sec=100.0)
    assert len(alerts) > 0
    mgr.acknowledge(alerts[0].alert_id)
    assert alerts[0].acknowledged is True


def test_acknowledge_all(mgr):
    _trigger_head_down(mgr, tid="P001", head_down_sec=100.0)
    # Use different ID to bypass cooldown for P001 same type
    _trigger_head_down(mgr, tid="P002", head_down_sec=100.0)
    mgr.acknowledge_all()
    assert all(a.acknowledged for a in mgr.alerts)


def test_active_alerts_excludes_acknowledged(mgr):
    alerts = _trigger_head_down(mgr, head_down_sec=100.0)
    mgr.acknowledge(alerts[0].alert_id)
    assert len(mgr.active_alerts) == 0


def test_teacher_review_alert_level(mgr):
    alerts = _trigger_head_down(mgr, head_down_sec=200.0)
    types = [a.alert_type for a in alerts]
    assert "head_down_review" in types


def test_reset_clears_state(mgr):
    _trigger_head_down(mgr, head_down_sec=100.0)
    mgr.reset()
    assert len(mgr.alerts) == 0
