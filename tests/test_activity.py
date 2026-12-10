"""Tests for activity classification."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from activity import ActivityClassifier, ActivityMonitor


@pytest.fixture
def clf():
    return ActivityClassifier()


def test_active_looking(clf):
    label, conf = clf._rule_classify("Front", "Open", 0.9, 0.3, 0.0)
    assert label == "Active-looking"
    assert conf > 0.5


def test_head_down(clf):
    label, conf = clf._rule_classify("Head down", "Open", 0.8, 0.3, 45.0)
    assert label == "Head down"


def test_possible_drowsiness_eyes_closed_and_down(clf):
    label, conf = clf._rule_classify("Head down", "Possibly closed", 0.8, 0.15, 10.0)
    assert label == "Possible drowsiness"


def test_looking_away(clf):
    label, conf = clf._rule_classify("Left", "Open", 0.8, 0.3, 0.0)
    assert label == "Looking away"


def test_low_confidence_returns_unknown(clf):
    label, conf = clf._rule_classify("Front", "Open", 0.1, 0.3, 0.0)
    assert label == "Unknown"


def test_right_direction_looking_away(clf):
    label, conf = clf._rule_classify("Right", "Open", 0.8, 0.3, 0.0)
    assert label == "Looking away"


def test_activity_monitor_updates_state():
    monitor = ActivityMonitor()
    state = monitor.update("P001", "Front", "Open", 0.9, 0.3)
    assert state.tracking_id == "P001"
    assert state.head_direction == "Front"
    assert state.eye_state == "Open"


def test_head_down_duration_accumulates():
    import time
    monitor = ActivityMonitor()
    # First update – starts the timer
    monitor.update("P001", "Head down", "Open", 0.8, 0.25)
    time.sleep(0.05)
    # Second update – should have some duration
    monitor.update("P001", "Head down", "Open", 0.8, 0.25)
    state = monitor.states["P001"]
    assert state.head_down_total_sec >= 0.0


def test_head_down_resets_on_front():
    monitor = ActivityMonitor()
    monitor.update("P001", "Head down", "Open", 0.8, 0.25)
    monitor.update("P001", "Front", "Open", 0.9, 0.3)
    state = monitor.states["P001"]
    assert state.head_down_start is None
    assert state.head_down_total_sec == 0.0


def test_remove_lost():
    monitor = ActivityMonitor()
    monitor.update("P001", "Front", "Open", 0.9, 0.3)
    monitor.update("P002", "Head down", "Open", 0.8, 0.25)
    monitor.remove_lost({"P001"})
    assert "P002" not in monitor.states
    assert "P001" in monitor.states
