"""
Tests for vision utilities.
These tests cover pure-logic functions that do NOT require a webcam or
the MediaPipe model file.  process_frame() requires both and is excluded
from the automated test suite (run manually with a webcam/video).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest

# Import only the pure functions – avoid triggering MediaPipe init at module level
from vision import (
    _classify_head,
    _iou,
    _ear,
    FaceTracker,
    annotate_frame,
    FaceResult,
    open_camera,
    MAX_LOST,
)


# ── _classify_head ────────────────────────────────────────────────────────────

def test_classify_head_front():
    assert _classify_head(0.0, 0.0) == "Front"

def test_classify_head_down():
    assert _classify_head(0.0, 25.0) == "Head down"

def test_classify_head_up():
    assert _classify_head(0.0, -20.0) == "Head up"

def test_classify_head_left():
    assert _classify_head(-30.0, 0.0) == "Left"

def test_classify_head_right():
    assert _classify_head(30.0, 0.0) == "Right"

def test_classify_head_nan():
    assert _classify_head(float("nan"), float("nan")) == "Unknown"


# ── _iou ──────────────────────────────────────────────────────────────────────

def test_iou_no_overlap():
    assert _iou((0, 0, 10, 10), (20, 20, 10, 10)) == 0.0

def test_iou_full_overlap():
    assert abs(_iou((0, 0, 10, 10), (0, 0, 10, 10)) - 1.0) < 1e-6

def test_iou_partial():
    score = _iou((0, 0, 10, 10), (5, 5, 10, 10))
    assert 0.0 < score < 1.0

def test_iou_touching_edge():
    # Boxes touch at edge but don't overlap
    assert _iou((0, 0, 10, 10), (10, 0, 10, 10)) == 0.0


# ── _ear ──────────────────────────────────────────────────────────────────────

def test_ear_open_eye():
    # Synthetic wide-open eye shape
    pts = np.zeros((478, 2), dtype=np.float64)
    indices = [0, 1, 2, 3, 4, 5]
    pts[0] = [0, 5]   # outer left
    pts[3] = [10, 5]  # outer right
    pts[1] = [2, 7]   # top left
    pts[5] = [2, 3]   # bottom left
    pts[2] = [8, 7]   # top right
    pts[4] = [8, 3]   # bottom right
    ear_val = _ear(pts, indices)
    assert ear_val > 0.0

def test_ear_closed_eye():
    # Flat eye (top == bottom) → EAR near 0
    pts = np.zeros((478, 2), dtype=np.float64)
    indices = [0, 1, 2, 3, 4, 5]
    pts[0] = [0, 5]; pts[3] = [10, 5]
    pts[1] = [2, 5]; pts[5] = [2, 5]
    pts[2] = [8, 5]; pts[4] = [8, 5]
    ear_val = _ear(pts, indices)
    assert ear_val < 0.05

def test_ear_zero_width():
    pts = np.zeros((478, 2), dtype=np.float64)
    indices = [0, 1, 2, 3, 4, 5]
    # All points at same x → zero horizontal distance
    ear_val = _ear(pts, indices)
    assert ear_val == 0.0


# ── FaceTracker ───────────────────────────────────────────────────────────────

def test_tracker_new_detection():
    tracker = FaceTracker()
    active = tracker.update([(10, 10, 50, 50)])
    assert len(active) == 1

def test_tracker_two_detections():
    tracker = FaceTracker()
    active = tracker.update([(0, 0, 50, 50), (100, 100, 50, 50)])
    assert len(active) == 2

def test_tracker_id_persistence():
    tracker = FaceTracker()
    active1 = tracker.update([(10, 10, 50, 50)])
    tid1 = list(active1.keys())[0]
    # Same bbox next frame
    active2 = tracker.update([(12, 12, 50, 50)])
    tid2 = list(active2.keys())[0]
    assert tid1 == tid2

def test_tracker_ages_out():
    tracker = FaceTracker()
    tracker.update([(0, 0, 50, 50)])
    for _ in range(MAX_LOST + 2):
        tracker.update([])
    assert len(tracker._tracked) == 0

def test_tracker_reset():
    tracker = FaceTracker()
    tracker.update([(0, 0, 50, 50)])
    tracker.reset()
    assert len(tracker._tracked) == 0

def test_tracker_new_id_on_different_position():
    tracker = FaceTracker()
    tracker.update([(0, 0, 50, 50)])
    # Age out the first track completely
    for _ in range(MAX_LOST + 2):
        tracker.update([])
    # Now add a far-away detection — should create a fresh track
    active = tracker.update([(400, 400, 50, 50)])
    assert len(active) == 1


# ── annotate_frame ────────────────────────────────────────────────────────────

def test_annotate_frame_no_faces():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = annotate_frame(frame, [])
    assert result.shape == frame.shape

def test_annotate_frame_with_face():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    face = FaceResult(
        tracking_id="PTEST1",
        bbox=(50, 50, 100, 100),
        yaw=0.0, pitch=0.0, roll=0.0,
        head_direction="Front",
        eye_state="Open",
        ear=0.3,
        confidence=0.9,
    )
    result = annotate_frame(frame, [face])
    assert result.shape == frame.shape
    # Frame should be modified (not all zeros after annotation)
    assert not np.array_equal(result, frame)


# ── open_camera ───────────────────────────────────────────────────────────────

def test_open_camera_invalid_path():
    with pytest.raises(RuntimeError):
        open_camera("/nonexistent/video.mp4")

def test_open_camera_invalid_string_path():
    with pytest.raises(RuntimeError):
        open_camera("definitely_not_a_real_file.avi")
