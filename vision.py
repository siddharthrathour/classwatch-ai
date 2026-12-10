"""
vision.py – Camera capture, face detection, head-pose estimation,
            eye-state analysis and anonymous tracker.

Uses MediaPipe FaceLandmarker (Tasks API, mediapipe >= 1.0).
Requires models/face_landmarker.task – download with:
    python download_model.py

Head pose: solvePnP with 6 canonical landmarks.
Eye state: Eye Aspect Ratio (EAR) with temporal smoothing.
Tracker: IoU-based anonymous ID assignment.
"""

import math
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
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

DET_CONF   = CFG.get("detection", {}).get("min_detection_confidence", 0.5)
TRACK_CONF = CFG.get("detection", {}).get("min_tracking_confidence", 0.5)
MAX_FACES  = CFG.get("detection", {}).get("max_faces", 30)

HP = CFG.get("head_pose", {})
FRONT_YAW   = HP.get("front_yaw_threshold", 25)
SIDE_YAW    = HP.get("side_yaw_threshold", 35)
DOWN_PITCH  = HP.get("down_pitch_threshold", 20)
UP_PITCH    = HP.get("up_pitch_threshold", -15)

EYE_THRESH  = CFG.get("eye", {}).get("ear_threshold", 0.20)
EYE_SMOOTH  = CFG.get("eye", {}).get("smoothing_window", 5)

MAX_LOST    = CFG.get("tracking", {}).get("max_lost_frames", 30)
IOU_THRESH  = CFG.get("tracking", {}).get("iou_threshold", 0.3)

MODEL_PATH  = Path(__file__).parent / "models" / "face_landmarker.task"

# ── MediaPipe Tasks API setup ─────────────────────────────────────────────────

_VisionRunningMode  = mp.tasks.vision.RunningMode
_FaceLandmarker     = mp.tasks.vision.FaceLandmarker
_FaceLandmarkerOpts = mp.tasks.vision.FaceLandmarkerOptions
_BaseOptions        = mp.tasks.BaseOptions

_face_landmarker: Optional[_FaceLandmarker] = None


def _get_landmarker() -> Optional[_FaceLandmarker]:
    """Lazy-initialise the FaceLandmarker. Returns None if model file missing."""
    global _face_landmarker
    if _face_landmarker is not None:
        return _face_landmarker
    if not MODEL_PATH.exists():
        # Try to auto-download
        try:
            from download_model import download
            download()
        except Exception:
            return None
    if not MODEL_PATH.exists():
        return None
    opts = _FaceLandmarkerOpts(
        base_options=_BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=_VisionRunningMode.IMAGE,
        num_faces=MAX_FACES,
        min_face_detection_confidence=DET_CONF,
        min_face_presence_confidence=DET_CONF,
        min_tracking_confidence=TRACK_CONF,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=True,
    )
    _face_landmarker = _FaceLandmarker.create_from_options(opts)
    return _face_landmarker


# ── 3-D model points for head-pose solvePnP ──────────────────────────────────
# Standard 6-point face model (mm scale, right-handed).
_MODEL_POINTS = np.array([
    [0.0,    0.0,    0.0  ],   # Nose tip              idx 1
    [0.0,   -330.0, -65.0 ],   # Chin                  idx 152
    [-225.0,  170.0, -135.0],  # Left eye outer corner idx 263
    [ 225.0,  170.0, -135.0],  # Right eye outer corner idx 33
    [-150.0, -150.0, -125.0],  # Left mouth corner     idx 287
    [ 150.0, -150.0, -125.0],  # Right mouth corner    idx 57
], dtype=np.float64)

_LANDMARK_IDS = [1, 152, 263, 33, 287, 57]

# EAR landmark indices (MediaPipe Face Mesh 468-point topology)
_LEFT_EYE  = [362, 385, 387, 263, 373, 380]
_RIGHT_EYE = [33,  160, 158, 133, 153, 144]

# Face crop target size for recognition
_CROP_SIZE = 128


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class FaceResult:
    tracking_id: str
    bbox: Tuple[int, int, int, int]        # x, y, w, h
    yaw: float
    pitch: float
    roll: float
    head_direction: str
    eye_state: str
    ear: float
    confidence: float
    landmarks_px: Optional[np.ndarray] = None   # (N, 2) pixel coords
    face_crop: Optional[np.ndarray] = None       # cropped face BGR ~128x128


@dataclass
class TrackedFace:
    tracking_id: str
    bbox: Tuple[int, int, int, int]
    lost_frames: int = 0
    ear_history: deque = field(default_factory=lambda: deque(maxlen=EYE_SMOOTH))


# ── EAR ───────────────────────────────────────────────────────────────────────

def _ear(landmarks_px: np.ndarray, indices: List[int]) -> float:
    pts = landmarks_px[indices]
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])
    if C < 1e-6:
        return 0.0
    return (A + B) / (2.0 * C)


# ── Head direction ─────────────────────────────────────────────────────────────

def _classify_head(yaw: float, pitch: float) -> str:
    if math.isnan(yaw) or math.isnan(pitch):
        return "Unknown"
    if pitch > DOWN_PITCH:
        return "Head down"
    if pitch < UP_PITCH:
        return "Head up"
    if abs(yaw) <= FRONT_YAW:
        return "Front"
    return "Right" if yaw > 0 else "Left"


# ── IoU ───────────────────────────────────────────────────────────────────────

def _iou(a: Tuple, b: Tuple) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix  = max(ax, bx);       iy  = max(ay, by)
    ix2 = min(ax+aw, bx+bw); iy2 = min(ay+ah, by+bh)
    if ix2 <= ix or iy2 <= iy:
        return 0.0
    inter = (ix2-ix) * (iy2-iy)
    union = aw*ah + bw*bh - inter
    return inter / union if union > 0 else 0.0


# ── Tracker ───────────────────────────────────────────────────────────────────

class FaceTracker:
    def __init__(self):
        self._tracked: Dict[str, TrackedFace] = {}

    def update(self, detections: List[Tuple]) -> Dict[str, TrackedFace]:
        for tf in self._tracked.values():
            tf.lost_frames += 1

        unmatched_det = list(range(len(detections)))

        for tid, tf in list(self._tracked.items()):
            best_iou, best_det = IOU_THRESH, None
            for di in unmatched_det:
                score = _iou(tf.bbox, detections[di])
                if score > best_iou:
                    best_iou, best_det = score, di
            if best_det is not None:
                tf.bbox = detections[best_det]
                tf.lost_frames = 0
                unmatched_det.remove(best_det)

        for di in unmatched_det:
            new_id = f"P{uuid.uuid4().hex[:6].upper()}"
            self._tracked[new_id] = TrackedFace(tracking_id=new_id, bbox=detections[di])

        self._tracked = {
            tid: tf for tid, tf in self._tracked.items()
            if tf.lost_frames <= MAX_LOST
        }
        return self._tracked

    def reset(self):
        self._tracked.clear()


# ── Main processing ───────────────────────────────────────────────────────────

_global_tracker = FaceTracker()


def _extract_face_crop(frame: np.ndarray, bbox: Tuple[int, int, int, int],
                       extra_pad: int = 10) -> Optional[np.ndarray]:
    """Return a 128x128 BGR crop of the face region, or None on failure."""
    h, w = frame.shape[:2]
    x, y, fw, fh = bbox
    # Add extra padding around the already-padded bbox for better recognition
    x1 = max(0, x - extra_pad)
    y1 = max(0, y - extra_pad)
    x2 = min(w, x + fw + extra_pad)
    y2 = min(h, y + fh + extra_pad)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (_CROP_SIZE, _CROP_SIZE), interpolation=cv2.INTER_LINEAR)


def process_frame(frame: np.ndarray, tracker: Optional[FaceTracker] = None) -> List[FaceResult]:
    """
    Detect faces in frame, estimate head pose and eye state,
    update tracker, return FaceResult list.
    Falls back to empty list if model not loaded.
    """
    if tracker is None:
        tracker = _global_tracker

    landmarker = _get_landmarker()
    if landmarker is None:
        tracker.update([])
        return []

    h, w = frame.shape[:2]
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    detection_result = landmarker.detect(mp_img)

    face_lm_list = detection_result.face_landmarks          # list of list of NormalizedLandmark
    transform_list = detection_result.facial_transformation_matrixes  # list of 4x4 matrix or None

    if not face_lm_list:
        tracker.update([])
        return []

    focal = w
    cx, cy = w / 2.0, h / 2.0
    cam_matrix = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    detections = []
    raw_data   = []

    for face_lms in face_lm_list:
        pts = np.array([[lm.x * w, lm.y * h] for lm in face_lms], dtype=np.float64)

        # Bounding box
        xs, ys = pts[:, 0], pts[:, 1]
        x1, y1 = int(np.min(xs)), int(np.min(ys))
        x2, y2 = int(np.max(xs)), int(np.max(ys))
        pad = 10
        bbox = (
            max(0, x1 - pad),
            max(0, y1 - pad),
            min(w, x2 + pad) - max(0, x1 - pad),
            min(h, y2 + pad) - max(0, y1 - pad),
        )
        detections.append(bbox)

        # Head pose via solvePnP
        image_points = np.array(
            [[face_lms[i].x * w, face_lms[i].y * h] for i in _LANDMARK_IDS],
            dtype=np.float64,
        )
        yaw = pitch = roll = float("nan")
        ok, rvec, tvec = cv2.solvePnP(
            _MODEL_POINTS, image_points, cam_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if ok:
            rmat, _ = cv2.Rodrigues(rvec)
            proj = np.hstack([rmat, tvec])
            _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(proj)
            pitch = float(euler[0, 0])
            yaw   = float(euler[1, 0])
            roll  = float(euler[2, 0])

        head_dir = _classify_head(yaw, pitch)

        # EAR — guard against insufficient landmarks
        avg_ear = 0.0
        if len(pts) > max(max(_LEFT_EYE), max(_RIGHT_EYE)):
            left_ear  = _ear(pts, _LEFT_EYE)
            right_ear = _ear(pts, _RIGHT_EYE)
            avg_ear   = (left_ear + right_ear) / 2.0

        # Confidence: fraction of landmarks with valid normalised coords
        conf = sum(1 for lm in face_lms if 0.0 <= lm.x <= 1.0 and 0.0 <= lm.y <= 1.0) / max(len(face_lms), 1)

        raw_data.append((bbox, yaw, pitch, roll, head_dir, avg_ear, pts, conf))

    active_tracks = tracker.update(detections)

    # Map detection index → tracking ID by IoU
    assigned_tids: Dict[int, str] = {}
    for tid, tf in active_tracks.items():
        if tf.lost_frames > 0:
            continue
        for i, (bbox, *_) in enumerate(raw_data):
            if i in assigned_tids:
                continue
            if _iou(tf.bbox, bbox) > IOU_THRESH * 0.5:
                assigned_tids[i] = tid
                break

    results: List[FaceResult] = []
    for i, (bbox, yaw, pitch, roll, head_dir, avg_ear, pts, conf) in enumerate(raw_data):
        tid = assigned_tids.get(i, f"P{uuid.uuid4().hex[:6].upper()}")
        tf  = active_tracks.get(tid)
        if tf is not None:
            tf.ear_history.append(avg_ear)
            smoothed_ear = float(np.mean(tf.ear_history))
        else:
            smoothed_ear = avg_ear

        if smoothed_ear < EYE_THRESH and smoothed_ear > 0:
            eye_state = "Possibly closed"
        elif smoothed_ear > 0:
            eye_state = "Open"
        else:
            eye_state = "Unknown"

        # Extract face crop for recognition
        face_crop = _extract_face_crop(frame, bbox)

        results.append(FaceResult(
            tracking_id=tid,
            bbox=bbox,
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            head_direction=head_dir,
            eye_state=eye_state,
            ear=smoothed_ear,
            confidence=conf,
            landmarks_px=pts,
            face_crop=face_crop,
        ))

    return results


# ── Annotation ────────────────────────────────────────────────────────────────

def annotate_frame(frame: np.ndarray, faces: List[FaceResult],
                   recognition_labels: Optional[Dict[str, str]] = None) -> np.ndarray:
    """
    Draw bounding boxes and labels on a copy of frame.

    recognition_labels: optional dict mapping tracking_id → display label
                        (e.g. "Alice / R001"). When provided and recognition
                        is enabled, this replaces the anonymous tracking ID.
    """
    out = frame.copy()
    colour_map = {
        "Front":     (0, 220, 0),
        "Left":      (0, 165, 255),
        "Right":     (0, 165, 255),
        "Head down": (0, 0, 255),
        "Head up":   (255, 165, 0),
        "Unknown":   (180, 180, 180),
    }
    for f in faces:
        x, y, fw, fh = f.bbox
        colour = colour_map.get(f.head_direction, (180, 180, 180))
        cv2.rectangle(out, (x, y), (x + fw, y + fh), colour, 2)
        label = (recognition_labels or {}).get(f.tracking_id, f.tracking_id)
        cv2.putText(out, label, (x, max(y - 10, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
        cv2.putText(out, f"{f.head_direction} | {f.eye_state}",
                    (x, y + fh + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, colour, 1)
    cv2.putText(out, f"Detected: {len(faces)}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return out


# ── Camera helper ─────────────────────────────────────────────────────────────

def open_camera(source=None) -> cv2.VideoCapture:
    if source is None:
        source = CFG.get("camera", {}).get("default_source", 0)
    if isinstance(source, str) and source.strip().isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera/video source: {source!r}")
    fw = CFG.get("camera", {}).get("frame_width", 640)
    fh = CFG.get("camera", {}).get("frame_height", 480)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, fw)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, fh)
    return cap
