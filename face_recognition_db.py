"""
face_recognition_db.py – Student face enrollment and recognition for ClassWatch AI.

Uses the `face_recognition` library (wraps dlib) to compute 128-dimensional
face embeddings. All embeddings are stored as JSON blobs in SQLite via database.py.

NOTE: dlib requires CMake and C++ build tools.
  Windows:  Install Visual Studio Build Tools + cmake, then `pip install dlib`
  Linux:    `sudo apt-get install cmake libopenblas-dev liblapack-dev` then pip install dlib
  macOS:    `brew install cmake` then pip install dlib

Key design decisions:
  - Embeddings are loaded into memory once at startup for fast vectorised matching.
  - Matching uses numpy L2 distance across all enrolled students (handles 100+ in µs).
  - face_recognition is imported lazily so the rest of the app works even if dlib
    is not installed (recognition simply returns None when disabled).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import database as _db

logger = logging.getLogger(__name__)

# ── Types ─────────────────────────────────────────────────────────────────────

# In-memory cache: student_id → (name, roll_number, embedding ndarray)
_EmbeddingCache = Dict[int, Tuple[str, str, np.ndarray]]

_cache: _EmbeddingCache = {}
_cache_db_path: Optional[str] = None  # tracks which DB the cache was loaded from

# ── Lazy import of face_recognition ──────────────────────────────────────────

def _fr():
    """Return the face_recognition module, or raise ImportError with a helpful message."""
    try:
        import face_recognition as _face_rec
        return _face_rec
    except ImportError as exc:
        raise ImportError(
            "face_recognition / dlib is not installed. "
            "Install dlib first (requires cmake and C++ build tools), then:\n"
            "    pip install face-recognition\n"
            "See README for platform-specific instructions."
        ) from exc


# ── Embedding computation ─────────────────────────────────────────────────────

def compute_embedding(face_image_bgr: np.ndarray) -> Optional[np.ndarray]:
    """
    Compute a 128-d face embedding from a BGR image crop.

    Returns a 1-D numpy array of shape (128,), or None if no face is detected
    in the image (e.g. the crop is too small or contains no recognisable face).
    """
    if face_image_bgr is None or face_image_bgr.size == 0:
        return None

    fr = _fr()

    # face_recognition expects RGB
    rgb = cv2.cvtColor(face_image_bgr, cv2.COLOR_BGR2RGB)

    # Ensure image is large enough for dlib HOG detector (at least 70px)
    h, w = rgb.shape[:2]
    if h < 70 or w < 70:
        scale = max(70 / h, 70 / w)
        rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_LINEAR)

    locations = fr.face_locations(rgb, model="hog")
    if not locations:
        return None

    encodings = fr.face_encodings(rgb, known_face_locations=locations)
    if not encodings:
        return None

    # Return the first (largest) face embedding
    return np.array(encodings[0], dtype=np.float64)


# ── Database helpers (thin wrappers that keep cache in sync) ──────────────────

def load_embeddings(db_path: Optional[str] = None) -> _EmbeddingCache:
    """
    Load all enrolled student embeddings from the database into the in-memory cache.
    Returns the cache dict.  Call this at startup and after any enrollment changes.
    """
    global _cache, _cache_db_path
    _db.init_db(db_path)
    students = _db.get_all_students(db_path)
    cache: _EmbeddingCache = {}
    for s in students:
        try:
            enc = json.loads(s["face_encoding"])
            arr = np.array(enc, dtype=np.float64)
            if arr.shape == (128,):
                cache[s["id"]] = (s["name"], s["roll_number"], arr)
        except (json.JSONDecodeError, ValueError, KeyError) as exc:
            logger.warning("Skipping student id=%s due to bad encoding: %s", s.get("id"), exc)
    _cache = cache
    _cache_db_path = db_path
    logger.info("Loaded %d student embeddings from database.", len(_cache))
    return _cache


def enroll_student(
    name: str,
    roll_number: str,
    face_image_bgr: np.ndarray,
    db_path: Optional[str] = None,
    store_photo: bool = True,
) -> int:
    """
    Compute embedding from face_image_bgr, store it in the database, and
    update the in-memory cache.

    Parameters
    ----------
    name            : Student's full name.
    roll_number     : Unique roll/registration number.
    face_image_bgr  : BGR image that contains the student's face.
    db_path         : Optional path to the SQLite database.
    store_photo     : If True, store a 128×128 JPEG thumbnail alongside the embedding.

    Returns
    -------
    student_id (int) of the new or updated record.

    Raises
    ------
    ValueError  : If no face is detected in the provided image.
    ImportError : If face_recognition / dlib is not installed.
    """
    embedding = compute_embedding(face_image_bgr)
    if embedding is None:
        raise ValueError(
            f"No face detected in the enrollment image for '{name}' ({roll_number}). "
            "Please provide a clear, well-lit, front-facing photo."
        )

    # Optionally create a small thumbnail
    photo_bytes: Optional[bytes] = None
    if store_photo:
        thumb = cv2.resize(face_image_bgr, (128, 128), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            photo_bytes = buf.tobytes()

    encoding_json = json.dumps(embedding.tolist())
    student_id = _db.enroll_student(
        name=name,
        roll_number=roll_number,
        face_encoding=encoding_json,
        photo_bytes=photo_bytes,
        db_path=db_path,
    )

    # Keep in-memory cache in sync
    _cache[student_id] = (name, roll_number, embedding)
    logger.info("Enrolled student id=%d  name=%s  roll=%s", student_id, name, roll_number)
    return student_id


def remove_student(student_id: int, db_path: Optional[str] = None) -> None:
    """Remove a student from the database and evict them from the in-memory cache."""
    _db.delete_student(student_id, db_path)
    _cache.pop(student_id, None)
    logger.info("Removed student id=%d from database and cache.", student_id)


# ── Recognition ───────────────────────────────────────────────────────────────

def recognize_face(
    face_image_bgr: np.ndarray,
    threshold: float = 0.5,
    db_path: Optional[str] = None,
) -> Optional[Dict]:
    """
    Match face_image_bgr against all enrolled students.

    Uses vectorised numpy L2 distance across all embeddings in the cache.
    Handles 100 students in microseconds.

    Parameters
    ----------
    face_image_bgr : BGR image crop containing a face.
    threshold      : Maximum L2 distance to accept as a match (lower = stricter).
                     Typical face_recognition distances are 0.4–0.6 for the same
                     person. Default 0.5 is a reasonable balance.
    db_path        : If provided and cache is empty, load from this DB first.

    Returns
    -------
    dict with keys: student_id, name, roll_number, distance, confidence
    or None if no match found.

    confidence is computed as 1 - (distance / threshold), clamped to [0, 1].
    """
    # Ensure cache is populated
    if not _cache:
        if db_path is not None or _cache_db_path is not None:
            load_embeddings(db_path or _cache_db_path)
        if not _cache:
            return None  # no students enrolled

    query_embedding = compute_embedding(face_image_bgr)
    if query_embedding is None:
        return None

    # Vectorised L2 distance: shape (N,)
    ids   = list(_cache.keys())
    known = np.array([_cache[i][2] for i in ids])  # (N, 128)
    query = query_embedding                          # (128,)
    distances = np.linalg.norm(known - query, axis=1)

    best_idx  = int(np.argmin(distances))
    best_dist = float(distances[best_idx])

    if best_dist > threshold:
        return None

    student_id              = ids[best_idx]
    name, roll_number, _enc = _cache[student_id]

    # confidence: 1 at distance 0, 0 at distance == threshold
    confidence = float(np.clip(1.0 - best_dist / threshold, 0.0, 1.0))

    return {
        "student_id":  student_id,
        "name":        name,
        "roll_number": roll_number,
        "distance":    best_dist,
        "confidence":  confidence,
    }


# ── Convenience: bulk recognition on a list of face crops ────────────────────

def recognize_faces_bulk(
    face_images_bgr: List[np.ndarray],
    threshold: float = 0.5,
    db_path: Optional[str] = None,
) -> List[Optional[Dict]]:
    """
    Run recognition on a list of face crops. Returns a list of the same length,
    each element being a recognition result dict or None.
    """
    if not _cache:
        if db_path is not None or _cache_db_path is not None:
            load_embeddings(db_path or _cache_db_path)

    return [recognize_face(img, threshold=threshold, db_path=None) for img in face_images_bgr]
