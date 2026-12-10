"""
Tests for face_recognition_db.py and the new database helpers.

Face embedding computation and actual recognition require dlib/face_recognition
to be installed. When those are absent, the relevant tests are skipped rather
than failing, so the CI suite remains green on machines without dlib.

Database helpers (enroll_student, get_all_students, delete_student,
upsert_recognition_event, get_recognition_events) are tested with a
temporary SQLite database regardless of whether dlib is installed.
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest

import database as db

# ── Check dlib availability ───────────────────────────────────────────────────

try:
    import face_recognition as _fr_lib  # noqa: F401
    _DLIB_AVAILABLE = True
except ImportError:
    _DLIB_AVAILABLE = False

skip_if_no_dlib = pytest.mark.skipif(
    not _DLIB_AVAILABLE,
    reason="face_recognition / dlib not installed",
)

# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def tmp_db(tmp_path):
    p = str(tmp_path / "test_recognition.db")
    db.init_db(p)
    return p


def _make_fake_embedding(seed: int = 0) -> list:
    """Create a reproducible 128-d unit-vector as a fake embedding."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(128).astype(np.float64)
    v /= np.linalg.norm(v)
    return v.tolist()


def _make_black_face_image(size: int = 128) -> np.ndarray:
    """Return a black BGR image (no real face — used for testing error handling)."""
    return np.zeros((size, size, 3), dtype=np.uint8)


def _make_white_face_image(size: int = 128) -> np.ndarray:
    return np.full((size, size, 3), 255, dtype=np.uint8)


# ════════════════════════════════════════════════════════════════════════════
# DATABASE-LAYER TESTS (no dlib required)
# ════════════════════════════════════════════════════════════════════════════

class TestDatabaseStudentHelpers:
    """Tests for the student-related database functions added to database.py."""

    def test_init_creates_students_table(self, tmp_db):
        conn = db.get_connection(tmp_db)
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}
        assert "students" in tables

    def test_init_creates_recognition_events_table(self, tmp_db):
        conn = db.get_connection(tmp_db)
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}
        assert "recognition_events" in tables

    def test_enroll_student_inserts_row(self, tmp_db):
        enc = json.dumps(_make_fake_embedding(1))
        sid = db.enroll_student("Alice", "R001", enc, db_path=tmp_db)
        assert isinstance(sid, int) and sid > 0

    def test_enroll_student_stores_name_and_roll(self, tmp_db):
        enc = json.dumps(_make_fake_embedding(2))
        db.enroll_student("Bob", "R002", enc, db_path=tmp_db)
        students = db.get_all_students(tmp_db)
        names = [s["name"] for s in students]
        rolls = [s["roll_number"] for s in students]
        assert "Bob" in names
        assert "R002" in rolls

    def test_enroll_student_updates_on_duplicate_roll(self, tmp_db):
        enc1 = json.dumps(_make_fake_embedding(3))
        enc2 = json.dumps(_make_fake_embedding(4))
        id1 = db.enroll_student("Charlie", "R003", enc1, db_path=tmp_db)
        id2 = db.enroll_student("Charlie Updated", "R003", enc2, db_path=tmp_db)
        # Should update, not insert, so same id
        assert id1 == id2
        students = db.get_all_students(tmp_db)
        match = next(s for s in students if s["roll_number"] == "R003")
        assert match["name"] == "Charlie Updated"

    def test_get_all_students_empty(self, tmp_db):
        assert db.get_all_students(tmp_db) == []

    def test_delete_student(self, tmp_db):
        enc = json.dumps(_make_fake_embedding(5))
        sid = db.enroll_student("Dave", "R004", enc, db_path=tmp_db)
        db.delete_student(sid, db_path=tmp_db)
        students = db.get_all_students(tmp_db)
        assert all(s["id"] != sid for s in students)

    def test_enroll_with_photo_bytes(self, tmp_db):
        enc = json.dumps(_make_fake_embedding(6))
        photo = b"\xff\xd8\xff"  # minimal fake JPEG header
        sid = db.enroll_student("Eve", "R005", enc, photo_bytes=photo, db_path=tmp_db)
        # Verify the row exists; photo column is not returned by get_all_students
        assert sid > 0

    def test_upsert_recognition_event_insert(self, tmp_db):
        session_id = db.start_session(db_path=tmp_db)
        enc = json.dumps(_make_fake_embedding(7))
        student_id = db.enroll_student("Frank", "R006", enc, db_path=tmp_db)
        db.upsert_recognition_event(
            session_id=session_id, student_id=student_id,
            name="Frank", roll_number="R006",
            status="Present", duration_sec=120.0, db_path=tmp_db,
        )
        events = db.get_recognition_events(session_id, tmp_db)
        assert len(events) == 1
        assert events[0]["name"] == "Frank"
        assert events[0]["status"] == "Present"

    def test_upsert_recognition_event_update(self, tmp_db):
        session_id = db.start_session(db_path=tmp_db)
        enc = json.dumps(_make_fake_embedding(8))
        student_id = db.enroll_student("Grace", "R007", enc, db_path=tmp_db)
        db.upsert_recognition_event(
            session_id=session_id, student_id=student_id,
            name="Grace", roll_number="R007",
            status="In Progress", duration_sec=0.0, db_path=tmp_db,
        )
        db.upsert_recognition_event(
            session_id=session_id, student_id=student_id,
            name="Grace", roll_number="R007",
            status="Left", duration_sec=300.0, db_path=tmp_db,
        )
        events = db.get_recognition_events(session_id, tmp_db)
        assert len(events) == 1
        assert events[0]["status"] == "Left"
        assert events[0]["duration_sec"] == 300.0

    def test_get_recognition_events_empty(self, tmp_db):
        session_id = db.start_session(db_path=tmp_db)
        assert db.get_recognition_events(session_id, tmp_db) == []

    def test_recognition_events_scoped_to_session(self, tmp_db):
        s1 = db.start_session(db_path=tmp_db)
        s2 = db.start_session(db_path=tmp_db)
        enc = json.dumps(_make_fake_embedding(9))
        sid = db.enroll_student("Henry", "R008", enc, db_path=tmp_db)
        db.upsert_recognition_event(
            session_id=s1, student_id=sid, name="Henry", roll_number="R008",
            status="Present", duration_sec=60.0, db_path=tmp_db,
        )
        assert len(db.get_recognition_events(s1, tmp_db)) == 1
        assert len(db.get_recognition_events(s2, tmp_db)) == 0

    def test_existing_tables_still_present(self, tmp_db):
        """Ensure the new tables don't clobber original tables."""
        conn = db.get_connection(tmp_db)
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}
        for t in ("sessions", "participants", "activity_observations", "alerts", "attendance_summaries"):
            assert t in tables


# ════════════════════════════════════════════════════════════════════════════
# FACE_RECOGNITION_DB MODULE TESTS
# ════════════════════════════════════════════════════════════════════════════

class TestFaceRecognitionDbModule:
    """Tests for face_recognition_db.py that don't require dlib."""

    def test_import_succeeds(self):
        import face_recognition_db  # noqa: F401

    def test_compute_embedding_raises_without_dlib(self, monkeypatch):
        """compute_embedding should raise ImportError when dlib is unavailable."""
        if _DLIB_AVAILABLE:
            pytest.skip("dlib is installed — testing the error path is not applicable")
        import face_recognition_db as frdb
        with pytest.raises(ImportError, match="face_recognition"):
            frdb.compute_embedding(_make_black_face_image())

    def test_load_embeddings_returns_dict(self, tmp_db):
        import face_recognition_db as frdb
        result = frdb.load_embeddings(tmp_db)
        assert isinstance(result, dict)

    def test_load_embeddings_reads_enrolled_students(self, tmp_db):
        """load_embeddings should populate cache with valid 128-d encodings."""
        import face_recognition_db as frdb
        enc = json.dumps(_make_fake_embedding(10))
        db.enroll_student("Iris", "R009", enc, db_path=tmp_db)
        cache = frdb.load_embeddings(tmp_db)
        # At least one entry matching roll R009
        entries = [(v[0], v[1]) for v in cache.values()]
        assert ("Iris", "R009") in entries

    def test_load_embeddings_skips_bad_encoding(self, tmp_db):
        """A corrupted encoding JSON should be silently skipped."""
        import face_recognition_db as frdb
        db.enroll_student("Bad", "R_BAD", "not-valid-json", db_path=tmp_db)
        # Should not raise, just skip the bad row
        cache = frdb.load_embeddings(tmp_db)
        names = [v[0] for v in cache.values()]
        assert "Bad" not in names

    def test_remove_student_evicts_from_cache(self, tmp_db):
        import face_recognition_db as frdb
        enc = json.dumps(_make_fake_embedding(11))
        sid = db.enroll_student("Jack", "R010", enc, db_path=tmp_db)
        frdb.load_embeddings(tmp_db)
        assert sid in frdb._cache
        frdb.remove_student(sid, db_path=tmp_db)
        assert sid not in frdb._cache
        assert all(s["id"] != sid for s in db.get_all_students(tmp_db))

    def test_recognize_face_no_match_on_empty_db(self, tmp_db):
        """With no enrolled students, recognize_face should return None."""
        import face_recognition_db as frdb
        frdb._cache.clear()
        result = frdb.recognize_face(_make_black_face_image(), db_path=tmp_db)
        assert result is None


# ════════════════════════════════════════════════════════════════════════════
# TESTS REQUIRING DLIB
# ════════════════════════════════════════════════════════════════════════════

@skip_if_no_dlib
class TestRecognitionWithDlib:
    """
    These tests require the face_recognition library (dlib) to be installed.
    They use numpy-injected fake embeddings to avoid needing real face images,
    testing the matching logic without calling dlib for actual face detection.
    """

    def _inject_student(self, tmp_db, name: str, roll: str, seed: int) -> int:
        """Enroll a student with a fake embedding, bypassing image processing."""
        import face_recognition_db as frdb
        enc_list = _make_fake_embedding(seed)
        enc_json = json.dumps(enc_list)
        sid = db.enroll_student(name, roll, enc_json, db_path=tmp_db)
        # Manually populate cache (bypasses compute_embedding)
        frdb._cache[sid] = (name, roll, np.array(enc_list))
        return sid

    def test_recognize_face_matches_enrolled_student(self, tmp_db):
        """
        When the cache contains a student embedding and we query with an
        identical (or very close) embedding, recognize_face should return a match.
        """
        import face_recognition_db as frdb

        frdb._cache.clear()
        frdb.load_embeddings(tmp_db)

        sid = self._inject_student(tmp_db, "Known Student", "R100", seed=42)

        # Query with the exact same embedding → distance = 0 → confident match
        query_emb = np.array(_make_fake_embedding(42))
        # Directly test the matching logic by temporarily mocking compute_embedding
        original = frdb.compute_embedding

        def mock_compute(img):
            return query_emb

        frdb.compute_embedding = mock_compute
        try:
            result = frdb.recognize_face(_make_white_face_image(), threshold=0.6, db_path=tmp_db)
        finally:
            frdb.compute_embedding = original

        assert result is not None
        assert result["student_id"] == sid
        assert result["name"] == "Known Student"
        assert result["roll_number"] == "R100"
        assert result["distance"] < 1e-6
        assert result["confidence"] > 0.99

    def test_recognize_face_no_match_above_threshold(self, tmp_db):
        """A very different embedding should not match any enrolled student."""
        import face_recognition_db as frdb

        frdb._cache.clear()
        self._inject_student(tmp_db, "Student A", "R200", seed=1)

        # Perpendicular embedding → large L2 distance
        different_emb = np.array(_make_fake_embedding(999))
        original = frdb.compute_embedding

        def mock_compute(img):
            return different_emb

        frdb.compute_embedding = mock_compute
        try:
            result = frdb.recognize_face(
                _make_white_face_image(), threshold=0.1, db_path=tmp_db
            )
        finally:
            frdb.compute_embedding = original

        assert result is None

    def test_enroll_raises_on_no_face_detected(self, tmp_db):
        """enroll_student should raise ValueError when no face is found."""
        import face_recognition_db as frdb

        original = frdb.compute_embedding

        def mock_compute(img):
            return None  # simulate no face detected

        frdb.compute_embedding = mock_compute
        try:
            with pytest.raises(ValueError, match="No face detected"):
                frdb.enroll_student("Ghost", "R999", _make_black_face_image(), db_path=tmp_db)
        finally:
            frdb.compute_embedding = original

    def test_exit_detection_status_left(self, tmp_db):
        """
        Simulate the exit detection logic: a student's status should become
        'Left' and their duration should be recorded once they disappear.
        """
        import time

        session_id = db.start_session(db_path=tmp_db)
        enc = json.dumps(_make_fake_embedding(20))
        student_id = db.enroll_student("Exiting Student", "R300", enc, db_path=tmp_db)

        # Student appears
        db.upsert_recognition_event(
            session_id=session_id, student_id=student_id,
            name="Exiting Student", roll_number="R300",
            status="In Progress", duration_sec=0.0, db_path=tmp_db,
        )

        # Student is gone for >30 s — mark as Left with duration
        db.upsert_recognition_event(
            session_id=session_id, student_id=student_id,
            name="Exiting Student", roll_number="R300",
            status="Left", duration_sec=45.0, db_path=tmp_db,
        )

        events = db.get_recognition_events(session_id, tmp_db)
        assert len(events) == 1
        ev = events[0]
        assert ev["status"] == "Left"
        assert ev["duration_sec"] == 45.0

    def test_multiple_students_best_match_returned(self, tmp_db):
        """With multiple enrolled students, the closest match wins."""
        import face_recognition_db as frdb

        frdb._cache.clear()
        frdb.load_embeddings(tmp_db)

        s1 = self._inject_student(tmp_db, "Student X", "RX01", seed=11)
        s2 = self._inject_student(tmp_db, "Student Y", "RY01", seed=22)

        # Query with an embedding very close to Student X (seed=11), not Y
        query_emb = np.array(_make_fake_embedding(11)) + np.random.default_rng(0).standard_normal(128) * 0.01
        original = frdb.compute_embedding

        def mock_compute(img):
            return query_emb

        frdb.compute_embedding = mock_compute
        try:
            result = frdb.recognize_face(_make_white_face_image(), threshold=0.6, db_path=tmp_db)
        finally:
            frdb.compute_embedding = original

        assert result is not None
        assert result["student_id"] == s1

    def test_vectorised_matching_100_students(self, tmp_db):
        """Vectorised matching should handle 100 enrolled students correctly."""
        import face_recognition_db as frdb

        frdb._cache.clear()
        frdb.load_embeddings(tmp_db)

        target_seed = 50
        for i in range(100):
            self._inject_student(tmp_db, f"Student{i}", f"R{i:04d}", seed=i)

        # Query with the embedding matching student at target_seed
        query_emb = np.array(_make_fake_embedding(target_seed))
        original = frdb.compute_embedding

        def mock_compute(img):
            return query_emb

        frdb.compute_embedding = mock_compute
        try:
            result = frdb.recognize_face(_make_white_face_image(), threshold=0.6, db_path=tmp_db)
        finally:
            frdb.compute_embedding = original

        assert result is not None
        assert result["roll_number"] == f"R{target_seed:04d}"
