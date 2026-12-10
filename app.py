"""
app.py – ClassWatch AI: Streamlit dashboard.

Supports three input modes:
  1. Browser camera (WebRTC) – works on any device via link, including smartboards
  2. Upload video file        – for testing or recorded sessions
  3. Local webcam (index)    – for direct local deployment

Deploy to Streamlit Community Cloud for link-only access.
"""

import threading
import time
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional
import queue

import av
import cv2
import numpy as np
import requests
import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import yaml

from activity import ActivityMonitor
from alerts import AlertManager
from attendance import AttendanceManager, fmt_duration
from database import (
    acknowledge_alert,
    end_session,
    get_alerts,
    get_attendance_summary,
    get_sessions,
    init_db,
    insert_alert,
    insert_observation,
    save_attendance_summary,
    start_session,
    upsert_participant,
    enroll_student as db_enroll_student,
    get_all_students,
    delete_student,
    upsert_recognition_event,
    get_recognition_events,
)
from vision import FaceTracker, annotate_frame, open_camera, process_frame

# Lazy import of face recognition (requires dlib; optional)
def _load_frdb():
    try:
        import face_recognition_db as frdb
        return frdb
    except ImportError:
        return None

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="ClassWatch AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load config ───────────────────────────────────────────────────────────────

def _load_cfg() -> dict:
    cfg_path = Path(__file__).parent / "config.yaml"
    if cfg_path.exists():
        with open(cfg_path) as f:
            return yaml.safe_load(f) or {}
    return {}

CFG = _load_cfg()
DB_PATH = CFG.get("database", {}).get("path", "data/classwatch.db")

Path("data").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)
Path("data/labelled").mkdir(exist_ok=True)
init_db(DB_PATH)

# ── STUN/TURN config for WebRTC ──────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def _get_cloudflare_ice_servers(key_id: str, api_token: str) -> list:
    """Fetch short-lived TURN credentials without exposing them to app users."""
    response = requests.post(
        f"https://rtc.live.cloudflare.com/v1/turn/keys/{key_id}/credentials/generate-ice-servers",
        headers={"Authorization": f"Bearer {api_token}"},
        json={"ttl": 7200},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()["iceServers"]


def _build_rtc_config():
    fallback = RTCConfiguration({
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]},
            {"urls": ["stun:stun1.l.google.com:19302"]},
        ]
    })
    try:
        key_id = st.secrets.get("CLOUDFLARE_TURN_KEY_ID")
        api_token = st.secrets.get("CLOUDFLARE_TURN_KEY_API_TOKEN")
    except StreamlitSecretNotFoundError:
        return fallback, False, False

    if not key_id or not api_token:
        return fallback, False, False

    try:
        ice_servers = _get_cloudflare_ice_servers(key_id, api_token)
    except (requests.RequestException, KeyError, ValueError):
        return fallback, False, True
    return RTCConfiguration({"iceServers": ice_servers}), True, False


RTC_CONFIG, TURN_ENABLED, TURN_CONFIG_ERROR = _build_rtc_config()

# ── Session-state initialisation ──────────────────────────────────────────────

defaults = {
    "running":          False,
    "session_id":       None,
    "session_start_ts": None,
    "face_tracker":     None,
    "activity_monitor": None,
    "attendance_mgr":   None,
    "alert_mgr":        None,
    "latest_frame":     None,
    "latest_faces":     [],
    "stop_event":       None,
    "cap_thread":       None,
    "source_input":     "0",
    "input_mode":       "Browser Camera (Smartboard / Any Device)",
    # Shared dict passed to background thread (avoids st.session_state in thread)
    "_shared":          {"frame": None, "faces": [], "error": None},
    # Face recognition
    "recognition_enabled":   False,
    "recognition_threshold": 0.5,
    # Maps tracking_id → {student_id, name, roll_number, first_seen, last_seen, duration_sec, status}
    "_recog_state":          {},
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── WebRTC video processor ────────────────────────────────────────────────────

class _VideoProcessor:
    """
    Runs in the WebRTC thread for each incoming video frame.
    Processes face detection and updates shared state objects directly.
    """
    def __init__(self):
        self.tracker     = FaceTracker()
        self.act_monitor = ActivityMonitor()
        self.attend_mgr  = AttendanceManager()
        self.alert_mgr   = AlertManager()
        self.session_id  = None
        self._last_db_obs = time.monotonic()
        self._obs_interval = 5.0
        self._state_lock = threading.Lock()
        self.latest_faces = []
        self.last_error = None

    def get_status(self):
        """Return callback state safely to the Streamlit script thread."""
        with self._state_lock:
            return list(self.latest_faces), self.last_error

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        try:
            faces = process_frame(img, self.tracker)
            active_ids = [f.tracking_id for f in faces]
            self.attend_mgr.update(active_ids)

            states = {}
            for f in faces:
                state = self.act_monitor.update(
                    f.tracking_id, f.head_direction,
                    f.eye_state, f.confidence, f.ear,
                )
                states[f.tracking_id] = state
                self.alert_mgr.evaluate(
                    tracking_id=f.tracking_id,
                    head_direction=f.head_direction,
                    eye_state=f.eye_state,
                    activity=state.activity,
                    head_down_sec=state.head_down_total_sec,
                    eye_close_count=state.eye_close_count,
                    db_insert_fn=insert_alert if self.session_id else None,
                    session_id=self.session_id,
                )

            self.act_monitor.remove_lost(set(active_ids))

            now = time.monotonic()
            if self.session_id and (now - self._last_db_obs) >= self._obs_interval:
                self._last_db_obs = now
                for f in faces:
                    st_obj = states.get(f.tracking_id)
                    p_obj = self.attend_mgr.participants.get(f.tracking_id)
                    if st_obj and p_obj:
                        try:
                            insert_observation(
                                session_id=self.session_id, tracking_id=f.tracking_id,
                                head_direction=f.head_direction, eye_state=f.eye_state,
                                activity=st_obj.activity, confidence=f.confidence,
                                db_path=DB_PATH,
                            )
                            upsert_participant(
                                session_id=self.session_id, tracking_id=f.tracking_id,
                                total_present_sec=p_obj.presence_sec,
                                attendance_status=p_obj.status, db_path=DB_PATH,
                            )
                        except Exception:
                            pass

            annotated = annotate_frame(img, faces)
            with self._state_lock:
                self.latest_faces = list(faces)
                self.last_error = None
            return av.VideoFrame.from_ndarray(annotated, format="bgr24")
        except Exception as exc:
            # Keep sending the live camera image if inference or annotation fails.
            with self._state_lock:
                self.last_error = f"{type(exc).__name__}: {exc}"
            return av.VideoFrame.from_ndarray(img, format="bgr24")


# ── Background worker for video file / local webcam ──────────────────────────

def _camera_worker(
    source,
    stop_event: threading.Event,
    tracker: FaceTracker,
    act_monitor: ActivityMonitor,
    attend_mgr: AttendanceManager,
    alert_mgr: AlertManager,
    session_id: Optional[int],
    shared: dict,
    db_path: str,
    fps_target: int = 15,
):
    try:
        cap = open_camera(source)
    except RuntimeError as e:
        shared["error"] = str(e)
        return

    frame_delay  = 1.0 / fps_target
    obs_interval = 5.0
    last_db_obs  = time.monotonic()

    while not stop_event.is_set():
        t0 = time.monotonic()
        ret, frame = cap.read()
        if not ret:
            if isinstance(source, str) and source not in ("0",):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break

        faces = process_frame(frame, tracker)
        active_ids = [f.tracking_id for f in faces]
        attend_mgr.update(active_ids)

        states = {}
        for f in faces:
            state = act_monitor.update(
                f.tracking_id, f.head_direction,
                f.eye_state, f.confidence, f.ear,
            )
            states[f.tracking_id] = state
            alert_mgr.evaluate(
                tracking_id    = f.tracking_id,
                head_direction = f.head_direction,
                eye_state      = f.eye_state,
                activity       = state.activity,
                head_down_sec  = state.head_down_total_sec,
                eye_close_count= state.eye_close_count,
                db_insert_fn   = insert_alert if session_id else None,
                session_id     = session_id,
            )

        act_monitor.remove_lost(set(active_ids))

        now = time.monotonic()
        if session_id and (now - last_db_obs) >= obs_interval:
            last_db_obs = now
            for f in faces:
                st_obj = states.get(f.tracking_id)
                p_obj  = attend_mgr.participants.get(f.tracking_id)
                if st_obj and p_obj:
                    try:
                        insert_observation(
                            session_id=session_id, tracking_id=f.tracking_id,
                            head_direction=f.head_direction, eye_state=f.eye_state,
                            activity=st_obj.activity, confidence=f.confidence,
                            db_path=db_path,
                        )
                        upsert_participant(
                            session_id=session_id, tracking_id=f.tracking_id,
                            total_present_sec=p_obj.presence_sec,
                            attendance_status=p_obj.status, db_path=db_path,
                        )
                    except Exception:
                        pass

        annotated = annotate_frame(frame, faces)
        shared["frame"] = annotated
        shared["faces"] = faces

        elapsed = time.monotonic() - t0
        sleep = frame_delay - elapsed
        if sleep > 0:
            time.sleep(sleep)

    cap.release()


# ── Session helpers ───────────────────────────────────────────────────────────

def _start_file_session(source):
    tracker     = FaceTracker()
    act_monitor = ActivityMonitor()
    attend_mgr  = AttendanceManager()
    alert_mgr   = AlertManager()
    shared      = {"frame": None, "faces": [], "error": None}
    stop_ev     = threading.Event()
    sid = start_session(
        label=f"Session {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        db_path=DB_PATH,
    )
    t = threading.Thread(
        target=_camera_worker,
        args=(source, stop_ev, tracker, act_monitor,
              attend_mgr, alert_mgr, sid, shared,
              DB_PATH, CFG.get("camera", {}).get("fps_target", 15)),
        daemon=True,
    )
    st.session_state.update({
        "face_tracker": tracker, "activity_monitor": act_monitor,
        "attendance_mgr": attend_mgr, "alert_mgr": alert_mgr,
        "_shared": shared, "stop_event": stop_ev,
        "cap_thread": t, "session_id": sid,
        "session_start_ts": time.time(),
        "latest_frame": None, "latest_faces": [],
        "running": True,
    })
    t.start()


def _stop_session():
    stop_ev = st.session_state.get("stop_event")
    if stop_ev:
        stop_ev.set()
    sid        = st.session_state.get("session_id")
    attend_mgr = st.session_state.get("attendance_mgr")
    if sid and attend_mgr:
        attend_mgr.end_session()
        for tid, p in attend_mgr.participants.items():
            save_attendance_summary(
                session_id=sid, tracking_id=tid,
                present_sec=p.presence_sec, status=p.effective_status(),
                teacher_confirmed=p.teacher_confirmed, db_path=DB_PATH,
            )
        end_session(sid, db_path=DB_PATH)
    st.session_state["running"] = False


def _sync_shared():
    shared = st.session_state.get("_shared", {})
    if shared.get("frame") is not None:
        st.session_state["latest_frame"] = shared["frame"]
    if shared.get("faces") is not None:
        st.session_state["latest_faces"] = shared["faces"]

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🎓 ClassWatch AI")
    st.caption("Real-Time Classroom Monitoring")
    st.divider()

    st.subheader("Input Mode")
    input_mode = st.radio(
        "Choose input",
        [
            "🌐 Browser Camera (Smartboard / Any Device)",
            "📁 Upload Video File",
            "💻 Local Webcam (index)",
        ],
        index=0,
        disabled=st.session_state["running"],
    )
    st.session_state["input_mode"] = input_mode

    # ── Mode-specific controls
    _resolved_source = None

    if "Local Webcam" in input_mode:
        cam_idx = st.text_input("Webcam index", value="0",
                                disabled=st.session_state["running"])
        _resolved_source = int(cam_idx.strip()) if cam_idx.strip().isdigit() else 0

    elif "Upload Video" in input_mode:
        uploaded = st.file_uploader(
            "Upload video", type=["mp4", "avi", "mov", "mkv"],
            disabled=st.session_state["running"],
        )
        if uploaded:
            tmp_path = Path(tempfile.gettempdir()) / uploaded.name
            tmp_path.write_bytes(uploaded.read())
            _resolved_source = str(tmp_path)
            st.caption(f"Ready: `{uploaded.name}`")

    # Start/Stop only for non-WebRTC modes
    if "Browser Camera" not in input_mode:
        col1, col2 = st.columns(2)
        _can_start = not st.session_state["running"] and _resolved_source is not None
        with col1:
            if st.button("▶ Start", width="stretch", type="primary",
                         disabled=not _can_start):
                _start_file_session(_resolved_source)
                st.rerun()
        with col2:
            if st.button("⏹ Stop", width="stretch",
                         disabled=not st.session_state["running"]):
                _stop_session()
                st.rerun()
    else:
        st.caption("Camera starts automatically on the Live tab.")

    st.divider()
    if st.session_state["running"]:
        st.success("🟢 Session active")
        if st.session_state["session_start_ts"]:
            st.metric("Duration", fmt_duration(time.time() - st.session_state["session_start_ts"]))
        err = st.session_state.get("_shared", {}).get("error")
        if err:
            st.error(f"Camera error: {err}")
    elif "Browser Camera" in input_mode:
        st.info("📷 Browser camera ready on Live tab")
    else:
        st.info("⚫ No active session")

    alert_mgr = st.session_state.get("alert_mgr")
    active_alerts = alert_mgr.active_alerts if alert_mgr else []
    if active_alerts:
        st.warning(f"⚠ {len(active_alerts)} active alert(s)")

    st.divider()
    st.subheader("👁 Recognition Settings")
    recog_enabled = st.toggle(
        "Enable Face Recognition",
        value=st.session_state.get("recognition_enabled", False),
        help="OFF by default for privacy. Enable only when students have been enrolled.",
    )
    st.session_state["recognition_enabled"] = recog_enabled

    if recog_enabled:
        recog_thresh = st.slider(
            "Confidence threshold",
            min_value=0.3, max_value=0.8,
            value=st.session_state.get("recognition_threshold", 0.5),
            step=0.05,
            help="Lower = stricter matching. Default 0.5.",
        )
        st.session_state["recognition_threshold"] = recog_thresh
        st.info("🔍 Recognition active — student names shown on bounding boxes.")
    else:
        st.caption("🔒 Anonymous mode — no names shown.")

    st.divider()
    if recog_enabled:
        st.caption("🔍 Face recognition enabled · Names shown on bounding boxes")
    else:
        st.caption("🔒 Anonymous tracking · No face recognition · No video storage")

def _run_recognition_on_faces(faces, session_id, threshold: float, db_path: str):
    """
    Run face recognition on each face crop, update the in-session recognition
    state dict, and persist recognition events to the database.

    Returns a dict: tracking_id → display label (e.g. "Alice / R001")
    """
    frdb = _load_frdb()
    if frdb is None:
        return {}

    recog_state = st.session_state.get("_recog_state", {})
    now = time.time()
    labels: dict = {}
    seen_tids = set()

    for face in faces:
        tid = face.tracking_id
        seen_tids.add(tid)
        crop = face.face_crop
        if crop is None:
            continue

        try:
            match = frdb.recognize_face(crop, threshold=threshold, db_path=db_path)
        except Exception:
            match = None

        if match:
            sid = match["student_id"]
            name = match["name"]
            roll = match["roll_number"]
            labels[tid] = f"{name} / {roll}"

            if tid in recog_state:
                # Update last_seen and duration
                entry = recog_state[tid]
                entry["last_seen"] = now
                entry["duration_sec"] = now - entry["first_seen"]
                entry["status"] = "Present"
            else:
                recog_state[tid] = {
                    "student_id": sid,
                    "name": name,
                    "roll_number": roll,
                    "first_seen": now,
                    "last_seen": now,
                    "duration_sec": 0.0,
                    "status": "Present",
                }

            if session_id:
                try:
                    upsert_recognition_event(
                        session_id=session_id,
                        student_id=sid,
                        name=name,
                        roll_number=roll,
                        status="Present",
                        duration_sec=recog_state[tid]["duration_sec"],
                        db_path=db_path,
                    )
                except Exception:
                    pass

    # Exit detection: mark students not seen recently as "Left"
    exit_timeout = CFG.get("face_recognition", {}).get("exit_timeout_sec", 30)
    for tid, entry in list(recog_state.items()):
        if tid not in seen_tids:
            elapsed_since_seen = now - entry["last_seen"]
            if elapsed_since_seen > exit_timeout and entry["status"] != "Left":
                entry["status"] = "Left"
                entry["duration_sec"] = entry["last_seen"] - entry["first_seen"]
                if session_id:
                    try:
                        upsert_recognition_event(
                            session_id=session_id,
                            student_id=entry["student_id"],
                            name=entry["name"],
                            roll_number=entry["roll_number"],
                            status="Left",
                            duration_sec=entry["duration_sec"],
                            db_path=db_path,
                        )
                    except Exception:
                        pass

    st.session_state["_recog_state"] = recog_state
    return labels


# ── Tabs ──────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📷 Live Classroom",
    "📊 Activity",
    "✅ Attendance",
    "🔔 Alerts",
    "📈 Analytics",
    "👥 Students",
])

# ════════════════════════════════════════════════════════════════════
# TAB 1 – LIVE CLASSROOM
# ════════════════════════════════════════════════════════════════════
with tab1:
    st.header("Live Classroom")
    input_mode = st.session_state.get("input_mode", "")

    if "Browser Camera" in input_mode:
        st.info("📷 Allow camera access when prompted. Detection starts automatically.")

        if TURN_CONFIG_ERROR:
            st.warning(
                "Cloudflare TURN credentials could not be loaded. Check the "
                "CLOUDFLARE_TURN_KEY_ID and CLOUDFLARE_TURN_KEY_API_TOKEN "
                "values in Streamlit app secrets."
            )
        elif not TURN_ENABLED:
            st.caption(
                "If the camera connection times out on your network, configure "
                "Cloudflare TURN credentials in Streamlit app secrets."
            )

        # Initialise session objects for WebRTC mode on first use
        if st.session_state.get("session_id") is None:
            sid = start_session(
                label=f"Session {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                db_path=DB_PATH,
            )
            st.session_state["session_id"]       = sid
            st.session_state["session_start_ts"] = time.time()
            st.session_state["attendance_mgr"]   = AttendanceManager()
            st.session_state["alert_mgr"]        = AlertManager()
            st.session_state["running"]          = True

        processor_factory = _VideoProcessor

        ctx = webrtc_streamer(
            key="classwatch",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIG,
            video_processor_factory=processor_factory,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

        # Sync shared objects from processor back to session state
        if ctx.video_processor:
            vp = ctx.video_processor
            st.session_state["face_tracker"]     = vp.tracker
            st.session_state["activity_monitor"] = vp.act_monitor
            st.session_state["attendance_mgr"]   = vp.attend_mgr
            st.session_state["alert_mgr"]        = vp.alert_mgr
            vp.session_id = st.session_state.get("session_id")

        @st.fragment(run_every="1s")
        def _render_camera_status():
            vp = ctx.video_processor
            faces, error = vp.get_status() if vp else ([], None)
            st.metric("People detected", len(faces))
            if error:
                st.warning(f"Video is live, but face processing failed: {error}")

        _render_camera_status()

    elif st.session_state["running"]:
        _sync_shared()
        faces = st.session_state.get("latest_faces", [])
        col_feed, col_stats = st.columns([3, 1])

        with col_feed:
            frame_ph = st.empty()
            frame = st.session_state.get("latest_frame")

            # Recognition
            recog_labels = {}
            if st.session_state.get("recognition_enabled") and faces and frame is not None:
                recog_labels = _run_recognition_on_faces(
                    faces,
                    session_id=st.session_state.get("session_id"),
                    threshold=st.session_state.get("recognition_threshold", 0.5),
                    db_path=DB_PATH,
                )
                # Re-annotate with recognition labels
                # Retrieve original frame before annotation from shared dict
                raw_frame = st.session_state.get("_shared", {}).get("frame") or frame
                frame = annotate_frame(raw_frame, faces, recognition_labels=recog_labels)

            if frame is not None:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_ph.image(frame_rgb, channels="RGB", width="stretch")
            else:
                frame_ph.info("Waiting for first frame…")

        with col_stats:
            st.metric("People detected", len(faces))
            act_monitor = st.session_state.get("activity_monitor")
            act_counts = {}
            if act_monitor:
                for f_obj in faces:
                    state = act_monitor.states.get(f_obj.tracking_id)
                    if state:
                        act_counts[state.activity] = act_counts.get(state.activity, 0) + 1
            if act_counts:
                st.markdown("**Activity breakdown**")
                icons = {"Active-looking":"🟢","Looking away":"🟡","Head down":"🔴",
                         "Possible drowsiness":"🔴","Unknown":"⚫"}
                for act, cnt in sorted(act_counts.items()):
                    st.write(f"{icons.get(act,'⚫')} {act}: **{cnt}**")

            # Show live recognition table
            if st.session_state.get("recognition_enabled"):
                recog_state = st.session_state.get("_recog_state", {})
                if recog_state:
                    st.markdown("**Recognised students**")
                    rows = []
                    for entry in recog_state.values():
                        rows.append({
                            "Name": entry["name"],
                            "Roll No": entry["roll_number"],
                            "Status": entry["status"],
                            "Time": fmt_duration(entry["duration_sec"]),
                        })
                    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        time.sleep(0.10)
        st.rerun()
    else:
        st.info("Select an input mode in the sidebar and start a session.")

# ════════════════════════════════════════════════════════════════════
# TAB 2 – ACTIVITY
# ════════════════════════════════════════════════════════════════════
with tab2:
    st.header("Activity Monitor")
    act_monitor = st.session_state.get("activity_monitor")
    attend_mgr  = st.session_state.get("attendance_mgr")
    states = act_monitor.states if act_monitor else {}

    if not states:
        st.info("No faces currently tracked.")
    else:
        rows = []
        for tid, s in states.items():
            p = attend_mgr.participants.get(tid) if attend_mgr else None
            rows.append({
                "ID": tid, "Head": s.head_direction, "Eyes": s.eye_state,
                "Activity": s.activity, "Conf": f"{s.confidence:.2f}",
                "Head-down": fmt_duration(s.head_down_total_sec),
                "Alert level": s.head_down_level,
                "Present": fmt_duration(p.presence_sec if p else 0),
            })
        df = pd.DataFrame(rows)

        def _colour(val):
            m = {
                "Active-looking":      "background-color:#d4edda;color:#155724",
                "Looking away":        "background-color:#fff3cd;color:#856404",
                "Head down":           "background-color:#f8d7da;color:#721c24",
                "Possible drowsiness": "background-color:#f8d7da;color:#721c24",
                "Unknown":             "background-color:#e2e3e5;color:#383d41",
            }
            return m.get(val, "")

        st.dataframe(df.style.map(_colour, subset=["Activity"]),
                     width="stretch", hide_index=True)
        st.caption("⚠ Observational estimates only. Head-down may mean reading or note-taking.")

# ════════════════════════════════════════════════════════════════════
# TAB 3 – ATTENDANCE
# ════════════════════════════════════════════════════════════════════
with tab3:
    st.header("Attendance")
    attend_mgr = st.session_state.get("attendance_mgr")
    summary = attend_mgr.get_summary() if attend_mgr else []

    if not summary:
        st.info("No participants tracked yet.")
    else:
        st.subheader("Current session – attendance suggestions")
        st.caption("Teacher confirmation required before treating as official.")
        status_options = ["Present", "Attendance review", "Insufficient observation"]
        for item in summary:
            tid  = item["tracking_id"]
            cols = st.columns([2, 2, 2, 2, 1])
            cols[0].write(f"**{tid}**")
            cols[1].write(f"Present: {fmt_duration(item['presence_sec'])}")
            cols[2].write(f"Suggested: **{item['suggested_status']}**")
            new_status = cols[3].selectbox(
                "Override", status_options,
                index=status_options.index(item["suggested_status"])
                      if item["suggested_status"] in status_options else 2,
                key=f"confirm_{tid}", label_visibility="collapsed",
            )
            if cols[4].button("✓", key=f"btn_{tid}"):
                attend_mgr.confirm_attendance(tid, new_status)
                sid = st.session_state.get("session_id")
                p   = attend_mgr.participants.get(tid)
                if sid and p:
                    save_attendance_summary(
                        session_id=sid, tracking_id=tid,
                        present_sec=p.presence_sec, status=new_status,
                        teacher_confirmed=True, db_path=DB_PATH,
                    )
                st.success(f"Confirmed {tid} → {new_status}")

        st.divider()
        csv_data = attend_mgr.export_csv()
        st.download_button(
            "⬇ Download attendance CSV", data=csv_data,
            file_name=f"attendance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )

    st.divider()
    st.subheader("Past sessions")
    sessions = get_sessions(DB_PATH)
    if sessions:
        st.dataframe(pd.DataFrame(sessions)[["id","started_at","ended_at","label"]],
                     width="stretch", hide_index=True)
        selected_sid = st.selectbox(
            "View attendance for session",
            [s["id"] for s in sessions],
            format_func=lambda x: f"Session {x} – {next((s['started_at'] for s in sessions if s['id']==x),'')}",
        )
        if selected_sid:
            past = get_attendance_summary(selected_sid, DB_PATH)
            if past:
                st.dataframe(pd.DataFrame(past), width="stretch", hide_index=True)
            else:
                st.info("No attendance summary saved for this session yet.")
    else:
        st.info("No past sessions in the database.")

# ════════════════════════════════════════════════════════════════════
# TAB 4 – ALERTS
# ════════════════════════════════════════════════════════════════════
with tab4:
    st.header("Alerts")
    st.caption("⚠ Recommendations only — not evidence for disciplinary action.")
    alert_mgr  = st.session_state.get("alert_mgr")
    active     = alert_mgr.active_alerts if alert_mgr else []
    all_alerts = alert_mgr.alerts if alert_mgr else []

    col_active, col_hist = st.columns(2)
    with col_active:
        st.subheader(f"Active ({len(active)})")
        if not active:
            st.success("No active alerts.")
        else:
            for a in active:
                with st.expander(f"⚠ {a.alert_type.replace('_',' ').title()} – {a.tracking_id}"):
                    st.write(a.message)
                    st.caption(f"Time: {a.triggered_at_str}  |  Duration: {fmt_duration(a.duration_sec)}")
                    if st.button("Acknowledge", key=f"ack_{a.alert_id}"):
                        sid = st.session_state.get("session_id")
                        alert_mgr.acknowledge(a.alert_id,
                                              db_ack_fn=acknowledge_alert if sid else None)
                        st.rerun()
            if st.button("Acknowledge all"):
                alert_mgr.acknowledge_all(
                    db_ack_fn=acknowledge_alert if st.session_state.get("session_id") else None)
                st.rerun()

    with col_hist:
        st.subheader(f"History ({len(all_alerts)})")
        if not all_alerts:
            st.info("No alerts generated this session.")
        else:
            rows = [{"ID": a.tracking_id, "Type": a.alert_type.replace("_"," "),
                     "Time": a.triggered_at_str, "Dur.": fmt_duration(a.duration_sec),
                     "Ack.": "✓" if a.acknowledged else "–"}
                    for a in reversed(all_alerts)]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

# ════════════════════════════════════════════════════════════════════
# TAB 5 – ANALYTICS
# ════════════════════════════════════════════════════════════════════
with tab5:
    st.header("Analytics")
    act_monitor = st.session_state.get("activity_monitor")
    attend_mgr  = st.session_state.get("attendance_mgr")
    states      = act_monitor.states if act_monitor else {}
    summary     = attend_mgr.get_summary() if attend_mgr else []

    if not states and not summary:
        st.info("Start a session to see analytics.")
    else:
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Activity distribution")
            act_dist = {}
            for s in states.values():
                act_dist[s.activity] = act_dist.get(s.activity, 0) + 1
            if act_dist:
                st.bar_chart(pd.DataFrame(
                    {"Activity": list(act_dist.keys()), "Count": list(act_dist.values())}
                ).set_index("Activity"))
            else:
                st.info("No activity data yet.")

        with col_b:
            st.subheader("Attendance status distribution")
            if summary:
                sd = {}
                for item in summary:
                    s = item["effective_status"]; sd[s] = sd.get(s,0)+1
                st.bar_chart(pd.DataFrame(
                    {"Status": list(sd.keys()), "Count": list(sd.values())}
                ).set_index("Status"))
            else:
                st.info("No attendance data yet.")

        st.divider()
        st.subheader("Head-down duration by participant")
        hd_rows = [{"Tracking ID": tid,
                    "Head-down (s)": round(s.head_down_total_sec,1),
                    "Level": s.head_down_level}
                   for tid, s in states.items() if s.head_down_total_sec > 0]
        if hd_rows:
            df_hd = pd.DataFrame(hd_rows).sort_values("Head-down (s)", ascending=False)
            st.dataframe(df_hd, width="stretch", hide_index=True)
            st.bar_chart(df_hd.set_index("Tracking ID")["Head-down (s)"])
        else:
            st.info("No head-down events recorded yet.")

        st.divider()
        st.subheader("Presence duration by participant")
        if summary:
            df_pres = pd.DataFrame([{"ID": r["tracking_id"],
                                      "Present (min)": r["presence_min"],
                                      "Status": r["effective_status"]} for r in summary])
            st.dataframe(df_pres, width="stretch", hide_index=True)
            if not df_pres.empty:
                st.bar_chart(df_pres.set_index("ID")["Present (min)"])

# ════════════════════════════════════════════════════════════════════
# TAB 6 – STUDENTS
# ════════════════════════════════════════════════════════════════════
with tab6:
    st.header("👥 Students")

    frdb = _load_frdb()
    if frdb is None:
        st.error(
            "face_recognition / dlib is not installed. "
            "Install dlib and face-recognition to use this feature.\n\n"
            "See README for platform-specific installation instructions."
        )
    else:
        # Ensure embeddings are loaded for the current DB
        frdb.load_embeddings(DB_PATH)

        sub_enroll, sub_live = st.tabs(["📋 Enroll Student", "🔍 Live Recognition Log"])

        # ── Sub-tab A: Enroll Student ─────────────────────────────────────
        with sub_enroll:
            st.subheader("Enroll a New Student")
            st.caption("Enter the student's details and provide a clear, well-lit, front-facing photo.")

            with st.form("enroll_form", clear_on_submit=True):
                enroll_name = st.text_input("Full Name *")
                enroll_roll = st.text_input("Roll Number *")

                photo_source = st.radio(
                    "Photo source", ["📷 Camera capture", "📁 Upload image"],
                    horizontal=True,
                )
                enroll_img_bytes = None

                if photo_source == "📷 Camera capture":
                    cam_photo = st.camera_input("Take photo")
                    if cam_photo is not None:
                        enroll_img_bytes = cam_photo.getvalue()
                else:
                    uploaded_photo = st.file_uploader(
                        "Upload face photo", type=["jpg", "jpeg", "png"],
                    )
                    if uploaded_photo is not None:
                        enroll_img_bytes = uploaded_photo.read()

                submitted = st.form_submit_button("Enroll", type="primary")

            if submitted:
                if not enroll_name.strip():
                    st.error("Please enter the student's name.")
                elif not enroll_roll.strip():
                    st.error("Please enter the roll number.")
                elif enroll_img_bytes is None:
                    st.error("Please provide a photo (camera capture or file upload).")
                else:
                    # Decode image bytes → numpy BGR
                    nparr = np.frombuffer(enroll_img_bytes, np.uint8)
                    face_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    if face_img is None:
                        st.error("Could not decode the image. Please try another photo.")
                    else:
                        with st.spinner("Computing face embedding…"):
                            try:
                                new_sid = frdb.enroll_student(
                                    name=enroll_name.strip(),
                                    roll_number=enroll_roll.strip(),
                                    face_image_bgr=face_img,
                                    db_path=DB_PATH,
                                    store_photo=True,
                                )
                                st.success(
                                    f"✅ Enrolled **{enroll_name.strip()}** "
                                    f"(Roll: {enroll_roll.strip()}, ID: {new_sid})"
                                )
                                frdb.load_embeddings(DB_PATH)
                            except ValueError as exc:
                                st.error(str(exc))
                            except Exception as exc:
                                st.error(f"Enrollment failed: {exc}")

            # ── Enrolled students table ───────────────────────────────────
            st.divider()
            st.subheader("Enrolled Students")
            students = get_all_students(DB_PATH)
            if not students:
                st.info("No students enrolled yet.")
            else:
                for stu in students:
                    cols = st.columns([3, 2, 3, 1])
                    cols[0].write(f"**{stu['name']}**")
                    cols[1].write(stu["roll_number"])
                    cols[2].caption(f"Enrolled: {stu['enrolled_at'][:19]}")
                    if cols[3].button("🗑", key=f"del_stu_{stu['id']}",
                                      help=f"Delete {stu['name']}"):
                        frdb.remove_student(stu["id"], db_path=DB_PATH)
                        st.success(f"Deleted {stu['name']} ({stu['roll_number']})")
                        st.rerun()

                st.caption(f"Total enrolled: **{len(students)}**")

        # ── Sub-tab B: Live Recognition Log ───────────────────────────────
        with sub_live:
            st.subheader("Live Recognition Log")
            if not st.session_state.get("recognition_enabled"):
                st.info(
                    "Face recognition is currently **OFF**. "
                    "Enable it in the sidebar to start recognising students."
                )
            else:
                recog_state = st.session_state.get("_recog_state", {})
                if not recog_state:
                    st.info("No students recognised yet in the current session.")
                else:
                    rows = []
                    for entry in recog_state.values():
                        rows.append({
                            "Name":    entry["name"],
                            "Roll No": entry["roll_number"],
                            "Status":  entry["status"],
                            "Time in Class": fmt_duration(entry["duration_sec"]),
                        })
                    df_recog = pd.DataFrame(rows)

                    def _status_colour(val):
                        m = {
                            "Present":     "background-color:#d4edda;color:#155724",
                            "Left":        "background-color:#f8d7da;color:#721c24",
                            "In Progress": "background-color:#fff3cd;color:#856404",
                        }
                        return m.get(val, "")

                    st.dataframe(
                        df_recog.style.map(_status_colour, subset=["Status"]),
                        width="stretch",
                        hide_index=True,
                    )
                    st.caption(f"Recognised this session: **{len(rows)}**")

                # Past session recognition events
                st.divider()
                st.subheader("Past Session Recognition Events")
                session_id = st.session_state.get("session_id")
                if session_id:
                    past_events = get_recognition_events(session_id, DB_PATH)
                    if past_events:
                        st.dataframe(
                            pd.DataFrame(past_events)[[
                                "name", "roll_number", "status",
                                "duration_sec", "first_seen_at", "last_seen_at"
                            ]].rename(columns={
                                "name": "Name", "roll_number": "Roll No",
                                "status": "Status", "duration_sec": "Duration (s)",
                                "first_seen_at": "First Seen", "last_seen_at": "Last Seen",
                            }),
                            width="stretch", hide_index=True,
                        )
                    else:
                        st.info("No recognition events saved for this session yet.")
