# ClassWatch AI

**Real-Time Classroom Attendance and Student Activity Monitoring using Computer Vision and MLOps**

---

## Overview

ClassWatch AI is a privacy-first classroom monitoring tool that uses a standard webcam to anonymously track faces, estimate head orientation and eye state, classify observable activity, and assist teachers with attendance tracking.

**Key principles:**
- Anonymous tracking IDs only — no face recognition by default
- No video stored by default
- All alerts are teacher recommendations, not automated judgements
- Teacher manually confirms all attendance suggestions
- Head-down posture may indicate reading or note-taking, not disengagement

---

## Features

| Feature | Description |
|---|---|
| Live camera | Webcam or video file input |
| Face detection | MediaPipe Face Mesh, up to 30 faces |
| Anonymous tracking | IoU-based tracker, temporary IDs (e.g. P3A7F2) |
| Head pose | Front / Left / Right / Head down / Head up |
| Eye state | Open / Possibly closed (EAR + temporal smoothing) |
| Activity | Active-looking / Looking away / Head down / Possible drowsiness |
| Attendance | Presence timing, teacher confirmation, CSV export |
| Alerts | Configurable thresholds, cooldowns, acknowledgement |
| Dashboard | 5-tab Streamlit UI |
| SQLite | Sessions, participants, observations, alerts |
| MLflow | Experiment tracking, training pipeline |

---

## Project Structure

```
ClassWatch-AI/
├── app.py           # Streamlit dashboard
├── vision.py        # Camera, face detection, head pose, eye analysis, tracker
├── activity.py      # Activity classification (rule-based + optional ML model)
├── attendance.py    # Attendance tracking and CSV export
├── alerts.py        # Alert generation and management
├── database.py      # SQLite persistence layer
├── train.py         # MLflow training pipeline
├── requirements.txt
├── config.yaml      # All configurable thresholds
├── Dockerfile
├── .gitignore
├── data/            # SQLite DB, labelled training data
├── models/          # Trained model artifacts
├── reports/         # CSV exports
├── tests/           # Pytest suite
└── mlruns/          # MLflow tracking data
```

---

## Installation

### Requirements
- Python 3.11 (recommended) or 3.10+
- Webcam (for live mode)

### Steps

```bash
# 1. Clone or download the project
cd ClassWatch-AI

# 2. Create a virtual environment (recommended)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Running the Application

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

1. Enter your camera source in the sidebar (0 = default webcam, or path to a video file for testing).
2. Click **▶ Start**.
3. The live feed with detection boxes appears on the **Live Classroom** tab.

---

## Running Tests

```bash
pytest tests/ -v
```

Expected output: all tests pass. Tests cover activity classification, duration calculations, attendance logic, alert generation, database operations, and CSV export. Vision tests that require a webcam are skipped if no camera is available.

---

## Configuration

Edit `config.yaml` to adjust thresholds:

```yaml
activity_thresholds:
  head_down_observation_sec: 30    # start observing
  head_down_warning_sec: 90        # first warning alert
  head_down_sustained_sec: 180     # sustained inactivity alert

alerts:
  cooldown_sec: 60                 # min gap between same alert for same ID
  head_down_trigger_sec: 90
```

---

## MLflow Training Pipeline

The rule-based classifier works immediately without training data.

To train a machine learning model when you have labelled data:

```bash
# CSV must have columns: head_direction, eye_state, ear, head_down_sec, label
python train.py --data data/labelled/activity_labels.csv --model models/activity_model

# View results in MLflow UI
mlflow ui
# Open http://localhost:5000
```

The trained model is loaded automatically by the activity classifier if present at `models/activity_model`.

---

## Docker

### Build

```bash
docker build -t classwatch-ai .
```

### Run with a video file

```bash
# Mount a video file into the container for testing
docker run -p 8501:8501 -v /path/to/video.mp4:/app/test.mp4 classwatch-ai
```

Then set the camera source to `/app/test.mp4` in the dashboard.

### Webcam in Docker

`cv2.VideoCapture(0)` requires passing the physical device:

```bash
# Linux only
docker run -p 8501:8501 --device=/dev/video0 classwatch-ai
```

This is not supported on Windows/macOS Docker Desktop. Use a video file for testing in containers.

---

## GitHub Push

```bash
git init
git add -A
git commit -m "ClassWatch AI: initial release"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/classwatch-ai.git
git push -u origin main
```

## Cloud Deployment (Streamlit Community Cloud)

> Public link works from any device. Browser camera connections may need a TURN relay depending on the device's network.

1. Push repo to GitHub (steps above)
2. Go to **https://share.streamlit.io**
3. Click **New app**
4. Connect your GitHub account
5. Select repo: `classwatch-ai`, branch: `main`, file: `app.py`
6. Click **Deploy**
7. Get your public link: `https://YOUR_USERNAME-classwatch-ai-app-XXXX.streamlit.app`

**Browser camera** uses WebRTC; on Streamlit Community Cloud, some networks require TURN relay credentials.

### Enable reliable browser camera connections

1. Create a Cloudflare Realtime TURN key in the Cloudflare dashboard. Cloudflare offers a free monthly relay allowance; relay traffic beyond that allowance may be billable.
2. In Streamlit Community Cloud, open the app's **Settings → Secrets** and add:

   ```toml
   CLOUDFLARE_TURN_KEY_ID = "your-turn-key-id"
   CLOUDFLARE_TURN_KEY_API_TOKEN = "your-turn-api-token"
   ```

3. Save the secrets and reboot the app. The app fetches short-lived ICE credentials server-side; do not put TURN keys in GitHub or share them publicly.

**Workarounds for cloud deployment:**
1. **Video file upload:** Upload a pre-recorded video file through the Streamlit file uploader (requires a minor app modification to accept uploaded files via `st.file_uploader`).
2. **WebRTC:** Use `streamlit-webrtc` to stream from the user's browser camera to the server for processing. This adds a dependency and requires a TURN server for reliable connections.
3. **Local execution is recommended** for real classroom use, as it provides the lowest latency and direct webcam access.

**To deploy on Streamlit Cloud (video file / demo mode):**
1. Push the repository to GitHub (ensure `data/classwatch.db` and `mlruns/` are in `.gitignore`).
2. Connect the repository at share.streamlit.io.
3. Set the camera source to a video file path that is part of the repository.

---

## Privacy Notes

- No face recognition is enabled by default.
- No video is stored by default.
- Only anonymous tracking IDs and behavioural observations are saved to the database.
- All attendance suggestions require manual teacher confirmation.
- Alerts are recommendations only and must not be used as evidence in disciplinary proceedings.
- Head-down posture is not equivalent to sleeping; it may indicate reading, writing, or note-taking.

---

## Limitations

- MediaPipe Face Mesh performs best with clear frontal lighting.
- Accuracy of head pose estimation degrades at extreme angles.
- EAR-based eye closure detection is an approximation and may misfire with glasses, partial occlusion, or extreme head angles.
- The activity classifier is rule-based unless labelled training data is provided via `train.py`.
- No accuracy figures are claimed for the rule-based system; it is a heuristic, not a validated model.

---

## License

This project is provided for educational and research purposes.
