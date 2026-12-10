"""
Download the MediaPipe FaceLandmarker .task model file.
Run once before starting the app:
    python download_model.py
"""
import urllib.request
import os
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)
MODEL_DIR  = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "face_landmarker.task"

def download():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists():
        print(f"Model already present: {MODEL_PATH}")
        return str(MODEL_PATH)
    print(f"Downloading FaceLandmarker model from:\n  {MODEL_URL}")
    print("This is ~3 MB and only needed once.")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print(f"Saved to: {MODEL_PATH}")
    return str(MODEL_PATH)

if __name__ == "__main__":
    download()
