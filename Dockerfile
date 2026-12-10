FROM python:3.11-slim

# System dependencies for OpenCV headless
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
# Use headless OpenCV in Docker (no display needed for stream processing)
RUN pip install --no-cache-dir opencv-python-headless>=4.9.0 \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p data models reports data/labelled mlruns

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

ENV STREAMLIT_SERVER_HEADLESS=true
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Note: cv2.VideoCapture(0) does not work in a container without a physical device
# passed through. For cloud/container deployment, webcam access requires WebRTC
# or a video file provided at runtime. See README.md for details.

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
