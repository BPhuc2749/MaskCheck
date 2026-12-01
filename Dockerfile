FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MASKCHECK_WEIGHTS=/app/weights/best.pt \
    YOLO_CONFIG_DIR=/tmp/maskcheck-ultralytics \
    MPLCONFIGDIR=/tmp/maskcheck-matplotlib \
    YOLO_AUTOINSTALL=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 maskcheck
WORKDIR /app
COPY requirements.txt ./requirements.txt
COPY BuildApp/requirements.txt ./BuildApp/requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY --chown=1000:1000 BuildApp/ ./BuildApp/
COPY --chown=1000:1000 Train_CaiTien/yolov8s_WIoU/yolov8s_WIoU/weights/best.pt ./weights/best.pt
USER maskcheck
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/health', timeout=4)"
CMD ["python", "BuildApp/app.py", "--host", "0.0.0.0", "--port", "8765"]
