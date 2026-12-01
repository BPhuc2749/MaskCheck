"""Bounded synchronous inference suitable for ZeroGPU (no worker threads)."""
import csv
import math
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO
from pipeline import Detector, MediaError
from tracking import Tracker, VideoStats
from video_encoder import VideoEncoder

OUTPUTS = Path(tempfile.gettempdir()) / "maskcheck-online-results"
OUTPUTS.mkdir(parents=True, exist_ok=True)


class OnlineDetector(Detector):
    def __init__(self, weights, use_gpu=False):
        if not weights.is_file():
            raise FileNotFoundError("Chưa có checkpoint MaskCheck.")
        self.cv, self.torch = cv2, torch
        cv2.setNumThreads(1)
        self.model = YOLO(str(weights), task="detect")
        if set(self.model.names.values()) != {"with_mask", "without_mask"}:
            raise ValueError("Checkpoint phải có hai lớp khẩu trang của MaskCheck.")
        self.device = "0" if use_gpu else "cpu"
        self.device_name = "ZeroGPU" if use_gpu else "CPU"
        self.gpu = None
        self.model.to("cuda:0" if use_gpu else "cpu")


def validate(source, confidence, video=False):
    if not source:
        raise MediaError("Hãy tải tệp hoặc chọn tệp mẫu trước.")
    source = Path(source)
    extensions = {".mp4", ".webm", ".mov", ".avi"} if video else {".jpg", ".jpeg", ".png", ".webp"}
    limit = 30 if video else 20
    if not source.is_file() or source.suffix.lower() not in extensions:
        raise MediaError("Định dạng tệp chưa được hỗ trợ.")
    if not 0 < source.stat().st_size <= limit * 1024**2:
        raise MediaError(f"Tệp phải có nội dung và không vượt {limit} MB.")
    if not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not .1 <= confidence <= .9:
        raise MediaError("Confidence phải nằm trong khoảng 0,10–0,90.")
    return source


def new_output():
    now = time.time()
    root = OUTPUTS.resolve()
    for directory in root.iterdir():
        if directory.is_dir() and not directory.is_symlink() and now - directory.stat().st_mtime > 3600:
            resolved = directory.resolve()
            if resolved.is_relative_to(root):
                shutil.rmtree(resolved, ignore_errors=True)
    directory = root / uuid.uuid4().hex
    directory.mkdir()
    return directory


def summary_text(result, device, video=False):
    s = result["summary"]
    rate = "N/A" if s["rate"] is None else f'{s["rate"] * 100:.1f}%'
    unit = "lượt ID theo giây" if video else "khuôn mặt"
    return (f'**Đeo khẩu trang:** {s["with_mask"]} · **Không đeo/đeo sai cách:** {s["without_mask"]} '
            f'· **Tổng:** {s["total"]} {unit} · **Tỷ lệ:** {rate}\n\n'
            f'**Thiết bị:** {device} · **Thời gian xử lý:** {result["elapsed"]:.2f} giây')


def image_result(detector, source, confidence):
    source = validate(source, confidence)
    output = new_output() / "result.png"
    result = detector.image(source, output, confidence)
    rows = [[i + 1, "Đeo khẩu trang" if d["label"] == "with_mask" else "Không đeo/đeo sai cách",
             round(d["confidence"] * 100, 1), *[round(x) for x in d["box"]]] for i, d in enumerate(result["detections"])]
    return str(output), summary_text(result, detector.device_name), rows, str(output)


def video_result(detector, source, confidence):
    source = validate(source, confidence, video=True)
    directory = new_output()
    output = directory / "result.webm"
    capture = cv2.VideoCapture(str(source))
    writer = None
    start = time.perf_counter()
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        expected = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not capture.isOpened() or not math.isfinite(fps) or not 1 <= fps <= 120:
            raise MediaError("Không đọc được video hoặc FPS không được hỗ trợ.")
        if math.isfinite(expected) and expected > 20 * fps + 1:
            raise MediaError("Video vượt giới hạn 20 giây của bản online.")
        output_fps = min(fps, 15)
        tracker, stats = Tracker(output_fps), VideoStats()
        source_frames = frames = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if source_frames >= math.ceil(20 * fps):
                raise MediaError("Video vượt giới hạn 20 giây.")
            timestamp = source_frames / fps
            source_frames += 1
            if timestamp + 1e-7 < frames / output_fps:
                continue
            height, width = frame.shape[:2]
            if height * width > 3840 * 2160:
                raise MediaError("Khung hình vượt giới hạn 8,3 megapixel.")
            if writer is None:
                factor = min(1, 960 / max(width, height))
                size = (max(2, round(width * factor / 2) * 2), max(2, round(height * factor / 2) * 2))
                writer = VideoEncoder(source, output, output_fps, size)
            frame = cv2.resize(frame, size)
            detections = detector.predict(frame, confidence)
            visible = tracker.update(detections, frames)
            stats.observe(int(frames / output_fps + 1e-9), visible)
            detector.draw(frame, visible)
            writer.write(frame)
            frames += 1
            if time.perf_counter() - start > 45:
                raise MediaError("Video xử lý quá lâu. Hãy dùng clip ngắn hơn.")
        if not frames:
            raise MediaError("Video không có khung hình đọc được.")
        writer.finish(frames / output_fps)
    finally:
        capture.release()
        if writer is not None:
            writer.close()
    result = stats.finish()
    result["elapsed"] = time.perf_counter() - start
    csv_path = directory / "statistics.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        w = csv.DictWriter(file, fieldnames=["second", "with_mask", "without_mask", "total", "rate"])
        w.writeheader()
        w.writerows(result["seconds"])
    return str(output), summary_text(result, detector.device_name, video=True), str(csv_path), str(output)
