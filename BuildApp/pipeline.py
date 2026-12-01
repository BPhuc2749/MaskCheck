"""Run the selected YOLOv8s checkpoint on uploaded media."""

import csv
import logging
import math
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter, sleep

from tracking import Detection, Tracker, VideoStats, WITH_MASK, WITHOUT_MASK, iou, summarize

ROOT = Path(__file__).resolve().parent
WEIGHTS = Path(os.environ.get("MASKCHECK_WEIGHTS", str(
    ROOT.parent / "Train_CaiTien/yolov8s_WIoU/yolov8s_WIoU/weights/best.pt"
))).expanduser()
IMAGE_SIZE = 512
NMS_IOU = 0.50
COLORS = {WITH_MASK: (137, 225, 62), WITHOUT_MASK: (100, 127, 255)}
MAX_PIXELS = 3840 * 2160
MAX_SECONDS = 300


class MediaError(ValueError):
    pass


class DeviceUnavailable(RuntimeError):
    pass


class Detector:
    def __init__(self, device=None):
        if not WEIGHTS.is_file():
            raise FileNotFoundError(f"Không tìm thấy trọng số WIoU tại {WEIGHTS}")
        os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
        import cv2
        import torch
        from ultralytics import YOLO

        self.cv = cv2
        self.torch = torch
        cv2.setNumThreads(1)
        self.model = YOLO(str(WEIGHTS), task="detect")
        if set(self.model.names.values()) != {WITH_MASK, WITHOUT_MASK}:
            raise RuntimeError("Checkpoint cần có hai lớp with_mask và without_mask.")
        requested = device or os.getenv("MASKCHECK_DEVICE") or None
        self.device = requested if requested not in {None, "gpu"} else (
            "0" if torch.cuda.is_available() else "cpu"
        )
        self.gpu = None
        if self.device == "cpu" or self.device.startswith("dml:"):
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.device_name = self.device.upper() if self.device == "cpu" else self.device
        if self.device.isdecimal():
            try:
                self.device_name = torch.cuda.get_device_name(int(self.device))
            except (RuntimeError, AssertionError, ValueError) as exc:
                raise DeviceUnavailable("Không khởi tạo được GPU CUDA. Hãy chọn CPU hoặc kiểm tra driver.") from exc
        if self.device.startswith("dml:") or (requested in {None, "gpu"} and self.device == "cpu"):
            from gpu_detector import ADAPTER_FILE, DirectMLWorker, graph_path

            try:
                adapter = int(self.device.split(":", 1)[1]) if self.device.startswith("dml:") else (
                    int(ADAPTER_FILE.read_text(encoding="ascii")) if ADAPTER_FILE.is_file() else None
                )
                if adapter is None and requested == "gpu":
                    raise DeviceUnavailable("GPU chưa khả dụng. Hãy chọn CPU hoặc thiết lập GPU theo README.")
                if adapter is not None:
                    self.gpu = DirectMLWorker(graph_path(WEIGHTS), adapter, IMAGE_SIZE)
                    self.device_name = f"DirectML (GPU {adapter})"
            except DeviceUnavailable:
                raise
            except Exception as exc:
                if requested:
                    logging.exception("Không khởi tạo được GPU DirectML")
                    raise DeviceUnavailable("Không chạy được GPU DirectML. Hãy chọn CPU hoặc kiểm tra cấu hình GPU.") from exc
                logging.warning("DirectML không khả dụng, chuyển sang CPU: %s", exc)

    def predict(self, frame, confidence):
        if self.gpu is not None:
            try:
                rows = self.gpu.predict(frame, confidence, NMS_IOU)
            except (OSError, ValueError, RuntimeError) as exc:
                logging.exception("DirectML dừng trong lúc suy luận")
                raise DeviceUnavailable("GPU dừng trong lúc nhận diện. Hãy thử lại hoặc chọn CPU.") from exc
        else:
            # Passing a torch.device keeps Ultralytics from rewriting CUDA_VISIBLE_DEVICES.
            device = self.torch.device(f"cuda:{self.device}" if self.device.isdecimal() else self.device)
            result = self.model.predict(
                frame, imgsz=IMAGE_SIZE, conf=confidence, iou=NMS_IOU, agnostic_nms=True,
                device=device, rect=False, verbose=False,
                half=self.device.isdecimal(),
            )[0]
            rows = result.boxes.data.cpu().tolist()
        return [
            Detection(tuple(row[:4]), self.model.names[int(row[5])], row[4])
            for row in rows
        ]

    def draw(self, frame, visible, box_scale=(1.0, 1.0)):
        cv = self.cv
        height, width = frame.shape[:2]
        sx, sy = box_scale
        zoom = max(sx, sy)
        line = max(1, round(zoom))
        captions = []
        for key, label, detection in visible:
            a, b, c, d = detection.box
            x1, y1, x2, y2 = map(round, (a * sx, b * sy, c * sx, d * sy))
            x1, x2 = min(width - 1, x1), min(width - 1, x2)
            y1, y2 = min(height - 1, y1), min(height - 1, y2)
            color = COLORS[label]
            prefix = f"#{key} " if key is not None else ""
            score = f" {detection.confidence:.0%}" if key is None else ""
            name = label.replace("_", " ")
            caption = f"{prefix}{name}{score}"
            scale = max(.29, min(.65, width / (sx * 1550), max(1, c - a) / 120)) * zoom
            (text_width, text_height), baseline = cv.getTextSize(
                caption, cv.FONT_HERSHEY_SIMPLEX, scale, line
            )
            label_height = text_height + baseline + 4 * line
            cv.rectangle(frame, (x1, y1), (x2, y2), color, line, cv.LINE_AA)
            captions.append(((x1, y1, x2, y2), caption, color, scale, text_width + 6 * line, label_height, text_height))
        placed = []
        for (x1, y1, x2, y2), caption, color, scale, label_width, label_height, text_height in captions:
            candidates = []
            for x, y in [(x1, y1 - label_height), (x2 - label_width, y1 - label_height),
                         (x1, y2 + 1), (x2 - label_width, y2 + 1), (x1, y1)]:
                x = max(0, min(x, width - label_width))
                y = max(0, min(y, height - label_height))
                candidates.append((x, y, x + label_width, y + label_height))
            chosen = min(candidates, key=lambda position: sum(iou(position, prior) for prior in placed))
            placed.append(chosen)
            x, y, right, bottom = chosen
            cv.rectangle(frame, (x, y), (right, bottom), color, -1)
            cv.putText(frame, caption, (x + 3 * line, y + text_height + 2 * line),
                       cv.FONT_HERSHEY_SIMPLEX, scale, (27, 23, 14), line, cv.LINE_AA)

    def image(self, source, output, confidence):
        import numpy as np

        start = perf_counter()
        frame = self.cv.imdecode(np.fromfile(source, dtype=np.uint8), self.cv.IMREAD_COLOR)
        if frame is None:
            raise MediaError("Không đọc được ảnh. Kiểm tra định dạng hoặc thử một tệp khác.")
        if frame.shape[0] * frame.shape[1] > MAX_PIXELS:
            raise MediaError("Ảnh vượt giới hạn 8,3 megapixel.")
        detections = self.predict(frame, confidence)
        self.draw(frame, [(None, det.label, det) for det in detections])
        ok, encoded = self.cv.imencode(".png", frame)
        if not ok:
            raise MediaError("Không mã hóa được ảnh kết quả.")
        encoded.tofile(output)
        return {
            "summary": summarize(Counter(det.label for det in detections)),
            "detections": [
                {"label": det.label, "confidence": det.confidence, "box": det.box}
                for det in sorted(detections, key=lambda det: -det.confidence)
            ],
            "elapsed": perf_counter() - start,
        }

    def video(self, source, output, confidence, report, publish=None):
        from motion import Motion
        from video_encoder import EncoderError, VideoEncoder

        cv = self.cv
        start = perf_counter()
        capture = cv.VideoCapture(str(source))
        writer = None
        worker = ThreadPoolExecutor(max_workers=1, initializer=self.torch.init_num_threads)
        future = None
        frames = 0
        observations = 0
        inferences = 0
        scene = 0
        inference_cost = .1
        playback_start = None
        previous_gray = None
        visible = []
        frame_counts = []
        try:
            if not capture.isOpened():
                raise MediaError("Không mở được video. Hãy thử MP4 (H.264) hoặc WebM (VP8).")
            fps = capture.get(cv.CAP_PROP_FPS)
            if not math.isfinite(fps) or not 1 <= fps <= 240:
                raise MediaError("Không đọc được FPS hợp lệ từ video.")
            frame_count = capture.get(cv.CAP_PROP_FRAME_COUNT)
            expected = round(frame_count) if math.isfinite(frame_count) and frame_count > 0 else 0
            if expected > MAX_SECONDS * fps + 1:
                raise MediaError("Video vượt giới hạn 5 phút.")
            tracker, stats = Tracker(fps), VideoStats()
            preview = output.with_name("preview.jpg")
            preview_has_box = False
            last_preview = 0.0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frames >= math.ceil(MAX_SECONDS * fps):
                    raise MediaError("Video vượt giới hạn 5 phút.")
                height, width = frame.shape[:2]
                if height * width > MAX_PIXELS:
                    raise MediaError("Khung hình video vượt giới hạn 8,3 megapixel.")
                if writer is None:
                    export_size = (width, height)
                    factor = min(1, 960 / max(width, height))
                    size = (max(2, round(width * factor / 2) * 2),
                            max(2, round(height * factor / 2) * 2))
                    box_scale = (width / size[0], height / size[1])
                    writer = VideoEncoder(source, output, fps, export_size)
                    motion = Motion(size)
                if (width, height) != export_size:
                    frame = cv.resize(frame, export_size, interpolation=cv.INTER_LINEAR)
                analysis = frame if size == export_size else cv.resize(frame, size, interpolation=cv.INTER_AREA)
                gray = motion.gray(analysis)
                if previous_gray is None:
                    started = perf_counter()
                    detections = self.predict(analysis, confidence)
                    inferences += 1
                    inference_cost = perf_counter() - started
                    observations += 1
                    visible = tracker.update(detections, frames, observations)
                    playback_start = perf_counter()
                elif motion.cut(previous_gray, gray):
                    scene += 1
                    tracker.tracks.clear()
                    visible = []
                else:
                    predicted = motion.shift(previous_gray, gray, [det for _, _, det in visible])
                    visible = [(key, label, moved) for (key, label, _), moved in zip(visible, predicted)
                               if moved is not None]
                    tracker.move(visible)

                if future is not None and future.done():
                    detections = future.result()
                    future = None
                    inference_cost = .65 * inference_cost + .35 * (perf_counter() - submitted_at)
                    observations += 1
                    if scene == submitted_scene:
                        aligned = motion.shift(submitted_gray, gray, detections)
                        visible = tracker.update([det for det in aligned if det is not None], frames, observations)

                remaining = (expected - frames) / fps if expected else math.inf
                if frames > 0 and future is None and remaining > min(.25, inference_cost):
                    submitted_at, submitted_gray, submitted_scene = perf_counter(), gray, scene
                    future = worker.submit(self.predict, analysis.copy(), confidence)
                    inferences += 1
                previous_gray = gray

                counts = Counter(label for _, label, _ in visible)
                frame_counts.append([counts[WITH_MASK], counts[WITHOUT_MASK]])
                stats.observe(int(frames / fps + 1e-9), visible)
                self.draw(frame, visible, box_scale)
                deadline = playback_start + frames / fps
                frames += 1
                delay = deadline - perf_counter()
                if delay > 0:
                    sleep(delay)
                now = perf_counter()
                save_poster = frames == 1 or (not preview_has_box and visible)
                send_preview = publish is not None and (fps <= 30 or now - last_preview >= 1 / 30)
                if save_poster or send_preview:
                    if analysis is not frame:
                        self.draw(analysis, visible)
                    ok, encoded = cv.imencode(".jpg", analysis, [cv.IMWRITE_JPEG_QUALITY, 78])
                    if ok:
                        if save_poster:
                            encoded.tofile(preview)
                            preview_has_box = bool(visible)
                        if send_preview:
                            publish(frames, encoded.tobytes(), *frame_counts[-1], fps)
                            last_preview = now
                writer.write(frame)
                if frames == 1 or frames % max(1, round(fps / 2)) == 0:
                    report(frames, expected, fps, frames / (perf_counter() - start))
            if not frames:
                raise MediaError("Video không có khung hình đọc được.")
            # Container estimates may round up slightly, especially for variable-rate sources.
            if expected and frames + max(2, round(expected * 0.05)) < expected:
                raise MediaError("Video dừng giải mã sớm. Hãy xuất lại tệp rồi thử lại.")
            delay = playback_start + frames / fps - perf_counter()
            if delay > 0:
                sleep(delay)
            writer.finish(frames / fps)
        except EncoderError as exc:
            raise MediaError(str(exc)) from exc
        finally:
            capture.release()
            worker.shutdown(cancel_futures=True)
            if writer is not None:
                writer.close()
        elapsed = perf_counter() - start
        if not output.is_file() or output.stat().st_size == 0:
            raise MediaError("Không tạo được video kết quả.")
        result = stats.finish()
        fields = ("second", WITH_MASK, WITHOUT_MASK, "total", "rate")
        with output.with_name("statistics.csv").open("w", encoding="utf-8-sig", newline="") as file:
            csv_writer = csv.DictWriter(file, fieldnames=fields)
            csv_writer.writeheader()
            csv_writer.writerows(result["seconds"])
        return {
            **result, "frames": frames, "source_fps": fps, "elapsed": elapsed,
            "processing_fps": frames / elapsed, "duration": frames / fps,
            "playback_elapsed": elapsed - (playback_start - start),
            "inference_frames": inferences, "frame_counts": frame_counts,
            "width": export_size[0], "height": export_size[1],
        }
