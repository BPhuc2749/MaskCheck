"""Local HTTP service for the MaskCheck demo."""

import argparse
import json
import logging
import mimetypes
import os
import re
import shutil
import socket
import struct
import sys
import tempfile
import threading
import time
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from pipeline import Detector, DeviceUnavailable, MediaError, ROOT, WEIGHTS

WEB = ROOT / "web"
STORAGE_CONFIG = ROOT / ".runtime" / "storage-root"
FORMATS = {"image": {".jpg", ".jpeg", ".png", ".webp"}, "video": {".mp4", ".webm", ".mov", ".avi"}}
LIMITS = {"image": 20 * 1024**2, "video": 100 * 1024**2}
ARTIFACTS = {"result.png", "result.webm", "statistics.csv", "preview.jpg"}
MAX_AGE = 3600


class Jobs:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.records = {}
        self.lock = threading.Condition()
        self.active = None
        self.detectors = {}
        self.preview = None

    def reserve(self, kind):
        with self.lock:
            if self.active is not None:
                return None
            for key, job in list(self.records.items()):
                if time.monotonic() - job["updated"] > MAX_AGE:
                    shutil.rmtree(self.directory / key, ignore_errors=True)
                    del self.records[key]
            key = uuid.uuid4().hex
            (self.directory / key).mkdir()
            self.records[key] = {"id": key, "mode": kind, "state": "running", "updated": time.monotonic()}
            self.active = key
            self.preview = None
            return key

    def update(self, key, **fields):
        with self.lock:
            self.records[key].update(fields, updated=time.monotonic())
            if self.records[key]["state"] in {"done", "error"}:
                self.active = None
                self.preview = None
                self.lock.notify_all()

    def publish(self, key, frame, jpeg, masked, unmasked, fps):
        with self.lock:
            if self.active == key:
                self.preview = (frame, jpeg, masked, unmasked, fps)
                self.lock.notify_all()

    def next_preview(self, key, after):
        with self.lock:
            def ready():
                return self.active != key or (self.preview is not None and self.preview[0] > after)

            self.lock.wait_for(ready, timeout=1)
            if self.active != key:
                return False, None
            return True, self.preview if ready() else None

    def get(self, key):
        with self.lock:
            job = self.records.get(key)
            if job is None or (key != self.active and time.monotonic() - job["updated"] > MAX_AGE):
                return None
            return {name: value for name, value in job.items() if name != "updated"}

    def run(self, key, kind, source, confidence, device):
        directory = self.directory / key
        try:
            self.update(key, phase="Đang nạp mô hình")
            if device not in self.detectors:
                self.detectors[device] = Detector(device=device)
            detector = self.detectors[device]
            self.update(key, phase="Đang nhận diện", device=detector.device_name)
            output = directory / ("result.png" if kind == "image" else "result.webm")
            if kind == "image":
                result = detector.image(source, output, confidence)
            else:
                result = detector.video(
                    source, output, confidence, lambda frames, expected, source_fps, speed: self.update(
                        key, frames=frames, expected=expected, source_fps=source_fps, processing_fps=speed
                    ),
                    lambda *preview: self.publish(key, *preview),
                )
                result["csv"] = f"/api/jobs/{key}/statistics.csv"
            result.update(media=f"/api/jobs/{key}/{output.name}", device=detector.device_name)
            self.update(key, state="done", result=result)
        except DeviceUnavailable as exc:
            self.detectors.pop(device, None)
            self.update(key, state="error", error=str(exc))
        except MediaError as exc:
            self.update(key, state="error", error=str(exc))
        except (ImportError, FileNotFoundError) as exc:
            logging.exception("Không nạp được mô hình")
            self.update(key, state="error", error=f"Không nạp được mô hình: {exc}")
        except Exception:
            logging.exception("Xử lý thất bại")
            self.update(key, state="error", error="Không xử lý được tệp. Xem chi tiết tại cửa sổ chạy MaskCheck.")
        finally:
            source.unlink(missing_ok=True)
            if self.get(key)["state"] == "error":
                for name in ARTIFACTS:
                    (directory / name).unlink(missing_ok=True)


class Server(ThreadingHTTPServer):
    def __init__(self, port, jobs, host="127.0.0.1"):
        super().__init__((host, port), Handler)
        self.jobs = jobs

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def send_json(self, data, status=HTTPStatus.OK):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def error(self, message, status):
        self.send_json({"error": message}, status)

    def reject_upload(self, message, status):
        self.error(message, status)
        # Deliver the response before closing a socket whose upload may still be arriving.
        try:
            remaining = min(int(self.headers.get("Content-Length", "0")), max(LIMITS.values()))
            self.connection.shutdown(socket.SHUT_WR)
            self.connection.settimeout(1)
            deadline = time.monotonic() + 2
            while remaining > 0 and time.monotonic() < deadline:
                chunk = self.rfile.read1(min(256 * 1024, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
        except (OSError, ValueError):
            pass

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/health":
            available = WEIGHTS.is_file()
            self.send_json({"status": "ok" if available else "missing_model", "model_available": available},
                           HTTPStatus.OK if available else HTTPStatus.SERVICE_UNAVAILABLE)
            return
        static = {"/": "index.html", "/app.css": "app.css", "/app.js": "app.js", "/icon.svg": "icon.svg"}
        if path in static:
            self.send_file(WEB / static[path])
            return
        samples = {
            "/samples/anh-mau.jpg": "anh-mau.jpg",
            "/samples/video-cong-cong.mp4": "video-cong-cong.mp4",
            "/samples/video-mau.webm": "video-mau.webm",
        }
        if path in samples and (ROOT / "samples" / samples[path]).is_file():
            self.send_file(ROOT / "samples" / samples[path])
            return
        match = re.fullmatch(r"/api/jobs/([a-f0-9]{32})(?:/([a-z.]+))?", path)
        if match:
            key, name = match.groups()
            job = self.server.jobs.get(key)
            if job and name is None:
                self.send_json(job)
                return
            if job and name in {"live.mjpg", "live.frames"} and job["mode"] == "video":
                self.stream_preview(key, binary=name == "live.frames")
                return
            if job and job["state"] == "done" and name in ARTIFACTS:
                file = self.server.jobs.directory / key / name
                if file.is_file():
                    self.send_file(file)
                    return
        self.error("Không tìm thấy tài nguyên hoặc kết quả đã hết hạn.", HTTPStatus.NOT_FOUND)

    def stream_preview(self, key, binary):
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/octet-stream" if binary
                         else "multipart/x-mixed-replace; boundary=maskcheck")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        after = 0
        while True:
            running, preview = self.server.jobs.next_preview(key, after)
            if not running:
                if not binary:
                    self.wfile.write(b"--maskcheck--\r\n")
                return
            if preview is None:
                continue
            after, jpeg, masked, unmasked, fps = preview
            if binary:
                self.wfile.write(struct.pack("!IIHHd", len(jpeg), after, masked, unmasked, fps) + jpeg)
            else:
                self.wfile.write(
                    f"--maskcheck\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n"
                    f"X-Frame: {after}\r\n\r\n".encode("ascii") + jpeg + b"\r\n"
                )

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path != "/api/jobs":
            self.reject_upload("Đường dẫn không hợp lệ.", HTTPStatus.NOT_FOUND)
            return
        host = self.headers.get("Host")
        allowed_hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if host not in allowed_hosts or self.headers.get("Origin") not in {None, f"http://{host}"}:
            self.reject_upload("Yêu cầu phải xuất phát từ giao diện MaskCheck trên máy này.", HTTPStatus.FORBIDDEN)
            return
        params = parse_qs(url.query)
        kind = params.get("mode", [""])[0]
        device = params.get("device", ["cpu"])[0]
        extension = params.get("ext", [""])[0].lower()
        if device not in {"cpu", "gpu"}:
            self.reject_upload("Thiết bị nhận diện phải là CPU hoặc GPU.", HTTPStatus.BAD_REQUEST)
            return
        if extension not in FORMATS.get(kind, set()):
            self.reject_upload("Định dạng tệp chưa được hỗ trợ.", HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return
        try:
            confidence = float(params.get("conf", ["0.35"])[0])
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            confidence, size = 0, 0
        if not 0.10 <= confidence <= 0.90 or size <= 0:
            self.reject_upload("Tệp rỗng hoặc ngưỡng tin cậy không hợp lệ.", HTTPStatus.BAD_REQUEST)
            return
        if size > LIMITS[kind]:
            self.reject_upload("Tệp vượt dung lượng cho phép.", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        jobs = self.server.jobs
        key = jobs.reserve(kind)
        if key is None:
            self.reject_upload("Máy đang xử lý một tệp khác. Vui lòng thử lại sau.", HTTPStatus.CONFLICT)
            return
        source = jobs.directory / key / f"input{extension}"
        try:
            with source.open("wb") as file:
                remaining = size
                while remaining:
                    chunk = self.rfile.read(min(1024**2, remaining))
                    if not chunk:
                        raise OSError("Upload chưa hoàn tất")
                    file.write(chunk)
                    remaining -= len(chunk)
            threading.Thread(
                target=jobs.run, args=(key, kind, source, confidence, device), daemon=True
            ).start()
        except (OSError, RuntimeError):
            jobs.update(key, state="error", error="Không nhận được tệp đầy đủ.")
            source.unlink(missing_ok=True)
            self.error("Không nhận được tệp đầy đủ.", HTTPStatus.BAD_REQUEST)
            return
        self.send_json({"id": key}, HTTPStatus.ACCEPTED)

    def send_file(self, path):
        with path.open("rb") as file:
            size = os.fstat(file.fileno()).st_size
            first, last = 0, size - 1
            status = HTTPStatus.OK
            requested = self.headers.get("Range")
            if requested:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
                if match and size:
                    start, end = match.groups()
                    if start:
                        first = int(start)
                        last = min(int(end), last) if end else last
                    elif end:
                        first = max(0, size - int(end))
                    else:
                        first = size
                if not match or first > last:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                status = HTTPStatus.PARTIAL_CONTENT
            self.send_response(status)
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(last - first + 1))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            file.seek(first)
            remaining = last - first + 1
            while remaining:
                chunk = file.read(min(256 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def log_message(self, format, *args):
        if "/api/jobs/" not in self.path:
            super().log_message(format, *args)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="MaskCheck local demo")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1", help="bind address; use 0.0.0.0 inside Docker")
    parser.add_argument("--open", action="store_true", help="open the local UI in the default browser")
    parser.add_argument("--storage-dir", type=Path, help="parent folder for temporary uploads and results")
    args = parser.parse_args()
    storage = args.storage_dir
    try:
        if storage is None:
            try:
                configured = STORAGE_CONFIG.read_text(encoding="utf-8").strip()
            except FileNotFoundError:
                configured = ""
            if configured:
                storage = Path(configured)
        if storage is not None:
            storage = storage.expanduser().resolve()
            storage.mkdir(parents=True, exist_ok=True)
        session_storage = tempfile.TemporaryDirectory(prefix="maskcheck-", dir=storage)
    except OSError as exc:
        parser.exit(1, f"Không mở được thư mục tạm MaskCheck: {exc}\n")

    with session_storage as directory:
        with Server(args.port, Jobs(directory), host=args.host) as server:
            url = f"http://127.0.0.1:{server.server_port}"
            print(f"MaskCheck: {url}", flush=True)
            print(f"Tệp tạm: {directory}", flush=True)
            if args.open:
                threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
