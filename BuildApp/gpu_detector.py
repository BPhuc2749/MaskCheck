"""Windows GPU inference for the existing WIoU weights exported to ONNX."""

import hashlib
import json
import struct
import subprocess
import sys
import weakref
from pathlib import Path

import numpy as np

RUNTIME = Path(__file__).resolve().parent / ".runtime"
ADAPTER_FILE = RUNTIME / "directml-adapter"
REQUEST = struct.Struct("!IIff")
RESPONSE = struct.Struct("!I")


def graph_path(weights):
    with weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()[:16]
    return RUNTIME / f"yolov8s-wiou-{digest}.onnx"


class DirectMLDetector:
    def __init__(self, graph, adapter, image_size, torch):
        from ultralytics.data.augment import LetterBox
        from ultralytics.utils import nms, ops
        import onnxruntime as ort

        settings = ort.SessionOptions()
        settings.enable_mem_pattern = False
        settings.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        settings.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(graph), settings,
            providers=[("DmlExecutionProvider", {"device_id": str(adapter)}), "CPUExecutionProvider"],
        )
        if self.session.get_providers()[0] != "DmlExecutionProvider":
            raise RuntimeError(f"Không khởi tạo được DirectML trên GPU {adapter}.")
        self.session.disable_fallback()
        self.input_name = self.session.get_inputs()[0].name
        self.transform = LetterBox(new_shape=(image_size, image_size))
        self.torch = torch
        self.nms = nms
        self.ops = ops

    def predict(self, frame, confidence, iou):
        resized = self.transform(image=frame)
        tensor = np.ascontiguousarray(resized[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        tensor /= 255
        raw = self.session.run(None, {self.input_name: tensor})[0]
        prediction = self.nms.non_max_suppression(
            self.torch.from_numpy(raw), confidence, iou, agnostic=True, nc=2
        )[0]
        prediction[:, :4] = self.ops.scale_boxes(resized.shape[:2], prediction[:, :4], frame.shape)
        return prediction.tolist()


def close_worker(process):
    try:
        process.stdin.close()
        process.wait(timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        if process.poll() is None:
            process.kill()
            process.wait()
    finally:
        process.stdout.close()


class DirectMLWorker:
    """Keep the DirectML runtime separate from PyTorch CPU inference."""

    def __init__(self, graph, adapter, image_size):
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), str(graph), str(adapter), str(image_size)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.close = weakref.finalize(self, close_worker, self.process)
        try:
            self._receive()
        except Exception:
            self.close()
            raise

    def _receive(self):
        header = self.process.stdout.read(RESPONSE.size)
        if len(header) != RESPONSE.size:
            raise RuntimeError("Tiến trình DirectML đã dừng.")
        size, = RESPONSE.unpack(header)
        result = json.loads(self.process.stdout.read(size))
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def predict(self, frame, confidence, iou):
        height, width = frame.shape[:2]
        try:
            self.process.stdin.write(REQUEST.pack(width, height, confidence, iou))
            self.process.stdin.write(memoryview(np.ascontiguousarray(frame)).cast("B"))
            self.process.stdin.flush()
            return self._receive()["rows"]
        except (OSError, ValueError, RuntimeError):
            self.close()
            raise


def run_worker(graph, adapter, image_size):
    # Only the framed JSON protocol can use stdout.
    out = sys.stdout.buffer
    sys.stdout = sys.stderr
    source = sys.stdin.buffer

    def reply(value):
        payload = json.dumps(value, ensure_ascii=False).encode("utf-8")
        out.write(RESPONSE.pack(len(payload)) + payload)
        out.flush()

    try:
        import torch

        detector = DirectMLDetector(graph, adapter, image_size, torch)
        reply({"ready": True})
        while header := source.read(REQUEST.size):
            width, height, confidence, iou = REQUEST.unpack(header)
            pixels = source.read(width * height * 3)
            frame = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3)
            reply({"rows": detector.predict(frame, confidence, iou)})
    except BrokenPipeError:
        pass
    except Exception as exc:
        reply({"error": str(exc)})


if __name__ == "__main__":
    run_worker(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
