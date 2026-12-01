"""Export the project checkpoint and enable the selected DirectML adapter."""

import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from gpu_detector import ADAPTER_FILE, RUNTIME, DirectMLDetector, graph_path
from pipeline import IMAGE_SIZE, NMS_IOU, WEIGHTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=int, default=0, help="DXGI adapter index")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    if args.adapter < 0:
        parser.error("adapter index must be nonnegative")
    RUNTIME.mkdir(exist_ok=True)
    graph = graph_path(WEIGHTS)
    if not graph.exists():
        torch.set_num_threads(4)
        with tempfile.TemporaryDirectory(dir=RUNTIME) as directory:
            local = Path(directory) / "wiou.pt"
            shutil.copyfile(WEIGHTS, local)
            exported = YOLO(str(local)).export(
                format="onnx", imgsz=IMAGE_SIZE, opset=17, simplify=False, dynamic=False, device="cpu"
            )
            Path(exported).replace(graph)
    if not args.export_only:
        detector = DirectMLDetector(graph, args.adapter, IMAGE_SIZE, torch)
        detector.predict(np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8), .35, NMS_IOU)
        ADAPTER_FILE.write_text(str(args.adapter), encoding="ascii")
        print(f"DirectML GPU {args.adapter} ready.")


if __name__ == "__main__":
    main()
