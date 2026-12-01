"""
Verify extracted final YOLOv8s-P2-CA-WIoUv3 checkpoint.

Run after install_custom_modules.py, in a fresh Python process.
No training or inference is performed.
"""

import json
import hashlib
from pathlib import Path

from ultralytics import YOLO
from ultralytics.nn.modules.coordatt import CoordAtt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

MODEL = ROOT / "final/yolov8s_p2_ca_wiou_v3_best.pt"

with open(
    HERE / "run_provenance.json",
    encoding="utf-8"
) as f:
    provenance = json.load(f)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)
    return h.hexdigest()

assert MODEL.is_file(), MODEL
assert sha256(MODEL) == provenance["checkpoint_sha256"]

model = YOLO(str(MODEL))
net = model.model

ca = [
    i for i, layer in enumerate(net.model)
    if isinstance(layer, CoordAtt)
]

strides = [int(v) for v in net.stride.tolist()]

assert ca == [5, 8, 11]
assert strides == [4, 8, 16, 32]
assert net.model[-1].nc == 2
assert net.model[-1].nl == 4

print("MASKCHECK_MODEL_VERIFY: PASS")
print("Checkpoint SHA256:", sha256(MODEL))
print("CA layers:", ca)
print("Strides:", strides)
print("Classes:", model.names)
