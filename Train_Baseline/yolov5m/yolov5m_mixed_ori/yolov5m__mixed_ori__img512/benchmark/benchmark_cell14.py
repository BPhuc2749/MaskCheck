from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import math
import statistics
import time

import cv2
import numpy as np
import torch

from models.experimental import attempt_load
from utils.augmentations import letterbox
from utils.general import (
    non_max_suppression,
    scale_boxes
)

RUN = Path(
    "/kaggle/working/yolov5m__mixed_ori__img512"
)
DATA = Path(
    "/kaggle/input/datasets/phtranth/bomix-og/"
    "MaskCheck_Dataset_Final"
)
BENCH = RUN / "benchmark"

BEST = RUN / "weights/best.pt"
PROTOCOL = RUN / "eval/evaluation_protocol.json"

EXPECTED_SHA = (
    "84cebdef748b10b68f92744e8c992cc6e7a1b855"
    "01742585f06f461782e86028"
)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(part)
    return h.hexdigest()

assert sha256(BEST) == EXPECTED_SHA

protocol = json.loads(
    PROTOCOL.read_text(encoding="utf-8")
)

CONF = float(protocol["selected_confidence"])
NMS_IOU = float(protocol["nms_iou"])
MAX_DET = int(protocol["max_detections"])

assert abs(CONF - 0.6023973973973974) < 1e-12
assert NMS_IOU == 0.60
assert MAX_DET == 300

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 2

device = torch.device("cuda:0")

torch.cuda.set_device(device)

print("\n[A] LOADING YOLOv5m", flush=True)

model = attempt_load(
    str(BEST),
    device=device,
    fuse=True
)

model = model.half().eval()

names = model.names
if isinstance(names, (list, tuple)):
    names = dict(enumerate(names))

assert len(names) == 2
assert model.model[-1].nc == 2

print("GPU:", torch.cuda.get_device_name(0))
print("Model: YOLOv5m two-class")
print("FP16: YES")
print("Batch: 1")
print("Image size: 512")
print("Confidence:", CONF)
print("NMS IoU:", NMS_IOU)

# --------------------------------------------------------
# SELECT DETERMINISTIC VALIDATION IMAGES
# --------------------------------------------------------

print("\n[B] PREPARING VALIDATION SAMPLES")

IMAGE_DIR = DATA / "images/val"

extensions = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp", ".tif", ".tiff"
}

all_images = sorted(
    p for p in IMAGE_DIR.iterdir()
    if p.is_file()
    and p.suffix.lower() in extensions
)

assert len(all_images) == 258

indices = np.linspace(
    0, len(all_images) - 1,
    32, dtype=int
)

image_paths = [all_images[int(i)] for i in indices]

assert len(image_paths) == 32
assert len(set(image_paths)) == 32

# Decode images once for RAM pipeline.
ram_images = []

for path in image_paths:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert image is not None
    ram_images.append(image)

def preprocess(image):
    # Fixed 512x512 letterbox, not dynamic rectangle.
    frame = letterbox(
        image,
        new_shape=(512, 512),
        auto=False,
        stride=32
    )[0]

    # BGR HWC -> RGB CHW
    frame = frame[:, :, ::-1]
    frame = frame.transpose(2, 0, 1)

    return np.ascontiguousarray(frame)

# Preload GPU tensors for pure GPU-forward timing.
gpu_tensors = []

for image in ram_images:
    arr = preprocess(image)
    tensor = (
        torch.from_numpy(arr)
        .to(device)
        .half()
        .div_(255.0)
        .unsqueeze(0)
    )
    assert tensor.shape == (1, 3, 512, 512)
    gpu_tensors.append(tensor)

torch.cuda.synchronize(device)

print("Validation pool:", len(all_images))
print("Selected samples:", len(image_paths))
print("GPU tensors prepared: 32")
print("Dataset split: val only")

# --------------------------------------------------------
# INFERENCE HELPERS
# --------------------------------------------------------

def forward(tensor):
    output = model(tensor)
    return (
        output[0]
        if isinstance(output, (tuple, list))
        else output
    )

def full_pipeline(image):
    arr = preprocess(image)

    tensor = (
        torch.from_numpy(arr)
        .to(device)
        .half()
        .div_(255.0)
        .unsqueeze(0)
    )

    prediction = forward(tensor)

    detections = non_max_suppression(
        prediction,
        conf_thres=CONF,
        iou_thres=NMS_IOU,
        max_det=MAX_DET
    )

    assert len(detections) == 1

    det = detections[0]

    if len(det):
        det[:, :4] = scale_boxes(
            tensor.shape[2:],
            det[:, :4],
            image.shape[:2]
        ).round()

    # Include transfer of final detection results to CPU.
    result_cpu = det.detach().cpu().numpy()

    torch.cuda.synchronize(device)

    return len(result_cpu)

# --------------------------------------------------------
# WARMUP
# --------------------------------------------------------

print("\n[C] WARMUP")

WARMUP = 24

with torch.inference_mode():
    for i in range(WARMUP):
        image = ram_images[i % len(ram_images)]
        full_pipeline(image)

torch.cuda.synchronize(device)
torch.cuda.reset_peak_memory_stats(device)

print("Warmup iterations:", WARMUP)
print("Warmup status: PASS")

# --------------------------------------------------------
# MEASURE 3 DISTINCT LATENCY TYPES
# --------------------------------------------------------

print("\n[D] MEASURING LATENCY", flush=True)

samples = []

def add_sample(mode, index, image_name, elapsed_ms):
    assert math.isfinite(elapsed_ms)
    assert elapsed_ms > 0

    samples.append({
        "mode": mode,
        "sample_index": index + 1,
        "image": image_name,
        "latency_ms": float(elapsed_ms)
    })

# GPU-only forward: CUDA event measurement.
# No preprocessing, transfer, NMS or CPU readback.
with torch.inference_mode():

    for i in range(64):
        idx = i % len(gpu_tensors)
        tensor = gpu_tensors[idx]

        start = torch.cuda.Event(
            enable_timing=True
        )
        end = torch.cuda.Event(
            enable_timing=True
        )

        torch.cuda.synchronize(device)
        start.record()

        pred = forward(tensor)

        end.record()
        torch.cuda.synchronize(device)

        assert pred.device.type == "cuda"

        elapsed = start.elapsed_time(end)

        add_sample(
            "gpu_forward",
            i,
            image_paths[idx].name,
            elapsed
        )

print("GPU forward samples: 64 | PASS", flush=True)

# RAM full pipeline.
# Original decoded image is already in CPU RAM.
with torch.inference_mode():

    for i in range(64):
        idx = i % len(ram_images)

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        full_pipeline(ram_images[idx])

        elapsed = (
            time.perf_counter() - t0
        ) * 1000.0

        add_sample(
            "full_ram_pipeline",
            i,
            image_paths[idx].name,
            elapsed
        )

print("Full RAM samples: 64 | PASS", flush=True)

# File full pipeline.
# Includes cv2.imread + preprocessing + GPU +
# forward + NMS + CPU results transfer.
with torch.inference_mode():

    for i, path in enumerate(image_paths):

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        image = cv2.imread(
            str(path),
            cv2.IMREAD_COLOR
        )

        assert image is not None

        full_pipeline(image)

        elapsed = (
            time.perf_counter() - t0
        ) * 1000.0

        add_sample(
            "full_file_pipeline",
            i,
            path.name,
            elapsed
        )

print("Full file samples: 32 | PASS", flush=True)

assert len(samples) == 160

# --------------------------------------------------------
# SUMMARIZE LATENCY
# --------------------------------------------------------

print("\n[E] LATENCY RESULTS")

def summarize(values):
    values = np.asarray(
        values, dtype=np.float64
    )

    assert len(values) > 0
    mean = float(np.mean(values))

    return {
        "samples": int(len(values)),
        "mean_ms": mean,
        "median_ms": float(np.median(values)),
        "p90_ms": float(np.percentile(values, 90)),
        "p95_ms": float(np.percentile(values, 95)),
        "min_ms": float(np.min(values)),
        "max_ms": float(np.max(values)),
        "std_ms": float(np.std(values)),
        "fps_from_mean_latency": 1000.0 / mean
    }

modes = [
    "gpu_forward",
    "full_ram_pipeline",
    "full_file_pipeline"
]

summary = {}

for mode in modes:
    values = [
        row["latency_ms"]
        for row in samples
        if row["mode"] == mode
    ]

    summary[mode] = summarize(values)

    s = summary[mode]

    print(
        f"{mode:20s} | "
        f"n={s['samples']:3d} | "
        f"mean={s['mean_ms']:.3f} ms | "
        f"p95={s['p95_ms']:.3f} ms | "
        f"FPS={s['fps_from_mean_latency']:.2f}",
        flush=True
    )

# --------------------------------------------------------
# BENCHMARK-ONLY GPU MEMORY
# --------------------------------------------------------

print("\n[F] GPU MEMORY")

torch.cuda.synchronize(device)

memory = {
    "peak_allocated_gib": (
        torch.cuda.max_memory_allocated(device)
        / 1024**3
    ),
    "peak_reserved_gib": (
        torch.cuda.max_memory_reserved(device)
        / 1024**3
    ),
    "current_allocated_gib": (
        torch.cuda.memory_allocated(device)
        / 1024**3
    )
}

print(
    "Peak allocated GiB:",
    round(memory["peak_allocated_gib"], 4)
)
print(
    "Peak reserved GiB :",
    round(memory["peak_reserved_gib"], 4)
)
print(
    "Current allocated :",
    round(memory["current_allocated_gib"], 4)
)

# --------------------------------------------------------
# SAVE EVIDENCE
# --------------------------------------------------------

print("\n[G] SAVING BENCHMARK REPORTS")

CSV_PATH = BENCH / "latency_samples.csv"
JSON_PATH = BENCH / "latency_summary.json"
README = BENCH / "BENCHMARK_README.md"

assert not CSV_PATH.exists()
assert not JSON_PATH.exists()
assert not README.exists()

with CSV_PATH.open(
    "x", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "mode", "sample_index",
            "image", "latency_ms"
        ]
    )
    writer.writeheader()
    writer.writerows(samples)

report = {
    "model": "YOLOv5m original",
    "dataset": "mixed_ori",
    "checkpoint": "weights/best.pt",
    "checkpoint_sha256": EXPECTED_SHA,
    "best_epoch": 61,
    "hardware": {
        "gpu": torch.cuda.get_device_name(0),
        "gpu_index": 0,
        "visible_gpu_count": torch.cuda.device_count(),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda)
    },
    "inference": {
        "precision": "FP16",
        "batch_size": 1,
        "imgsz": 512,
        "fused_model": True,
        "confidence": CONF,
        "nms_iou": NMS_IOU,
        "max_detections": MAX_DET
    },
    "samples": {
        "split": "val",
        "pool_images": 258,
        "sampled_images": len(image_paths),
        "warmup_iterations": WARMUP,
        "gpu_forward_iterations": 64,
        "full_ram_iterations": 64,
        "full_file_iterations": 32,
        "sample_image_names": [
            p.name for p in image_paths
        ]
    },
    "latency": summary,
    "gpu_memory_benchmark_only": memory,
    "methodology": {
        "gpu_forward": (
            "CUDA event GPU forward only; excludes "
            "preprocessing, NMS and transfers."
        ),
        "full_ram_pipeline": (
            "perf_counter; decoded BGR image already in "
            "RAM; includes letterbox, CPU->GPU transfer, "
            "forward, NMS, box rescaling and CPU output."
        ),
        "full_file_pipeline": (
            "Same as RAM pipeline plus cv2.imread "
            "from Kaggle Input. Disk/cache affects time."
        ),
        "fps_definition": (
            "1000 / mean latency in milliseconds; "
            "sequential batch-1 throughput estimate."
        )
    },
    "limitations": [
        "Not webcam FPS or end-to-end application FPS.",
        "Not a two-GPU throughput measurement.",
        "Training VRAM peak not established by this test.",
        "File read timing depends on Kaggle storage/cache.",
        "Different benchmark methods cannot be directly compared.",
        "No validation or test metric is recalculated."
    ]
}

with JSON_PATH.open("x", encoding="utf-8") as f:
    json.dump(
        report,
        f,
        indent=2,
        ensure_ascii=False
    )

with README.open("x", encoding="utf-8") as f:
    f.write(
        "# YOLOv5m / mixed_ori - Inference Benchmark\n\n"
        "Hardware: Tesla T4 GPU 0, FP16, batch=1, "
        "512x512, fused YOLOv5m.\n\n"
        "Validation images only; 24 warmup iterations.\n\n"
        "| Mode | Samples | Mean ms | P95 ms | FPS |\n"
        "|---|---:|---:|---:|---:|\n"
    )

    for mode in modes:
        s = summary[mode]
        f.write(
            f"| {mode} | {s['samples']} "
            f"| {s['mean_ms']:.3f} "
            f"| {s['p95_ms']:.3f} "
            f"| {s['fps_from_mean_latency']:.2f} |\n"
        )

    f.write(
        "\nGPU forward excludes preprocessing and NMS. "
        "RAM pipeline includes preprocessing and NMS. "
        "File pipeline additionally includes image decoding. "
        "FPS is derived from average batch-1 latency, "
        "not real-time camera throughput.\n"
    )

# One comparison figure, no subplot.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(9, 5.5))

ax.boxplot(
    [
        [
            row["latency_ms"]
            for row in samples
            if row["mode"] == mode
        ]
        for mode in modes
    ],
    tick_labels=[
        "GPU forward",
        "Full RAM",
        "Full file"
    ],
    showmeans=True
)

ax.set_ylabel("Latency (ms)")
ax.set_title(
    "YOLOv5m FP16 B1 512 - Tesla T4 latency"
)
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig(
    BENCH / "latency_comparison.png",
    dpi=180
)
plt.close(fig)

assert CSV_PATH.is_file()
assert JSON_PATH.is_file()
assert README.is_file()
assert (BENCH / "latency_comparison.png").is_file()

print("latency_samples.csv  : PASS")
print("latency_summary.json : PASS")
print("BENCHMARK_README.md  : PASS")
print("latency_comparison.png: PASS")

print("\nPASS: BENCHMARK SCRIPT COMPLETED")
