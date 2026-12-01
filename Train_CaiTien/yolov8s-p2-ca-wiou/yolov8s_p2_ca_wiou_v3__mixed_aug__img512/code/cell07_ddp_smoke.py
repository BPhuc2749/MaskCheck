
import os
import json
import random
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.distributed as dist

from torch.nn.parallel import DistributedDataParallel as DDP
from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.modules.coordatt import CoordAtt
from ultralytics.utils.wiou_v3_maskcheck import install_wiou_v3, verify_wiou_v3
install_wiou_v3()
assert verify_wiou_v3()

ROOT = Path(
    "/kaggle/working/yolov8s_p2_ca_wiou_v3__mixed_aug__img512"
)

PREFLIGHT = Path(
    "/kaggle/working/MaskCheck_P2CA_WIoUv3_Preflight"
)

DATA_ROOT = Path(
    "/kaggle/input/datasets/phtranth/"
    "bomix-aug/MaskCheck_Augmented"
)

MODEL_YAML = ROOT / "code/yolov8s-p2-ca-nc2.yaml"
INIT_PATH = ROOT / "p2ca_coco_init_state.pt"

local_rank = int(os.environ["LOCAL_RANK"])
rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])

assert world_size == 2

torch.cuda.set_device(local_rank)

device = torch.device(f"cuda:{local_rank}")

dist.init_process_group(
    backend="nccl",
    init_method="env://"
)

try:
    random.seed(42 + rank)
    np.random.seed(42 + rank)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    # --------------------------------------------------------
    # A. BUILD MODEL
    # --------------------------------------------------------

    model = DetectionModel(
        str(MODEL_YAML),
        ch=3,
        nc=2,
        verbose=False
    )

    saved = torch.load(
        INIT_PATH,
        map_location="cpu",
        weights_only=True
    )

    assert saved["trained"] is False

    model.load_state_dict(
        saved["state_dict"],
        strict=True
    )

    model.args = SimpleNamespace(
        box=7.5,
        cls=0.5,
        dfl=1.5
    )

    assert isinstance(model.model[5], CoordAtt)
    assert isinstance(model.model[8], CoordAtt)
    assert isinstance(model.model[11], CoordAtt)

    assert model.model[-1].nl == 4
    assert model.stride.tolist() == [4, 8, 16, 32]

    model = model.to(device)
    model.train()

    ddp_model = DDP(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        broadcast_buffers=True,
        find_unused_parameters=False
    )

    # --------------------------------------------------------
    # B. PICK DIFFERENT TRAIN IMAGES FOR EACH RANK
    # --------------------------------------------------------

    image_dir = DATA_ROOT / "images/train"
    label_dir = DATA_ROOT / "labels/train"

    extensions = {
        ".jpg", ".jpeg", ".png", ".webp"
    }

    selected_pool = []

    for image_path in sorted(image_dir.iterdir()):

        if image_path.suffix.lower() not in extensions:
            continue

        label_path = label_dir / (
            image_path.stem + ".txt"
        )

        if not label_path.exists():
            continue

        lines = [
            x.strip()
            for x in label_path.read_text(
                encoding="utf-8-sig"
            ).splitlines()
            if x.strip()
        ]

        if not 1 <= len(lines) <= 20:
            continue

        values = np.array(
            [
                [float(x) for x in line.split()]
                for line in lines
            ],
            dtype=np.float32
        )

        if values.shape[1] != 5:
            continue

        if not np.isfinite(values).all():
            continue

        xy = values[:, 1:3]
        wh = values[:, 3:5]

        if not np.all(xy - wh / 2 >= 0):
            continue

        if not np.all(xy + wh / 2 <= 1):
            continue

        classes = set(
            values[:, 0].astype(int).tolist()
        )

        if not {0, 1}.issubset(classes):
            continue

        selected_pool.append(
            (image_path, values)
        )

        if len(selected_pool) >= 4:
            break

    assert len(selected_pool) == 4, (
        "Need four suitable training images"
    )

    # Rank 0 uses images 0,1.
    # Rank 1 uses images 2,3.
    samples = selected_pool[
        rank * 2 : (rank + 1) * 2
    ]

    # --------------------------------------------------------
    # C. BUILD LETTERBOX BATCH
    # --------------------------------------------------------

    SIZE = 512

    images = []
    classes = []
    boxes = []
    batch_indices = []

    for batch_id, (image_path, labels) in enumerate(samples):

        image = cv2.imread(str(image_path))

        assert image is not None

        h, w = image.shape[:2]

        ratio = min(SIZE / h, SIZE / w)

        new_w = int(round(w * ratio))
        new_h = int(round(h * ratio))

        image = cv2.resize(
            image,
            (new_w, new_h)
        )

        left = (SIZE - new_w) // 2
        right = SIZE - new_w - left

        top = (SIZE - new_h) // 2
        bottom = SIZE - new_h - top

        image = cv2.copyMakeBorder(
            image,
            top, bottom,
            left, right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114)
        )

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        images.append(
            np.ascontiguousarray(
                rgb.transpose(2, 0, 1)
            )
        )

        for cls, x, y, bw, bh in labels:

            classes.append([cls])

            boxes.append([
                (x * new_w + left) / SIZE,
                (y * new_h + top) / SIZE,
                bw * new_w / SIZE,
                bh * new_h / SIZE
            ])

            batch_indices.append(batch_id)

    batch = {
        "img": torch.from_numpy(
            np.stack(images)
        ).to(device).float() / 255.0,

        "cls": torch.tensor(
            classes,
            dtype=torch.float32,
            device=device
        ),

        "bboxes": torch.tensor(
            boxes,
            dtype=torch.float32,
            device=device
        ),

        "batch_idx": torch.tensor(
            batch_indices,
            dtype=torch.float32,
            device=device
        )
    }

    assert batch["img"].shape == (2, 3, 512, 512)

    # --------------------------------------------------------
    # D. DDP FORWARD + BACKWARD
    # --------------------------------------------------------

    torch.cuda.reset_peak_memory_stats(local_rank)

    ddp_model.zero_grad(set_to_none=True)

    result = ddp_model(batch)

    assert isinstance(result, (tuple, list))
    assert len(result) == 2

    total_loss, loss_items = result

    if total_loss.ndim > 0:
        total_loss = total_loss.sum()

    assert torch.isfinite(total_loss).item()
    assert float(total_loss.item()) > 0

    assert verify_wiou_v3(), "WIoU v3 missing in DDP rank"
    assert hasattr(ddp_model.module.criterion.bbox_loss, "wiou_iou_mean")
    local_wiou_ema = float(ddp_model.module.criterion.bbox_loss.wiou_iou_mean.item())
    assert 0.0 < local_wiou_ema <= 1.0

    total_loss.backward()

    torch.cuda.synchronize(local_rank)

    # --------------------------------------------------------
    # E. VERIFY CORE GRADIENT GROUPS
    # --------------------------------------------------------

    gradient_groups = {
        "backbone": "model.0.",
        "ca_p3": "model.5.",
        "ca_p4": "model.8.",
        "ca_p5": "model.11.",
        "p2_feature": "model.21.",
        "p2_bbox": "model.31.cv2.0.",
        "p2_cls": "model.31.cv3.0.",
    }

    group_values = {}

    for group, prefix in gradient_groups.items():

        magnitude = 0.0
        nonzero = 0

        for name, p in ddp_model.module.named_parameters():

            if not name.startswith(prefix):
                continue

            if p.grad is None:
                continue

            assert torch.isfinite(p.grad).all().item()

            value = float(
                p.grad.detach().abs().sum().item()
            )

            magnitude += value

            if value > 0:
                nonzero += 1

        assert nonzero > 0, (
            f"No gradient in {group} on rank {rank}"
        )

        group_values[group] = magnitude

    # AllReduce through DDP should result in identical
    # gradient values on both ranks.
    vector = torch.tensor(
        list(group_values.values()),
        device=device,
        dtype=torch.float64
    )

    gathered = [
        torch.zeros_like(vector)
        for _ in range(world_size)
    ]

    dist.all_gather(gathered, vector)

    synchronized = all(
        torch.allclose(
            gathered[0],
            other,
            rtol=1e-5,
            atol=1e-5
        )
        for other in gathered[1:]
    )

    assert synchronized, (
        "DDP gradients are not synchronized"
    )

    # --------------------------------------------------------
    # F. REPORT
    # --------------------------------------------------------

    peak_vram_gib = (
        torch.cuda.max_memory_allocated(local_rank)
        / 1024**3
    )

    report = {
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(local_rank),
        "samples": [
            p.name for p, _ in samples
        ],
        "images": len(samples),
        "boxes": len(boxes),
        "wiou_v3_active": True,
        "wiou_iou_mean": local_wiou_ema,
        "total_loss": float(
            total_loss.detach().cpu().item()
        ),
        "gradient_groups": group_values,
        "gradient_synchronized": synchronized,
        "peak_vram_gib": peak_vram_gib,
        "optimizer_step": False,
        "status": "PASS",
    }

    with open(
        PREFLIGHT / f"cell07_rank{rank}.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2
        )

    print(
        f"RANK {rank} | "
        f"GPU={local_rank} | "
        f"images={len(samples)} | "
        f"boxes={len(boxes)} | "
        f"loss={report['total_loss']:.6f} | "
        f"grad_sync=PASS | "
        f"peak_vram={peak_vram_gib:.3f}GiB",
        flush=True
    )

    dist.barrier()

    if rank == 0:

        with open(
            PREFLIGHT / "cell07_rank1.json",
            encoding="utf-8"
        ) as f:
            rank1 = json.load(f)

        assert rank1["status"] == "PASS"
        assert rank1["gradient_synchronized"]

        assert set(report["samples"]).isdisjoint(
            rank1["samples"]
        )

        summary = {
            "status": "PASS",
            "world_size": 2,
            "backend": "nccl",
            "input_size": 512,
            "total_images": 4,
            "gpu0": report,
            "gpu1": rank1,
            "gradient_synchronized": True,
            "optimizer_step": False,
            "training_performed": False,
        }

        with open(
            PREFLIGHT / "cell07_ddp_result.json",
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                summary,
                f,
                ensure_ascii=False,
                indent=2
            )

finally:

    if dist.is_initialized():
        dist.destroy_process_group()
