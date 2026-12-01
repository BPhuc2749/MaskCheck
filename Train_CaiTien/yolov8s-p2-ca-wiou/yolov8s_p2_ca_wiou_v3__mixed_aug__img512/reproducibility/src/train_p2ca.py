
import sys
import json
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils.wiou_v3_maskcheck import install_wiou_v3, verify_wiou_v3
install_wiou_v3()  # Every subprocess/rank: patch before model criterion initialization.
assert verify_wiou_v3()
from ultralytics.models.yolo.detect.maskcheck_p2ca_trainer import (
    MaskCheckP2CATrainer
)

ROOT = Path(
    "/kaggle/working/yolov8s_p2_ca_wiou_v3__mixed_aug__img512"
)

CODE = ROOT / "code"

with open(
    CODE / "training_config.json",
    encoding="utf-8"
) as f:
    cfg = json.load(f)

DATA_YAML = CODE / "data_mixed_aug.yaml"

assert ultralytics.__version__ == "8.4.204"
assert torch.cuda.device_count() == 2

def train_stage(stage):

    if stage not in (1, 2):
        raise ValueError("Stage must be 1 or 2")

    stage_cfg = cfg[f"stage{stage}"]

    train_root = ROOT / "train"
    output_dir = train_root / f"stage{stage}"

    if output_dir.exists():
        raise RuntimeError(
            f"Training directory already exists: {output_dir}"
        )

    if stage == 1:

        # YAML loading is intentional.
        # Custom trainer loads the verified initialization
        # in every training process, including DDP workers.
        source = Path(cfg["model_yaml"])

        assert source.exists()

        freeze = stage_cfg["freeze_layers"]
        epochs = stage_cfg["epochs"]
        lr0 = stage_cfg["lr0"]
        patience = 7

    else:

        source = (
            train_root / "stage1/weights/best.pt"
        )

        if not source.is_file():
            raise FileNotFoundError(
                "Stage 1 best.pt not found"
            )

        freeze = 0
        epochs = stage_cfg["epochs_max"]
        lr0 = stage_cfg["lr0"]
        patience = stage_cfg["patience"]

    model = YOLO(str(source))

    print("=" * 70, flush=True)
    print(
        f"MASKCHECK P2-CA | TRAIN STAGE {stage}",
        flush=True
    )
    print("Source :", source, flush=True)
    print("Epochs :", epochs, flush=True)
    print("LR0    :", lr0, flush=True)
    print("Freeze :", freeze, flush=True)
    print("GPUs   : 0,1", flush=True)
    print("Loss   : WIoU v3 (original BCE + DFL)", flush=True)
    print("Fitness: Validation mAP@0.5", flush=True)
    print("=" * 70, flush=True)

    model.train(
        trainer=MaskCheckP2CATrainer,

        data=str(DATA_YAML),

        epochs=epochs,
        patience=patience,

        imgsz=cfg["imgsz"],
        batch=cfg["batch_global"],

        device="0,1",
        workers=cfg["workers"],

        optimizer=cfg["optimizer"],
        lr0=lr0,
        lrf=cfg["lrf"],

        momentum=cfg["momentum"],
        weight_decay=cfg["weight_decay"],

        nbs=cfg["nbs"],
        cos_lr=cfg["cos_lr"],
        warmup_epochs=cfg["warmup_epochs"],

        freeze=freeze,

        amp=cfg["amp"],
        seed=cfg["seed"],
        deterministic=cfg["deterministic"],

        close_mosaic=stage_cfg["close_mosaic"],
        multi_scale=cfg["multi_scale"],

        cache=False,
        rect=False,
        resume=False,
        pretrained=True,

        save=True,
        save_period=-1,

        val=True,
        plots=True,

        project=str(train_root),
        name=f"stage{stage}",
        exist_ok=True,
    )

    best_path = output_dir / "weights/best.pt"

    if not best_path.is_file():
        raise RuntimeError(
            f"Training finished without best.pt: {best_path}"
        )

    print(
        f"MASKCHECK_STAGE{stage}_TRAIN_COMPLETE",
        flush=True
    )
    print(
        "BEST_CHECKPOINT:", best_path,
        flush=True
    )


if __name__ == "__main__":

    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python train_p2ca.py 1|2"
        )

    train_stage(int(sys.argv[1]))
