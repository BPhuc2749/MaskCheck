from pathlib import Path
import math
import os
import yaml

import torch
import ultralytics
from ultralytics.models.yolo.detect import DetectionTrainer


PLAN_PATH = Path(
    "/kaggle/working/MaskCheck_Training_Preflight/"
    "yolov8m__kaggle_aug__img512__train_plan.yaml"
)

WEIGHTS_PATH = Path("/kaggle/working/yolov8m.pt")

BEST_METRIC = "metrics/mAP50(B)"


class MaskCheckTrainer(DetectionTrainer):
    """
    YOLOv8m detection trainer.

    Select best.pt and perform early stopping using
    validation mAP@0.5 instead of default fitness.
    """

    def validate(self):

        # Preserve the best mAP50 from previous epochs.
        previous_best = self.best_fitness

        # Run standard Ultralytics validation.
        metrics, default_fitness = super().validate()

        if metrics is None:
            return metrics, default_fitness

        if BEST_METRIC not in metrics:
            raise KeyError(
                f"Required validation metric missing: "
                f"{BEST_METRIC}. Available: {list(metrics)}"
            )

        fitness = float(metrics[BEST_METRIC])

        if not math.isfinite(fitness):
            raise ValueError(
                f"Non-finite validation mAP50: {fitness}"
            )

        # Important:
        # super().validate() can update best_fitness
        # using default detection fitness.
        # Replace it using previous mAP50 best.
        self.best_fitness = (
            fitness
            if previous_best is None
            else max(float(previous_best), fitness)
        )

        return metrics, fitness


def main():

    if ultralytics.__version__ != "8.4.202":
        raise RuntimeError(
            "Ultralytics version changed. "
            "Verify custom trainer compatibility."
        )

    if not PLAN_PATH.is_file():
        raise FileNotFoundError(PLAN_PATH)

    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(WEIGHTS_PATH)

    world_size = int(
        os.environ.get("WORLD_SIZE", "1")
    )

    local_rank = int(
        os.environ.get("LOCAL_RANK", "-1")
    )

    rank = int(
        os.environ.get("RANK", "-1")
    )

    if world_size != 2 or local_rank not in (0, 1):
        raise RuntimeError(
            "This script must be launched with "
            "torch.distributed.run --nproc_per_node=2"
        )

    plan = yaml.safe_load(
        PLAN_PATH.read_text(encoding="utf-8")
    )

    args = dict(plan["train_args"])

    # Load COCO pretrained YOLOv8m.
    args["model"] = str(WEIGHTS_PATH)

    # Explicit DDP device configuration.
    args["device"] = "0,1"

    # Both DDP workers must use the SAME output path.
    # The notebook preflight checks that the run
    # directory does not already exist.
    args["exist_ok"] = True

    args["task"] = "detect"
    args["mode"] = "train"

    if rank == 0:
        print("=" * 65, flush=True)
        print("MASKCHECK | YOLOv8m TRAINING", flush=True)
        print("GPUs              : 2 x Tesla T4", flush=True)
        print("Global batch      :", args["batch"], flush=True)
        print("Epochs            :", args["epochs"], flush=True)
        print("Image size        :", args["imgsz"], flush=True)
        print("Optimizer         :", args["optimizer"], flush=True)
        print("Checkpoint metric :", BEST_METRIC, flush=True)
        print("Data YAML         :", args["data"], flush=True)
        print("Pretrained        :", args["model"], flush=True)
        print("=" * 65, flush=True)

    trainer = MaskCheckTrainer(
        overrides=args
    )

    trainer.train()

    if rank == 0:
        print(
            "TRAINING FINISHED. "
            "Verify best.pt and last.pt.",
            flush=True
        )


if __name__ == "__main__":
    main()
