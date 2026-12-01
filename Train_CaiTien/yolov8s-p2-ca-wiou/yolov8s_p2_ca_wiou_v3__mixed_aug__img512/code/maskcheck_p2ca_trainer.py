
from pathlib import Path
import json
import hashlib
import torch

from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.wiou_v3_maskcheck import install_wiou_v3, verify_wiou_v3
install_wiou_v3()


class MaskCheckP2CATrainer(DetectionTrainer):
    """
    MaskCheck P2-CA trainer.

    Stage 1:
        Strictly load the verified COCO-initialized state_dict.

    Stage 2:
        Use the Stage 1 best.pt checkpoint normally.

    Both stages:
        Select best.pt by Validation mAP@0.5.
    """

    ROOT = Path(
        "/kaggle/working/yolov8s_p2_ca_wiou_v3__mixed_aug__img512"
    )

    PREFLIGHT = Path(
        "/kaggle/working/MaskCheck_P2CA_WIoUv3_Preflight"
    )

    def get_model(self, cfg=None, weights=None, verbose=True):

        model = super().get_model(
            cfg=cfg,
            weights=weights,
            verbose=verbose
        )

        expected_yaml = (
            self.ROOT / "code/yolov8s-p2-ca-nc2.yaml"
        )

        current_model_path = Path(
            str(self.args.model)
        ).resolve()

        if current_model_path == expected_yaml.resolve():

            # Stage 1 MUST start from Cell 05 initialization.
            if weights is not None:
                raise RuntimeError(
                    "Unexpected extra weights in Stage 1"
                )

            init_path = (
                self.ROOT / "p2ca_coco_init_state.pt"
            )

            audit_path = (
                self.PREFLIGHT /
                "cell05_pretrained_transfer.json"
            )

            with open(
                audit_path,
                encoding="utf-8"
            ) as f:
                audit = json.load(f)

            h = hashlib.sha256()

            with open(init_path, "rb") as f:
                for block in iter(
                    lambda: f.read(1024 * 1024),
                    b""
                ):
                    h.update(block)

            actual_sha = h.hexdigest()

            if actual_sha != audit["init_state_sha256"]:
                raise RuntimeError(
                    "Initialization SHA256 mismatch"
                )

            payload = torch.load(
                init_path,
                map_location="cpu",
                weights_only=True
            )

            if payload["trained"] is not False:
                raise RuntimeError(
                    "Unexpected trained initialization"
                )

            model.load_state_dict(
                payload["state_dict"],
                strict=True
            )

            # Read back critical pretrained and new-layer tensors.
            loaded = model.state_dict()

            for key, value in payload["state_dict"].items():
                if not torch.equal(
                    loaded[key].cpu(),
                    value
                ):
                    raise RuntimeError(
                        f"State readback mismatch: {key}"
                    )

            print(
                "MASKCHECK_STAGE1_INIT_PASS | "
                f"SHA256={actual_sha} | "
                "state_dict=strict | "
                "P2+CA preserved",
                flush=True
            )

        return model

    def validate(self):
        """
        Override default fitness.

        best.pt and early stopping follow Validation mAP@0.5,
        not mAP@0.5:0.95.
        """

        previous_best = self.best_fitness

        metrics, default_fitness = super().validate()

        if metrics is None:
            return metrics, default_fitness

        key = "metrics/mAP50(B)"

        if key not in metrics:
            raise RuntimeError(
                f"Required Validation metric missing: {key}"
            )

        fitness = float(metrics[key])

        if not (0.0 <= fitness <= 1.0):
            raise RuntimeError(
                f"Invalid Validation mAP50: {fitness}"
            )

        self.best_fitness = (
            fitness
            if previous_best is None
            else max(float(previous_best), fitness)
        )

        return metrics, fitness
