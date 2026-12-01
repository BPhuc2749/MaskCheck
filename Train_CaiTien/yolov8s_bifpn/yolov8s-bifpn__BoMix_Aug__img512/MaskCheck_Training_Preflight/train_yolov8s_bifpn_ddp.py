
"""Train YOLOv8s-BiFPN (DDP 2 GPU) - doc theo train_plan.yaml.

Quy trinh 2 giai doan (dong/mo backbone):
  Giai doan 1 ("phase1", 40 epoch): freeze=10 - dong bang backbone
    (layer 0-9, weights COCO), chi train neck BiFPN + Detect head.
  Giai doan 2 ("phase2", 80 epoch): freeze=0 - mo toan bo, fine-tune
    voi LR thap hon (0.001), khoi dong tu best.pt cua giai doan 1.
  Tong 120 epoch. Best checkpoint chon theo val mAP@0.5 (giong mau
  YOLOv8m: MaskCheckTrainer dung metrics/mAP50(B) lam fitness thay
  cho fitness mac dinh cua Ultralytics).

Chay bang: torch.distributed.run --standalone --nproc_per_node=2
(2 worker, moi worker doc cung plan). Khong tu train khi import.
"""

from pathlib import Path
import json
import math
import os
import sys
import time

import yaml

# BiFPN + parse patch nam cung thu muc preflight voi script nay.
PREFLIGHT_DIR = Path(__file__).resolve().parent
if str(PREFLIGHT_DIR) not in sys.path:
    sys.path.insert(0, str(PREFLIGHT_DIR))

import bifpn  # noqa: E402
import torch  # noqa: E402
import ultralytics  # noqa: E402
from ultralytics.models.yolo.detect import DetectionTrainer  # noqa: E402
from ultralytics.nn.tasks import DetectionModel  # noqa: E402
from ultralytics.utils import LOCAL_RANK  # noqa: E402
from ultralytics.utils.torch_utils import get_torch_device_backend  # noqa: E402

bifpn.install_parse_patch()

TRAIN_SCRIPT_BUILD = "2026-11-11-v2-output"

# Thu muc goc tren Kaggle (de test local co the doi sang thu muc tam).
WORKING_DIR = Path("/kaggle/working")

PLAN_PATH = PREFLIGHT_DIR / "train_plan.yaml"
BEST_METRIC = "metrics/mAP50(B)"

# Duong dan weights cua giai doan dang chay; main() gan truoc khi
# dung MaskCheckTrainer (get_model doc no de nap weights).
_PHASE_WEIGHTS = None


class MaskCheckTrainer(DetectionTrainer):
    """YOLOv8s-BiFPN detection trainer.

    - Best checkpoint + early stopping theo val mAP@0.5 thay cho
      fitness mac dinh cua Ultralytics.
    - Nap weights theo giai doan (yolov8s.pt o phase1, best.pt cua
      phase1 o phase2) vao model dung tu YAML BiFPN.
    """

    def validate(self):
        # Giu best mAP50 tu cac epoch truoc.
        previous_best = self.best_fitness
        metrics, default_fitness = super().validate()
        if metrics is None:
            return metrics, default_fitness
        if BEST_METRIC not in metrics:
            raise KeyError(
                f"Required validation metric missing: {BEST_METRIC}. "
                f"Available: {list(metrics)}"
            )
        fitness = float(metrics[BEST_METRIC])
        if not math.isfinite(fitness):
            raise ValueError(f"Non-finite validation mAP50: {fitness}")
        # super().validate() co the cap nhat best_fitness theo
        # fitness mac dinh; thay bang best mAP50.
        self.best_fitness = (
            fitness
            if previous_best is None
            else max(float(previous_best), fitness)
        )
        return metrics, fitness

    def _setup_ddp(self):
        """Khoi tao DDP chi 1 lan trong moi worker.

        Ultralytics 8.4.204 khong kiem tra process group da khoi tao
        hay chua: _setup_ddp() goi thang dist.init_process_group().
        Script nay chay 2 phase (phase1 roi phase2) trong CUNG 1 worker
        process - phase1 init group xong khong huy (ultralytics khong
        goi destroy_process_group), nen trainer cua phase2 goi
        _setup_ddp() lai se gay:
            ValueError: trying to initialize the default process group twice!
        (Cung loi nay xay ra neu group da duoc init truoc _do_train.)
        Fix: neu group da khoi tao thi chi cap nhat device/accelerator
        theo LOCAL_RANK cua worker nay, khong init lai.
        """
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            device_type = self.args.device.split(":", 1)[0]
            device_type = device_type if device_type in {"npu", "xpu"} else "cuda"
            devices = self.args.device.split(":", 1)[-1].split(",")
            index = int(devices[LOCAL_RANK])
            self.device = torch.device(device_type, index)
            self.accelerator = get_torch_device_backend(self.device)
            self.accelerator.set_device(index)
            if device_type == "cuda":
                os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "1"
            return
        super()._setup_ddp()

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(
            DetectionModel(
                cfg, nc=self.data["nc"], ch=self.data["channels"],
                verbose=verbose,
            )
        )
        if _PHASE_WEIGHTS is not None:
            ckpt = torch.load(
                _PHASE_WEIGHTS, map_location="cpu", weights_only=False
            )
            model.load(ckpt)
        elif isinstance(weights, (str, Path)) and str(weights).endswith(".pt"):
            model.load(weights)
        return model


def _run_phase(plan, phase):
    """Chay 1 giai doan; bo qua neu best.pt + results.csv da co."""
    global _PHASE_WEIGHTS

    run_dir = WORKING_DIR / (
        plan["run_name"] + phase["run_suffix"]
    )
    best_pt = run_dir / "weights" / "best.pt"
    results_csv = run_dir / "results.csv"
    if best_pt.is_file() and results_csv.is_file():
        print(f"[{phase['name']}] SKIP - da xong: {best_pt}", flush=True)
        return run_dir

    weights = Path(phase["weights"])
    if not weights.is_file():
        raise FileNotFoundError(f"[{phase['name']}] Thieu weights: {weights}")
    _PHASE_WEIGHTS = weights

    args = dict(plan["train_args"])
    args["model"] = str(Path(plan["model_yaml"]))
    args["epochs"] = int(phase["epochs"])
    args["lr0"] = float(phase["lr0"])
    args["freeze"] = int(phase["freeze"])
    args["name"] = plan["run_name"] + phase["run_suffix"]
    args["exist_ok"] = True
    args["task"] = "detect"
    args["mode"] = "train"

    rank = int(os.environ.get("RANK", "-1"))
    if rank == 0:
        print("=" * 65, flush=True)
        print(f"MASKCHECK | YOLOv8s-BiFPN - {phase['name']}", flush=True)
        print(f"Freeze backbone  : {phase['freeze']}", flush=True)
        print(f"Epochs (phase)   : {phase['epochs']}", flush=True)
        print(f"LR0 (phase)      : {phase['lr0']}", flush=True)
        print(f"Weights          : {weights}", flush=True)
        print(f"Output           : {run_dir}", flush=True)
        print("=" * 65, flush=True)

    trainer = MaskCheckTrainer(overrides=args)
    _t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    trainer.train()
    _duration = time.time() - _t0
    # Ghi thong ke giai doan (de Buoc 11 lap config.yaml):
    # thoi gian train, peak VRAM, so tham so, dung luong best.pt.
    # Chi rank 0 ghi; peak VRAM la cua GPU rank 0.
    if rank == 0:
        (run_dir / "train").mkdir(parents=True, exist_ok=True)
        _peak_mib = None
        if torch.cuda.is_available():
            _peak_mib = int(
                torch.cuda.max_memory_allocated() // (1024 ** 2)
            )
        _best_pt = run_dir / "weights" / "best.pt"
        _stats = {
            "phase": phase["name"],
            "run_name": plan["run_name"] + phase["run_suffix"],
            "epochs": int(phase["epochs"]),
            "lr0": float(phase["lr0"]),
            "freeze": int(phase["freeze"]),
            "duration_s": round(_duration, 2),
            "peak_vram_mib": _peak_mib,
            "params": int(
                sum(p.numel() for p in trainer.model.parameters())
            ),
            "best_pt_bytes": (
                _best_pt.stat().st_size if _best_pt.is_file() else None
            ),
        }
        (run_dir / "train" / "phase_stats.json").write_text(
            json.dumps(_stats, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return run_dir


def main():
    if ultralytics.__version__ != "8.4.204":
        raise RuntimeError(
            "Ultralytics version changed. "
            "Verify BiFPN compatibility before training."
        )
    if not PLAN_PATH.is_file():
        raise FileNotFoundError(PLAN_PATH)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    rank = int(os.environ.get("RANK", "-1"))
    if world_size != 2 or local_rank not in (0, 1):
        raise RuntimeError(
            "This script must be launched with "
            "torch.distributed.run --nproc_per_node=2"
        )

    plan = yaml.safe_load(PLAN_PATH.read_text(encoding="utf-8"))
    assert isinstance(plan.get("run_name"), str) and plan["run_name"], (
        "Plan thieu run_name hop le."
    )
    assert isinstance(plan.get("phases"), list) and plan["phases"], (
        "Plan thieu danh sach phases."
    )

    for phase in plan["phases"]:
        _run_phase(plan, phase)

    if rank == 0:
        print("TRAINING FINISHED. Verify best.pt and last.pt.", flush=True)


if __name__ == "__main__":
    main()
