# -*- coding: utf-8 -*-
"""Train SSDLite-MobileNetV3-Large trên MaskCheck (BoMix_Aug) bằng DDP 2x T4.

Script độc lập, CHỈ chạy qua torchrun (không chạy trực tiếp trong cell):
    torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2
        train_ssdlite_mbv3_ddp.py

Đọc cấu hình từ file train_plan.yaml do Cell 04 của notebook ghi ra
(thư mục MaskCheck_Training_Preflight). Mọi tham số train (epochs, batch,
LR, SGD momentum, warmup, patience, seed...) đều lấy từ plan — script này
không chứa giá trị train mặc định nào.

Cấu trúc output (theo file phân công):
    <run>/
      config.yaml            tham số, data, seed, GPU/RAM, phiên bản
      weights/best.pt        checkpoint tốt nhất (val mAP@0.5 cao nhất)
      weights/last.pt        checkpoint epoch cuối
      weights/best.h5        best weights dạng HDF5 (chứa PyTorch state_dict)
      train/history.csv      loss, LR, val mAP@0.5 từng epoch
      train/curves.png       biểu đồ loss / mAP / LR
      train/train.log        (cell notebook copy log chạy vào đây)
      train/train_summary.json  thời gian train, peak VRAM, tham số...

Luồng: kiểm tra GPU/data -> DataLoader DDP -> model COCO pretrained ->
SGD momentum 0.9 + warmup tuyến tính + cosine -> AMP + EMA -> val mỗi epoch
bằng EMA weights, best theo val mAP@0.5, early stopping patience 25.

Các bẫy đã kiểm chứng (xem ssd_eval_lib + AGENTS.md):
  - ép import torch._utils trước khi tải COCO weights (lỗi DDP fork/spawn)
  - weights_backbone=None để reduce_tail=True (khớp checkpoint)
  - chốt an toàn: nvidia-smi phải thấy đúng 2 GPU trước khi train
  - device_id cho init_process_group (tránh UserWarning barrier)
"""
import copy
import csv
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

# Thư viện dùng chung nằm cùng thư mục preflight với script này.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ssd_eval_lib as L

PREFLIGHT_DIR = Path("/kaggle/working/MaskCheck_Training_Preflight")
# Plan co dinh 1 ten file: script KHONG hardcode ten run. Ten run that
# (run_name) doc tu plan; thu muc output suy ra tu run_name trong plan.
# Doi bo du lieu khac khong can sua gi trong script nay.
PLAN_PATH = PREFLIGHT_DIR / "train_plan.yaml"
BEST_METRIC = "val_map50"  # chọn best checkpoint theo val mAP@0.5


def _count_gpus_nvidia_smi():
    """Đếm GPU bằng nvidia-smi (không chạm tới CUDA -> an toàn)."""
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                             text=True, timeout=15)
        return sum(1 for line in out.stdout.splitlines()
                   if line.strip().startswith("GPU "))
    except Exception:
        return 0


class ModelEMA:
    """Trung bình trượt hàm mũ của weights (đánh giá bằng EMA thường +1~2% mAP)."""

    def __init__(self, model, decay=0.999):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        src = model.module if isinstance(model, DDP) else model
        d = self.decay
        for e_p, m_p in zip(self.ema.parameters(), src.parameters()):
            e_p.mul_(d).add_(m_p.detach(), alpha=1 - d)
        for e_b, m_b in zip(self.ema.buffers(), src.buffers()):
            e_b.copy_(m_b)

    def state_dict(self):
        return self.ema.state_dict()


def _sgd_param_groups(model, weight_decay=4e-5):
    """SGD: decay cho conv/linear weights, KHÔNG decay BatchNorm/bias."""
    bn_ids = set()
    for m in model.modules():
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d,
                          torch.nn.BatchNorm3d, torch.nn.GroupNorm,
                          torch.nn.LayerNorm)):
            bn_ids.add(id(m.weight))
            if m.bias is not None:
                bn_ids.add(id(m.bias))
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in bn_ids or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def train_one_epoch(model, loader, optimizer, scaler, device, epoch, ema=None):
    model.train()
    if isinstance(loader.sampler, DistributedSampler):
        loader.sampler.set_epoch(epoch)
    total, n = 0.0, 0
    use_amp = device.type == "cuda"
    for images, targets in loader:
        if all(t["boxes"].numel() == 0 for t in targets):
            continue  # bỏ batch không có object nào
        images = [im.to(device, non_blocking=True) for im in images]
        targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()}
                   for t in targets]
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, enabled=use_amp):
            loss_dict = model(images, targets)
            loss = sum(v for v in loss_dict.values())
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if ema is not None:
            ema.update(model)
        total += loss.item()
        n += 1
    return total / max(n, 1)


def check_dataset_splits(data_root, class_names, out_dir):
    """Kiểm tra nhanh 4 split của BoMix (train/val/test_kaggle/test_VN):
    đủ thư mục, ảnh có label tương ứng, label đúng 5 số, class id hợp lệ,
    tọa độ trong [0,1]. Ghi stats JSON vào train/data_check/."""
    import numpy as np
    from PIL import Image
    data_root = Path(data_root)
    out = Path(out_dir) / "train" / "data_check"
    out.mkdir(parents=True, exist_ok=True)
    nc = len(class_names)
    errors, warns, stats = [], [], {}
    for split in ["train", "val", "test_kaggle", "test_VN"]:
        img_dir, lbl_dir = data_root / "images" / split, data_root / "labels" / split
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            errors.append(f"Thiếu thư mục: {img_dir} hoặc {lbl_dir}")
            continue
        imgs = sorted(p for p in img_dir.iterdir()
                      if p.is_file() and p.suffix.lower() in L.IMAGE_EXTS)
        lbl_map = {p.stem: p for p in lbl_dir.glob("*.txt")}
        missing = [p.name for p in imgs if p.stem not in lbl_map]
        if missing:
            warns.append(f"[{split}] {len(missing)} ảnh không có label "
                         f"(vd: {missing[:3]}) -> coi như không có vật thể.")
        per_class = {name: 0 for name in class_names}
        n_boxes, bad = 0, 0
        for img_p in imgs:
            try:
                with Image.open(img_p) as im:
                    im.verify()
            except Exception as e:
                errors.append(f"[{split}] ảnh hỏng {img_p.name}: {e}")
                continue
            lp = lbl_map.get(img_p.stem)
            if lp is None:
                continue
            for ln, line in enumerate(lp.read_text(
                    encoding="utf-8", errors="replace").splitlines(), 1):
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    bad += 1
                    errors.append(f"{lp.name} dòng {ln}: cần 5 số, thấy {len(parts)}")
                    continue
                try:
                    c = int(float(parts[0]))
                    xc, yc, w, h = (float(x) for x in parts[1:5])
                except ValueError:
                    bad += 1
                    errors.append(f"{lp.name} dòng {ln}: chứa ký tự không phải số")
                    continue
                if not (0 <= c < nc):
                    errors.append(f"{lp.name} dòng {ln}: class id {c} ngoài [0, {nc - 1}]")
                    continue
                if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    bad += 1
                    warns.append(f"{lp.name} dòng {ln}: box bất thường -> bỏ qua")
                    continue
                per_class[class_names[c]] += 1
                n_boxes += 1
        stats[split] = {"n_images": len(imgs), "n_boxes": n_boxes,
                        "per_class": per_class}
        print(f"  [{split}] ảnh: {len(imgs)} | boxes: {n_boxes} | "
              f"{per_class}", flush=True)
    for w in warns:
        print(f"  [!] Cảnh báo: {w}", flush=True)
    if errors:
        raise RuntimeError("DỮ LIỆU CÓ LỖI, dừng train:\n  - " + "\n  - ".join(errors[:20]))
    with open(out / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print("  [✓] Dữ liệu OK.", flush=True)
    return stats


def main():
    import yaml

    # ---- Chốt an toàn: phải chạy qua torchrun với đúng 2 worker ----
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    rank = int(os.environ.get("RANK", "-1"))
    if world_size != 2 or local_rank not in (0, 1) or rank not in (0, 1):
        raise RuntimeError(
            "Script này phải chạy bằng: torch.distributed.run --standalone "
            "--nnodes=1 --nproc_per_node=2 train_ssdlite_mbv3_ddp.py "
            f"(thấy WORLD_SIZE={world_size}, RANK={rank}, LOCAL_RANK={local_rank}).")

    if not PLAN_PATH.is_file():
        raise FileNotFoundError(f"Không thấy train plan: {PLAN_PATH} "
                                "(chạy bước ghi plan trước).")
    plan = yaml.safe_load(PLAN_PATH.read_text(encoding="utf-8"))
    cfg = dict(plan["train_args"])
    run_name = plan["run_name"]
    assert isinstance(run_name, str) and run_name, "Plan thiếu run_name hợp lệ."

    # ---- Chốt an toàn: nvidia-smi phải thấy đúng 2 GPU (trước khi đụng CUDA) ----
    n_smi = _count_gpus_nvidia_smi()
    if n_smi != 2:
        raise RuntimeError(
            f"nvidia-smi chỉ thấy {n_smi} GPU (cần đúng 2x T4). "
            "Dừng lại để tránh train sót GPU — kiểm tra lại runtime Kaggle.")

    # ---- DDP ----
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", init_method="env://",
                            device_id=torch.device(f"cuda:{local_rank}"))
    device = torch.device(f"cuda:{local_rank}")
    L.set_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = True

    run_dir = Path("/kaggle/working") / run_name
    weights_dir = run_dir / "weights"
    train_dir = run_dir / "train"
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
        weights_dir.mkdir(parents=True, exist_ok=True)
        train_dir.mkdir(parents=True, exist_ok=True)

    if rank == 0:
        print("=" * 65, flush=True)
        print("MASKCHECK | SSDLite-MobileNetV3 TRAINING", flush=True)
        print("GPUs              : 2 x Tesla T4", flush=True)
        print("Global batch      :", cfg["batch_per_gpu"] * 2, flush=True)
        print("Batch per GPU     :", cfg["batch_per_gpu"], flush=True)
        print("Epochs            :", cfg["epochs"], flush=True)
        print("Image size        :", cfg["imgsz"], flush=True)
        print("Optimizer         : SGD momentum", cfg["momentum"], flush=True)
        print("Checkpoint metric :", BEST_METRIC, flush=True)
        print("Dataset           :", plan["dataset_root"], flush=True)
        print("Starting training", flush=True)
        print("=" * 65, flush=True)

    # ---- Data ----
    data_root = L.resolve_data_root(plan["dataset_root"])
    nc, names = L.load_class_info(
        data_root, [Path(data_root) / "data_test_kaggle.yaml",
                    Path(data_root) / "data_test_VN.yaml"])
    if names != L.CLASS_LIST:
        print(f"[!] Tên class trong YAML {names} khác chuẩn {L.CLASS_LIST} — "
              "dùng tên trong YAML.", flush=True)
    if rank == 0:
        print("=" * 70, flush=True)
        print("KIỂM TRA DỮ LIỆU", flush=True)
        print("=" * 70, flush=True)
        check_dataset_splits(data_root, names, run_dir)

    train_ds = L.MaskCheckDataset(data_root, "train", cfg["imgsz"], augment=True)
    val_ds = L.MaskCheckDataset(data_root, "val", cfg["imgsz"], augment=False)
    train_sampler = DistributedSampler(train_ds, shuffle=True)
    loader_kw = dict(num_workers=cfg["workers"], pin_memory=True,
                     collate_fn=L.collate_fn,
                     persistent_workers=cfg["workers"] > 0,
                     prefetch_factor=2 if cfg["workers"] > 0 else None)
    loader_kw = {k: v for k, v in loader_kw.items() if v is not None}
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_per_gpu"],
                              sampler=train_sampler, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_per_gpu"],
                            shuffle=False, **loader_kw)

    # ---- Model ----
    model = L.build_model(nc + 1, pretrained=True).to(device)
    if cfg.get("channels_last", 0) and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    raw_model = model.module
    n_params = L.count_parameters(raw_model)

    # ---- Optimizer / scheduler ----
    # LR trong plan là LR thực dùng ở effective batch = batch_per_gpu x 2.
    # (Quy tắc scale tuyến tính từ recipe 2.5e-3 @ eff 80: eff 32 -> 1e-3.)
    eff_batch = cfg["batch_per_gpu"] * world_size
    lr = float(cfg["lr0"])
    optimizer = torch.optim.SGD(_sgd_param_groups(raw_model, cfg["weight_decay"]),
                                lr=lr, momentum=cfg["momentum"], nesterov=False)
    if cfg["warmup_epochs"] > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=cfg["warmup_epochs"])
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(cfg["epochs"] - cfg["warmup_epochs"], 1))
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine],
            milestones=[cfg["warmup_epochs"]])
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))
    ema = ModelEMA(raw_model, decay=cfg["ema_decay"]) if rank == 0 else None

    if rank == 0:
        print(f"[info] classes={nc} {names} | device={device} | GPUs={world_size} "
              f"(DDP) | effective_batch={eff_batch} | lr={lr:.6f} | "
              f"imgsz={cfg['imgsz']} | seed={cfg['seed']} | AMP=on | "
              f"params={n_params:,}", flush=True)

    # ---- Vòng lặp train ----
    t_train0 = time.time()
    best_map, bad_epochs = -1.0, 0
    best_epoch = 0
    history = []
    log_f = None
    if rank == 0:
        log_f = open(train_dir / "history.csv", "w", newline="", encoding="utf-8")
        log_w = csv.writer(log_f)
        log_w.writerow(["epoch", "train_loss", "val_map50", "lr", "time_s"])

    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler,
                                     device, epoch, ema=ema)
        scheduler.step()
        cur_lr = scheduler.get_last_lr()[0]

        if rank == 0:
            val_model = ema.ema if ema is not None else raw_model
            preds, gts, _ = L.collect_predictions(val_model, val_loader, device)
            val_map = L.evaluate_map50(preds, gts, nc + 1)
        else:
            val_map = 0.0
        val_t = torch.tensor(float(val_map), device=device)
        dist.broadcast(val_t, src=0)
        val_map = float(val_t.item())

        improved = val_map > best_map
        if improved:
            best_map, bad_epochs, best_epoch = val_map, 0, epoch
            if rank == 0:
                best_state = ema.state_dict() if ema is not None \
                    else raw_model.state_dict()
                torch.save({"epoch": epoch,
                            "model": best_state,
                            "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(),
                            "best_map50": best_map,
                            "train_metrics": {"mAP50": best_map,
                                              "fitness": best_map},
                            "train_args": cfg,
                            "class_names": {i: n for i, n in enumerate(names)},
                            "arch": "ssdlite_mbv3",
                            "torch_version": str(torch.__version__)},
                           weights_dir / "best.pt")
        else:
            bad_epochs += 1

        dt = time.time() - t0
        history.append({"epoch": epoch, "loss": train_loss,
                        "val_map50": val_map, "lr": cur_lr})
        if rank == 0:
            torch.save({"epoch": epoch,
                        "model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "best_map50": best_map,
                        "train_metrics": {"mAP50": best_map,
                                          "fitness": best_map},
                        "train_args": cfg,
                        "class_names": {i: n for i, n in enumerate(names)},
                        "arch": "ssdlite_mbv3",
                        "torch_version": str(torch.__version__)},
                       weights_dir / "last.pt")
            log_w.writerow([epoch, f"{train_loss:.4f}", f"{val_map:.4f}",
                            f"{cur_lr:.6f}", f"{dt:.1f}"])
            log_f.flush()
            tag = "  <-- BEST" if improved else ""
            print(f"epoch {epoch:3d}/{cfg['epochs']} | loss {train_loss:.4f} | "
                  f"val mAP@0.5 {val_map:.4f} (best {best_map:.4f}) | "
                  f"lr {cur_lr:.6f} | {dt:.1f}s{tag}", flush=True)

        if bad_epochs >= cfg["patience"]:
            if rank == 0:
                print(f"\nEarlyStopping: dừng ở epoch {epoch}: val mAP@0.5 "
                      f"không cải thiện sau {cfg['patience']} epoch. "
                      f"Best = {best_map:.4f} (epoch {best_epoch})", flush=True)
            break

    train_seconds = time.time() - t_train0

    # ---- Sau train (rank 0): full AP trên val cho best.pt + artifacts ----
    summary = {"completed_epochs": len(history),
               "best_epoch": best_epoch,
               "best_val_map50": best_map,
               "train_seconds": round(train_seconds, 1)}
    if rank == 0:
        log_f.close()
        # Full AP (mAP@0.5:0.95, AP75) trên val cho model tốt nhất, rồi cập
        # nhật vào best.pt để cell audit đối chiếu được cả 2 metric.
        best_model, _ = L.load_checkpoint_model(
            weights_dir / "best.pt", nc + 1, device)
        preds, gts, _ = L.collect_predictions(best_model, val_loader, device)
        ap = L.evaluate_ap(preds, gts, nc + 1, names)
        ckpt = torch.load(str(weights_dir / "best.pt"), map_location="cpu",
                          weights_only=False)
        ckpt["train_metrics"]["mAP50-95"] = ap["map50_95"]
        ckpt["train_metrics"]["AP75"] = ap["ap75_mean"]
        torch.save(ckpt, weights_dir / "best.pt")
        summary["best_val_map50_95"] = ap["map50_95"]
        summary["best_val_ap75"] = ap["ap75_mean"]

        L.plot_training_curves(history, train_dir / "curves.png")
        L.export_weights_h5(ckpt["model"], weights_dir / "best.h5")

        peak_vram_gib = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                         if device.type == "cuda" else 0.0)
        summary["peak_vram_gib"] = round(peak_vram_gib, 2)
        summary["n_params"] = n_params
        summary["best_pt_size_mib"] = round(
            (weights_dir / "best.pt").stat().st_size / (1024 ** 2), 2)
        summary["effective_batch"] = eff_batch
        summary["lr_used"] = lr
        with open(train_dir / "train_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        _write_config_yaml(run_dir, plan, cfg, data_root, nc, names,
                           eff_batch, lr, n_params, summary, device)
        print(f"TRAINING FINISHED. Best val mAP@0.5={best_map:.4f} "
              f"(epoch {best_epoch}). Verify best.pt and last.pt.", flush=True)

    dist.barrier()
    dist.destroy_process_group()


def _eval_map50(preds_all, gts_all, num_classes):
    """Dự phòng (không dùng trong luồng chính)."""
    return evaluate_map50(preds_all, gts_all, num_classes)


def _write_config_yaml(run_dir, plan, cfg, data_root, nc, names,
                       eff_batch, lr, n_params, summary, device):
    """config.yaml theo phân công: tham số, data, seed, GPU/RAM, phiên bản."""
    import yaml
    gpu_names = [torch.cuda.get_device_name(i)
                 for i in range(torch.cuda.device_count())]
    try:
        import psutil
        ram_gib = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    except Exception:
        ram_gib = None
    import torchvision
    config = {
        "run_name": plan["run_name"],
        "model": "ssdlite_mbv3",
        "arch": "SSDLite320-MobileNetV3-Large (torchvision, COCO pretrained)",
        "dataset": plan["dataset"],
        "dataset_root": str(data_root),
        "train_yaml": plan.get("train_yaml"),
        "test_vn_yaml": plan.get("test_vn_yaml"),
        "splits": {"train": "images/train", "val": "images/val",
                   "test_kaggle": "images/test_kaggle",
                   "test_VN": "images/test_VN"},
        "classes": {i: n for i, n in enumerate(names)},
        "num_classes": nc,
        "seed": cfg["seed"],
        "input_size": cfg["imgsz"],
        "augmentation_online": {
            "ssd_random_crop": "IoU {0.1,0.3,0.5,0.7,0.9} + random",
            "ssd_random_expand": "p=0.2, max_scale=3.0",
            "horizontal_flip": "p=0.5",
            "color_jitter": "brightness/contrast/saturation 0.2, hue 0.05",
        },
        "train": {
            "epochs": cfg["epochs"],
            "batch_per_gpu": cfg["batch_per_gpu"],
            "global_batch": eff_batch,
            "optimizer": "SGD",
            "lr0": lr,
            "momentum": cfg["momentum"],
            "weight_decay": cfg["weight_decay"],
            "lr_scheduler": "LinearLR warmup + CosineAnnealingLR",
            "warmup_epochs": cfg["warmup_epochs"],
            "patience": cfg["patience"],
            "amp": True,
            "ema_decay": cfg.get("ema_decay", 0.999),
            "workers": cfg["workers"],
            "best_metric": BEST_METRIC,
        },
        "hardware": {
            "gpu_count": torch.cuda.device_count(),
            "gpu_names": gpu_names,
            "ram_total_gib": ram_gib,
        },
        "software": {
            # torch 2.11: torch.__version__ la doi tuong TorchVersion
            # (khong phai str thuong) -> yaml.safe_dump se loi
            # RepresenterError. Ep het ve str truoc khi dump.
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "cuda": str(torch.version.cuda),
            "python": sys.version.split()[0],
        },
        "results": summary,
        "n_params": n_params,
    }
    with open(Path(run_dir) / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
    print(f"[✓] config.yaml -> {Path(run_dir) / 'config.yaml'}", flush=True)


if __name__ == "__main__":
    main()
