# -*- coding: utf-8 -*-
"""Thư viện dùng chung cho pipeline SSDLite-MobileNetV3 MaskCheck.

Dùng bởi:
  - train_ssdlite_mbv3_ddp.py (train DDP qua torchrun)
  - các cell notebook đánh giá (val / test_kaggle / test_VN, benchmark)

Nội dung: dataset YOLO-format, build_model (SSDLite320-MobileNetV3-Large
COCO pretrained + thay classification head), đọc/ghi weights .h5, tính
mAP kiểu COCO (mAP@0.5, AP75, mAP@0.5:0.95), quét ngưỡng confidence -> đường
cong F1, ghép dự đoán - ground truth (cùng lớp, IoU >= 0.5, một-một),
ma trận nhầm lẫn, vẽ PR / F1-confidence / confusion, gallery ảnh lỗi
(GT | Prediction), benchmark tốc độ batch=1.

Mọi hàm tính metric đều làm việc trên box theo tọa độ pixel của ảnh ĐÃ
RESIZE về imgsz (đúng như lúc train/đánh giá trong script gốc); việc đổi
sang pixel ảnh gốc chỉ làm lúc ghi predictions.csv / vẽ gallery.

Quy ước lớp (theo file phân công): 0 = with_mask, 1 = without_mask.
Trong tensor target của torchvision, label = class_id + 1 (0 là background).
"""
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import Dataset

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:  # pragma: no cover
    HAS_MPL = False

# ----------------------------------------------------------------------
# Hằng số chung
# ----------------------------------------------------------------------
CLASS_NAMES = {0: "with_mask", 1: "without_mask"}
CLASS_LIST = ["with_mask", "without_mask"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
GT_COLORS = {0: "#16a34a", 1: "#ea580c"}  # xanh lá / cam (khớp form YOLO)

# Dấu bản build: driver KIỂM TRA giá trị này sau khi import để phát hiện
# module CŨ còn nằm trong sys.modules của kernel Kaggle (kernel sống suốt
# phiên làm việc; import thường trả về module cũ dù file .py đã ghi đè).
# Mỗi lần sửa lib PHẢI đổi giá trị này, nếu không chốt kiểm tra sẽ không
# phân biệt được bản cũ/mới. Bản hiện tại: fix benchmark (bỏ [0] sau
# ToTensor) + fix này.
LIB_BUILD = "2026-11-04-benchmark-fix"


def set_seed(seed=42):
    """Cố định mọi nguồn ngẫu nhiên để tái lập được kết quả."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------
# Dataset: đường dẫn + YAML + kiểm tra nhanh
# ----------------------------------------------------------------------
def resolve_data_root(data_root):
    """Tự tìm thư mục dataset thật (thư mục chứa images/ + labels/).

    Chấp nhận cả đường dẫn tới thư mục cha (vd .../bomix-aug) lẫn thư mục
    dataset trực tiếp (vd .../bomix-aug/MaskCheck_Augmented): dò tối đa
    2 cấp con để tìm thư mục chứa images/ + labels/.
    """
    root = Path(data_root)

    def is_dataset_dir(d):
        return (d / "images").is_dir() and (d / "labels").is_dir()

    if not root.exists():
        raise SystemExit(
            f"\n[LỖI] Không tìm thấy đường dẫn: {root}\n"
            "  Hãy kiểm tra dataset đã được Add vào notebook chưa, rồi copy "
            "đúng đường dẫn (trong Kaggle: mở dataset ở panel bên phải > copy path).")
    if is_dataset_dir(root):
        return str(root)
    candidates = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        if is_dataset_dir(sub):
            candidates.append(sub)
        else:
            for sub2 in sorted(sub.iterdir()):
                if sub2.is_dir() and is_dataset_dir(sub2):
                    candidates.append(sub2)

    def score(p):  # ưu tiên tên chứa "augmented"/"final"
        n = p.name.lower()
        return (0 if "augment" in n else 1, 0 if "final" in n else 1, n)

    if candidates:
        best = sorted(candidates, key=score)[0]
        print(f"[info] Tự dò thấy thư mục dataset thật: {best}")
        return str(best)
    raise SystemExit(
        f"\n[LỖI] Trong {root} không tìm thấy thư mục nào chứa images/ + labels/.\n"
        f"  Nội dung hiện tại: {[p.name for p in sorted(root.iterdir())]}\n"
        "  Hãy trỏ tới thư mục chứa MaskCheck_Augmented, hoặc tới chính thư mục đó.")


def read_yaml_file(yaml_path):
    """Đọc 1 file YAML của dataset, trả về dict (rỗng nếu lỗi)."""
    import yaml
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"YAML không phải dict: {yaml_path}")
    return data


def normalize_names(names, nc):
    """Chuẩn hóa trường names của YAML về dạng list theo class id."""
    if isinstance(names, dict):
        out = [names[k] for k in sorted(names, key=lambda k: int(k))]
    elif isinstance(names, (list, tuple)):
        out = list(names)
    else:
        out = []
    if len(out) != nc:
        raise ValueError(f"names ({len(out)}) không khớp nc={nc}: {out}")
    return [str(n) for n in out]


def load_class_info(data_root, yaml_paths):
    """Lấy (nc, names) từ các file YAML của dataset.

    Ưu tiên file YAML đầu tiên đọc được; nếu không có YAML thì quét
    thư mục labels/train để đếm class (fallback của script gốc).
    """
    for yp in yaml_paths:
        yp = Path(yp)
        if not yp.is_file():
            continue
        try:
            d = read_yaml_file(yp)
            nc = int(d.get("nc", 0))
            names = normalize_names(d.get("names"), nc) if nc else None
            if names:
                return nc, names
        except Exception as e:
            print(f"[!] Không đọc được {yp} ({e}), thử nguồn khác.")
    # Fallback: quét label train
    classes = set()
    for f in (Path(data_root) / "labels" / "train").glob("*.txt"):
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line:
                classes.add(int(float(line.split()[0])))
    nc = (max(classes) + 1) if classes else 1
    return nc, [f"class_{i}" for i in range(nc)]


def list_split_images(data_root, split):
    """Liệt kê ảnh của 1 split (đã sắp xếp)."""
    img_dir = Path(data_root) / "images" / split
    if not img_dir.is_dir():
        return []
    return sorted(p for p in img_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def count_split(data_root, split):
    """Đếm (số ảnh, số label) của 1 split."""
    imgs = list_split_images(data_root, split)
    lbl_dir = Path(data_root) / "labels" / split
    labels = ([p for p in lbl_dir.iterdir()
               if p.is_file() and p.suffix.lower() == ".txt"]
              if lbl_dir.is_dir() else [])
    return len(imgs), len(labels)


# ----------------------------------------------------------------------
# Augmentation kiểu SSD (giữ nguyên từ script đã kiểm chứng)
# ----------------------------------------------------------------------
def _jaccard_patch(patch, boxes):
    """IoU giữa 1 patch (4,) xyxy và N boxes (N,4), numpy."""
    ix1 = np.maximum(patch[0], boxes[:, 0])
    iy1 = np.maximum(patch[1], boxes[:, 1])
    ix2 = np.minimum(patch[2], boxes[:, 2])
    iy2 = np.minimum(patch[3], boxes[:, 3])
    inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
    area_p = (patch[2] - patch[0]) * (patch[3] - patch[1])
    area_b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area_p + area_b - inter, 1e-9)


def ssd_random_crop(img, boxes, labels, trials=50):
    """Random crop kiểu SSD (Liu et al., ECCV 2016): giữ box có tâm trong
    patch, cắt box theo biên patch; ràng buộc IoU tối thiểu {0.1,...,0.9}."""
    if len(boxes) == 0:
        return img, boxes, labels
    W, H = img.size
    mode = random.choice(["whole", 0.1, 0.3, 0.5, 0.7, 0.9, "random"])
    if mode == "whole":
        return img, boxes, labels
    min_iou = None if mode == "random" else float(mode)
    for _ in range(trials):
        target_area = random.uniform(0.1, 1.0) * (W * H)
        aspect = random.uniform(0.5, 2.0)
        pw = int(round(math.sqrt(target_area * aspect)))
        ph = int(round(math.sqrt(target_area / aspect)))
        if pw < 8 or ph < 8 or pw >= W or ph >= H:
            continue
        px = random.randint(0, W - pw)
        py = random.randint(0, H - ph)
        patch = np.array([px, py, px + pw, py + ph], dtype=np.float32)
        if min_iou is not None and _jaccard_patch(patch, boxes).max() < min_iou:
            continue
        cx = (boxes[:, 0] + boxes[:, 2]) / 2
        cy = (boxes[:, 1] + boxes[:, 3]) / 2
        keep = (cx >= px) & (cx <= px + pw) & (cy >= py) & (cy <= py + ph)
        if not np.any(keep):
            continue
        nb = boxes[keep].copy()
        nl = labels[keep].copy()
        nb[:, [0, 2]] = np.clip(nb[:, [0, 2]], px, px + pw) - px
        nb[:, [1, 3]] = np.clip(nb[:, [1, 3]], py, py + ph) - py
        bw, bh = nb[:, 2] - nb[:, 0], nb[:, 3] - nb[:, 1]
        keep2 = (bw > 2) & (bh > 2)
        if not np.any(keep2):
            continue
        return img.crop((px, py, px + pw, py + ph)), nb[keep2], nl[keep2]
    return img, boxes, labels


def ssd_random_expand(img, boxes, labels, p=0.2, max_scale=3.0):
    """Zoom-out kiểu SSD (paper §3.6): đặt ảnh lên canvas nền xám lớn hơn,
    giúp phát hiện vật nhỏ tốt hơn. p=0.2 theo ablation đã kiểm chứng."""
    if len(boxes) == 0 or random.random() > p:
        return img, boxes, labels
    W, H = img.size
    scale = random.uniform(1.0, max_scale)
    nW, nH = int(W * scale), int(H * scale)
    canvas = Image.new("RGB", (nW, nH), (127, 127, 127))
    ox, oy = random.randint(0, nW - W), random.randint(0, nH - H)
    canvas.paste(img, (ox, oy))
    nb = boxes.copy()
    nb[:, [0, 2]] += ox
    nb[:, [1, 3]] += oy
    return canvas, nb, labels


class MaskCheckDataset(Dataset):
    """Dataset YOLO-format: images/<split> + labels/<split> (5 số/dòng).

    Box trong target theo tọa độ pixel của ảnh ĐÃ RESIZE về imgsz.
    augment=True: SSD expand + random crop + lật ngang + ColorJitter nhẹ
    (chỉ dùng cho train). return_meta=True: trả thêm orig_size / image_id /
    image_path để ghi predictions.csv và vẽ gallery (chỉ dùng cho eval).
    """

    def __init__(self, root, split="train", img_size=512, augment=False,
                 return_meta=False):
        self.img_dir = Path(root) / "images" / split
        self.lbl_dir = Path(root) / "labels" / split
        self.img_size = img_size
        self.augment = augment
        self.return_meta = return_meta
        self.jitter = (T.ColorJitter(brightness=0.2, contrast=0.2,
                                     saturation=0.2, hue=0.05)
                       if augment else None)
        self.files = sorted(p for p in self.img_dir.iterdir()
                            if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not self.files:
            raise FileNotFoundError(f"Không thấy ảnh nào trong {self.img_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_path = self.files[idx]
        img = Image.open(img_path).convert("RGB")
        w0, h0 = img.size
        orig_w, orig_h = w0, h0  # kích thước gốc, giữ nguyên dù có augment

        boxes, labels = [], []
        label_path = self.lbl_dir / (img_path.stem + ".txt")
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8",
                                             errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                c = int(float(parts[0]))
                xc, yc, w, h = (float(x) for x in parts[1:5])
                x1 = (xc - w / 2) * w0
                y1 = (yc - h / 2) * h0
                x2 = (xc + w / 2) * w0
                y2 = (yc + h / 2) * h0
                boxes.append([x1, y1, x2, y2])
                labels.append(c + 1)  # +1: 0 là background
        boxes = np.array(boxes, dtype=np.float32).reshape(-1, 4)
        labels = np.array(labels, dtype=np.int64)

        if self.augment:
            img, boxes, labels = ssd_random_expand(img, boxes, labels, p=0.2)
            img, boxes, labels = ssd_random_crop(img, boxes, labels)
            w0, h0 = img.size

        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        sx, sy = self.img_size / w0, self.img_size / h0

        do_flip = self.augment and random.random() < 0.5
        if do_flip:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        if self.jitter is not None:
            img = self.jitter(img)

        if len(boxes):
            boxes[:, [0, 2]] *= sx
            boxes[:, [1, 3]] *= sy
            if do_flip:
                boxes[:, [0, 2]] = self.img_size - boxes[:, [2, 0]]
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, self.img_size)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, self.img_size)
            keep = (boxes[:, 2] - boxes[:, 0] > 1) & (boxes[:, 3] - boxes[:, 1] > 1)
            boxes, labels = boxes[keep], labels[keep]

        img_t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        target = {"boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                  "labels": torch.as_tensor(labels, dtype=torch.int64),
                  "image_id": torch.tensor([idx])}
        if self.return_meta:
            meta = {"orig_size": (int(orig_w), int(orig_h)),
                    "image_id": img_path.stem,
                    "image_path": str(img_path)}
            return img_t, target, meta
        return img_t, target


def collate_fn(batch):
    """Mỗi ảnh có số box khác nhau -> không stack được, trả về tuple."""
    return tuple(zip(*batch))


def collate_eval_fn(batch):
    """Dành cho eval có return_meta=True: (images, targets, metas)."""
    images, targets, metas = zip(*batch)
    return images, targets, metas


# ----------------------------------------------------------------------
# Model SSDLite-MobileNetV3 + weights .h5
# ----------------------------------------------------------------------
def build_model(num_classes, pretrained=True):
    """SSDLite320-MobileNetV3-Large, chỉnh classification head theo số class.

    num_classes bao gồm background (nc + 1).

    Không truyền num_classes cùng lúc với weights: torchvision bắt
    num_classes phải khớp đúng 91 class của COCO weights. Cách đúng:
      1. Nạp model kèm weights COCO (giữ backbone đã học).
      2. "Phẫu thuật" classification head: thay Conv2d CUỐI của mỗi block
         dự đoán bằng Conv2d mới có số output = num_anchors * num_classes.
    Hai bẫy đã kiểm chứng từ source torchvision (xem AGENTS.md):
      - ép `import torch._utils` trước khi tải weights (lỗi DDP fork/spawn
        trên torch 2.11: module 'torch' has no attribute '_utils').
      - ép `weights_backbone=None` để reduce_tail=True trong MỌI trường hợp
        (kiến trúc khớp checkpoint đã train từ bản COCO).
    Khởi tạo head theo chuẩn SSD: weight N(0, 0.03), bias -4.6.
    """
    from torchvision.models.detection import (
        ssdlite320_mobilenet_v3_large,
        SSDLite320_MobileNet_V3_Large_Weights,
    )
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1 if pretrained else None
    import torch._utils  # noqa: F401  (xem ghi chú ở docstring)
    model = ssdlite320_mobilenet_v3_large(weights=weights, weights_backbone=None)

    def _iter_convs(module):
        for name, child in module.named_children():
            if isinstance(child, torch.nn.Conv2d):
                yield module, name, child
            else:
                yield from _iter_convs(child)

    cls_head = model.head.classification_head
    num_anchors = model.anchor_generator.num_anchors_per_location()
    for block, na in zip(cls_head.module_list, num_anchors):
        convs = list(_iter_convs(block))
        if not convs:
            raise RuntimeError(
                "Không tìm thấy Conv2d nào trong classification head, "
                "không thể chỉnh số class. Hãy kiểm tra phiên bản torchvision.")
        parent, name, last = convs[-1]
        new_conv = torch.nn.Conv2d(
            last.in_channels, int(na) * num_classes,
            kernel_size=last.kernel_size, stride=last.stride,
            padding=last.padding, dilation=last.dilation,
            groups=last.groups, bias=(last.bias is not None),
            padding_mode=last.padding_mode)
        torch.nn.init.normal_(new_conv.weight, std=0.03)
        if new_conv.bias is not None:
            torch.nn.init.constant_(new_conv.bias, -4.6)
        setattr(parent, name, new_conv)

    # Đồng bộ số class head đang cache (num_columns / num_classes), nếu
    # không forward sẽ lỗi shape.
    for attr in ("num_columns", "num_classes"):
        if hasattr(cls_head, attr):
            setattr(cls_head, attr, num_classes)
    return model


def export_weights_h5(state_dict, h5_path):
    """Lưu state_dict PyTorch thành file HDF5 (.h5) — KHÔNG phải Keras."""
    try:
        import h5py
    except ImportError:
        raise RuntimeError("Thiếu h5py. Cài bằng: pip install h5py")
    h5_path = Path(h5_path)
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_path, "w") as f:
        f.attrs["description"] = ("SSDLite320-MobileNetV3-Large weights exported "
                                  "from PyTorch state_dict (MaskCheck)")
        f.attrs["num_tensors"] = len(state_dict)
        for k, v in state_dict.items():
            arr = v.detach().cpu().numpy()
            if arr.shape == ():  # tensor scalar 0-chiều: h5py không cho nén
                f.create_dataset(k, data=arr)
            else:
                f.create_dataset(k, data=arr, compression="gzip")
    print(f"[✓] Đã lưu weights dạng HDF5 -> {h5_path}")


def load_weights_h5(h5_path):
    """Đọc file .h5 (HDF5 chứa PyTorch state_dict) thành state_dict."""
    import h5py
    state_dict = {}
    with h5py.File(h5_path, "r") as f:
        for k in f.keys():
            # np.asanyarray: dataset scalar đọc ra là numpy scalar thuần
            # (vd numpy.int64) -> ép về ndarray 0-chiều cho torch.from_numpy
            state_dict[k] = torch.from_numpy(np.asanyarray(f[k][()]))
    return state_dict


def load_checkpoint_model(ckpt_path, num_classes, device):
    """Dựng model 2-class và nạp weights từ best.pt/last.pt.

    Checkpoint do script train lưu có dạng dict {"model": state_dict, ...};
    chấp nhận cả state_dict trần. Trả về model ở chế độ eval trên device.
    """
    model = build_model(num_classes, pretrained=False)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
    elif isinstance(ckpt, dict):
        state = ckpt
    else:
        raise ValueError(f"Checkpoint không nhận dạng được: {ckpt_path}")
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, ckpt


def set_eval_thresholds(model, score_thresh, nms_thresh, detections_per_img=300):
    """Đặt ngưỡng của khâu hậu xử lý (postprocess) của SSD khi đánh giá.

    torchvision SSD lưu các ngưỡng này thành thuộc tính của model và dùng
    trong postprocess: score_thresh (lọc box yếu), nms_thresh (NMS),
    detections_per_img (số box tối đa/ảnh). Đặt ở đây để protocol đánh giá
    (AP: score 0.001 / NMS 0.7; fixed: score = confidence đã khóa / NMS 0.7)
    được áp dụng đúng, thay vì dùng mặc định 0.05/0.45/200 của model.
    """
    for attr, value in (("score_thresh", float(score_thresh)),
                        ("nms_thresh", float(nms_thresh)),
                        ("detections_per_img", int(detections_per_img))):
        if not hasattr(model, attr):
            raise RuntimeError(
                f"Model SSD không có thuộc tính {attr} — phiên bản torchvision "
                "không hỗ trợ đặt ngưỡng hậu xử lý. Dừng để kiểm tra.")
        setattr(model, attr, value)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------
# Metric kiểu COCO (đã kiểm chứng trong script train gốc)
# ----------------------------------------------------------------------
def _box_iou(a, b):
    """Ma trận IoU giữa a (N,4) và b (M,4), numpy."""
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def _average_precision(rec, prec):
    """Nội suy precision-recall kiểu COCO rồi tính diện tích (AP)."""
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 2, -1, -1):  # làm precision đơn điệu giảm
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _per_class_matches(preds_all, gts_all, num_classes, iou_thr, conf_thr=0.0):
    """Ghép dự đoán với ground-truth cho từng class (tham lam theo confidence).

    Trả về dict class_id -> {tp, fp (mảng 0/1 theo thứ tự confidence giảm),
    n_gt, scores}. conf_thr: chỉ xét dự đoán có confidence >= ngưỡng.
    """
    result = {}
    for c in range(1, num_classes):  # label 1..nc (0 là background)
        dets, gt_state, n_gt = [], [], 0
        for i, ((pb, ps, pl), (gb, gl)) in enumerate(zip(preds_all, gts_all)):
            gtb = gb[gl == c]
            gt_state.append({"boxes": gtb, "matched": np.zeros(len(gtb), dtype=bool)})
            n_gt += len(gtb)
            for b, s, l in zip(pb, ps, pl):
                if l == c and s >= conf_thr:
                    dets.append((i, float(s), np.asarray(b, dtype=np.float32)))
        dets.sort(key=lambda x: x[1], reverse=True)
        tp = np.zeros(len(dets))
        fp = np.zeros(len(dets))
        for j, (img_i, _s, box) in enumerate(dets):
            g = gt_state[img_i]
            if len(g["boxes"]) == 0:
                fp[j] = 1
                continue
            ious = _box_iou(box[None, :], g["boxes"])[0]
            # Chỉ xét GT chưa bị chiếm: lấy GT trống có IoU cao nhất
            # (khác bản script gốc chỉ argmax trên mọi GT rồi kết luận FP
            # khi GT tốt nhất đã bị chiếm — sai chuẩn COCO khi có GT trùng).
            ious_free = np.where(g["matched"], -1.0, ious)
            k = int(np.argmax(ious_free))
            if ious_free[k] >= iou_thr:
                tp[j] = 1
                g["matched"][k] = True  # mỗi GT chỉ được chiếm 1 lần
            else:
                fp[j] = 1
        result[c] = {"tp": tp, "fp": fp, "n_gt": n_gt,
                     "scores": np.array([d[1] for d in dets])}
    return result


def _ap_from_tp_fp(tp, fp, n_gt):
    if n_gt == 0:
        return float("nan")
    cumtp, cumfp = np.cumsum(tp), np.cumsum(fp)
    rec = cumtp / n_gt
    prec = cumtp / np.maximum(cumtp + cumfp, 1e-9)
    return _average_precision(rec, prec)


def _pr_arrays(tp, fp, n_gt):
    """Mảng (recall, precision) tích lũy theo thứ tự confidence giảm."""
    if n_gt == 0:
        return np.array([]), np.array([])
    cumtp, cumfp = np.cumsum(tp), np.cumsum(fp)
    return cumtp / n_gt, cumtp / np.maximum(cumtp + cumfp, 1e-9)


@torch.no_grad()
def collect_predictions(model, loader, device, use_amp=True):
    """Chạy model trên cả tập, gom dự đoán + ground-truth (tọa độ resized).

    Trả về (preds_all, gts_all, metas) với preds_all[i] = (boxes, scores,
    labels) numpy, gts_all[i] = (boxes, labels) numpy, metas[i] = dict
    orig_size/image_id/image_path nếu loader trả meta, ngược lại None.
    """
    model.eval()
    preds_all, gts_all, metas = [], [], []
    use_amp = bool(use_amp) and device.type == "cuda"
    for batch in loader:
        if len(batch) == 3:
            images, targets, batch_metas = batch
            metas.extend(list(batch_metas))
        else:
            images, targets = batch
            metas.extend([None] * len(images))
        images = [im.to(device) for im in images]
        with torch.amp.autocast(device.type, enabled=use_amp):
            outputs = model(images)
        for out, tgt in zip(outputs, targets):
            preds_all.append((out["boxes"].cpu().numpy(),
                              out["scores"].cpu().numpy(),
                              out["labels"].cpu().numpy()))
            gts_all.append((tgt["boxes"].numpy(), tgt["labels"].numpy()))
    return preds_all, gts_all, metas


def evaluate_map50(preds_all, gts_all, num_classes):
    """mAP@0.5 nhanh gọn, dùng trong vòng lặp train (early stopping)."""
    matches = _per_class_matches(preds_all, gts_all, num_classes, iou_thr=0.5)
    aps = [_ap_from_tp_fp(m["tp"], m["fp"], m["n_gt"]) for m in matches.values()]
    aps = [a for a in aps if not np.isnan(a)]
    return float(np.mean(aps)) if aps else 0.0


def evaluate_ap(preds_all, gts_all, num_classes, class_names):
    """AP kiểu COCO: mAP@0.5, AP75, mAP@0.5:0.95, AP từng class từng ngưỡng.

    Trả về dict gồm ap50_per_class, ap75_per_class, map50, ap75_mean,
    map50_95, và dữ liệu thô _matches50 (phục vụ vẽ PR + quét F1).
    """
    out = {}
    thresholds = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    per_thr = {}
    for thr in thresholds:
        mm = _per_class_matches(preds_all, gts_all, num_classes, iou_thr=thr)
        aps = {}
        for c, m in mm.items():
            aps[class_names[c - 1]] = _ap_from_tp_fp(m["tp"], m["fp"], m["n_gt"])
        per_thr[thr] = (mm, aps)
    ap50 = per_thr[0.5][1]
    ap75 = per_thr[0.75][1]
    valid50 = [v for v in ap50.values() if not np.isnan(v)]
    valid75 = [v for v in ap75.values() if not np.isnan(v)]
    out["ap50_per_class"] = ap50
    out["ap75_per_class"] = ap75
    out["map50"] = float(np.mean(valid50)) if valid50 else 0.0
    out["ap75_mean"] = float(np.mean(valid75)) if valid75 else 0.0
    per_thr_maps = []
    for thr in thresholds:
        vals = [v for v in per_thr[thr][1].values() if not np.isnan(v)]
        per_thr_maps.append(float(np.mean(vals)) if vals else 0.0)
    out["map50_95"] = float(np.mean(per_thr_maps))
    out["map_per_iou"] = {str(t): m for t, m in zip(thresholds, per_thr_maps)}
    out["_matches50"] = per_thr[0.5][0]
    return out


def smooth_curve(y, f=0.1):
    """Làm mượt đường cong bằng bộ lọc hộp (giống ultralytics.utils.metrics.smooth)."""
    y = np.asarray(y, dtype=float)
    if len(y) == 0:
        return y
    nf = round(len(y) * f * 2) // 2 + 1
    if nf <= 1:
        return y.copy()
    p = np.ones(nf // 2)
    yp = np.concatenate((p * y[0], y, p * y[-1]), 0)
    return np.convolve(yp, np.ones(nf) / nf, mode="valid")


def f1_curve_data(matches50, class_names, conf_grid=None):
    """Quét ngưỡng confidence, tính P/R/F1 từng class + macro ở mỗi ngưỡng.

    Dùng trực tiếp mảng (tp, fp, scores) đã ghép ở IoU=0.5 nên không cần
    ghép lại cho từng ngưỡng. Trả về dict với conf_grid, per_class
    {name: (P, R, F1)}, macro_f1.
    """
    if conf_grid is None:
        conf_grid = np.round(np.arange(0.0, 1.001, 0.01), 2)
    per_class = {}
    for c in range(1, len(class_names) + 1):
        m = matches50[c]
        scores, tp, fp = m["scores"], m["tp"], m["fp"]
        n_gt = m["n_gt"]
        ps, rs, f1s = [], [], []
        for t in conf_grid:
            keep = scores >= t
            n_tp = float(tp[keep].sum())
            n_fp = float(fp[keep].sum())
            prec = n_tp / (n_tp + n_fp) if (n_tp + n_fp) > 0 else 0.0
            rec = n_tp / n_gt if n_gt > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            ps.append(prec)
            rs.append(rec)
            f1s.append(f1)
        per_class[class_names[c - 1]] = {
            "precision": np.array(ps), "recall": np.array(rs),
            "f1": np.array(f1s)}
    macro_f1 = np.mean([v["f1"] for v in per_class.values()], axis=0) \
        if per_class else np.zeros(len(conf_grid))
    return {"conf_grid": np.asarray(conf_grid, dtype=float),
            "per_class": per_class, "macro_f1": macro_f1}


def propose_confidence(f1data, smooth_f=0.1):
    """Chọn confidence từ đường cong macro-F1 đã làm mượt (chỉ dùng val).

    Trả về (confidence, macro_f1_tại_điểm_chọn, đường cong đã mượt).
    """
    smoothed = smooth_curve(f1data["macro_f1"], f=smooth_f)
    best_idx = int(np.argmax(smoothed))
    return (float(f1data["conf_grid"][best_idx]),
            float(smoothed[best_idx]), smoothed)


# ----------------------------------------------------------------------
# Ghép dự đoán - GT ở ngưỡng cố định + ma trận nhầm lẫn + gallery
# ----------------------------------------------------------------------
def box_iou_xyxy(a, b):
    """IoU giữa 2 box xyxy (list/tuple 4 số)."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_gt_yolo(label_path, width, height, class_names):
    """Đọc label YOLO, đổi sang box xyxy theo pixel ảnh gốc (có clip).

    Trả về (gt_list, n_clipped). gt_list: [{"cls", "xyxy"}]. File label
    gốc không bị sửa — clip chỉ áp dụng trong bộ nhớ lúc đánh giá.
    """
    gt = []
    clipped = 0
    if not Path(label_path).is_file():
        return gt, clipped
    for raw in Path(label_path).read_text(
            encoding="utf-8-sig", errors="replace").splitlines():
        if not raw.strip():
            continue
        parts = raw.split()
        assert len(parts) == 5, label_path
        cls = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:])
        assert cls in class_names, f"class id lạ {cls} trong {label_path}"
        assert bw > 0 and bh > 0
        original = [(xc - bw / 2) * width, (yc - bh / 2) * height,
                    (xc + bw / 2) * width, (yc + bh / 2) * height]
        xyxy = [max(0.0, min(float(width), original[0])),
                max(0.0, min(float(height), original[1])),
                max(0.0, min(float(width), original[2])),
                max(0.0, min(float(height), original[3]))]
        if any(abs(a - b) > 1e-7 for a, b in zip(original, xyxy)):
            clipped += 1
        assert xyxy[2] > xyxy[0] and xyxy[3] > xyxy[1]
        gt.append({"cls": cls, "xyxy": xyxy})
    return gt, clipped


def match_same_class(gt, pred, match_iou=0.5):
    """Ghép một-một, cùng lớp, IoU >= ngưỡng, tham lam theo confidence giảm.

    gt: [{"cls", "xyxy"}]; pred: [{"cls", "conf", "xyxy"}] (tọa độ cùng hệ).
    Trả về (statuses, match_gt_idx, match_iou, unmatched_gt_idx).
    Sai lớp -> FP của lớp dự đoán + FN của lớp GT (do ghép chỉ cùng lớp).
    """
    matched_gt = set()
    statuses = ["FP"] * len(pred)
    match_gt = [None] * len(pred)
    match_ious = [0.0] * len(pred)
    order = sorted(range(len(pred)), key=lambda i: -pred[i]["conf"])
    for pi in order:
        best_gi, best_iou = None, match_iou
        for gi, g in enumerate(gt):
            if gi in matched_gt or g["cls"] != pred[pi]["cls"]:
                continue
            score = box_iou_xyxy(pred[pi]["xyxy"], g["xyxy"])
            if score >= best_iou:
                best_iou, best_gi = score, gi
        if best_gi is not None:
            matched_gt.add(best_gi)
            statuses[pi] = "TP"
            match_gt[pi] = best_gi
            match_ious[pi] = best_iou
    unmatched = [gi for gi in range(len(gt)) if gi not in matched_gt]
    return statuses, match_gt, match_ious, unmatched


def confusion_matrix_data(gt, pred, match_iou=0.5, num_classes=2):
    """Ma trận nhầm lẫn kiểu Ultralytics: hàng = GT, cột = dự đoán, thêm
    hàng/cột background. Ghép tham lam theo confidence, cho phép khác lớp:
    khác lớp -> ô ngoài đường chéo; không ghép được -> nền (FP/FN).

    Trả về ma trận (num_classes+1) x (num_classes+1), chỉ số cuối = background.
    """
    cm = np.zeros((num_classes + 1, num_classes + 1), dtype=int)
    matched_gt = set()
    order = sorted(range(len(pred)), key=lambda i: -pred[i]["conf"])
    for pi in order:
        best_gi, best_iou = None, match_iou
        for gi, g in enumerate(gt):
            if gi in matched_gt:
                continue
            score = box_iou_xyxy(pred[pi]["xyxy"], g["xyxy"])
            if score >= best_iou:
                best_iou, best_gi = score, gi
        if best_gi is not None:
            matched_gt.add(best_gi)
            cm[gt[best_gi]["cls"], pred[pi]["cls"]] += 1
        else:
            cm[num_classes, pred[pi]["cls"]] += 1  # FP với nền
    for gi, g in enumerate(gt):
        if gi not in matched_gt:
            cm[g["cls"], num_classes] += 1  # FN: bỏ sót
    return cm


def fixed_threshold_metrics(preds_all, gts_all, num_classes, class_names,
                            conf_thr, match_iou=0.5):
    """TP/FP/FN ở ngưỡng confidence cố định, theo ghép cùng lớp một-một.

    preds_all/gts_all theo tọa độ resized (cùng hệ). Trả về dict:
    per_class [{class_id, class_name, GT, TP, FP, FN, precision, recall, f1}],
    overall {TP, FP, FN, macro/micro P/R/F1}.
    """
    from collections import Counter
    counts = {c: Counter() for c in range(num_classes)}
    for (pb, ps, pl), (gb, gl) in zip(preds_all, gts_all):
        gt = [{"cls": int(l) - 1, "xyxy": [float(x) for x in b]}
              for b, l in zip(gb, gl)]
        pred = [{"cls": int(l) - 1, "conf": float(s), "xyxy": [float(x) for x in b]}
                for b, s, l in zip(pb, ps, pl) if s >= conf_thr]
        statuses, _, _, unmatched = match_same_class(gt, pred, match_iou)
        for g in gt:
            counts[g["cls"]]["GT"] += 1
        for p, st in zip(pred, statuses):
            counts[p["cls"]][st] += 1
        for gi in unmatched:
            counts[gt[gi]["cls"]]["FN"] += 1
    rows = []
    for c in range(num_classes):
        k = counts[c]
        tp, fp, fn = k["TP"], k["FP"], k["FN"]
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        rows.append({"class_id": c, "class_name": class_names[c],
                     "GT": k["GT"], "TP": tp, "FP": fp, "FN": fn,
                     "precision": p, "recall": r, "f1": f1})
    total_tp = sum(r["TP"] for r in rows)
    total_fp = sum(r["FP"] for r in rows)
    total_fn = sum(r["FN"] for r in rows)
    overall = {
        "TP": total_tp, "FP": total_fp, "FN": total_fn,
        "macro_precision": float(np.mean([r["precision"] for r in rows])) if rows else 0.0,
        "macro_recall": float(np.mean([r["recall"] for r in rows])) if rows else 0.0,
        "macro_f1": float(np.mean([r["f1"] for r in rows])) if rows else 0.0,
        "micro_precision": total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0,
        "micro_recall": total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0,
    }
    return {"per_class": rows, "overall": overall}


# ----------------------------------------------------------------------
# Vẽ biểu đồ + gallery ảnh lỗi
# ----------------------------------------------------------------------
def plot_pr_curve(matches50, class_names, ap50_per_class, out_path):
    """PR curve từng class ở IoU=0.5 (đặt tên pr_curve.png theo phân công)."""
    if not HAS_MPL:
        return None
    plt.figure(figsize=(7, 6))
    for c in range(1, len(class_names) + 1):
        m = matches50[c]
        if m["n_gt"] == 0:
            continue
        rec, prec = _pr_arrays(m["tp"], m["fp"], m["n_gt"])
        ap = ap50_per_class[class_names[c - 1]]
        plt.plot(rec, prec, label=f"{class_names[c - 1]} (AP={ap:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall curves @ IoU=0.5")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120)
    plt.close()
    return out_path


def plot_f1_conf_curve(f1data, out_path):
    """Đường cong F1 theo confidence (đặt tên f1_conf_curve.png)."""
    if not HAS_MPL:
        return None
    plt.figure(figsize=(7, 6))
    for name, d in f1data["per_class"].items():
        plt.plot(f1data["conf_grid"], d["f1"], label=name)
    plt.plot(f1data["conf_grid"], f1data["macro_f1"],
             label="macro-F1", linewidth=2, color="black")
    plt.xlabel("Confidence")
    plt.ylabel("F1")
    plt.title("F1-Confidence curves @ IoU=0.5")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120)
    plt.close()
    return out_path


def plot_confusion_matrix(cm, class_names, out_path):
    """Ma trận nhầm lẫn (hàng GT, cột dự đoán, có nền)."""
    if not HAS_MPL:
        return None
    labels = list(class_names) + ["background"]
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    ax.set_title("Confusion matrix")
    vmax = cm.max() if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > vmax / 2 else "black")
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120)
    plt.close()
    return out_path


def plot_training_curves(history, out_path):
    """3 biểu đồ: train loss, val mAP@0.5, LR theo epoch."""
    if not HAS_MPL or not history:
        return None
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot(ep, [h["loss"] for h in history], marker="o", ms=3)
    axes[0].set_title("Train loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(ep, [h["val_map50"] for h in history], marker="o", ms=3, color="green")
    axes[1].set_title("Validation mAP@0.5")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(True, alpha=0.3)
    axes[2].plot(ep, [h["lr"] for h in history], color="orange")
    axes[2].set_title("Learning rate")
    axes[2].set_xlabel("Epoch")
    axes[2].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    return out_path


_FONT = None


def _get_font():
    global _FONT
    if _FONT is None:
        _FONT = ImageFont.load_default()
    return _FONT


def draw_boxes_pil(canvas, boxes, offset_x, offset_y, is_gt, class_names):
    """Vẽ box lên canvas PIL. GT: chỉ tên lớp; pred: tên lớp + confidence."""
    draw = ImageDraw.Draw(canvas)
    font = _get_font()
    for item in boxes:
        x1, y1, x2, y2 = item["xyxy"]
        x1 += offset_x
        x2 += offset_x
        y1 += offset_y
        y2 += offset_y
        color = GT_COLORS.get(item["cls"], "#16a34a")
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        label = class_names[item["cls"]]
        if not is_gt:
            label += f" {item['conf']:.2f}"
        text_y = max(offset_y, y1 - 15)
        draw.text((x1 + 2, text_y), label, fill=color, font=font,
                  stroke_width=1, stroke_fill="white")


def save_error_gallery(image_path, gt, pred, counts, conf, nms_iou,
                       match_iou, output_path, class_names):
    """Ảnh lỗi ghép đôi: trái Ground Truth, phải Prediction (có class + conf).

    Header ghi số GT, TP/FP/FN kèm ngưỡng đánh giá — đúng mẫu của phân công.
    Chỉ lưu ảnh có FP hoặc FN (cell gọi hàm này tự quyết).
    """
    with Image.open(image_path) as im:
        img = im.convert("RGB")
    w, h = img.size
    header = 55
    canvas = Image.new("RGB", (2 * w, h + header), "white")
    canvas.paste(img, (0, header))
    canvas.paste(img, (w, header))
    draw = ImageDraw.Draw(canvas)
    font = _get_font()
    draw.text((8, 5), f"GROUND TRUTH | GT={len(gt)}", fill="black", font=font)
    draw.text((w + 8, 5),
              f"PREDICTION | TP={counts['TP']} FP={counts['FP']} FN={counts['FN']}",
              fill="black", font=font)
    draw.text((8, 27),
              f"Conf={conf:.4f} | NMS={nms_iou:.2f} | Match IoU={match_iou:.2f}",
              fill="black", font=font)
    draw_boxes_pil(canvas, gt, 0, header, True, class_names)
    draw_boxes_pil(canvas, pred, w, header, False, class_names)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=90)


def to_orig_coords(boxes_resized, orig_w, orig_h, imgsz):
    """Đổi box từ tọa độ ảnh resized (imgsz x imgsz) sang pixel ảnh gốc."""
    if len(boxes_resized) == 0:
        return np.zeros((0, 4), dtype=float)
    b = np.asarray(boxes_resized, dtype=float).copy()
    b[:, [0, 2]] *= orig_w / imgsz
    b[:, [1, 3]] *= orig_h / imgsz
    return b


# ----------------------------------------------------------------------
# Benchmark tốc độ batch=1 (3 chế độ như form YOLO)
# ----------------------------------------------------------------------
def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def _summarize_latency(values_ms):
    arr = np.asarray(values_ms, dtype=float)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": mean_ms,
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "fps_serial_batch1": 1000.0 / mean_ms if mean_ms > 0 else None,
        "n": int(len(arr)),
    }


@torch.no_grad()
def benchmark_model(model, device, imgsz, image_paths, warmup=10,
                    measured=64, file_iterations=32, use_amp=True):
    """Đo latency batch=1 trên 1 GPU: (1) forward thuần trên GPU,
    (2) pipeline đầy đủ với ảnh trong RAM, (3) pipeline đầy đủ đọc từ file.

    Trả về (stats_dict, samples_list). Mỗi sample: {mode, index, path,
    latency_ms}. Dùng CUDA events khi có GPU để đo chính xác.
    """
    model.eval()
    use_amp = bool(use_amp) and device.type == "cuda"
    paths = [Path(p) for p in image_paths]
    if not paths:
        raise ValueError("benchmark_model: không có ảnh mẫu.")

    def run_forward(img_t):
        with torch.amp.autocast(device.type, enabled=use_amp):
            return model([img_t.to(device)])

    def time_call(fn):
        if device.type == "cuda":
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            _sync(device)
            s.record()
            fn()
            e.record()
            _sync(device)
            return s.elapsed_time(e)
        t0 = time.perf_counter()
        fn()
        return (time.perf_counter() - t0) * 1000.0

    # Chuẩn bị tensor mẫu cho chế độ GPU-forward
    dummy = torch.rand(1, 3, imgsz, imgsz)
    for _ in range(warmup):
        run_forward(dummy[0])

    samples = []

    def record(mode, index, path, latency_ms):
        samples.append({"mode": mode, "index": index, "path": str(path),
                        "latency_ms": float(latency_ms)})

    # (1) GPU forward thuần
    pure = []
    for i in range(measured):
        lat = time_call(lambda: run_forward(dummy[0]))
        pure.append(lat)
        record("gpu_forward", i, paths[i % len(paths)], lat)

    # (2) Pipeline đầy đủ, ảnh đã nạp sẵn trong RAM (PIL -> tensor)
    ram_images = []
    for p in paths:
        with Image.open(p) as im:
            ram_images.append(im.convert("RGB").copy())
    # ToTensor tra ve [C, H, W] (KHONG phai batch) nen KHONG lay [0]:
    # [0] se cat chi con 1 kenh -> [H, W] 2D, model bao loi (bug 2026-11-04).
    to_tensor = T.Compose([T.Resize((imgsz, imgsz)),
                           T.ToTensor()])
    for i in range(warmup):
        run_forward(to_tensor(ram_images[i % len(ram_images)]))
    memory = []
    for i in range(measured):
        img = ram_images[i % len(ram_images)]

        def _run(img=img):
            run_forward(to_tensor(img))

        lat = time_call(_run)
        memory.append(lat)
        record("ram_pipeline", i, paths[i % len(paths)], lat)

    # (3) Pipeline đầy đủ, đọc file từ đĩa mỗi lần
    file_lat = []
    for i in range(file_iterations):
        p = paths[i % len(paths)]

        def _run(p=p):
            with Image.open(p) as im:
                run_forward(to_tensor(im.convert("RGB")))

        lat = time_call(_run)
        file_lat.append(lat)
        record("file_pipeline", i, p, lat)

    stats = {
        "gpu_forward": _summarize_latency(pure),
        "ram_pipeline": _summarize_latency(memory),
        "file_pipeline": _summarize_latency(file_lat),
    }
    return stats, samples


# ----------------------------------------------------------------------
# Điều phối đánh giá cấp cao (cell notebook gọi các hàm này)
# ----------------------------------------------------------------------
def write_ap_eval_outputs(eval_dir, model_name, dataset_code, split,
                          image_count, checkpoint, imgsz, ap, f1data,
                          proposed_conf, preds_all, gts_all, class_names,
                          software, batch_size, nms_iou, ap_confidence):
    """Ghi toàn bộ output của 1 lượt đánh giá AP (val/test) vào eval_dir.

    Ghi: metrics.json, metrics_per_class.csv, pr_curve.png,
    f1_conf_curve.png, confusion_matrix.png (ở ngưỡng đề xuất/khóa).
    Trả về dict tóm tắt (đã gồm per-class P/R/F1 ở ngưỡng đó).
    """
    from collections import Counter
    eval_dir = Path(eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)

    fixed = fixed_threshold_metrics(preds_all, gts_all, len(class_names),
                                    class_names, proposed_conf, 0.5)
    per_class_rows = []
    for row in fixed["per_class"]:
        name = row["class_name"]
        per_class_rows.append({
            "Class": name,
            "AP50": ap["ap50_per_class"][name],
            "AP75": ap["ap75_per_class"][name],
            "precision": row["precision"],
            "recall": row["recall"],
            "f1": row["f1"],
            "GT": row["GT"], "TP": row["TP"],
            "FP": row["FP"], "FN": row["FN"],
        })
    import pandas as pd
    per_class_df = pd.DataFrame(per_class_rows, columns=[
        "Class", "AP50", "AP75", "precision", "recall", "f1",
        "GT", "TP", "FP", "FN"])
    per_class_file = eval_dir / "metrics_per_class.csv"
    per_class_df.to_csv(per_class_file, index=False)

    plot_pr_curve(ap["_matches50"], class_names, ap["ap50_per_class"],
                  eval_dir / "pr_curve.png")
    plot_f1_conf_curve(f1data, eval_dir / "f1_conf_curve.png")

    # Confusion matrix ở ngưỡng đề xuất/khóa (ghép cho phép khác lớp).
    cm = np.zeros((len(class_names) + 1, len(class_names) + 1), dtype=int)
    for (pb, ps, pl), (gb, gl) in zip(preds_all, gts_all):
        gt = [{"cls": int(l) - 1, "xyxy": [float(x) for x in b]}
              for b, l in zip(gb, gl)]
        pred = [{"cls": int(l) - 1, "conf": float(s),
                 "xyxy": [float(x) for x in b]}
                for b, s, l in zip(pb, ps, pl) if s >= proposed_conf]
        cm += confusion_matrix_data(gt, pred, 0.5, len(class_names))
    plot_confusion_matrix(cm, class_names, eval_dir / "confusion_matrix.png")

    metrics_report = {
        "model": model_name,
        "dataset": dataset_code,
        "split": split,
        "image_count": int(image_count),
        "checkpoint": str(checkpoint),
        "input_size": int(imgsz),
        "torch_version": software.get("torch"),
        "torchvision_version": software.get("torchvision"),
        "evaluation": {
            "confidence_for_AP": float(ap_confidence),
            "nms_iou": float(nms_iou),
            "precision": "fp16",
            "batch_size": int(batch_size),
            "gpu": "Tesla T4",
        },
        "metrics": {
            "precision": fixed["overall"]["micro_precision"],
            "recall": fixed["overall"]["micro_recall"],
            "macro_precision": fixed["overall"]["macro_precision"],
            "macro_recall": fixed["overall"]["macro_recall"],
            "macro_f1": fixed["overall"]["macro_f1"],
            "map50": ap["map50"],
            "ap75_mean": ap["ap75_mean"],
            "map50_95": ap["map50_95"],
        },
        "per_class_ap50": ap["ap50_per_class"],
        "per_class_ap75": ap["ap75_per_class"],
        "note": ("P/R/F1 là chỉ số ở ngưỡng confidence đề xuất/khóa "
                 "(không phải curve statistics). AP/mAP tính ở "
                 "confidence_for_AP."),
    }
    metrics_file = eval_dir / "metrics.json"
    metrics_file.write_text(json.dumps(metrics_report, indent=2,
                                       ensure_ascii=False), encoding="utf-8")
    return {"metrics_file": metrics_file, "per_class_file": per_class_file,
            "fixed": fixed, "confusion_matrix": cm.tolist()}


def run_fixed_threshold_eval(model, data_root, split, imgsz, conf, nms_iou,
                             match_iou, class_names, eval_dir, device,
                             batch_size=8):
    """Lượt đánh giá ngưỡng cố định cho 1 split: predictions.csv,
    fixed_threshold_metrics.json, metrics_per_class_fixed.csv,
    errors/index.csv + errors/gallery/*.jpg, iou_diagnostics.json.

    Model phải được đặt score_thresh=conf / nms_thresh=nms_iou trước khi gọi.
    Box trong predictions.csv theo pixel ảnh GỐC; ghép TP/FP/FN theo tọa độ
    resized (IoU bất biến qua scale).
    """
    from collections import Counter
    import pandas as pd
    eval_dir = Path(eval_dir)
    error_dir = eval_dir / "errors"
    gallery_dir = error_dir / "gallery"
    gallery_dir.mkdir(parents=True, exist_ok=True)

    ds = MaskCheckDataset(data_root, split, imgsz, augment=False,
                          return_meta=True)
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=2, pin_memory=True,
                        collate_fn=collate_eval_fn)
    preds_all, gts_all, metas = collect_predictions(model, loader, device)

    pred_c = {i: Counter() for i in range(len(class_names))}
    prediction_rows, error_rows = [], []
    matched_tp_ious = []
    total_clipped = 0
    seen_ids = set()

    for (pb, ps, pl), (gb, gl), meta in zip(preds_all, gts_all, metas):
        image_id = meta["image_id"]
        assert image_id not in seen_ids, f"Trùng image_id: {image_id}"
        seen_ids.add(image_id)
        orig_w, orig_h = meta["orig_size"]
        image_path = Path(meta["image_path"])

        # Ghép ở tọa độ resized.
        gt_resized = [{"cls": int(l) - 1, "xyxy": [float(x) for x in b]}
                      for b, l in zip(gb, gl)]
        pred_resized = [{"cls": int(l) - 1, "conf": float(s),
                         "xyxy": [float(x) for x in b]}
                        for b, s, l in zip(pb, ps, pl)]
        statuses, matched, match_ious, unmatched = match_same_class(
            gt_resized, pred_resized, match_iou)

        # Box dự đoán đổi sang pixel ảnh gốc để ghi CSV + vẽ gallery.
        pred_orig = to_orig_coords(pb, orig_w, orig_h, imgsz)

        image_counts = Counter()
        for g in gt_resized:
            pred_c[g["cls"]]["GT"] += 1
        for i, p in enumerate(pred_resized):
            status = statuses[i]
            pred_c[p["cls"]][status] += 1
            image_counts[status] += 1
            x1, y1, x2, y2 = (float(v) for v in pred_orig[i])
            prediction_rows.append({
                "image_id": image_id,
                "class_id": p["cls"],
                "class_name": class_names[p["cls"]],
                "confidence": p["conf"],
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "image_width": orig_w, "image_height": orig_h,
                "match_status": status,
                "matched_gt_index": matched[i],
                "matched_iou": match_ious[i],
            })
            if status == "TP":
                matched_tp_ious.append(match_ious[i])
        for gi in unmatched:
            pred_c[gt_resized[gi]["cls"]]["FN"] += 1
            image_counts["FN"] += 1

        if image_counts["FP"] or image_counts["FN"]:
            # Gallery: GT đọc từ file label (pixel gốc) + pred (pixel gốc).
            label_path = (Path(data_root) / "labels" / split /
                          (image_id + ".txt"))
            gt_orig, clipped = load_gt_yolo(
                label_path, orig_w, orig_h,
                {i: n for i, n in enumerate(class_names)})
            total_clipped += clipped
            pred_gallery = [{"cls": int(l) - 1, "conf": float(s),
                             "xyxy": [float(v) for v in b]}
                            for b, s, l in zip(pred_orig, ps, pl)]
            gallery_name = f"{image_id}__gt_pred.jpg"
            gallery_path = gallery_dir / gallery_name
            save_error_gallery(image_path, gt_orig, pred_gallery,
                               image_counts, conf, nms_iou, match_iou,
                               gallery_path, class_names)
            error_rows.append({
                "image_id": image_id,
                "gt": len(gt_orig),
                "tp": image_counts["TP"],
                "fp": image_counts["FP"],
                "fn": image_counts["FN"],
                "error_type": ("FP+FN" if image_counts["FP"] and image_counts["FN"]
                               else "FP" if image_counts["FP"] else "FN"),
                "gallery_path": str(gallery_path),
            })

    fixed = fixed_threshold_metrics(preds_all, gts_all, len(class_names),
                                    class_names, conf, match_iou)
    fixed_class_df = pd.DataFrame(fixed["per_class"])
    fixed_class_df.to_csv(eval_dir / "metrics_per_class_fixed.csv", index=False)

    pred_columns = ["image_id", "class_id", "class_name", "confidence",
                    "x1", "y1", "x2", "y2", "image_width", "image_height",
                    "match_status", "matched_gt_index", "matched_iou"]
    pd.DataFrame(prediction_rows, columns=pred_columns).to_csv(
        eval_dir / "predictions.csv", index=False)
    pd.DataFrame(error_rows, columns=["image_id", "gt", "tp", "fp", "fn",
                                      "error_type", "gallery_path"]).to_csv(
        error_dir / "index.csv", index=False)

    fixed_report = {
        "dataset": None,  # cell gọi hàm điền thêm
        "split": split,
        "image_count": len(seen_ids),
        "thresholds": {"confidence": conf, "nms_iou": nms_iou,
                       "match_iou": match_iou},
        "overall": fixed["overall"],
        "per_class": fixed["per_class"],
        "images_with_errors": len(error_rows),
        "gt_boxes_clipped_for_evaluation": total_clipped,
    }
    (eval_dir / "fixed_threshold_metrics.json").write_text(
        json.dumps(fixed_report, indent=2, ensure_ascii=False),
        encoding="utf-8")

    tp_ious = np.asarray(matched_tp_ious, dtype=float)
    iou_report = {
        "split": split,
        "matched_tp_count": int(len(tp_ious)),
        "matched_tp_iou_ge_075": int((tp_ious >= 0.75).sum()) if len(tp_ious) else 0,
        "mean_tp_iou": float(tp_ious.mean()) if len(tp_ious) else 0.0,
        "median_tp_iou": float(np.median(tp_ious)) if len(tp_ious) else 0.0,
    }
    (eval_dir / "iou_diagnostics.json").write_text(
        json.dumps(iou_report, indent=2, ensure_ascii=False),
        encoding="utf-8")
    return {"n_images": len(seen_ids), "fixed": fixed,
            "n_error_images": len(error_rows),
            "iou_report": iou_report,
            "n_clipped": total_clipped}
