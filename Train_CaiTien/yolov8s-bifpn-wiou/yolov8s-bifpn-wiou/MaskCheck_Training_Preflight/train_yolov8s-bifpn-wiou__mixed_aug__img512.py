
import json, sys
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils import metrics as M
from ultralytics.utils.torch_utils import init_seeds

import bifpn
bifpn.install_parse_patch()

import ultralytics.utils.loss as _yolo_loss

_ORIGINAL_BBOX_INIT = _yolo_loss.BboxLoss.__init__

def _wiou_bbox_init(self, reg_max=16):
    _ORIGINAL_BBOX_INIT(self, reg_max)
    self.register_buffer('wiou_iou_mean', torch.tensor(1.0, dtype=torch.float32))

def _wiou_bbox_forward(self, pred_dist, pred_bboxes, anchor_points,
                       target_bboxes, target_scores, target_scores_sum, fg_mask, imgsz, stride):
    # Ultralytics 8.4.204 passes imgsz and stride after fg_mask.
    if not fg_mask.any():
        zero = pred_bboxes.sum() * 0.0 + pred_dist.sum() * 0.0
        return zero, zero
    # WIoU v1 geometry plus v3 dynamic non-monotonic focusing; work in FP32 for stability.
    weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1).float()
    pred = pred_bboxes[fg_mask].float()
    target = target_bboxes[fg_mask].float()
    lt = torch.maximum(pred[:, :2], target[:, :2])
    rb = torch.minimum(pred[:, 2:], target[:, 2:])
    inter = torch.clamp(rb-lt, min=0).prod(-1)
    pred_wh = torch.clamp(pred[:, 2:]-pred[:, :2], min=0)
    target_wh = torch.clamp(target[:, 2:]-target[:, :2], min=0)
    union = pred_wh.prod(-1)+target_wh.prod(-1)-inter
    iou = inter/(union+1e-7)
    iou_loss = 1.0-iou

    # WIoU v1: exponential penalty for center distance within the smallest enclosing box.
    enclosing_lt = torch.minimum(pred[:, :2], target[:, :2])
    enclosing_rb = torch.maximum(pred[:, 2:], target[:, 2:])
    enclosing_wh = torch.clamp(enclosing_rb-enclosing_lt, min=1e-7)
    enclosing_diag2 = enclosing_wh.square().sum(-1).detach().clamp_min(1e-7)
    pred_center=(pred[:, :2]+pred[:, 2:])*0.5
    target_center=(target[:, :2]+target[:, 2:])*0.5
    center_dist2=(pred_center-target_center).square().sum(-1)
    distance_attention=torch.exp(center_dist2/enclosing_diag2)

    # Wise-IoU reference hyperparameters: EMA momentum .01, alpha 1.7, delta 2.7.
    mean=self.wiou_iou_mean.to(device=iou.device,dtype=torch.float32)
    with torch.no_grad():
        mean.mul_(0.99).add_(0.01*iou_loss.detach().mean())
    beta=iou_loss.detach() / mean.detach().clamp_min(1e-7)
    focusing=beta/(2.7*torch.pow(torch.tensor(1.7,device=beta.device),beta-2.7))
    wiou_v3=focusing*distance_attention*iou_loss
    loss_box=(wiou_v3.unsqueeze(-1)*weight).sum()/target_scores_sum.float().clamp_min(1.0)

    # Giữ nguyên Distribution Focal Loss của YOLOv8.
    if self.dfl_loss:
        from ultralytics.utils.tal import bbox2dist
        target_ltrb=bbox2dist(anchor_points,target_bboxes,self.dfl_loss.reg_max-1)
        loss_dfl=self.dfl_loss(pred_dist[fg_mask].view(-1,self.dfl_loss.reg_max),target_ltrb[fg_mask])*weight
        loss_dfl=loss_dfl.sum()/target_scores_sum.float().clamp_min(1.0)
    else:
        loss_dfl=torch.tensor(0.0,device=pred_dist.device)
    return loss_box,loss_dfl

_yolo_loss.BboxLoss.__init__ = _wiou_bbox_init
_yolo_loss.BboxLoss.forward = _wiou_bbox_forward

print("BOX_LOSS: WIoU v3; BCE and DFL retained", flush=True)

C = json.load(open(sys.argv[1])); STAGE = int(sys.argv[2]); S = C[f"stage{STAGE}"]

# Ultralytics mặc định chọn best theo mAP50-95 -> đổi thành mAP@0.5 (best.pt + early stopping)
def fitness_map50(self):
    return float(np.nan_to_num(np.array(self.mean_results()))[2])
M.Metric.fitness = fitness_map50
print(f"FITNESS_PATCH: stage {STAGE} - best.pt + early stopping theo mAP@0.5", flush=True)

def load_pretrained_backbone(model, weights_path):
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    pretrained = checkpoint.get("ema") or checkpoint["model"]
    source_state = pretrained.float().state_dict()
    backbone_prefixes = tuple(f"model.{i}." for i in range(10))
    backbone_state = {
        key: value
        for key, value in model.model.state_dict().items()
        if key.startswith(backbone_prefixes)
    }
    for key, value in backbone_state.items():
        if key not in source_state or source_state[key].shape != value.shape:
            raise RuntimeError(f"COCO backbone is incompatible at {key}")
    assert backbone_state, "No YOLOv8s backbone tensors found"
    model.model.load_state_dict({key: source_state[key] for key in backbone_state}, strict=False)
    return len(backbone_state)


if STAGE == 1:
    init_seeds(C["seed"], deterministic=True)
    model = YOLO(C["model_yaml"])
    assert isinstance(model.model.model[10], bifpn.BiFPN)
    assert model.model.stride.tolist() == [8, 16, 32]
    n_loaded = load_pretrained_backbone(model, C["weights"])
    # Ultralytics uses model.model to initialize the trainer when model.ckpt is set.
    model.ckpt = {"model": model.model, "epoch": -1}
    model.ckpt_path = C["weights"]
    print(f"PRETRAINED_MAP: stage 1 loaded {n_loaded} COCO backbone tensors", flush=True)
else:
    model = YOLO(C["stage1_best"])
    assert isinstance(model.model.model[10], bifpn.BiFPN)

# WIoU v3 được dùng trong cả hai giai đoạn, mỗi giai đoạn tạo optimizer riêng.
model.train(
    data=C["data_yaml"], epochs=S["epochs"], freeze=S["freeze"], lr0=S["lr0"], resume=False,
    imgsz=C["img_size"], batch=C["batch_size"], nbs=C["nbs"],
    optimizer=C["optimizer"], lrf=C["lrf"], momentum=C["momentum"],
    weight_decay=C["weight_decay"], cos_lr=True, warmup_epochs=C["warmup_epochs"],
    warmup_momentum=C["warmup_momentum"], patience=S["patience"],
    close_mosaic=C["close_mosaic"], multi_scale=C["multi_scale"],
    seed=C["seed"], deterministic=True, amp=True, workers=C["workers"], device=C["device"],
    project=C["train_dir"], name=f"stage{STAGE}", exist_ok=True,
    pretrained=True, save=True, save_period=-1, plots=True, val=True, cache=False,
)
