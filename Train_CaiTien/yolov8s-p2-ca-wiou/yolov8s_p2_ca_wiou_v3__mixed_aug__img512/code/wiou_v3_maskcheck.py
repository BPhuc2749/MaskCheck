"""WIoU v3 regression for MaskCheck YOLOv8s-P2-CA.

Based on the WIoU v3 BboxLoss replacement implemented in the team's
CA+WIoU and P2+WIoU notebooks in Google Drive. Ultralytics 8.4.204 only.
Non-monotonic dynamic focusing: beta / (delta * alpha**(beta-delta)),
with alpha=1.7, delta=2.7, EMA=0.01. YOLOv8 BCE and DFL stay unchanged.

Install in every process/rank before model criterion is created.
"""
import inspect
import torch
from ultralytics.utils import loss as _loss

WIOU_EMA_MOMENTUM = 0.01
WIOU_ALPHA = 1.7
WIOU_DELTA = 2.7
WIOU_ID = "maskcheck_wiou_v3_ema001_a17_d27"


def install_wiou_v3():
    BboxLoss = _loss.BboxLoss
    if getattr(BboxLoss.forward, "_maskcheck_wiou_v3", False):
        return WIOU_ID

    previous_init = BboxLoss.__init__
    previous_forward = BboxLoss.forward
    if getattr(previous_forward, "_maskcheck_other_loss_patch", False):
        raise RuntimeError("Unexpected prior box-loss patch")
    signature = inspect.signature(previous_forward)
    required = ["pred_dist", "pred_bboxes", "anchor_points", "target_bboxes",
                "target_scores", "target_scores_sum", "fg_mask", "imgsz", "stride"]
    if any(k not in signature.parameters for k in required):
        raise RuntimeError("Ultralytics BboxLoss.forward signature incompatible with WIoU v3")

    def wiou_init(self, *args, **kwargs):
        previous_init(self, *args, **kwargs)
        self.register_buffer("wiou_iou_mean", torch.tensor(1.0, dtype=torch.float32))

    def wiou_forward(self, pred_dist, pred_bboxes, anchor_points,
                     target_bboxes, target_scores, target_scores_sum,
                     fg_mask, imgsz, stride):
        # Preserve gradient paths in empty-positive batches.
        if not fg_mask.any():
            zero = pred_bboxes.sum() * 0.0 + pred_dist.sum() * 0.0
            return zero, zero

        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1).float()
        pred = pred_bboxes[fg_mask].float()
        target = target_bboxes[fg_mask].float()

        lt = torch.maximum(pred[:, :2], target[:, :2])
        rb = torch.minimum(pred[:, 2:], target[:, 2:])
        inter = torch.clamp(rb - lt, min=0).prod(-1)
        pwh = torch.clamp(pred[:, 2:] - pred[:, :2], min=0)
        twh = torch.clamp(target[:, 2:] - target[:, :2], min=0)
        union = pwh.prod(-1) + twh.prod(-1) - inter
        iou = (inter / (union + 1e-7)).clamp(0, 1)
        iou_loss = 1.0 - iou

        enclosing_lt = torch.minimum(pred[:, :2], target[:, :2])
        enclosing_rb = torch.maximum(pred[:, 2:], target[:, 2:])
        enclosing_wh = torch.clamp(enclosing_rb - enclosing_lt, min=1e-7)
        enclosing_diag2 = enclosing_wh.square().sum(-1).detach().clamp_min(1e-7)
        pc = (pred[:, :2] + pred[:, 2:]) * 0.5
        tc = (target[:, :2] + target[:, 2:]) * 0.5
        distance_attention = torch.exp((pc - tc).square().sum(-1) / enclosing_diag2)

        # EMA state is rank-local, matches the previous WIoU experiments.
        if self.wiou_iou_mean.device != iou_loss.device:
            raise RuntimeError("WIoU EMA buffer must reside on the model device")
        if torch.is_grad_enabled():
            with torch.no_grad():
                self.wiou_iou_mean.mul_(1 - WIOU_EMA_MOMENTUM).add_(
                    WIOU_EMA_MOMENTUM * iou_loss.detach().mean())
        beta = iou_loss.detach() / self.wiou_iou_mean.detach().clamp_min(1e-7)
        alpha = torch.as_tensor(WIOU_ALPHA, device=beta.device, dtype=beta.dtype)
        focusing = beta / (WIOU_DELTA * torch.pow(alpha, beta - WIOU_DELTA))
        wiou_v3 = focusing * distance_attention * iou_loss
        denominator = torch.as_tensor(target_scores_sum, device=pred.device,
                                      dtype=torch.float32).clamp_min(1.0)
        loss_box = (wiou_v3.unsqueeze(-1) * weight).sum() / denominator

        if self.dfl_loss:
            from ultralytics.utils.tal import bbox2dist
            target_ltrb = bbox2dist(anchor_points, target_bboxes,
                                    self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(
                pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max),
                target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / denominator
        else:
            loss_dfl = pred_dist.sum() * 0.0

        return loss_box, loss_dfl

    wiou_forward._maskcheck_wiou_v3 = True
    BboxLoss.__init__ = wiou_init
    BboxLoss.forward = wiou_forward
    print("MASKCHECK_WIOU_V3_ACTIVE | EMA=0.01 alpha=1.7 delta=2.7 | BCE+DFL unchanged", flush=True)
    return WIOU_ID


def verify_wiou_v3():
    return bool(getattr(_loss.BboxLoss.forward, "_maskcheck_wiou_v3", False))
