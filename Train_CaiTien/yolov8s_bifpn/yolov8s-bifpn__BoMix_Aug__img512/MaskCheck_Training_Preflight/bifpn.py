
"""BiFPN neck cho YOLOv8s (ultralytics 8.4.204) - kieu EfficientDet.

Dinh nghia trong file Word (Bang 3.3): "Thay co che hop nhat PAN-FPN
bang BiFPN co trong so hoc duoc tai cac muc P3-P5; giu backbone va ba
dau phat hien". Cu the:
- Giu nguyen backbone YOLOv8s (layer 0-9: Conv/C2f/SPPF).
- Thay neck PAN-FPN bang 1 lan lap BiFPN 3 muc (P3, P4, P5):
    top-down:  P4_td = Fuse(P4, up(P5)); P3_out = Fuse(P3, up(P4_td))
    bottom-up: P4_out = Fuse(P4, P4_td, down(P3_out)); P5_out = Fuse(P5, down(P4_out))
  Moi Fuse la tong co trong so hoc duoc (fast normalized fusion cua
  EfficientDet: ReLU(w) / (sum(w) + eps)) + conv tach theo chieu sau
  (depthwise-separable 3x3: DWConv 3x3 + Conv 1x1).
- Dau ra: [P3_out, P4_out, P5_out] cung chieu rong (256 kenh o scale s),
  dua vao Detect goc (ba dau phat hien, khong doi).

Vi sao can patch parse_model: ultralytics chi ho tro module nhan nhieu
dau vao qua cac nhanh rieng (Concat, Detect, CBFuse...). BiFPN nhan
danh sach [P3, P4, P5] (f=[4, 6, 9]) nen parse_model goc se gay o
`c2 = ch[f]` (f la list). install_parse_patch() chen them 1 nhanh
`elif m is BiFPN` vao ban sao cua ham parse_model cua dung phien ban
ultralytics dang cai (kiem tra bang assert, sai phien ban se bao loi
chu khong chay sai lang) va cai ban da patch vao ultralytics.nn.tasks.
Chi chay voi ultralytics==8.4.204 (khop pin trong 1-cell).
"""

import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv, DWConv

BIFPN_BUILD = "2026-11-11-bifpn-v1"


class _SepConv(nn.Module):
    """Conv tach theo chieu sau 3x3 (EfficientDet): DW 3x3 + PW 1x1."""

    def __init__(self, c):
        super().__init__()
        self.dw = DWConv(c, c, 3)
        self.pw = Conv(c, c, 1)

    def forward(self, x):
        return self.pw(self.dw(x))


class BiFPN(nn.Module):
    """BiFPN 3 muc (P3-P5), 1 lan lap.

    Args:
        c1 (list[int]): so kenh dau vao [P3, P4, P5]
            (o scale s: [128, 256, 512]).
        c2 (int): chieu rong thong nhat cua cac muc ra
            (o scale s: 256).
    forward(xs): nhan list [P3, P4, P5], tra list
        [P3_out, P4_out, P5_out] (moi muc c2 kenh).
    """

    def __init__(self, c1, c2):
        super().__init__()
        if len(c1) != 3:
            raise ValueError(f"BiFPN can 3 muc vao, nhan {len(c1)}: {c1}")
        self.c2 = c2
        # Dua 3 muc ve cung chieu rong bang Conv 1x1.
        self.unify = nn.ModuleList([Conv(c, c2, 1) for c in c1])
        # Trong so hoc duoc cho moi phep hop nhat (khoi tao 1.0).
        self.w_p4_td = nn.Parameter(torch.ones(2))
        self.w_p3 = nn.Parameter(torch.ones(2))
        self.w_p4 = nn.Parameter(torch.ones(3))
        self.w_p5 = nn.Parameter(torch.ones(2))
        self.conv_p4_td = _SepConv(c2)
        self.conv_p3 = _SepConv(c2)
        self.conv_p4 = _SepConv(c2)
        self.conv_p5 = _SepConv(c2)
        self.eps = 1e-4

    def _fuse(self, w, *xs):
        """Tong co trong so kieu EfficientDet (fast normalized fusion)."""
        w = F.relu(w)
        return sum(wi * xi for wi, xi in zip(w, xs)) / (w.sum() + self.eps)

    def _resize(self, x, ref):
        if x.shape[-2:] == ref.shape[-2:]:
            return x
        return F.interpolate(x, size=ref.shape[-2:], mode="nearest")

    def forward(self, xs):
        p3, p4, p5 = (u(x) for u, x in zip(self.unify, xs))
        # Top-down.
        p4_td = self.conv_p4_td(
            self._fuse(self.w_p4_td, p4, self._resize(p5, p4))
        )
        p3_out = self.conv_p3(
            self._fuse(self.w_p3, p3, self._resize(p4_td, p3))
        )
        # Bottom-up.
        p4_out = self.conv_p4(
            self._fuse(self.w_p4, p4, p4_td, self._resize(p3_out, p4))
        )
        p5_out = self.conv_p5(
            self._fuse(self.w_p5, p5, self._resize(p4_out, p5))
        )
        return [p3_out, p4_out, p5_out]


def install_parse_patch():
    """Chen nhanh BiFPN vao parse_model cua ultralytics dang cai.

    Cach lam: lay source cua parse_model goc, chen 1 nhanh `elif`
    truoc `else: c2 = ch[f]` roi exec trong namespace la ban sao cua
    ultralytics.nn.tasks.__dict__ (co them BiFPN). Neu source goc
    khong con dung anchor (doi phien ban ultralytics) thi assert
    that bai chu khong patch sai. Goi nhieu lan an toan: chi patch
    lai khi class BiFPN thay doi (vd import lai sau khi sua file).
    """
    import ultralytics.nn.tasks as tasks

    if getattr(tasks, "_BIFPN_PATCHED", None) is BiFPN:
        return
    orig = getattr(tasks, "_BIFPN_ORIG_SRC", None)
    if orig is None:
        orig = inspect.getsource(tasks.parse_model)
        tasks._BIFPN_ORIG_SRC = orig
    anchor = "        else:\n            c2 = ch[f]\n"
    assert orig.count(anchor) == 1, (
        "Khong tim thay anchor trong parse_model - "
        "ultralytics doi phien ban, dung patch thu cong."
    )
    branch = (
        "        elif m is BiFPN:\n"
        "            c1 = [ch[x] for x in f]\n"
        "            c2 = make_divisible(min(args[0], max_channels) * width, 8)\n"
        "            args = [c1, c2, *args[1:]]\n"
    )
    patched = orig.replace(anchor, branch + anchor)
    ns = dict(tasks.__dict__)
    ns["BiFPN"] = BiFPN
    exec(compile(patched, "bifpn_parse_model", "exec"), ns)
    tasks.parse_model = ns["parse_model"]
    tasks.BiFPN = BiFPN
    tasks._BIFPN_PATCHED = BiFPN
