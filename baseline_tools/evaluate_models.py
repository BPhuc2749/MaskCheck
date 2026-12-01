r"""Evaluate the ten MIX checkpoints on local GPU with one metric protocol.

Run with the existing CUDA environment, not the document-authoring runtime:
  C:\Users\BaoPhuc\.conda\envs\genai_gpu\python.exe baseline_tools/evaluate_models.py
Only trusted checkpoints supplied in this workspace are deserialized.
Original training outputs are never overwritten. Results are resumable by model.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import pathlib
import platform
import sys
import time
from collections import OrderedDict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
os.environ.setdefault('YOLO_CONFIG_DIR', str(BASE / 'baseline_results' / 'ultralytics_settings'))
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
os.environ.setdefault('MPLCONFIGDIR', str(BASE / 'baseline_results' / 'mpl_cache'))
sys.path.insert(0, str(BASE / 'baseline_tools/vendor/MaskCheck_YOLOv5_Custom'))

import cv2
import numpy as np
import torch
import torchvision
from torchvision.ops import batched_nms
import ultralytics

NAMES = ['with_mask', 'without_mask']
IOUS = np.linspace(.5, .95, 10)
CONF_FLOOR = .001
NMS_IOU = .6
MAX_DET = 300
IMAGE_SIZE = 512
EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def manifest(dataset_group='mix'):
    records = []
    for family in ['yolov5s', 'yolov5m', 'yolov8s', 'yolov8m', 'SSDMobileNet']:
        parent = BASE / 'Train_Baseline' / family
        for variant in sorted(parent.iterdir()):
            if not variant.is_dir():
                continue
            is_mix = 'mix' in variant.name.lower()
            is_kaggle = 'kaggle' in variant.name.lower()
            if not ((is_mix and dataset_group in ['mix', 'all']) or (is_kaggle and dataset_group in ['kaggle', 'all'])):
                continue
            checkpoints = list(variant.glob('*/weights/best.pt'))
            if len(checkpoints) != 1:
                raise ValueError(f'Expected one delivered best.pt in {variant}: {checkpoints}')
            version = 'kaggle_aug' if is_kaggle else ('ori' if 'ori' in variant.name or variant.name.endswith('_OG') else 'aug')
            data_dir = 'FaceMaskDetection_Kaggle_Augmented' if is_kaggle else ('MaskCheck_Dataset_Final' if version == 'ori' else 'MaskCheck_Augmented')
            records.append(dict(id=f'{family}_{version}', family=family, version=version,
                                checkpoint=str(checkpoints[0].resolve()),
                                dataset=str(BASE / data_dir)))
    assert len(records) == {'mix': 10, 'kaggle': 5, 'all': 15}[dataset_group], records
    return records


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def load_trusted_checkpoint(path):
    # Kaggle checkpoints contain PosixPath objects, which need mapping on Windows.
    old = pathlib.PosixPath
    # Python 3.13 stores concrete paths in pathlib._local; this runtime is 3.11.
    sys.modules.setdefault('pathlib._local', pathlib)
    if os.name == 'nt':
        pathlib.PosixPath = pathlib.WindowsPath
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    finally:
        pathlib.PosixPath = old


class Adapter:
    def __init__(self, spec, device='cuda:0', precision='fp32'):
        self.spec = spec
        self.device = torch.device(device)
        self.dtype = torch.float16 if precision == 'fp16' else torch.float32
        self.family = spec['family']
        ckpt = load_trusted_checkpoint(spec['checkpoint'])
        self.checkpoint_epoch = ckpt.get('epoch') if isinstance(ckpt, dict) else None
        if self.family == 'SSDMobileNet':
            libpath = BASE / 'Train_Baseline/SSDMobileNet/MaskCheck_BoMix_OG/MaskCheck_Training_Preflight/ssd_eval_lib.py'
            module_spec = importlib.util.spec_from_file_location('maskcheck_ssd_local', libpath)
            lib = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(lib)
            model = lib.build_model(3, pretrained=False)
            model.load_state_dict(ckpt.get('model', ckpt), strict=True)
            model.score_thresh = CONF_FLOOR
            model.nms_thresh = NMS_IOU
            model.detections_per_img = MAX_DET
            # Native 320 transform is retained: the delivered model was trained this way.
            self.native_size = list(model.transform.fixed_size or (320, 320))
        else:
            model = ckpt.get('ema')
            if model is None:
                model = ckpt['model']
            self.native_size = [IMAGE_SIZE, IMAGE_SIZE]
        model = model.float().eval()
        self.params_unfused = sum(p.numel() for p in model.parameters())
        self.fused = False
        if self.family != 'SSDMobileNet':
            model = model.fuse()
            self.fused = True
        self.params = sum(p.numel() for p in model.parameters())
        self.model = model.to(self.device, dtype=self.dtype).eval()

    def prepare(self, image):
        h, w = image.shape[:2]
        if self.family == 'SSDMobileNet':
            rgb = cv2.cvtColor(cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE)), cv2.COLOR_BGR2RGB)
            meta = (w / IMAGE_SIZE, h / IMAGE_SIZE, 0., 0.)
        else:
            gain = min(IMAGE_SIZE / h, IMAGE_SIZE / w)
            new_w, new_h = round(w * gain), round(h * gain)
            dw, dh = (IMAGE_SIZE - new_w) / 2, (IMAGE_SIZE - new_h) / 2
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            boxed = cv2.copyMakeBorder(resized, round(dh - .1), round(dh + .1), round(dw - .1), round(dw + .1), cv2.BORDER_CONSTANT, value=(114, 114, 114))
            rgb = cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB)
            meta = (1 / gain, 1 / gain, round(dw - .1), round(dh - .1))
        tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).to(self.device, dtype=self.dtype).div_(255).unsqueeze(0)
        return tensor, meta

    def infer(self, tensor, confidence=CONF_FLOOR):
        """Model inference with decode + same-class NMS, returns GPU xyxy/conf/class."""
        if self.family == 'SSDMobileNet':
            self.model.score_thresh = confidence
            pred = self.model([tensor[0]])[0]
            keep = (pred['labels'] >= 1) & (pred['labels'] <= 2)
            return torch.cat([pred['boxes'][keep], pred['scores'][keep, None], (pred['labels'][keep, None] - 1).float()], 1)
        output = self.model(tensor)
        prediction = output[0] if isinstance(output, tuple) else output
        if self.family.startswith('yolov5'):
            p = prediction[0]
            p = p[p[:, 4] > confidence]
            xywh, scores = p[:, :4], p[:, 5:7] * p[:, 4:5]
        else:
            p = prediction[0].transpose(0, 1)
            xywh, scores = p[:, :4], p[:, 4:6]
        # Multi-label candidates use the same rule for both YOLO families.
        ii, cc = torch.where(scores > confidence)
        if not len(ii):
            return torch.empty((0, 6), device=self.device)
        boxes = xywh[ii].clone()
        boxes[:, :2] = xywh[ii, :2] - xywh[ii, 2:] / 2
        boxes[:, 2:] = xywh[ii, :2] + xywh[ii, 2:] / 2
        conf = scores[ii, cc]
        if len(conf) > 30000:
            order = conf.argsort(descending=True)[:30000]
            boxes, conf, cc = boxes[order], conf[order], cc[order]
        keep = batched_nms(boxes.float(), conf.float(), cc, NMS_IOU)[:MAX_DET]
        return torch.cat([boxes[keep], conf[keep, None], cc[keep, None].float()], 1)

    def predict(self, image, confidence=CONF_FLOOR):
        tensor, (sx, sy, px, py) = self.prepare(image)
        pred = self.infer(tensor, confidence).float().cpu().numpy()
        pred[:, [0, 2]] = (pred[:, [0, 2]] - px) * sx
        pred[:, [1, 3]] = (pred[:, [1, 3]] - py) * sy
        pred[:, [0, 2]] = pred[:, [0, 2]].clip(0, image.shape[1])
        pred[:, [1, 3]] = pred[:, [1, 3]].clip(0, image.shape[0])
        return pred


def images_for(root, split):
    paths = sorted(p for p in (Path(root) / 'images' / split).iterdir() if p.suffix.lower() in EXTS)
    if not paths:
        raise ValueError(f'No images in {root}/{split}')
    return paths


def ground_truth(root, split, image_path, image):
    label = Path(root) / 'labels' / split / (image_path.stem + '.txt')
    a = np.loadtxt(label, ndmin=2, dtype=np.float64)
    if a.shape[1] != 5 or not np.isin(a[:, 0], [0, 1]).all():
        raise ValueError(f'Invalid label {label}')
    xywh = a[:, 1:] * np.array([image.shape[1], image.shape[0], image.shape[1], image.shape[0]])
    xyxy = np.column_stack([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2])
    return np.column_stack([xyxy, a[:, 0]])


def box_iou_np(a, b):
    wh = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]))
    inter = wh.prod(2)
    area_a = np.maximum(a[:, 2:] - a[:, :2], 0).prod(1)
    area_b = np.maximum(b[:, 2:] - b[:, :2], 0).prod(1)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


def match_image(pred, gt):
    """Confidence-greedy, same-class, one-to-one matching at each IoU."""
    pred = pred[np.argsort(-pred[:, 4], kind='stable')]
    correct = np.zeros((len(pred), len(IOUS)), dtype=bool)
    if not len(pred) or not len(gt):
        return pred, correct
    ious = box_iou_np(pred[:, :4], gt[:, :4])
    for k, threshold in enumerate(IOUS):
        used = set()
        for i, pr in enumerate(pred):
            available = np.array([j for j in range(len(gt)) if j not in used and gt[j, 4] == pr[5] and ious[i, j] >= threshold], dtype=int)
            if len(available):
                j = available[np.argmax(ious[i, available])]
                correct[i, k] = True
                used.add(int(j))
    return pred, correct


def ap101(recall, precision):
    # Same 101-recall-point interpolation/integration for all architectures.
    mrec = np.concatenate(([0.], recall, [1.]))
    mpre = np.concatenate(([1.], precision, [0.]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    return float(np.trapezoid(np.interp(np.linspace(0, 1, 101), mrec, mpre), np.linspace(0, 1, 101)))


def aggregate(records):
    pred = np.concatenate([r['pred'] for r in records])
    correct = np.concatenate([r['correct'] for r in records])
    gt_count = np.bincount(np.concatenate([r['gt'][:, 4].astype(int) for r in records]), minlength=2)
    order = np.argsort(-pred[:, 4], kind='stable')
    return pred[order], correct[order], gt_count


def prf_at(stats, threshold):
    pred, correct, counts = stats
    classes = []
    for c in range(2):
        mask = (pred[:, 5] == c) & (pred[:, 4] >= threshold)
        tp = int(correct[mask, 0].sum())
        fp = int(mask.sum()) - tp
        fn = int(counts[c]) - tp
        precision = tp / (tp + fp) if tp + fp else 0.
        recall = tp / int(counts[c]) if counts[c] else 0.
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
        classes.append(dict(class_id=c, class_name=NAMES[c], GT=int(counts[c]), TP=tp, FP=fp, FN=fn, precision=precision, recall=recall, f1=f1))
    return dict(per_class=classes, precision=float(np.mean([c['precision'] for c in classes])),
                recall=float(np.mean([c['recall'] for c in classes])), f1=float(np.mean([c['f1'] for c in classes])))


def metrics(stats, threshold):
    pred, correct, counts = stats
    result = prf_at(stats, threshold)
    aps = []
    for c in range(2):
        mask = pred[:, 5] == c
        tp = correct[mask].cumsum(0)
        fp = (~correct[mask]).cumsum(0)
        recall = tp / max(int(counts[c]), 1)
        precision = tp / np.maximum(tp + fp, 1)
        class_ap = np.array([ap101(recall[:, k], precision[:, k]) if len(tp) and counts[c] else 0. for k in range(10)])
        aps.append(class_ap)
        result['per_class'][c].update(AP50=float(class_ap[0]), AP50_95=float(class_ap.mean()))
    result.update(map50=float(np.mean(aps, axis=0)[0]), map50_95=float(np.mean(aps)), selected_confidence=threshold)
    return result


def calibrate(stats):
    thresholds = np.linspace(.001, .999, 1000)
    scores = [prf_at(stats, float(t))['f1'] for t in thresholds]
    return float(thresholds[int(np.argmax(scores))])


@torch.inference_mode()
def collect(adapter, root, split, save_path):
    records = []
    paths = images_for(root, split)
    for i, path in enumerate(paths):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f'Unreadable image: {path}')
        gt = ground_truth(root, split, path, image)
        pred, correct = match_image(adapter.predict(image), gt)
        records.append(dict(image=path.name, gt=gt, pred=pred, correct=correct))
        if (i + 1) % 50 == 0:
            print(f'  {split}: {i+1}/{len(paths)}', flush=True)
    # Save enough per-image information to audit/recompute AP without reloading a model.
    dump(save_path, [{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in r.items()} for r in records])
    return records


def environment():
    return dict(python=sys.version, platform=platform.platform(), torch=torch.__version__, torchvision=torchvision.__version__,
                ultralytics=ultralytics.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0), gpu_total_memory=torch.cuda.get_device_properties(0).total_memory)


def protocol():
    return dict(imgsz=IMAGE_SIZE, precision='fp32', batch=1, ap_confidence=CONF_FLOOR, nms_iou=NMS_IOU, max_det=MAX_DET,
                ap_iou_thresholds=IOUS.tolist(), ap_method='101-point interpolated precision envelope; trapezoidal integration',
                matching='confidence-descending same-class greedy one-to-one, independently at each IoU',
                calibration='1000 thresholds from 0.001 to 0.999; maximize validation macro-F1; smallest threshold on ties',
                test_used_for_selection=False, preprocessing='YOLO letterbox 512 square; SSD external resize 512 followed by native trained transform 320')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='*', help='e.g. yolov5m_ori yolov8m_aug; default all ten MIX models')
    parser.add_argument('--output', type=Path, default=BASE / 'baseline_results/common_eval')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--datasets', choices=['mix', 'kaggle', 'all'], default='mix')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('CUDA GPU is required; no silent CPU fallback.')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    specs = [s for s in manifest(args.datasets) if not args.models or s['id'] in args.models]
    if not specs:
        raise SystemExit('No matching model IDs')
    dump(args.output / 'environment.json', environment())
    dump(args.output / 'protocol.json', protocol())
    all_results = []
    for spec in specs:
        dst = args.output / spec['id']
        summary = dst / 'metrics.json'
        if summary.exists() and not args.force:
            print('Resume: keeping', spec['id'], flush=True)
            all_results.append(json.loads(summary.read_text(encoding='utf-8')))
            continue
        print('Loading', spec['id'], flush=True)
        adapter = Adapter(spec)
        result = dict(**spec, checkpoint_sha256=sha256(spec['checkpoint']), parameter_count=adapter.params,
                      parameter_count_unfused=adapter.params_unfused, native_network_size=adapter.native_size,
                      checkpoint_epoch=adapter.checkpoint_epoch, results={})
        with torch.inference_mode():
            for split in ['val', 'test_kaggle', 'test_VN']:
                records = collect(adapter, spec['dataset'], split, dst / f'{split}_predictions.json')
                stats = aggregate(records)
                if split == 'val':
                    threshold = calibrate(stats)
                out = metrics(stats, threshold)
                out['images'] = len(records)
                result['results'][split] = out
                print(spec['id'], split, {k: round(out[k], 5) for k in ['map50', 'map50_95', 'precision', 'recall', 'f1']}, flush=True)
        dump(summary, result)
        all_results.append(result)
        del adapter
        torch.cuda.empty_cache()
    dump(args.output / 'summary.json', all_results)
    print('Saved', args.output, flush=True)


if __name__ == '__main__':
    main()
