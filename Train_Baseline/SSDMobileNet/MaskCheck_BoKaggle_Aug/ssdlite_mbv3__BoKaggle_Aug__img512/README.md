# MaskCheck - SSDLite-MobileNetV3 / BoMix_Aug / img512

Run: `ssdlite_mbv3__BoKaggle_Aug__img512`

## Model

- Architecture: SSDLite320-MobileNetV3-Large (torchvision), COCO pretrained, classification head replaced for 2 classes.
- Classes: 0 = with_mask, 1 = without_mask.
- Optimizer: SGD, momentum 0.9, weight decay 4e-5 (no decay on BatchNorm/bias).
- LR: 0.001 (warmup 3 epochs + cosine), global batch 32 (16/GPU x 2x Tesla T4).
- Epochs: 120, patience 25, AMP on, EMA decay 0.999, seed 42.
- Best checkpoint: val mAP@0.5 = 0.4112 (epoch 120).

## Dataset

- Source: /kaggle/input/datasets/phtranth/bokaggle-aug/FaceMaskDetection_Kaggle_Augmented
- Splits: train / val / test_kaggle / test_VN (YOLO format, images/ + labels/).
- Confidence/NMS thresholds were selected on validation only and kept frozen for both test splits (see `eval/evaluation_protocol.json`). Test was never used for tuning.

## Results (locked thresholds)

| split | mAP@0.5 | AP75 | mAP@0.5:0.95 | macro F1 | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| test_kaggle | 0.4514 | 0.2587 | 0.2524 | 0.4735 | 279 | 184 | 253 |
| test_VN | 0.3283 | 0.0071 | 0.0848 | 0.3874 | 174 | 179 | 392 |

## Files

- `config.yaml` - tham so train, data, seed, GPU, phien ban.
- `weights/best.pt`, `weights/last.pt`, `weights/best.h5`.
- `train/history.csv`, `train/curves.png`, `train/train.log`.
- `eval/<split>/metrics.json`, `metrics_per_class.csv`, `predictions.csv`, `confusion_matrix.png`, `pr_curve.png`, `f1_conf_curve.png`, `errors/index.csv`, `errors/gallery/`.
- `eval/evaluation_protocol.json` - nguong da khoa tu val.
- `benchmark/speed.json` - latency/FPS batch 1.
- `summary.csv` - 1 dong / run / test split.

Confidence khoa: 0.2400 | NMS IoU: 0.7 | Match IoU: 0.5.
