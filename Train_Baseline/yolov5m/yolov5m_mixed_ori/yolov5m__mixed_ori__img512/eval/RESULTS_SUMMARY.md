# MaskCheck — YOLOv5m / mixed_ori

## Model and evaluation protocol

- Original YOLOv5m architecture, fine-tuned on mixed_ori
- Best checkpoint: epoch 61, selected by Validation mAP@0.5
- Checkpoint SHA-256: `84cebdef748b10b68f92744e8c992cc6e7a1b85501742585f06f461782e86028`
- Locked confidence: `0.6023973973973974` (selected on Validation)
- AP confidence: 0.001; NMS IoU: 0.60
- Fixed TP/FP/FN: same-class greedy one-to-one IoU >= 0.50
- No Test data used to select checkpoint or threshold

## Results

| Split | Images | GT | mAP@0.5 | mAP@0.5:0.95 | Fixed Macro F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 258 | 1186 | 91.38% | 55.00% | 87.73% | 994 | 75 | 192 |
| test_kaggle | 123 | 532 | 91.60% | 61.03% | 88.00% | 462 | 31 | 70 |
| test_VN | 136 | 566 | 89.47% | 50.49% | 85.75% | 448 | 31 | 118 |

## Error galleries

Each split contains `errors/index.csv`, `errors/gallery/` and `errors/montage.jpg`.
GT panel: green matched, orange missed.
Predictions panel: blue TP, red FP.
Gallery paths in index.csv are relative and portable.

## Interpretation limits

- AP metrics and fixed-threshold classification counts use different evaluation procedures.
- IoU diagnostics include only matched true positives.
- YOLOv8m/kaggle_aug was trained on different data; architecture-only comparisons are not justified.
- The saved YOLOv5 validation/test runtime values are not a controlled full-pipeline FPS benchmark.
- Dataset images are not included in this result directory.
