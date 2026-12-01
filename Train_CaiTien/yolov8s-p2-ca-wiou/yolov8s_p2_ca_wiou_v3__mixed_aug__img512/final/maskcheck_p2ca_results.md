# MaskCheck — YOLOv8s-P2-CA-WIoUv3

## 1. Model configuration

- Architecture: YOLOv8s + P2 + Coordinate Attention
- Dataset: mixed_aug
- Classes: with_mask, without_mask
- Image size: 512 × 512
- Detection strides: 4, 8, 16, 32
- Coordinate Attention layers: 5, 8, 11
- Loss: WIoU v3; original BCE + DFL
- Pretraining: YOLOv8s COCO
- Initial pretrained transfer coverage: 90.50% of state elements
- Optimizer: SGD
- Global batch: 16
- GPUs: 2 × Tesla T4
- Random seed: 42

## 2. Training

| Item | Stage 1 | Stage 2 |
|---|---:|---:|
| Epochs completed | 10 | 104 |
| Best epoch | 10 | 79 |
| Training-history best Validation mAP@0.5 | 87.743% | 90.840% |

Selected checkpoint: stage2 best.pt.

Independent Validation metrics for selected checkpoint:

- Precision: 91.136%
- Recall: 85.173%
- mAP@0.5: 90.854%
- mAP@0.5:0.95: 54.532%

## 3. Final test results

| Metric | Test Kaggle | Test VN |
|---|---:|---:|
| Images | 123 | 136 |
| Ground-truth objects | 532 | 566 |
| Precision | 89.473% | 89.709% |
| Recall | 86.127% | 84.585% |
| mAP@0.5 | 91.178% | 88.914% |
| mAP@0.5:0.95 | 61.001% | 48.468% |

## 4. Class-wise evaluation

| Test split | Class | GT | Precision | Recall | F1 from P/R | AP@0.5 | AP@0.5:0.95 |
|---|---|---:|---:|---:|---:|---:|---:|
| test_kaggle | with_mask | 416 | 91.155% | 91.668% | 91.411% | 95.602% | 66.940% |
| test_kaggle | without_mask | 116 | 87.791% | 80.587% | 84.035% | 86.755% | 55.063% |
| test_VN | with_mask | 196 | 88.690% | 82.143% | 85.291% | 86.552% | 49.645% |
| test_VN | without_mask | 370 | 90.729% | 87.027% | 88.839% | 91.275% | 47.291% |

## 5. Evaluation protocol

- The final checkpoint was selected using Validation mAP@0.5.
- Both Test splits used the same model and inference settings.
- Image size: 512
- Confidence for AP calculation: 0.001
- NMS IoU threshold: 0.7
- Maximum detections per image: 300
- FP16 validation: enabled
- Test results were not used to modify the checkpoint.
- All reported overall mAP values belong to their respective splits.

The class-wise F1 figures above are calculated from the
reported class Precision and Recall values. They are not
necessarily the maximum points on Ultralytics F1-confidence
curves.

## 6. Observations

- Test Kaggle mAP@0.5: 91.178%
- Test VN mAP@0.5: 88.914%
- Test VN minus Test Kaggle mAP@0.5: -2.2647 percentage points
- Test VN minus Test Kaggle mAP@0.5:0.95: -12.5330 percentage points

Performance differences between test datasets should be
investigated through false-positive, false-negative, and
bounding-box localization analysis.

## 7. Model integrity

Final checkpoint: `yolov8s_p2_ca_wiou_v3_best.pt`

SHA-256: `102f8b6e4b2f4063ae57ffca964767b3161166d5c7f813add696cf55fc6ee96a`

The source dataset and final checkpoint were not modified
during consolidation.
