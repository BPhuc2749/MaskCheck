# MaskCheck — YOLOv8s-P2-CA

## 1. Model configuration

- Architecture: YOLOv8s + P2 + Coordinate Attention
- Dataset: mixed_aug
- Classes: with_mask, without_mask
- Image size: 512 × 512
- Detection strides: 4, 8, 16, 32
- Coordinate Attention layers: 5, 8, 11
- Loss: Original YOLOv8; no WIoU
- Pretraining: YOLOv8s COCO
- Initial pretrained transfer coverage: 90.50% of state elements
- Optimizer: SGD
- Global batch: 16
- GPUs: 2 × Tesla T4
- Random seed: 42

## 2. Training

| Item | Stage 1 | Stage 2 |
|---|---:|---:|
| Epochs completed | 10 | 90 |
| Best epoch | 10 | 65 |
| Training-history best Validation mAP@0.5 | 87.651% | 91.413% |

Selected checkpoint: Stage 2 best.pt.

Independent Validation metrics for selected checkpoint:

- Precision: 89.999%
- Recall: 86.365%
- mAP@0.5: 91.390%
- mAP@0.5:0.95: 55.047%

## 3. Final test results

| Metric | Test Kaggle | Test VN |
|---|---:|---:|
| Images | 123 | 136 |
| Ground-truth objects | 532 | 566 |
| Precision | 87.588% | 93.943% |
| Recall | 86.240% | 81.836% |
| mAP@0.5 | 90.790% | 89.795% |
| mAP@0.5:0.95 | 60.959% | 49.900% |

## 4. Class-wise evaluation

| Test split | Class | GT | Precision | Recall | F1 from P/R | AP@0.5 | AP@0.5:0.95 |
|---|---|---:|---:|---:|---:|---:|---:|
| test_kaggle | with_mask | 416 | 90.253% | 92.308% | 91.269% | 94.789% | 66.359% |
| test_kaggle | without_mask | 116 | 84.922% | 80.172% | 82.479% | 86.791% | 55.559% |
| test_VN | with_mask | 196 | 94.929% | 81.633% | 87.780% | 88.781% | 51.444% |
| test_VN | without_mask | 370 | 92.957% | 82.040% | 87.158% | 90.809% | 48.356% |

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

- Test Kaggle mAP@0.5: 90.790%
- Test VN mAP@0.5: 89.795%
- Test VN minus Test Kaggle mAP@0.5: -0.9952 percentage points
- Test VN minus Test Kaggle mAP@0.5:0.95: -11.0592 percentage points

Performance differences between test datasets should be
investigated through false-positive, false-negative, and
bounding-box localization analysis.

## 7. Model integrity

Final checkpoint: `yolov8s_p2_ca_best.pt`

SHA-256: `69d736fa0c2e3609b3e5e99f8132a30ea809d1e6101a70c6c7d06b5850b8c195`

The source dataset and final checkpoint were not modified
during consolidation.
