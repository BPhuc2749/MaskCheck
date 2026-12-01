# MaskCheck — YOLOv5m / mixed_ori

## Model

- Architecture: original YOLOv5m, not YOLOv5mu.
- Pretrained initialization: YOLOv5 v7.0 COCO.
- Two-class fine-tuning: with_mask, without_mask.
- Image size: 512; global batch: 16; two Tesla T4.
- Completed epochs: 86; best epoch: 61.
- Best checkpoint chosen by Validation mAP@0.5.

## Results

| Split | Images | GT | mAP@0.5 | mAP@0.5:0.95 | Fixed Macro F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 258 | 1186 | 91.38% | 55.00% | 87.73% | 994 | 75 | 192 |
| test_kaggle | 123 | 532 | 91.60% | 61.03% | 88.00% | 462 | 31 | 70 |
| test_VN | 136 | 566 | 89.47% | 50.49% | 85.75% | 448 | 31 | 118 |

## Key files

- `weights/best.pt`: selected model.
- `weights/last.pt`: final epoch checkpoint.
- `weights/epoch60.pt`: epoch 61 checkpoint evidence.
- `results.csv`, `opt.yaml`, `hyp.yaml`: training history/config.
- `train.log`: complete recorded training log.
- `eval/evaluation_protocol.json`: locked evaluation rules.
- `eval/comparison_summary.csv`: comparison across splits.
- `eval/<split>/errors/`: GT/prediction error galleries.
- `eval/diagnostics/`: Test VN error diagnostics.
- `benchmark/`: three latency measurement modes.
- `reproducibility/`: source, pretrained, GPU samples and plan.
- `dataset_configs/`: original dataset YAML copies.
- `audit/`: checkpoint checks and file manifests.

## Reproduction

- Official YOLOv5 commit: `0a85386d269bf8b49873a24591491c1a4b7024a8`.
- An archive of the exact patched YOLOv5 source is included.
- Extract custom source and use the saved training plan.
- Reattach the original BoMix_OG dataset.
- Original Kaggle absolute paths may need adjustment.
- Original Kaggle notebook is delivered separately.

## Benchmark (Tesla T4, FP16, batch 1)

- gpu_forward: 7.829 ms, 127.74 FPS.
- full_ram_pipeline: 10.299 ms, 97.10 FPS.
- full_file_pipeline: 17.422 ms, 57.40 FPS.

## Evaluation integrity

- Locked confidence: `0.6023973973973974`.
- Confidence selected exclusively using Validation.
- Test Kaggle and Test VN were not used for tuning.
- See `LIMITATIONS.md` before reporting conclusions.
