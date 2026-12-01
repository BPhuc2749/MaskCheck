# MaskCheck — YOLOv8m / kaggle_aug / img512

## Training

- Model: YOLOv8m, pretrained COCO
- Dataset: kaggle_aug
- Train / Val: 1163 / 123 images
- Test Kaggle / Test VN: 123 / 136 images
- Hardware: 2 x Tesla T4
- Image size: 512
- Optimizer: SGD
- Global batch: 16
- Epochs completed: 65 of 120
- Best epoch: 40, selected by Validation mAP50
- Best recorded Validation mAP50: 0.91199
- Time to last logged epoch: 1030.91 seconds

## Evaluation summary

| Split | mAP50 | mAP50-95 | Fixed Macro F1 | Error images |
|---|---:|---:|---:|---:|
| val | 91.29% | 62.56% | 87.52% | 41 |
| test_kaggle | 87.30% | 60.12% | 82.75% | 47 |
| test_VN | 46.50% | 11.78% | 53.78% | 114 |

AP/mAP and fixed-confidence detection scores use distinct
evaluation protocols. See eval/evaluation_protocol.json.

## Inference benchmark (batch 1, Tesla T4, FP16)

- Pure GPU forward: 8.719 ms
- Full pipeline from RAM: 11.578 ms
- Full pipeline from file: 23.729 ms

## Main deliverables

- config.yaml: training, hardware and software metadata
- weights/: best.pt and last.pt
- train/: script, training plan, history, curves and log
- eval/: metrics, plots, predictions and error galleries
- benchmark/: latency results and raw samples
- audit/: checkpoint and delivery verification evidence
- dataset_configs/: original Kaggle YAML configurations
- LIMITATIONS.md: limitations and interpretation cautions
- notebook/: authentic exported notebook required

## Gallery references

The `gallery_path` field in each `eval/<split>/errors/index.csv`
is relative to the directory containing that index.csv file.

For example, `gallery/example__gt_pred.jpg` resolves to
`eval/<split>/errors/gallery/example__gt_pred.jpg`.

## Reproducibility

The training script is an archival copy of the actual custom
DDP script. Its original Kaggle working paths are retained.
The input dataset and original COCO pretrained weights are
not embedded in the output package.

## Notebook requirement

Include the authentic Kaggle `.ipynb` export with this delivery
or provide it separately to the group leader.

## Important

Test sets were used only for independent evaluation.
They were not used for training, threshold selection
or checkpoint selection.

Read LIMITATIONS.md before interpreting Test VN results.
