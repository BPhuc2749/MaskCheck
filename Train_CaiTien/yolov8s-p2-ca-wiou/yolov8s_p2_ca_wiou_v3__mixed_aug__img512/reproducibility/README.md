# MaskCheck — YOLOv8s-P2-CA-WIoUv3

## Model overview

This project contains one experimental object detector:

**YOLOv8s + P2 + Coordinate Attention**

The model detects two classes:

- `0`: with_mask
- `1`: without_mask

Architecture:
- YOLOv8s backbone
- P2, P3, P4, P5 detection heads
- Detection strides: 4, 8, 16, 32
- Coordinate Attention at layers 5, 8, 11
- WIoU v3 box loss (EMA .01, alpha 1.7, delta 2.7), BCE + DFL unchanged

## Final checkpoint

File (relative to experiment root):

`final/yolov8s_p2_ca_wiou_v3_best.pt`

SHA-256:

`102f8b6e4b2f4063ae57ffca964767b3161166d5c7f813add696cf55fc6ee96a`

Selected from stage2 using **Validation mAP@0.5**.

## Training

- Dataset: mixed_aug
- Resolution: 512 x 512
- Seed: 42
- Hardware: 2 x Tesla T4
- Optimizer: SGD
- Global batch: 16
- Stage 1: 10 epochs, frozen original backbone
- Stage 2: 104 epochs completed, all layers trainable
- Best Stage 2 epoch: 79
- Original pretrained transfer coverage: 90.50%

The initialization state is stored at the experiment root:

`p2ca_coco_init_state.pt`

The custom training driver uses absolute Kaggle paths.
Reproducing training requires restoring the same project
layout and mounting the original mixed_aug dataset.

## Accuracy

| Metric | Validation | Test Kaggle | Test VN |
|---|---:|---:|---:|
| Precision | 0.911365 | 0.894732 | 0.897093 |
| Recall | 0.851734 | 0.861273 | 0.845849 |
| mAP@0.5 | 0.908537 | 0.911782 | 0.889135 |
| mAP@0.5:0.95 | 0.545319 | 0.610012 | 0.484682 |

Test Kaggle: 123 images / 532 GT objects.

Test VN: 136 images / 566 GT objects.

Test data was not used for model checkpoint selection.

## Performance

Single NVIDIA Tesla T4, FP16, batch size 1, image size 512.

| Mode | FPS |
|---|---:|
| GPU Forward, model only | 103.90 |
| RAM Pipeline | 81.92 |
| File Pipeline | 49.64 |

GPU Forward excludes preprocessing and NMS.
These measurements are not combined two-GPU throughput.

## Restoring custom Ultralytics modules

The checkpoint depends on custom source code:

- `src/coordatt.py`
- `src/maskcheck_p2ca_trainer.py`
- `src/wiou_v3_maskcheck.py`

Use Ultralytics 8.4.204.

In a fresh environment, first install a compatible
CUDA-enabled PyTorch version, then required packages.

Run:

```bash
python reproducibility/install_custom_modules.py
```

The installer patches the installed Ultralytics
package to register Coordinate Attention and the
custom trainer. It refuses to overwrite a different
existing custom module.

After installation, start a fresh Python process or
restart the notebook kernel.

Verify the extracted checkpoint:

```bash
python reproducibility/verify_model.py
```

To load the model for inference:

```python
from ultralytics import YOLO
model = YOLO("final/yolov8s_p2_ca_wiou_v3_best.pt")
```

## Training reproducibility

Training requires the original mixed_aug dataset under:

`/kaggle/input/datasets/phtranth/bomix-aug/MaskCheck_Augmented`

The project files in `reproducibility/src/` correspond to
the original `code/` directory. Restore them to `code/`
under the original Kaggle project root before training.

Stage 1 requires `p2ca_coco_init_state.pt` at the
experiment root and the installed custom trainer.

Original commands used a two-GPU torchrun process:

```bash
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 code/train_p2ca.py 1
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 code/train_p2ca.py 2
```

Do not run these commands in an existing completed
training directory: the scripts prevent silent
overwriting of past runs.

The COCO pretrained asset and the Kaggle dataset must
be available for complete training reproduction.

GPU, CUDA, driver and library differences can cause
minor numerical or training-result variations.
Exact bitwise reproduction is not guaranteed.

## Experiment evidence

- `audits/`: verification records from Cell 01 to Cell 17
- `logs/`: DDP smoke test and Stage 1/2 training logs
- `environment.json`: software and hardware versions
- `run_provenance.json`: verified experimental results
- `source_manifest.json`: hashes of source/evidence files

Other outputs are stored in the experiment root:

- `final/`: checkpoint and metric tables
- `train/`: training checkpoints and histories
- `evaluation/`: test plots
- `analysis/`: error-analysis reports and figures
- `benchmarks/`: raw timing data and reports

## Important limitations

1. This is a single P2-CA experiment, not a new
   cross-model comparison.
2. The two Test datasets have different class
   distributions and image conditions.
3. Diagnostic TP/FP/FN at confidence 0.25 are not
   official AP measurements.
4. The benchmark was measured on one Tesla T4.
5. The original dataset is not copied into this
   reproducibility folder.
6. The final ZIP package should be checked for
   completeness and SHA-256 integrity.
7. Candidate architecture WIoU v3 was selected after the group had inspected prior
   Test VN/Kaggle results. Therefore these Test splits are not entirely untouched
   for the *overall research programme*. An independent external holdout is needed
   to validate claims of generalization beyond model-selection bias.
