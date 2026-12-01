# MaskCheck — YOLOv8m kaggle_aug: Limitations

## Generalization to Vietnam images

Test VN performance is substantially lower than Test Kaggle.

- Test Kaggle mAP50: 0.873033
- Test VN mAP50: 0.465012
- Test VN mAP50-95: 0.117807
- Test VN AP75: 0.011258

Error-gallery inspection shows crowded scenes, small faces,
occlusions and challenging lighting in selected examples.

Distribution shift and annotation-convention differences are
possible explanations, not confirmed root causes.

No checkpoint, confidence threshold or hyperparameter was
reselected based on either test set.

## Checkpoint selection

best.pt was selected at epoch 40 using Validation mAP50.
This was verified against checkpoint metrics, training history
and the early-stopping log.

## Precision and metrics

AP/mAP uses the low-confidence PR-curve protocol.
Fixed-threshold TP/FP/FN uses confidence 0.48348348348348347,
NMS IoU 0.7, and one-to-one same-class matching at IoU >= 0.5.

These two evaluation methods must not be conflated.

## Resource measurement limitations

The full historical peak GPU memory for both training GPUs
was not recorded. GPU_mem 2.54 GiB is the highest observed
value extracted from the training log, not a verified peak.

Batch-1 benchmark VRAM is not training peak VRAM.
Benchmark results are measured on Tesla T4 GPU 0.

## Dataset limitations

Source images and labels are not bundled in this run directory.
The two included dataset YAML files refer to Kaggle-mounted
input locations and require the same datasets to be mounted.

The earlier data-leakage audit checked exact duplicates and
near-duplicate perceptual hashes under defined thresholds.
It does not prove the absence of every possible source-level
or same-scene overlap.

Minor annotation boundary clipping was performed in memory
for evaluation where needed; source labels were unchanged.

## Training script and notebook

The original custom DDP training script and training plan
are included as evidence. They use the original Kaggle paths
and are not a path-independent single-command installer.

The authentic Kaggle notebook (.ipynb) must be exported
separately and included or submitted with the delivery.
A generated substitute would not preserve the full notebook.
