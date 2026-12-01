# Evaluation and measurement notes

Native AP curve statistics and fixed-threshold metrics are separate.
Native confusion_matrix.png uses YOLOv5's internal confusion-matrix
thresholds; it is not the fixed-threshold TP/FP/FN table.

Fixed-threshold inference uses square letterbox 512x512.
GT boxes outside image boundaries are clipped in memory only.
Source dataset files are not modified; clipped counts are reported.

Benchmark reports forward and image-pipeline latency.
It does not measure complete video FPS, drawing or display.

Rank-0 peak allocated VRAM covers the training process through the
final training checkpoint. Rank-1 peak VRAM is not measured.

Export the authentic Kaggle notebook separately for delivery.
