# YOLOv5m / mixed_ori - Inference Benchmark

Hardware: Tesla T4 GPU 0, FP16, batch=1, 512x512, fused YOLOv5m.

Validation images only; 24 warmup iterations.

| Mode | Samples | Mean ms | P95 ms | FPS |
|---|---:|---:|---:|---:|
| gpu_forward | 64 | 7.829 | 8.287 | 127.74 |
| full_ram_pipeline | 64 | 10.299 | 10.905 | 97.10 |
| full_file_pipeline | 32 | 17.422 | 28.249 | 57.40 |

GPU forward excludes preprocessing and NMS. RAM pipeline includes preprocessing and NMS. File pipeline additionally includes image decoding. FPS is derived from average batch-1 latency, not real-time camera throughput.
