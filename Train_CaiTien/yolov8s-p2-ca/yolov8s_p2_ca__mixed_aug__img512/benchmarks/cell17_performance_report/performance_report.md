# MaskCheck — YOLOv8s-P2-CA Performance Benchmark

## Environment

- GPU: NVIDIA Tesla T4 (one GPU, device 0)
- Precision: FP16
- Input: 512 × 512 pixels
- Batch size: 1
- Source: 64 fixed Validation images
- Warm-up: 15 iterations
- Repeats: 3
- Measurements per mode: 192
- Total raw measurements: 576
- CUDA synchronization: enabled
- Model fused: yes
- Checkpoint SHA-256: `69d736fa0c2e3609b3e5e99f8132a30ea809d1e6101a70c6c7d06b5850b8c195`

## Performance

| Metric | GPU Forward | RAM Pipeline | File Pipeline |
|---|---:|---:|---:|
| FPS | 103.06 | 80.84 | 48.93 |
| Mean latency (ms) | 9.70 | 12.37 | 20.44 |
| Median latency (ms) | 9.64 | 12.07 | 18.69 |
| P95 latency (ms) | 10.41 | 13.89 | 31.45 |
| Peak allocated VRAM (MiB) | 162.57 | 162.07 | 162.07 |
| Peak reserved VRAM (MiB) | 450.00 | 450.00 | 450.00 |

## Interpretation

GPU Forward measures model-only inference with a GPU-resident
tensor, excluding CPU preprocessing, transfer and NMS.

RAM Pipeline includes preprocessing, host-to-device transfer,
inference and NMS.

File Pipeline additionally includes file reading and decoding.

The GPU Forward throughput must not be reported as
end-to-end application FPS.

File reads may benefit from operating-system caching.
Results represent one GPU only, not combined two-GPU throughput.

## Timing reconciliation

The original Cell 16 RAM Pipeline measured total time from
t0 to t4. Named component measurements began at t1.

Cell 17-FIX therefore records the small unassigned interval
as `other_dispatch_ms`. It does not remove, modify, or
re-measure any original latency observation.

This interval includes Python dispatch and measurement
overhead before the named pipeline components begin.
It should not be interpreted as additional model inference time.

The file `pipeline_breakdown.csv` records all components,
including this residual, so that their sum equals mean total
latency within numerical tolerance.

## Provenance

- Original measurements: `benchmark_raw.csv` from Cell 16
- Original summary: `benchmark_summary.json` from Cell 16
- Recalculation: Cell 17-FIX
- No new inference, training, or benchmark execution
