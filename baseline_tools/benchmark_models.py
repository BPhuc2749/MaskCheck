"""Benchmark all ten MIX checkpoints under one repeatable GPU protocol.

Same GPU, FP32 (or explicit --precision fp16), batch 1, common source images,
confidence 0.25, class-aware NMS IoU 0.60, max_det 300; no drawing or writing.
Primary timing: read/decode + prepare/H2D + model + decode/NMS + boxes to CPU.
Preloaded timing: already-prepared GPU tensor + model + decode/NMS.
Native SSD transform remains 320 as trained, explicitly recorded in each row.
No accuracy or video-throughput claims are inferred from these image timings.
"""
import argparse
import csv
import gc
import json
import time
from pathlib import Path

from evaluate_models import (BASE, Adapter, environment, manifest, images_for, dump,
                             sha256, torch, cv2, np, NMS_IOU, IMAGE_SIZE, MAX_DET)


def distribution(values):
    a = np.array(values)
    return dict(n=len(a), mean_ms=float(a.mean()), median_ms=float(np.median(a)),
                p95_ms=float(np.quantile(a, .95)), std_ms=float(a.std()),
                fps=1000 / float(a.mean()))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--precision', choices=['fp32', 'fp16'], default='fp32')
    parser.add_argument('--images', type=int, default=100)
    parser.add_argument('--warmup', type=int, default=30)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--models', nargs='*')
    parser.add_argument('--datasets', choices=['mix', 'kaggle', 'all'], default='mix')
    parser.add_argument('--output', type=Path, default=BASE / 'baseline_results/common_benchmark')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('CUDA GPU required; no CPU fallback')
    if args.images < 1 or args.rounds < 1 or args.warmup < 0:
        raise SystemExit('Invalid benchmark counts')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    specs = [s for s in manifest(args.datasets) if not args.models or s['id'] in args.models]
    paths = images_for(BASE / 'MaskCheck_Dataset_Final', 'val')
    # Uniformly sample the same sorted validation list for every architecture.
    paths = [paths[i] for i in np.linspace(0, len(paths) - 1, min(args.images, len(paths))).astype(int)]
    protocol = dict(device='cuda:0', precision=args.precision, external_input_size=IMAGE_SIZE, batch=1,
                    confidence=.25, nms_iou=NMS_IOU, max_det=MAX_DET, warmup=args.warmup,
                    rounds=args.rounds, files=[p.name for p in paths],
                    file_cache='warm: read each image before benchmarking; no attempt to flush OS cache',
                    preloaded_scope='GPU tensor ready -> model + decode + NMS; no disk/CPU transfer',
                    image_pipeline_scope='read/decode + preprocess + H2D + model + decode/NMS + boxes to CPU; excludes drawing/saving/video',
                    model_order='interleaved rounds; reverse order in odd rounds; per-model warmup each round',
                    native_preprocessing='YOLO 512 letterbox; SSD native trained internal transform 320 retained')
    dump(args.output / 'protocol.json', protocol)
    dump(args.output / 'environment.json', environment())
    samples = {s['id']: dict(preloaded=[], image_pipeline=[]) for s in specs}
    metadata = {}
    for p in paths:
        if cv2.imread(str(p)) is None:
            raise ValueError(p)
    for rnd in range(args.rounds):
        order = specs if rnd % 2 == 0 else list(reversed(specs))
        for spec in order:
            print(f'Round {rnd+1}/{args.rounds}: {spec["id"]}', flush=True)
            adapter = Adapter(spec, precision=args.precision)
            metadata[spec['id']] = dict(**spec, checkpoint_sha256=sha256(spec['checkpoint']),
                parameter_count=adapter.params, parameter_count_unfused=adapter.params_unfused,
                native_network_size=adapter.native_size, fused=adapter.fused)
            tensors = [adapter.prepare(cv2.imread(str(p)))[0] for p in paths]
            for i in range(args.warmup):
                adapter.infer(tensors[i % len(tensors)], .25)
            torch.cuda.synchronize()
            for x in tensors:
                torch.cuda.synchronize()
                start = time.perf_counter()
                out = adapter.infer(x, .25)
                torch.cuda.synchronize()
                samples[spec['id']]['preloaded'].append((time.perf_counter() - start) * 1000)
            for p in paths:
                torch.cuda.synchronize()
                start = time.perf_counter()
                out = adapter.predict(cv2.imread(str(p)), .25)
                torch.cuda.synchronize()
                samples[spec['id']]['image_pipeline'].append((time.perf_counter() - start) * 1000)
            del adapter, tensors, out
            gc.collect()
            torch.cuda.empty_cache()
            dump(args.output / 'samples.json', samples)
    results = []
    for spec in specs:
        r = metadata[spec['id']]
        r['preloaded_inference'] = distribution(samples[spec['id']]['preloaded'])
        r['image_pipeline'] = distribution(samples[spec['id']]['image_pipeline'])
        results.append(r)
    dump(args.output / 'summary.json', results)
    with (args.output / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['model','params','precision','network_input','inference_ms','inference_fps','pipeline_ms','pipeline_fps','pipeline_p95_ms'])
        writer.writeheader()
        for r in results:
            writer.writerow(dict(model=r['id'],params=r['parameter_count'],precision=args.precision,network_input=str(r['native_network_size']),
                inference_ms=r['preloaded_inference']['mean_ms'],inference_fps=r['preloaded_inference']['fps'],
                pipeline_ms=r['image_pipeline']['mean_ms'],pipeline_fps=r['image_pipeline']['fps'],pipeline_p95_ms=r['image_pipeline']['p95_ms']))
    print('Saved', args.output, flush=True)


if __name__ == '__main__':
    main()
