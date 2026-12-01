"""Validate and integrate the new YOLOv8s Mix Aug evaluation and common FPS run."""
from pathlib import Path
import csv
import hashlib
import json
import shutil

BASE = Path(__file__).resolve().parents[1]
RESULTS = BASE / 'baseline_results'
UPDATE = RESULTS / 'yolov8s_mix_aug_update'
BACKUP = UPDATE / 'previous_outputs'
TARGET_ID = 'yolov8s_aug'

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)

def backup(path):
    path = Path(path)
    target = BACKUP / path.relative_to(BASE)
    if path.is_file() and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)

def main():
    old_mix = read(RESULTS / 'common_eval/summary.json')
    kaggle = read(RESULTS / 'common_eval_kaggle/summary.json')
    incoming = read(UPDATE / 'eval/summary.json')
    assert len(incoming) == 1 and incoming[0]['id'] == TARGET_ID
    new = incoming[0]
    assert new['checkpoint_sha256'] == hashlib.sha256(Path(new['checkpoint']).read_bytes()).hexdigest()
    assert read(UPDATE / 'eval/protocol.json') == read(RESULTS / 'common_eval/protocol.json')
    mix = [new if r['id'] == TARGET_ID else r for r in old_mix]
    quality = {r['id']: r for r in mix + kaggle}
    assert len(mix) == 10 and len(kaggle) == 5 and len(quality) == 15
    benchmarks = read(UPDATE / 'benchmark_all/summary.json')
    samples = read(UPDATE / 'benchmark_all/samples.json')
    assert len(benchmarks) == 15 and {r['id'] for r in benchmarks} == set(quality)
    protocol = read(UPDATE / 'benchmark_all/protocol.json')
    previous_protocol = read(RESULTS / 'common_benchmark/protocol.json')
    for key in ['precision','batch','external_input_size','confidence','nms_iou','max_det','warmup','rounds','files']:
        assert protocol[key] == previous_protocol[key], key
    assert len(protocol['files']) == 100
    for r in benchmarks:
        q = quality[r['id']]
        assert r['checkpoint_sha256'] == q['checkpoint_sha256'], r['id']
        assert r['parameter_count'] == q['parameter_count']
        for field, sample_field in [('preloaded_inference','preloaded'),('image_pipeline','image_pipeline')]:
            assert r[field]['n'] == len(samples[r['id']][sample_field]) == 300
            assert abs(r[field]['fps'] - 1000/r[field]['mean_ms']) < 1e-10
    for q in quality.values():
        for split, m in q['results'].items():
            assert abs(m['map50'] - sum(c['AP50'] for c in m['per_class'])/2) < 1e-10
            assert abs(m['map50_95'] - sum(c['AP50_95'] for c in m['per_class'])/2) < 1e-10
            for metric in ['precision','recall','f1']:
                assert abs(m[metric] - sum(c[metric] for c in m['per_class'])/2) < 1e-10
            assert m['selected_confidence'] == q['results']['val']['selected_confidence']
            for c in m['per_class']:
                assert c['TP'] + c['FN'] == c['GT']
    assert new['results']['val']['images'] == 258
    assert new['results']['test_kaggle']['images'] == 123
    assert new['results']['test_VN']['images'] == 136
    assert [c['GT'] for c in new['results']['test_kaggle']['per_class']] == [416,116]
    assert [c['GT'] for c in new['results']['test_VN']['per_class']] == [196,370]
    # Preserve previous artifacts and result records before replacing derived outputs.
    for p in [BASE/'4.6.docx', BASE/'outputs/metrics_3_datasets/Metrics_3_bo_du_lieu.xlsx', RESULTS/'common_eval/summary.json']:
        backup(p)
    for p in (RESULTS / 'common_eval' / TARGET_ID).iterdir():
        backup(p)
    for p in (UPDATE / 'eval' / TARGET_ID).iterdir():
        if p.is_file():
            shutil.copy2(p, RESULTS / 'common_eval' / TARGET_ID / p.name)
    write(RESULTS / 'common_eval/summary.json', mix)
    for folder, records in [('common_benchmark', mix),('common_benchmark_kaggle', kaggle)]:
        ids = {r['id'] for r in records}
        rows = [r for r in benchmarks if r['id'] in ids]
        root = RESULTS / folder
        for name in ['summary.json','summary.csv','samples.json','protocol.json','environment.json']:
            backup(root/name)
        write(root/'summary.json', rows)
        write(root/'samples.json', {key:value for key,value in samples.items() if key in ids})
        write(root/'protocol.json', protocol)
        write(root/'environment.json', read(UPDATE/'benchmark_all/environment.json'))
        with (root/'summary.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['model','params','precision','network_input','inference_ms','inference_fps','pipeline_ms','pipeline_fps','pipeline_p95_ms'])
            writer.writeheader()
            for r in rows:
                writer.writerow(dict(model=r['id'],params=r['parameter_count'],precision=protocol['precision'],network_input=str(r['native_network_size']),
                    inference_ms=r['preloaded_inference']['mean_ms'],inference_fps=r['preloaded_inference']['fps'],
                    pipeline_ms=r['image_pipeline']['mean_ms'],pipeline_fps=r['image_pipeline']['fps'],pipeline_p95_ms=r['image_pipeline']['p95_ms']))
    print('PASS: updated checkpoint verified; 45 evaluation records and 9,000 timing samples validated.')
    print('Integrated YOLOv8s Mix Aug metrics and one shared benchmark session for all 15 configurations.')

if __name__ == '__main__':
    main()
