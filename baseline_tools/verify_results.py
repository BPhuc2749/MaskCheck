import json
from pathlib import Path
xs=json.loads(Path('baseline_results/common_eval/summary.json').read_text(encoding='utf-8'))
for j in xs:
 for split,m in j['results'].items():
  assert abs(m['map50']-sum(c['AP50'] for c in m['per_class'])/2)<1e-10
  assert abs(m['map50_95']-sum(c['AP50_95'] for c in m['per_class'])/2)<1e-10
  for key,ck in [('precision','precision'),('recall','recall'),('f1','f1')]:assert abs(m[key]-sum(c[ck] for c in m['per_class'])/2)<1e-10
  for c in m['per_class']:
   assert c['TP']+c['FN']==c['GT']
   assert abs(c['precision']-c['TP']/max(c['TP']+c['FP'],1))<1e-10
   assert abs(c['recall']-c['TP']/max(c['GT'],1))<1e-10
  for k in ['map50','map50_95','precision','recall','f1']:assert 0<=m[k]<=1
  assert m['selected_confidence']==j['results']['val']['selected_confidence']
assert len(xs)==10 and len({j['checkpoint_sha256'] for j in xs})==10
print('PASS: 10 distinct checkpoints, 30 splits; AP means, macro metrics, counts and locked val thresholds consistent.')
