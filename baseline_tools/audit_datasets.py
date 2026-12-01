from pathlib import Path
import json,hashlib,tarfile
base=Path('.');summary={}
for name in ['MaskCheck_Dataset_Final','MaskCheck_Augmented']:
 root=base/name;summary[name]={}
 for split in ['train','val','test_kaggle','test_VN']:
  ims=sorted((root/'images'/split).glob('*'));lbs=sorted((root/'labels'/split).glob('*.txt'));counts=[0,0]
  for f in lbs:
   for line in f.read_text(encoding='utf-8-sig').splitlines():
    if line.strip():counts[int(line.split()[0])]+=1
  summary[name][split]={'images':len(ims),'label_files':len(lbs),'with_mask':counts[0],'without_mask':counts[1]}
  print(name,split,summary[name][split])
for split in ['val','test_kaggle','test_VN']:
 a=base/'MaskCheck_Dataset_Final';b=base/'MaskCheck_Augmented'
 for kind in ['images','labels']:
  af={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (a/kind/split).glob('*')};bf={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (b/kind/split).glob('*')}
  print('SAME',split,kind,af==bf)
Path('baseline_results/dataset_audit.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
p=next(Path('Train_Baseline/yolov5m/yolov5m_mixed_ori').rglob('yolov5_custom_source.tar.gz'))
with tarfile.open(p) as t:print('ARCHIVE',t.getnames()[:15])
