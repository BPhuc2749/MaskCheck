from pathlib import Path
import tarfile
root=Path('baseline_tools/vendor').resolve();root.mkdir(parents=True,exist_ok=True)
src=next(Path('Train_Baseline/yolov5m/yolov5m_mixed_ori').rglob('yolov5_custom_source.tar.gz'))
with tarfile.open(src) as t:
 for m in t.getmembers():
  if m.issym() or m.islnk():continue
  target=(root/m.name).resolve()
  if not target.is_relative_to(root):raise ValueError(m.name)
  if m.isfile():
   target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(t.extractfile(m).read())
print('Extracted source',root)
