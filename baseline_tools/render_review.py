from pathlib import Path
from pdf2image import convert_from_path
from pypdf import PdfReader
p=Path('baseline_results/section46_review.pdf');out=Path('baseline_results/section46_review');out.mkdir(exist_ok=True)
for i,im in enumerate(convert_from_path(str(p),dpi=125,poppler_path='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1105-1297-0_26.1105.1297.0_x64__3k8sg7r9htsxt/dependencies/native/poppler/Library/bin')):im.save(out/f'page-{i+1}.png')
r=PdfReader(p);print('PAGES',len(r.pages))
for i,pg in enumerate(r.pages):
 t=pg.extract_text();print(i+1,len(t),repr(t[:80]),repr(t[-90:]))
