"""Export a vector comparison figure and a print-quality PNG from measured results."""
import json
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from pdf2image import convert_from_path

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / 'baseline_results/figures'
OUT.mkdir(exist_ok=True)
q = {r['id']: r for r in json.loads((BASE/'baseline_results/common_eval/summary.json').read_text(encoding='utf-8'))}
b = {r['id']: r for r in json.loads((BASE/'baseline_results/common_benchmark/summary.json').read_text(encoding='utf-8'))}
pdfmetrics.registerFont(TTFont('Arial', 'C:/Windows/Fonts/arial.ttf'))
pdfmetrics.registerFont(TTFont('ArialBold', 'C:/Windows/Fonts/arialbd.ttf'))
pdf = OUT / 'map50_fps_mix_aug.pdf'
c = canvas.Canvas(str(pdf), pagesize=(1000, 460))
c.setTitle('So sánh mAP@0.5 và FPS trên bộ Mix Aug')
models = [('yolov5m', 'YOLOv5m', '#B65C17'), ('yolov8s', 'YOLOv8s', '#14659A'), ('yolov8m', 'YOLOv8m', '#7550A0')]
fmt = lambda x: f'{x:.2f}'.replace('.', ',')
for index, (split, title) in enumerate([('test_kaggle', '(a) Test Kaggle'), ('test_VN', '(b) Test Việt Nam')]):
    left, bottom, width, height = 67+index*490, 104, 395, 285
    X = lambda fps: left + (fps-40)/40*width
    Y = lambda ap: bottom + (ap-87.5)/5*height
    c.setFillColor(HexColor('#151515')); c.setFont('ArialBold', 15)
    c.drawCentredString(left+width/2, 420, title)
    c.setFont('Arial', 11)
    for y in [88,89,90,91,92]:
        c.setStrokeColor(HexColor('#E1E5E8')); c.setLineWidth(.6)
        c.line(left,Y(y),left+width,Y(y))
        c.setFillColor(HexColor('#333333')); c.drawRightString(left-9,Y(y)-4,str(y))
    for x in [40,50,60,70,80]:
        c.setStrokeColor(HexColor('#E1E5E8')); c.line(X(x),bottom,X(x),bottom+height)
        c.setFillColor(HexColor('#333333')); c.drawCentredString(X(x),bottom-20,str(x))
    c.setStrokeColor(HexColor('#555555')); c.line(left,bottom,left+width,bottom); c.line(left,bottom,left,bottom+height)
    c.setDash(5,4); c.setStrokeColor(HexColor('#777777')); c.line(left,Y(88),left+width,Y(88)); c.setDash()
    c.setFillColor(HexColor('#555555')); c.setFont('Arial',10); c.drawString(left+8,Y(88)+7,'Mục tiêu 88%')
    c.setFont('Arial',12); c.drawCentredString(left+width/2,57,'Tốc độ xử lý ảnh (FPS) →')
    c.saveState(); c.translate(left-40,bottom+height/2); c.rotate(90); c.drawCentredString(0,0,'mAP@0.5 (%) →'); c.restoreState()
    for key,name,color in models:
        ident = key+'_aug'
        ap = q[ident]['results'][split]['map50']*100
        fps = b[ident]['image_pipeline']['fps']
        x,y = X(fps),Y(ap)
        c.setFillColor(HexColor(color)); c.circle(x,y,5,fill=1,stroke=0)
        # Place labels inward to keep all text inside the panel.
        dx = 12 if key=='yolov8m' else -12
        dy = -28 if key=='yolov5m' and split=='test_kaggle' else 17
        align = c.drawString if dx>0 else c.drawRightString
        c.setFont('ArialBold',11); align(x+dx,y+dy,name)
        c.setFont('Arial',10); align(x+dx,y+dy-14,fmt(ap)+'%; '+fmt(fps)+' FPS')
c.setFillColor(HexColor('#444444'));c.setFont('Arial',10)
c.drawCentredString(500,25,'Huấn luyện: Mix Aug  •  Cùng quy trình đo FPS trên ảnh tĩnh; chưa phải FPS toàn bộ pipeline video.')
c.showPage();c.save()
poppler = 'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1105-1297-0_26.1105.1297.0_x64__3k8sg7r9htsxt/dependencies/native/poppler/Library/bin'
convert_from_path(str(pdf), dpi=190, poppler_path=poppler)[0].save(OUT/'map50_fps_mix_aug.png')
print(OUT/'map50_fps_mix_aug.png')
