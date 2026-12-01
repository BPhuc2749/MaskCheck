"""Plot all five Mix Aug models using stored common evaluation results."""
import json
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from pdf2image import convert_from_path
BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'baseline_results/figures'
OUT.mkdir(exist_ok=True)
quality={r['id']:r for r in json.loads((BASE/'baseline_results/common_eval/summary.json').read_text(encoding='utf-8'))}
speed={r['id']:r for r in json.loads((BASE/'baseline_results/common_benchmark/summary.json').read_text(encoding='utf-8'))}
pdfmetrics.registerFont(TTFont('Arial','C:/Windows/Fonts/arial.ttf'))
pdfmetrics.registerFont(TTFont('ArialBold','C:/Windows/Fonts/arialbd.ttf'))
models=[('yolov5s','YOLOv5s'),('yolov5m','YOLOv5m'),('yolov8s','YOLOv8s'),('yolov8m','YOLOv8m'),('SSDMobileNet','SSDLite MobileNetV3')]
fmt=lambda x:f'{x:.2f}'.replace('.',',')
c=canvas.Canvas(str(OUT/'map50_fps_mix_aug.pdf'),pagesize=(1100,480))
c.setTitle('So sánh năm mô hình huấn luyện trên Mix Aug')
def text(x,y,s,size=12,bold=False,color='#202020',align='left'):
    c.setFont('ArialBold' if bold else 'Arial',size);c.setFillColor(HexColor(color))
    {'left':c.drawString,'right':c.drawRightString,'center':c.drawCentredString}[align](x,y,s)
L,W,R,V=160,350,800,220
text(L+W/2,445,'(a) Chất lượng phát hiện trên hai tập test',14,True,align='center')
text(R+V/2,445,'(b) Tốc độ xử lý ảnh',14,True,align='center')
for x,label,col in [(L,'Test Kaggle','#356C9B'),(L+155,'Test Việt Nam','#BF6929')]:
    c.setFillColor(HexColor(col));c.rect(x,410,14,10,fill=1,stroke=0);text(x+21,409,label,11)
text(R+V/2,409,'Cùng quy trình benchmark',11,align='center')
for x0,width,maximum,steps in [(L,W,100,range(0,101,20)),(R,V,90,range(0,91,15))]:
    for tick in steps:
        x=x0+width*tick/maximum;c.setStrokeColor(HexColor('#E1E5E8'));c.setLineWidth(.6);c.line(x,72,x,390)
        text(x,53,str(tick),10,align='center')
    c.setStrokeColor(HexColor('#666666'));c.line(x0,72,x0+width,72)
target=L+W*.88
c.setStrokeColor(HexColor('#666666'));c.setDash(4,3);c.line(target,72,target,390);c.setDash()
text(target,394,'Mục tiêu 88%',10,align='center')
for i,(model,label) in enumerate(models):
    y=360-i*62;key=model+'_aug'
    text(L-12,y-4,label,11,model=='yolov8s',align='right')
    text(R-12,y-4,label,11,model=='yolov8s',align='right')
    for split,dy,col in [('test_kaggle',3,'#356C9B'),('test_VN',-15,'#BF6929')]:
        value=100*quality[key]['results'][split]['map50']
        c.setFillColor(HexColor(col));c.rect(L,y+dy,W*value/100,12,fill=1,stroke=0)
        text(L+W*value/100+5,y+dy+1,fmt(value)+'%',10)
    value=speed[key]['image_pipeline']['fps']
    c.setFillColor(HexColor('#267C78'));c.rect(R,y-10,V*value/90,22,fill=1,stroke=0)
    text(R+V*value/90+6,y-3,fmt(value),11,model=='yolov8s')
text(L+W/2,27,'mAP@0.5 (%)',12,align='center')
text(R+V/2,27,'FPS ảnh',12,align='center')
c.showPage();c.save()
poppler='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1105-1297-0_26.1105.1297.0_x64__3k8sg7r9htsxt/dependencies/native/poppler/Library/bin'
convert_from_path(str(OUT/'map50_fps_mix_aug.pdf'),dpi=200,poppler_path=poppler)[0].save(OUT/'map50_fps_mix_aug.png')
print('Plotted 5 Mix Aug models, 10 measured mAP50 values and 5 measured FPS values.')
