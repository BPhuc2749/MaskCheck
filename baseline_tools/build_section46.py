"""Build the concise Word section using the completed, common GPU evaluation.

Use the bundled document runtime (python-docx), not the CUDA environment.
"""
from pathlib import Path
import json
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

BASE = Path(__file__).resolve().parents[1]
xs = json.loads((BASE/'baseline_results/common_eval/summary.json').read_text(encoding='utf-8'))
bs = json.loads((BASE/'baseline_results/common_benchmark/summary.json').read_text(encoding='utf-8'))
quality = {x['id']: x for x in xs}
speed = {x['id']: x for x in bs}
assert len(quality) == len(speed) == 10
MODELS = ['yolov5s','yolov5m','yolov8s','yolov8m','SSDMobileNet']
LABELS = dict(zip(MODELS,['YOLOv5s','YOLOv5m','YOLOv8s','YOLOv8m','SSDLite MBV3']))
def n(v): return f'{v:.2f}'.replace('.',',')
def pct(v): return n(100*v)
def fps(model,version):return speed[f'{model}_{version}']['image_pipeline']['fps']
def result(model, version, split):return quality[f'{model}_{version}']['results'][split]
def delta(model, split, key):return 100*(result(model,'aug',split)[key]-result(model,'ori',split)[key])
def apdelta(model, split, cls):return 100*(result(model,'aug',split)['per_class'][cls]['AP50']-result(model,'ori',split)['per_class'][cls]['AP50'])

d = Document();sec=d.sections[0]
sec.page_width=Cm(21);sec.page_height=Cm(29.7)
sec.top_margin=Cm(2.1);sec.bottom_margin=Cm(2.0);sec.left_margin=Cm(2.2);sec.right_margin=Cm(1.6)
for st in d.styles:
    if st.type==1:
        st.font.name='Times New Roman';st.font.color.rgb=RGBColor(0,0,0)
        fonts=st.element.get_or_add_rPr().get_or_add_rFonts()
        for key in list(fonts.attrib):
            if 'theme' in key.lower():del fonts.attrib[key]
        for key in ['ascii','hAnsi','eastAsia','cs']:fonts.set(qn('w:'+key),'Times New Roman')
        for el in list(st.element.iter(qn('w:pBdr'))):el.getparent().remove(el)
normal=d.styles['Normal'];normal.font.size=Pt(12)
normal.paragraph_format.line_spacing=1.15;normal.paragraph_format.space_after=Pt(5)
normal.paragraph_format.first_line_indent=Cm(.7)
title=d.styles['Title'];title.font.size=Pt(14);title.font.bold=True
title.paragraph_format.first_line_indent=Cm(0);title.paragraph_format.space_after=Pt(8)
caption=d.styles['Caption'];caption.font.size=Pt(11);caption.font.bold=True;caption.font.italic=False
caption.paragraph_format.first_line_indent=Cm(0);caption.paragraph_format.keep_with_next=True
d.core_properties.title='4.6 Kết quả thực nghiệm định lượng'
d.core_properties.author='Nhóm 04'
d.core_properties.subject='Kết quả TN1 trên bộ mix Original và Augmented'

def p(text, small=False, bold_lead=None, new_page=False):
    z=d.add_paragraph();z.alignment=Align.JUSTIFY
    z.paragraph_format.page_break_before=new_page
    if bold_lead and text.startswith(bold_lead):
        z.add_run(bold_lead).bold=True;z.add_run(text[len(bold_lead):])
    else:z.add_run(text)
    if small:
        z.paragraph_format.first_line_indent=Cm(0);z.paragraph_format.line_spacing=1.1
        for r in z.runs:r.font.size=Pt(10)
    return z

expected_tables=[]
def table(caption_text,split,version,new_page=False):
    cap=d.add_paragraph(caption_text,'Caption');cap.alignment=Align.CENTER
    cap.paragraph_format.page_break_before=new_page
    headers=['Mô hình','P','R','F1','mAP\n0.5','mAP\n0.5:0.95','AP\nWM','AP\nWOM','Tham số\nM','FPS\nảnh']
    widths=[2.35,1.2,1.2,1.2,1.4,1.7,1.55,1.55,1.5,1.5]
    widths=[w*17.2/sum(widths) for w in widths]
    rows=[]
    for model in MODELS:
        key=f'{model}_{version}';r=quality[key]['results'][split];b=speed[key]
        rows.append([LABELS[model],
                     *[pct(r[k]) for k in ['precision','recall','f1','map50','map50_95']],
                     *[pct(c['AP50']) for c in r['per_class']],n(b['parameter_count']/1e6),n(b['image_pipeline']['fps'])])
    expected_tables.append(rows)
    t=d.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    for c,w in zip(t.columns,widths):c.width=Cm(w)
    for c,txt in zip(t.rows[0].cells,headers):c.text=txt
    for row in rows:
        for c,txt in zip(t.add_row().cells,row):c.text=txt
    rep=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(rep)
    for i,row in enumerate(t.rows):
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        for j,(cell,w) in enumerate(zip(row.cells,widths)):
            cell.width=Cm(w);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cp=cell._tc.get_or_add_tcPr();b=OxmlElement('w:tcBorders')
            for edge in ['top','left','bottom','right']:
                e=OxmlElement('w:'+edge);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D9D9D9');b.append(e)
            cp.append(b);mar=OxmlElement('w:tcMar')
            for edge,value in [('top',65),('bottom',65),('left',35),('right',35)]:
                e=OxmlElement('w:'+edge);e.set(qn('w:w'),str(value));e.set(qn('w:type'),'dxa');mar.append(e)
            cp.append(mar)
            if i==0:
                e=OxmlElement('w:shd');e.set(qn('w:fill'),'E8EDF2');cp.append(e)
            for z in cell.paragraphs:
                z.alignment=Align.LEFT if j==0 else Align.CENTER
                f=z.paragraph_format;f.first_line_indent=Cm(0);f.line_spacing=1.1;f.space_before=Pt(0);f.space_after=Pt(0)
                for run in z.runs:run.font.name='Times New Roman';run.font.size=Pt(9);run.bold=(i==0)
    return t

d.add_paragraph('4.6 Kết quả thực nghiệm định lượng','Title')
p('Kết quả TN1 được trình bày riêng cho bộ Original và Augmented trên hai tập kiểm thử Kaggle và Việt Nam. Việc đối chiếu mAP@0.5 với mục tiêu 0,88, kết hợp tốc độ xử lý, là cơ sở lựa chọn mô hình nền và trả lời câu hỏi nghiên cứu RQ1.')
table('Bảng 4.7 Kết quả TN1 trên bộ Original với test Kaggle 123 ảnh và 532 đối tượng','test_kaggle','ori')
p('Đơn vị chất lượng: %. WM = with_mask; WOM = without_mask; AP là AP@0.5; P/R/F1 là trung bình macro. Tham số tính theo triệu; FPS gồm đọc ảnh, tiền xử lý, suy luận, NMS và đưa box về CPU.',small=True)
p(f'Bảng 4.7 cho thấy YOLOv8m đạt mAP@0.5 cao nhất 92,74%. YOLOv8s đạt 90,92%, thấp hơn 1,82 điểm phần trăm nhưng vẫn vượt mục tiêu 88%, đồng thời nhanh hơn {n(fps("yolov8s","ori")-fps("yolov8m","ori"))} FPS. Quy mô 11,13 triệu tham số so với 25,84 triệu của YOLOv8m là yếu tố có thể giải thích lợi thế tốc độ và mức đánh đổi về mAP. Ở YOLOv8s, AP with_mask đạt 94,78%, cao hơn without_mask (87,07%) 7,71 điểm. Kết quả đi kèm Recall with_mask cao hơn (88,70% so với 77,59%), cho thấy lớp without_mask bị bỏ sót nhiều hơn tại ngưỡng đánh giá. Phân bố train Original thiên về with_mask có thể góp phần làm mô hình học đặc trưng lớp này tốt hơn.')
table('Bảng 4.8 Kết quả TN1 trên bộ Augmented với test Kaggle 123 ảnh và 532 đối tượng','test_kaggle','aug')
p(f'Bảng 4.8 cho thấy YOLOv8m dẫn đầu mAP@0.5 (91,22%), còn YOLOv8s đạt 88,62%, vượt mục tiêu 88% và đạt {n(fps("yolov8s","aug"))} FPS. Tốc độ cao hơn YOLOv5m 26,25% và YOLOv8m 65,44% phù hợp với ưu thế chi phí tính toán của cấu hình nhỏ. F1 thấp hơn YOLOv5m 2,10 điểm, chủ yếu do Recall thấp hơn 4,00 điểm. AP with_mask của YOLOv8s đạt 94,57%, cao hơn without_mask (82,67%) 11,90 điểm; Recall tương ứng là 89,90% và 71,55%. Train đã gần cân bằng nên chênh lệch AP không thể chỉ giải thích bằng số nhãn. Lớp without_mask gồm cả không đeo và đeo sai cách, có thể tạo đặc trưng đa dạng hơn và khiến mô hình khó bao quát đầy đủ lớp này.')

table('Bảng 4.9 Kết quả TN1 trên bộ Original với test Việt Nam 136 ảnh và 566 đối tượng','test_VN','ori',new_page=True)
p('Quy ước như Bảng 4.7. YOLO dùng đầu vào 512; SSDLite giữ transform nội bộ 320 như khi huấn luyện. FPS được đo trên ảnh tĩnh và chưa thay thế phép đo FPS của toàn bộ pipeline video.',small=True)
p(f'Bảng 4.9 cho thấy YOLOv5m đạt mAP@0.5 cao nhất 89,74%; YOLOv8s đạt 88,35%, vượt mục tiêu 88% và nhanh hơn {n(fps("yolov8s","ori")-fps("yolov5m","ori"))} FPS. YOLOv8s có F1 cao nhất 85,55% vì mức tăng Precision 1,73 điểm so với YOLOv5m bù lại mức giảm Recall 0,79 điểm. AP without_mask đạt 90,81%, cao hơn with_mask (85,88%) 4,93 điểm. Kết quả phù hợp với tỷ lệ bỏ sót with_mask cao hơn: 46/196 đối tượng (23,47%) so với 55/370 (14,86%) của without_mask tại ngưỡng đánh giá. Sự đảo chiều AP so với test Kaggle cho thấy khả năng nhận diện từng lớp còn phụ thuộc đặc trưng nguồn ảnh, thay vì chỉ do tỷ lệ nhãn train.')
table('Bảng 4.10 Kết quả TN1 trên bộ Augmented với test Việt Nam 136 ảnh và 566 đối tượng','test_VN','aug')
p('Bảng 4.10 cho thấy YOLOv8s đạt mAP@0.5 cao nhất 89,03% và Recall cao nhất 81,40%. So với YOLOv8m, hai chỉ số cao hơn 0,51 và 2,10 điểm phần trăm, nhưng Precision thấp hơn 2,77 điểm; ngưỡng confidence thấp hơn (0,421 so với 0,601) có thể góp phần giữ nhiều dự đoán hơn và tạo ra đánh đổi này. AP without_mask đạt 90,53%, cao hơn with_mask (87,53%) 3,00 điểm. Tại ngưỡng đánh giá, without_mask cũng có Precision cao hơn (90,53% so với 89,20%) và Recall cao hơn (82,70% so với 80,10%), phù hợp với việc mô hình ít báo nhầm và bỏ sót tương đối hơn ở lớp này. Các chỉ số tại ngưỡng cố định hỗ trợ diễn giải kết quả theo lớp, không được dùng thay cho AP trên toàn đường Precision–Recall.')
figure = d.add_paragraph()
figure.alignment = Align.CENTER
figure.paragraph_format.first_line_indent = Cm(0)
figure.paragraph_format.page_break_before = True
figure.paragraph_format.keep_with_next = True
figure.add_run().add_picture(str(BASE/'baseline_results/figures/map50_fps_mix_aug.png'), width=Cm(17.2))
cap = d.add_paragraph('So sánh mAP@0.5 và FPS của năm mô hình huấn luyện trên bộ Mix Aug', 'Caption')
cap.alignment = Align.CENTER
p('Biểu đồ cho thấy YOLOv8m đạt mAP@0.5 Kaggle cao nhất (91,22%), nhỉnh hơn YOLOv5m (91,12%), nhưng có tốc độ thấp nhất (44,61 FPS). YOLOv8s đạt mAP@0.5 Việt Nam cao nhất (89,03%) và xử lý 73,81 FPS, nhanh hơn YOLOv5m 26,25% và YOLOv8m 65,44%. Cấu hình nhỏ hơn của YOLOv8s có thể giải thích lợi thế tốc độ, đồng thời đánh đổi 2,60 điểm phần trăm mAP@0.5 Kaggle so với YOLOv8m. YOLOv5s nhanh nhất (79,94 FPS) nhưng mAP@0.5 Việt Nam chỉ đạt 86,13%, chưa đạt mục tiêu 88%. SSDLite MobileNetV3 đạt 47,97 FPS và mAP@0.5 chỉ 52,03% trên Kaggle, 60,22% trên Việt Nam, nên chưa đáp ứng yêu cầu chất lượng. FPS được đo trên ảnh tĩnh theo cùng quy trình, chưa phải tốc độ toàn bộ pipeline video.')
p('Từ kết quả trên, câu hỏi RQ1 được xem xét theo hai tiêu chí: đạt mAP@0.5 ≥ 88% trên cả hai tập kiểm thử và ưu tiên tốc độ xử lý cao để hướng đến ứng dụng thời gian thực. Với trọng tâm nghiên cứu tiếp theo là bộ Mix Aug, YOLOv8s là mô hình phù hợp hơn trong năm mô hình đã khảo sát: đạt mAP@0.5 88,62% trên Kaggle và 89,03% trên Việt Nam, đồng thời có tốc độ cao nhất trong các mô hình đáp ứng mục tiêu ở cả hai tập. So với YOLOv5m, mô hình giảm 2,50 điểm phần trăm mAP@0.5 Kaggle nhưng tăng 0,06 điểm trên Việt Nam và tăng 26,25% tốc độ. YOLOv8m vẫn có ưu thế về mAP@0.5 Kaggle và mAP@0.5:0.95 trên cả hai tập; tuy nhiên, mức đánh đổi này được chấp nhận theo tiêu chí đã nêu vì YOLOv8s vẫn vượt mục tiêu mAP@0.5 và nhanh hơn YOLOv8m 65,44%.')


footer=sec.footer.paragraphs[0];footer.alignment=Align.CENTER
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
out=BASE/'4.6.docx';d.save(out)
check=Document(out)
assert len(check.tables)==4 and len(check.inline_shapes)==1
assert not any('4.6.1' in z.text for z in check.paragraphs)
for t,expected in zip(check.tables,expected_tables):
    assert [[c.text for c in row.cells] for row in t.rows[1:]]==expected
print('Saved',out,'with exactly 4 tables, one comparison figure, and all table cells verified.')
