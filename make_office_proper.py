from pathlib import Path
from docx import Document
from pptx import Presentation
from pptx.util import Inches, Pt

BASE=Path(__file__).parent; OUT=BASE.parent.parent/'outputs'; OUT.mkdir(exist_ok=True)
def add_doc(src,name,title):
    d=Document(); d.add_heading(title,0)
    for line in (BASE/src).read_text(encoding='utf-8').splitlines():
        if not line.strip(): continue
        if line.startswith('# '): d.add_heading(line[2:],1)
        elif line.startswith('## '): d.add_heading(line[3:],2)
        elif line.startswith('### '): d.add_heading(line[4:],3)
        elif line.startswith('- '): d.add_paragraph(line[2:],style='List Bullet')
        else: d.add_paragraph(line)
    d.save(OUT/name)
add_doc('REPORT.md','scamguard_bao_cao.docx','Báo cáo ScamGuard AI')
add_doc('report_theory.md','scamguard_chung_minh_ly_thuyet.docx','Chứng minh lý thuyết Đề tài 2')
r=Presentation(); r.slide_width=Inches(13.333); r.slide_height=Inches(7.5)
sections=[]
for line in (BASE/'slides_outline.md').read_text(encoding='utf-8').splitlines():
    if line.startswith('## '): sections.append([line[3:],[]])
    elif line.startswith('- ') and sections: sections[-1][1].append(line[2:])
for head,items in sections:
    s=r.slides.add_slide(r.slide_layouts[1]); s.shapes.title.text=head
    tf=s.placeholders[1].text_frame; tf.clear()
    for i,item in enumerate(items):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph(); p.text=item; p.font.size=Pt(22)
r.save(OUT/'scamguard_slides.pptx')
print('done')
