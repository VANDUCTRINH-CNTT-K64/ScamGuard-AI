from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from xml.sax.saxutils import escape

BASE = Path(__file__).parent
OUT = BASE.parent.parent / "outputs"
OUT.mkdir(exist_ok=True)

def make_docx(filename, title, text):
    ps = [f"<w:p><w:r><w:rPr><w:b/><w:sz w:val='36'/></w:rPr><w:t>{escape(title)}</w:t></w:r></w:p>"]
    for line in text.splitlines():
        if not line.strip(): continue
        ps.append(f"<w:p><w:r><w:t xml:space='preserve'>{escape(line)}</w:t></w:r></w:p>")
    doc = "<w:document xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'><w:body>" + ''.join(ps) + "<w:sectPr/></w:body></w:document>"
    types = "<Types xmlns='http://schemas.openxmlformats.org/package/2006/content-types'><Default Extension='rels' ContentType='application/vnd.openxmlformats-package.relationships+xml'/><Default Extension='xml' ContentType='application/xml'/><Override PartName='/word/document.xml' ContentType='application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml'/></Types>"
    rel = "<Relationships xmlns='http://schemas.openxmlformats.org/package/2006/relationships'><Relationship Id='rId1' Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument' Target='word/document.xml'/></Relationships>"
    with ZipFile(OUT / filename, 'w', ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml', types); z.writestr('_rels/.rels', rel); z.writestr('word/document.xml', doc)

def make_pptx(text):
    sections=[]
    for line in text.splitlines():
        if line.startswith('## '): sections.append([line[3:], []])
        elif line.startswith('- ') and sections: sections[-1][1].append(line[2:])
    ct = ["<Types xmlns='http://schemas.openxmlformats.org/package/2006/content-types'><Default Extension='rels' ContentType='application/vnd.openxmlformats-package.relationships+xml'/><Default Extension='xml' ContentType='application/xml'/><Override PartName='/ppt/presentation.xml' ContentType='application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml'/>"]
    slides=[]
    for i,(head,bs) in enumerate(sections,1):
        ct.append(f"<Override PartName='/ppt/slides/slide{i}.xml' ContentType='application/vnd.openxmlformats-officedocument.presentationml.slide+xml'/>")
        txt=escape(head+'\\n'+'\\n'.join('• '+b for b in bs))
        slides.append(f"<p:sld xmlns:p='http://schemas.openxmlformats.org/presentationml/2006/main' xmlns:a='http://schemas.openxmlformats.org/drawingml/2006/main'><p:cSld><p:spTree><p:sp><p:txBody><a:bodyPr/><a:p><a:r><a:t>{txt}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>")
    ct.append('</Types>')
    pres="<p:presentation xmlns:p='http://schemas.openxmlformats.org/presentationml/2006/main'><p:sldIdLst>"+''.join(f"<p:sldId id='{255+i}'/>" for i in range(len(slides)))+"</p:sldIdLst></p:presentation>"
    with ZipFile(OUT/'scamguard_slides.pptx','w',ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml',''.join(ct)); z.writestr('ppt/presentation.xml',pres)
        for i,s in enumerate(slides,1): z.writestr(f'ppt/slides/slide{i}.xml',s)

make_docx('scamguard_bao_cao.docx','Báo cáo ScamGuard AI',(BASE/'REPORT.md').read_text(encoding='utf-8'))
make_docx('scamguard_chung_minh_ly_thuyet.docx','Chứng minh lý thuyết Đề tài 2',(BASE/'report_theory.md').read_text(encoding='utf-8'))
make_pptx((BASE/'slides_outline.md').read_text(encoding='utf-8'))
print('Đã tạo 3 tệp trong', OUT)
