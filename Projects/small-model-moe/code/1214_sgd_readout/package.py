"""Merge checked vector masters and embed speaker notes. Notes stay editable in PowerPoint."""
from readback import dest,w,sysroot
from pathlib import Path
import hashlib,re,csv
from zipfile import ZipFile,ZIP_DEFLATED
from io import BytesIO
import xml.etree.ElementTree as ET
import pymupdf as fitz
from lxml.etree import SubElement
from pptx import Presentation
from pptx.oxml.ns import qn
from pptx.util import Pt
fig=dest/'figures'
src=(dest/'notes.md').read_text()
short=src.split('## 一分钟发言')[1].split('## 逐页讲解')[0].strip().split('\n\n')
extra=src.split('\n### ')[1:]
assert len(extra)==8 and len(short)==3
p=Presentation()
p.core_properties.title='共享注意力在什么条件下会拖慢长尾学习'
p.core_properties.author='表征分析'
p.slide_width=Pt(960);p.slide_height=Pt(540)
images=[]
with fitz.open() as doc:
    toc=[]
    for i in range(1,9):
        with fitz.open(fig/f'{i:02d}.pdf') as d:
            assert len(d)==1
            page=d[0]
            assert abs(page.rect.width/page.rect.height-16/9)<.003
            assert '\ufffd' not in page.get_text()
            expected=ET.parse(fig/f'{i:02d}.svg').getroot()
            title=expected[0].text
            clean=lambda x:re.sub(r'\s','',x)
            assert clean(title) in clean(page.get_text()),(i,title)
            doc.insert_pdf(d)
            toc.append([1,title,i])
        path=fig/f'{i:02d}.png'
        pic=path.read_bytes()
        script=((short[i-1].replace('**','')+'\n\n') if i<=3 else '')+extra[i-1].strip()
        assert extra[i-1].startswith(f'{i:02d}')
        images.append((hashlib.sha256(pic).hexdigest(),script))
        slide=p.slides.add_slide(p.slide_layouts[6])
        slide.name=title
        a=slide.shapes.add_picture(BytesIO(pic),0,0,p.slide_width,p.slide_height)
        a.name=title
        a._element.nvPicPr.cNvPr.set('descr',title+'。'+expected[1].text)
        slide.notes_slide.notes_text_frame.text=script
    doc.set_toc(toc)
    doc.set_metadata({'title':p.core_properties.title,'author':'表征分析'})
    doc.save(dest/'meeting.pdf',garbage=4,deflate=True)
    doc.select([0,1,2]);doc.set_toc(toc[:3])
    doc.save(dest/'one-minute.pdf',garbage=4,deflate=True)
root=p._element
rid=[e.get(qn('r:id')) for e in root.find(qn('p:sldIdLst'))]
cust=SubElement(root,qn('p:custShowLst'))
root.insert_element_before(cust,'p:photoAlbum','p:custDataLst','p:kinsoku','p:defaultTextStyle','p:modifyVerifier','p:extLst')
def route(k,name,indices):
    sub=SubElement(cust,qn('p:custShow'),name=name,id=str(k))
    sn=SubElement(sub,qn('p:sldLst'))
    for j in indices:SubElement(sn,qn('p:sld'),{qn('r:id'):rid[j-1]})
route(1,'一分钟主讲',[1,2,3]);route(2,'主讲与拆分成本',[1,4,5,6,2,8,3,7])
p.save(dest/'meeting.pptx')
for file,num in [('one-minute.pdf',3),('meeting.pdf',8)]:
    with fitz.open(dest/file) as doc:
        assert len(doc)==len(doc.get_toc())==num
        for i,page in enumerate(doc,1):
            with fitz.open(fig/f'{i:02d}.pdf') as ref:
                assert page.get_pixmap().samples==ref[0].get_pixmap().samples
        print(file,num,'matched original vector pages')
q=Presentation(dest/'meeting.pptx')
assert len(q.slides)==8
for s,(checksum,txt) in zip(q.slides,images):
    assert s.notes_slide.notes_text_frame.text==txt and hashlib.sha256(s.shapes[0].image.blob).hexdigest()==checksum
assert [len(show[0]) for show in q._element.find(qn('p:custShowLst'))]==[3,8]
with ZipFile(dest/'meeting.pptx') as z:assert z.testzip() is None
print('notes and deck OK')

