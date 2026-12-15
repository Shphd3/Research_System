"""Package the checked PDF pages and the HTML presenter's scripts. No network."""
import hashlib
import re
from pathlib import Path
from zipfile import ZipFile
from lxml.etree import SubElement
import pymupdf as fitz
from pptx import Presentation
from pptx.oxml.ns import qn
from pptx.util import Pt
from io import BytesIO
from briefing import DEST,HERE,deck

source=(HERE/'deck.html').read_text()
notes={int(n):message for n,message in re.findall(r"^\s*(\d+):'([^']+)'", source.split('const oneMinute={')[1].split('}')[0],re.M)}
routes=re.search(r'routes=\{short:\[([0-9,]+)\],normal:\[([0-9,]+)\]',source)
shows={name:list(map(int,indices.split(','))) for name,indices in zip(('一分钟','五分钟'),routes.groups())}
assert list(notes)==shows['一分钟']==[1,13,22] and len(shows['五分钟'])==19
f=fitz.open(DEST/'brief.pdf')
assert len(f)==len(deck)==33
p=Presentation()
p.slide_width=Pt(f[0].rect.width)
p.slide_height=Pt(f[0].rect.height)
p.core_properties.title='注意力更新怎样影响长尾学习'
p.core_properties.author='表征分析'
p.core_properties.subject='实测、公式与自然语言合成验证'
p.core_properties.comments='沿用原版页码。自定义放映中可选择一分钟或五分钟。'
refs=[]
for i,(page,(key,title,point,note,sec)) in enumerate(zip(f,deck),1):
    assert page.rect==f[0].rect
    slide=p.slides.add_slide(p.slide_layouts[6])
    slide.name=f'{i:02d}　{title}'
    data=page.get_pixmap(matrix=fitz.Matrix(2.8,2.8),alpha=False).tobytes('png')
    img=slide.shapes.add_picture(BytesIO(data),0,0,p.slide_width,p.slide_height)
    img.name=title
    info=img._element.nvPicPr.cNvPr
    info.set('descr',point)
    info.set('title',title)
    script=f'第 {i} 页　{title}\n\n'
    if i in notes:script+='一分钟\n'+notes[i]+'\n\n详细讲法\n'
    script+=note+f'\n\n参见《推导和检验》第 {sec} 节。'
    slide.notes_slide.notes_text_frame.text=script
    refs.append((hashlib.sha256(data).digest(),script,title))
root=p._element
rid=[e.get(qn('r:id')) for e in root.find(qn('p:sldIdLst'))]
cust=SubElement(root,qn('p:custShowLst'))
root.insert_element_before(cust,'p:photoAlbum','p:custDataLst','p:kinsoku','p:defaultTextStyle','p:modifyVerifier','p:extLst')
for k,(name,indices) in enumerate(shows.items(),1):
    sub=SubElement(cust,qn('p:custShow'),name=name,id=str(k))
    sn=SubElement(sub,qn('p:sldLst'))
    for j in indices:SubElement(sn,qn('p:sld'),{qn('r:id'):rid[j-1]})
path=DEST/'brief.pptx'
p.save(path)
with ZipFile(path) as z:assert not z.testzip()
q=Presentation(path)
assert len(q.slides)==len(f)
for i,(slide,(h,script,title)) in enumerate(zip(q.slides,refs),1):
    assert len(slide.shapes)==1
    sh=slide.shapes[0]
    assert sh.name==title and sh.left==sh.top==0 and sh.width==q.slide_width and sh.height==q.slide_height
    assert h==hashlib.sha256(sh.image.blob).digest()
    assert slide.notes_slide.notes_text_frame.text==script
for show in q._element.find(qn('p:custShowLst')):
    assert [rid.index(e.get(qn('r:id')))+1 for e in show[0]]==shows[show.get('name')]
print('PPTX ok',len(q.slides),len(shows),sh.image.size,path.stat().st_size)
