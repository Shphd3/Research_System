"""Scale Chromium output to a 7.5-inch vector PDF and render true 300 dpi PNG, then inspect."""
import sys,json
from pathlib import Path
import pymupdf as pdf
from PIL import Image
from xml.etree import ElementTree as ET
def art(source,stage):
    rows=[]
    for svg in sorted(source.glob('*.svg')):
        tag=svg.stem
        box=ET.parse(svg).getroot()
        w=float(box.attrib['width']);h=float(box.attrib['height'])
        with pdf.open(stage/(tag+'.pdf')) as f, pdf.open() as final:
            assert f.page_count==1,(tag,f.page_count)
            sheet=final.new_page(width=540,height=540*h/w)
            sheet.show_pdf_page(sheet.rect,f,0)
            final.set_metadata(dict(title=box.attrib['aria-label'],subject='Controlled language model experiment, grouped by independent worlds'))
            final.save(source/(tag+'.pdf'),garbage=4,deflate=True)
        with pdf.open(source/(tag+'.pdf')) as g:
            p=g[0];vector=len(p.get_drawings())
            strings=p.get_text().strip()
            assert vector>=6 and len(p.get_fonts()) and len(strings)>32,(svg,vector,strings)
            assert '\ufffd' not in strings and '\x00' not in strings
            p.get_pixmap(dpi=300,alpha=False).save(source/(tag+'.png'))
            p.get_pixmap(dpi=125,alpha=False).save(stage/(tag+'.png'))
            with Image.open(source/(tag+'.png')) as img:
                assert img.width==2250 and abs(img.info['dpi'][0]-300)<0.2
                rows.append(dict(name=tag,pdf_paths=vector,pdf_fonts=len(p.get_fonts()),characters=len(strings),width=img.width,height=img.height,dpi=img.info['dpi'][0]))
    (stage/'paper-checks.json').write_text(json.dumps(rows,indent=2))
    print('verified 300 dpi + vector text + labels',len(rows))
if __name__=='__main__':art(Path(sys.argv[1]),Path(sys.argv[2]))
