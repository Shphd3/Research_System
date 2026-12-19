"""Prove that the deck renders without rasterizing the experimental charts."""
from pathlib import Path
import pymupdf as pdf
import sys,json
folder,check=map(Path,sys.argv[1:])
meta=json.loads((folder/'deck.json').read_text())
doc=pdf.open(folder/'meeting.pdf')
assert len(doc)==len(meta['findings'])+3
stats=[]
for i,p in enumerate(doc):
    text=p.get_text()
    assert len(text)>64 and '\ufffd' not in text and '\0' not in text
    if 0<i<len(doc)-2:assert len(p.get_drawings())>12 and len(p.get_images())==0
    assert len(p.get_fonts())>=2
    p.get_pixmap(matrix=pdf.Matrix(.9,.9)).save(check/f'p{i+1:02}.png')
    stats.append(dict(page=i+1,draws=len(p.get_drawings()),fonts=len(p.get_fonts()),letters=len(text)))
(check/'vectors.json').write_text(json.dumps(stats,indent=2))
print('checked',len(doc),'pages of vector PDF')
