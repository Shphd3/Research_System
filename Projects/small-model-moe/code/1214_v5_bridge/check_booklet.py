"""Attach an outline, give a short three-page reading copy, and check the actual printed deck."""
from briefing import *
import pymupdf as pdf
from collections import Counter
def main():
    target=DEST/'brief.pdf'
    refs=[1,13,22]
    doc=pdf.open(target)
    assert len(doc)==len(deck)==33
    toc=[]
    sections={1:'真实测量',10:'公式与敏感性',19:'中文合成验证',26:'当前判断',27:'答疑与来源'}
    for i,(key,short,*_) in enumerate(deck,1):
        if i in sections:toc.append([1,sections[i],i])
        toc.append([2,f'{i:02}　{short}',i])
    if not doc.get_toc():
        doc.set_toc(toc)
        v=doc.metadata
        v.update(subject='QKV 梯度、训练门槛和中文合成验证',author='长尾学习研究组会')
        doc.set_metadata(v)
        out=doc.tobytes(garbage=3,deflate=True)
        doc.close()
        doc=pdf.open(stream=out,filetype='pdf')
        assert len(doc)==len(deck) and len(doc.get_toc())==len(toc)
        target.write_bytes(out)
    other=pdf.open()
    for i in refs:other.insert_pdf(doc,from_page=i-1,to_page=i-1)
    other.set_toc([[1,deck[i-1][1],k+1] for k,i in enumerate(refs)])
    other.set_metadata({'title':'长尾学习与注意力更新 · 一分钟组会','subject':'原演示的第 1、13、22 页'})
    small=DEST/'short.pdf'
    small.write_bytes(other.tobytes(garbage=4,deflate=True))
    other.close();doc.close()
    problems=[]
    for name,paths in [('brief.pdf',range(1,34)),('short.pdf',refs)]:
        with pdf.open(DEST/name) as p:
            assert len(p)==len(paths)
            assert len(p.get_toc())==(38 if name=='brief.pdf' else 3)
            for page,num in zip(p,paths):
                val=''.join(page.get_text().split())
                assert f'{num:02}/33' in val and '要点' in val and len(val)>115,(num,len(val))
                assert '�' not in val and '□' not in val
                assert abs(page.rect.width-960)<1 and abs(page.rect.height-585)<1
                for box in page.get_text('blocks'):
                    if min(box[:2])<-1 or box[2]>962 or box[3]>587:problems.append((num,list(box[:4])))
                if name=='brief.pdf' and num in [1,6,13,16,21,22,26,31,32]:
                    page.get_pixmap(matrix=pdf.Matrix(.86,.86),alpha=False).save(Path(os.environ['WORK'])/'preview'/f'pdf{num}.png')
            print(name,len(paths),len(p.get_toc()),'bookmarks')
    assert not problems,problems
    # Check slide figures are SVG masters with print and high-resolution copies.
    import struct
    keys=[k for k,*a in deck if k not in ['decision','sources','rules']]
    files=list((DEST/'figures').glob('*.svg'));assert {k.stem for k in files}==set(keys)
    for path in files:
        ET.parse(path)
        dat=path.with_suffix('.png').read_bytes()
        assert dat[:8]==b'\x89PNG\r\n\x1a\n'
        assert struct.unpack('>II',dat[16:24])==(3200,1600)
        i=dat.index(b'pHYs')
        assert struct.unpack('>IIB',dat[i+4:i+13])==(11811,11811,1)
        with pdf.open(path.with_suffix('.pdf')) as s:
            assert len(s)==1 and len(s[0].get_text())>70
    print(len(files),'figure triplets. No clipped text.')
if __name__=='__main__':main()
