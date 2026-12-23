"""Local-only file and navigation checks."""
import re,os,sys
from pathlib import Path
from bs4 import BeautifulSoup
from urllib.parse import unquote,urlsplit
from xml.etree import ElementTree as ET
from collections import Counter
import hashlib
R=Path(os.environ['SR']);G=Path(os.environ['SG']);M=G.parent.parent;C=Path(os.environ['SX'])
E=M/'experiments/10_loop_mechanisms/E21_semantic_write'
H=M/'problem_anchors/10_loop_mechanisms/H21_semantic_write'
me=Path('.research/memory/conversations/1218-loop-transformer-的-kv专家与表征演化机制分析/continuation.md')
live=('draft' not in sys.argv)
errors=[];count=0
docs=[*H.glob('*.md'),*E.glob('*.md'),*G.glob('*.md'),*R.glob('*.md'),R/'index.html',R.parent.parent/'README.md',me]
for p in docs:
    src=p.read_text()
    assert '\ufffd' not in src,p
    if p.suffix=='.md':
        links=re.findall(r'\]\(([^)]+)\)',src)
    else:
        html=BeautifulSoup(src,'html.parser')
        assert len(html.select('#item option'))==256
        assert len(html.select('#selectModel option'))==6
        ids=[e['id'] for e in html.select('[id]')]
        assert len(ids)==len(set(ids))
        assert not html.select('script[src],link[rel=stylesheet],img[src]')
        links=[a['href'] for a in html.select('a[href]')]
        assert all(not urlsplit(i).scheme for i in links)
        for lnk in links:
            if lnk.startswith('#') and lnk[1:] not in ids:errors.append((p,lnk))
        print('embedded figures',len(html.select('svg')),'panels',len(html.select('section')))
    for lnk in links:
        dest=urlsplit(lnk)
        if dest.scheme or not dest.path:continue
        count+=1
        target=p.parent/unquote(dest.path)
        if not target.exists():
            if not(live or (target.suffix not in ('.png','.pdf','.sha256') and target.name not in ('summary.md','detailed.md'))):continue
            errors.append((p.name,lnk))
        elif dest.fragment.startswith('L')and dest.fragment[1:].isnumeric():
            if len(target.read_text().splitlines())<int(dest.fragment[1:]):errors.append((p.name,lnk))
for v in sorted(R.glob('*.svg')):
    root=ET.parse(v).getroot()
    assert root.find('{http://www.w3.org/2000/svg}title').text
    assert not re.search('[一-龥]',v.read_text())
    if live:assert v.with_suffix('.png').read_bytes()[:8]==b'\x89PNG\r\n\x1a\n'
print('checked',count,'local paths in',len(docs),'files. errors',len(errors))
for x in errors[:20]:print(x)
if live:
    assert len(list(R.glob('*.pdf')))==2
    assert len(list(R.glob('*.svg')))==len(list(R.glob('*.png')))==20
    assert len(html.select('#itemStep option'))==2
    assert '尚未计入' not in (R/'index.html').read_text()
assert not errors
