from pathlib import Path
import os, re, json, csv, zipfile, struct, hashlib
import xml.etree.ElementTree as ET
from collections import Counter
base=Path(__file__).resolve().parent
os.chdir(base)
svgs=list(Path('figures').glob('*.svg'))
assert len(svgs)==len(list(Path('figures').glob('*.png')))==109
body=Path('index.html').read_text()
for p in svgs:
 s=p.read_text()
 assert s in body, p
 el=ET.fromstring(s)
 assert all(not re.search('[\u4e00-\u9fff]',v) for v in el.itertext())
 png=p.with_suffix('.png').read_bytes()
 assert png[:8]==b'\x89PNG\r\n\x1a\n' and struct.unpack('>II',png[16:24])==(int(el.get('width'))*2,int(el.get('height'))*2),p
ids=re.findall(' id="([^"]+)"',body)
assert len(ids)==len(set(ids))
assert set(re.findall('href="#([^"]+)"',body))<=set(ids)
assert re.findall('<h2>[^<]+</h2>',body)
for n in ['README.md','manuscript.md']:
 for a in re.findall(r'\]\(([^)]+)\)',Path(n).read_text()):
  if a.startswith('https://'): continue
  assert Path(a.split('#')[0]).is_file(),a
r=list(csv.DictReader(open('literature.csv',encoding='utf-8-sig')))
assert len(r)==len({x['id'] for x in r})==len({x['url'] for x in r})==90
assert all(x['url'] in body for x in r)
b=Path('references.bib').read_text()
bibkeys=set(re.findall('@misc{([^,]+),',b))
tex=Path('sections.tex').read_text()
cites={k for match in re.findall(r'\\cite{([^}]+)}',tex) for k in match.split(',')}
assert len(cites)==42 and len(bibkeys)==90 and cites<=bibkeys
assert b.count('{')==b.count('}')
assert '[@' not in body and '†' not in b
print('Verified',len(svgs),'figure pairs,',len(cites),'manuscript citations,',len(bibkeys),'BibTeX entries.')
print(Counter(a['access'] for a in r))
files=sorted([p for p in Path('.').rglob('*') if p.is_file() and p.suffix not in ['.zip','.pyc'] and p.name!='SHA256SUMS' and not p.name.startswith('preview')])
sha=Path('SHA256SUMS')
sha.write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p)+'\n' for p in files))
name='loop_atlas.zip'
with zipfile.ZipFile(name,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in [*files,sha]:z.write(p,'loop_atlas/'+str(p))
with zipfile.ZipFile(name) as z:
 assert z.testzip() is None
 for p in files:
  assert z.read('loop_atlas/'+str(p))==p.read_bytes()
 print(len(z.namelist()),'entries in',name,Path(name).stat().st_size,'bytes')

