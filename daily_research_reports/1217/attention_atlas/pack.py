from pathlib import Path
import re,csv,json,zipfile
from PIL import Image
from xml.etree import ElementTree as ET
p=Path(__file__).resolve().parent
papers=sorted(p.glob('[0-9][0-9]_*.svg'));assert len(papers)==13
def archive(path):
 x=path.read_bytes();assert b'/Subtype /Image' not in x and b'DejaVuSans' in x
 return len(re.findall(br'/Type /Page\b',x))
assert archive(p/'paper_figures.pdf')==13
src=(p/'index.html').read_text()
data=json.JSONDecoder().raw_decode(src.split('const records=',1)[1])[0]
assert len(data)==len(json.loads((p/'architectures.json').read_text()))
print('catalogue',len(data))
font=next(ET.parse(papers[0]).getroot().iter('{http://www.w3.org/2000/svg}style')).text
with zipfile.ZipFile(p/'attention_atlas.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as z:
 for path in papers:
  ET.parse(path)
  assert archive(path.with_suffix('.pdf'))==1
  with Image.open(path.with_suffix('.png')) as im:
   assert all(abs(x-300)<.1 for x in im.info['dpi']) and im.width==2175
  for suf in ['.svg','.pdf','.png']:
   f=path.with_suffix(suf);z.write(f,'figures/'+f.name)
 for f in ('index.html','paper_figures.pdf','language.csv','synthetic.csv','recalculated_percent.csv','example.csv','architectures.json','README.md','build.py','book.cjs','render.cjs','pack.py'):
  z.write(p/f,f)
 for k,(svg,_,note,mode,m) in data.items():
  svg=svg.replace('</title>','</title><style>'+font+'</style>')
  ET.fromstring(svg);z.writestr('variants/'+k+'.svg',svg)
with zipfile.ZipFile(p/'attention_atlas.zip')as z:
 assert z.testzip() is None;print('archive',len(z.namelist()))

