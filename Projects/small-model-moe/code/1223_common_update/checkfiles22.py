import os,re,pathlib,urllib.parse,xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image
from html.parser import HTMLParser
class Html(HTMLParser):
    def __init__(self):
        super().__init__();self.links=[];self.ids=[]
    def handle_starttag(self,tag,attr):
        d=dict(attr)
        if 'id' in d:self.ids.append(d['id'])
        if tag=='a':self.links.append(d['href'])
R=Path(os.environ['XR']);E=Path(os.environ['XE'])
P=E.parents[1]
fs=[R/'组会简稿.md',R/'深度研究.md',R/'original.html',R/'index.html',R.parents[1]/'README.md',E/'log.md',P/'problem_anchors/10_loop_mechanisms/H22_common_update/anchor_cn.md',*(P/'experiments/10_loop_mechanisms/E22_common_update').glob('*.md')]
n=0;fail=[]
for file in fs:
    raw=file.read_text()
    if file.suffix=='.html':
        h=Html();h.feed(raw)
        links=h.links
        assert all(k[1:] in h.ids for k in links if k.startswith('#'))
    else:links=re.findall(r'\]\(([^)\n]+)\)',raw)
    for k in links:
        if k.startswith(('http','#','mailto:')):continue
        u=urllib.parse.unquote(k.split('#')[0])
        if not (file.parent/u).exists():fail.append((file.name,u))
        n+=1
for name in R.glob('*.svg'):
    ET.parse(name)
    with Image.open(name.with_suffix('.png')) as im:
        assert im.width>=1080;im.verify()
print('links',n,'failures',fail);assert not fail
