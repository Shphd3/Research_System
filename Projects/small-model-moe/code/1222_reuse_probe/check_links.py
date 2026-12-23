from brief import *
from html.parser import HTMLParser
import re
class Links(HTMLParser):
 def __init__(self):
  super().__init__(); self.hrefs=[]; self.ids=set()
 def handle_starttag(self,tag,attrs):
  attrs=dict(attrs)
  if tag=='a':self.hrefs.append(attrs['href'])
  if 'id' in attrs:self.ids.add(attrs['id'])
def verify():
 h=Links();html=(out/'index.html').read_text();h.feed(html)
 for path in h.hrefs:
  if path.startswith('#'):assert path[1:] in h.ids,path
  else:assert (out/path).resolve().exists(),path
 assert not re.search(r'\b(?:nan|inf|TODO|placeholder)\b',html,re.I)
 for path in L.glob('*.md'):
  for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
   assert (L/link.split('#',1)[0]).resolve().exists(),str(path)+':'+link
 for name in ['decomposition','updates','interaction']:
  assert (out/(name+'.svg')).read_text()in html
  assert (out/(name+'.png')).stat().st_size>1024
 for q in [3000,6000,15259]:
  for arm,cn in [('base','B'),('reuse','R')]:
   f=read(O/f'{arm}{q}_by_module.csv')
   for row in f:
    close(float(row['shared_size'])**2+float(row['other_size'])**2,.01**2,1e-10)
    for z in ['H','T']:
     close(float(row['shared_'+z])+float(row['other_'+z])+float(row['interaction_'+z]),row['all_'+z])
   close(np.mean([float(r['all_T'])for r in f]),direct(q,'delta_T')[arm],1e-6)
 for m in ['top1','top5','within_top1','within_top5']:
  rs=tab('p2_ranks',15259)
  def a(k):return float(find(rs,measure=m,condition=k)['estimate'])
  close(a('R_on-B_off'),point(15259,k=m)['delta'])
  close(a('R_on-B_on')+a('B_on-B_off'),a('R_on-B_off'))
  close(a('R_off-B_off')+a('R_on-R_off'),a('R_on-B_off'))
 print('Verified',len(h.hrefs),'HTML links and all local Markdown links. Raw ranking, module step and plot identities pass.')
if __name__=='__main__':verify()
