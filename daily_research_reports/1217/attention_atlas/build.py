"""Rebuild from archived prediction summaries. Run in the figure folder."""
from pathlib import Path
import csv,json,base64,io,html,math,statistics,copy
from fontTools import subset
from fontTools.ttLib import TTFont
from PIL import ImageFont
P=Path(__file__).resolve().parent
E=Path('/data/250010109/MoE_Router/experiments/1217_unet_moe')
C=Path('/data/250010109/Research_System/Projects/small-model-moe/code/1217_unet_moe')
A=E/'analysis'
def rows(f):return list(csv.DictReader(f.open()))
def js(f):return json.loads(f.read_text())
def save(f,t): (P/f).write_text(t)
def write(f,data):
 with (P/f).open('w') as out:
  w=csv.DictWriter(out,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
def avg(x):return statistics.mean(map(float,x))
nat={};configs={};nraw=[]
for n in ('n1','n2'):
 if not (A/n/'scores.csv').exists():continue
 conf=js(A/n/(n+'.json')); d={}
 for row in rows(A/n/'scores.csv'):
  if row['metric']!='nll':continue
  k=row['model'];b=row['bucket']
  v=d.setdefault(k,{})
  v[b]=float(row['mean']);v['n_'+b]=int(row['n']);v['s_'+b]=row['per_seed']
 for m in conf['models']:
  k=m['label']
  opts=conf['base']|m
  configs[n,k]=opts
  assert k in d
  a=[x for x in rows(A/n/'cells.csv') if x['model']==k]
  assert len(a)==len(conf['worlds']) and abs(avg(r['nll'] for r in a)-d[k]['all'])<1e-6
  nraw.append(dict(run=n,model=k,params=a[0]['params'],seconds=avg(r['training_seconds'] for r in a),**d[k],arch=json.dumps(opts)))
 nat[n]=d
if 'n2' not in nat:
 run='n2';d={};base=E/'remote/n2';cfg=js(base/'release/n2.json')
 for i,mod in enumerate(cfg['models']):
  k=mod['label'];opts=cfg['base']|mod;configs[run,k]=opts
  r=[js(base/f'results/train/{s}_base_{i:02d}_{k}/metrics.json')for s in cfg['worlds']]
  assert all(a['evals'][-1]['step']==2048 and a['evals'][-1]['tokens']==16777216 and a['final'] for a in r)
  z=[a['evals'][-1]['tail'] for a in r];v={}
  for b in ('all','tail_first','tail_seen','tail','first'):
   t='' if b=='all' else b+'_';vals=[a[t+'nll']for a in z]
   v[b]=avg(vals);v['n_'+b]=z[0][t+'n'];v['s_'+b]=json.dumps(vals)
   assert v['n_'+b]==z[1][t+'n']==nat['n1']['std_aux']['n_'+b]
  d[k]=v
  nraw.append(dict(run=run,model=k,params=r[0]['info']['params'],seconds=avg(a['seconds'] for a in r),**v,arch=json.dumps(opts)))
 nat[run]=d


write('language.csv',nraw)
syn={};sraw=[]
keys='min_orig min_before H_pre_parent_policy H_auc_held L_auc_held H_joint_tail_flip H_late_tail_held H_late_tail_flip H_late_parent_policy min_retained min_review old_ok'.split()
for u in 'u7 u8 u9 u10 u11f u12f u13 u14f u15 u16f u17 u18f u18c u19 u20f u21 u22 u23 u24 u25 u26 u27p u27b u28 u29 u30a u30b u30n u30d u30p u31 u32'.split():
 f=A/u/'worlds.csv'
 if not f.exists():continue
 for r in rows(f):
  if not all(t in r for t in keys):continue
  k=u,int(r['world']),r['label']
  syn[k]={t:float(r[t])*100 for t in keys}
  sraw.append(dict(run=u,world=k[1],model=k[2],**{t:r[t] for t in keys}))
write('synthetic.csv',sraw)
N='#162B42';blue='#16558C';teal='#097972';amb='#AE5514';gray='#50657A';slate='#708296';grid='#CBD7DF';pale='#F1F5F8';ink='#FFFFFF';vio='#655090'
tint={blue:'#E6F0FB',teal:'#DDF3EF',amb:'#FFF0DE',gray:pale,slate:pale,N:pale,vio:'#F1ECFA'}
fontsdir=Path('/usr/local/lib/python3.10/dist-packages/matplotlib/mpl-data/fonts/ttf')
fs=[fontsdir/('DejaVuSans'+v+'.ttf') for v in ['','-Bold']]
def fontcss(paths,chars,family):
 result=''
 for i,p in enumerate(paths):
  font=TTFont(p);o=subset.Options();o.drop_tables+=['FFTM'];s=subset.Subsetter(options=o);s.populate(text=chars);s.subset(font)
  font.flavor='woff';b=io.BytesIO();font.save(b)
  result+='@font-face{font-family:'+family+';font-weight:'+str(400+300*i)+';src:url(data:font/woff;base64,'+base64.b64encode(b.getvalue()).decode()+') format("woff")}'
 return result
font=fontcss(fs,''.join(chr(i) for i in range(32,128))+'×·÷–—−→↓↑ᵀₕ√ΣΔαβγθ⊙∥≤≥¹²λ≈′⁄∈','Atlas')
fm=[ImageFont.truetype(str(p),100) for p in fs]
names=[]; figs={}
def fmt(s):return str(s).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')
class G:
 def __init__(self,name,title,h,w=1200):
  self.name=name;self.title=title;self.w=w;self.h=h;self.items=[];self.add=self.items.append;self.rect(0,0,w,h,ink,0)
 def rect(self,x,y,w,h,c,r=7,stroke='none',sw=1.6):
  self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}" stroke="{stroke}" stroke-width="{sw}"/>')
 def t(self,x,y,s,size=21,color=N,b=0,a='middle',limit=0):
  s=str(s).replace('   ','  ');wid=fm[b].getlength(s)*size/100
  if limit and wid>limit:size=round(size*limit/wid,2)
  self.add(f'<text x="{x}" y="{y}" text-anchor="{a}" font-size="{size}" font-weight="{400+300*b}" fill="{color}">{fmt(s)}</text>')
 def l(self,x,y,s,*a,**kw): self.t(x,y,s,*a,**kw,a='start')
 def path(self,d,c=gray,w=2.4,dash=''):
  self.add(f'<path d="{d}" stroke="{c}" stroke-width="{w}" fill="none" stroke-linejoin="round" stroke-linecap="round" stroke-dasharray="{dash}"/>')
 def ar(self,*pts,c=gray,w=2.6,arr=True):
  self.path('M'+' L'.join(f'{x} {y}' for x,y in pts),c,w)
  if arr:
   x,y=pts[-1];a,b=pts[-2];ang=math.degrees(math.atan2(y-b,x-a))
   self.add(f'<path d="M0 0 L-11 -5.5 L-11 5.5Z" fill="{c}" transform="translate({x} {y}) rotate({ang})"/>')
 def dot(self,x,y,r=4,c=gray,edge='none'):
  self.add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" stroke="{edge}" stroke-width="2"/>')
 def plus(self,x,y,c=gray,s='+',r=20):
  self.dot(x,y,r,ink,c); self.t(x,y+7,s,22,c,1)
 def box(self,x,y,w,h,s,sub='',c=blue,sz=22,solid=False):
  self.rect(x-w/2,y-h/2,w,h,c if solid else tint[c],8,c,1.8)
  self.t(x,y+sz*.34-(14 if sub else 0),s,sz,ink if solid else c,1,limit=w-13)
  if sub:self.t(x,y+21,sub,18,ink if solid else N,limit=w-12)
 def band(self,y,s,tag):
  self.rect(23,y,36,34,N,5);self.t(41,y+25,tag,22,ink,1); self.l(74,y+26,s,26,N,1)
 def rule(self,y):self.path(f'M25 {y}H1175',grid,1.6)
 def track(self,x,y,n,c,w=13,h=18,active=()):
  for j in range(n):self.rect(x+(w+4)*j,y,w,h,c if not active or j in active else tint[c],2)
 def src(self,x,y,s,c=gray,w=68):self.box(x,y,w,42,s,c=c,sz=21)
 def svg(self,inline=False):
  return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" role="img" aria-label="{fmt(self.title)}" style="white-space:pre;font-family:Atlas,DejaVu Sans,sans-serif"><title>{fmt(self.title)}</title>'+('' if inline else '<style>'+font+'</style>')+''.join(self.items)+'</svg>'
 def store(self):
  save(self.name+'.svg',self.svg());names.append(self.name);figs[self.name]=self.svg(True)
def trunk(g,strict=False):
 g.band(18,'Two-scale causal encoder' if not strict else 'Two-attention variant','A')
 g.t(1174,43,'T positions   ·   width d   ·   batch axis omitted',18,gray,0,'end')
 g.box(115,122,176,78,'E','token + position',amb)
 g.box(360,122,214,78,'Local attention' if not strict else 'Causal filter','+ FFN   →   F' if not strict else 'depthwise   →   F',blue)
 g.box(596,122,164,78,'Pool ×4','per head',gray)
 g.box(804,122,162,78,'Coarse','causal blocks',blue)
 g.box(1055,122,222,78,'Align   →   C','last complete block',blue)
 for a,b in [(203,253),(467,514),(678,723),(885,944)]:g.ar((a,122),(b,122))
 g.track(41,182,12,amb,9,14);g.track(285,182,12,blue,9,14)
 g.track(523,182,3,slate,46,14);g.track(732,182,3,blue,46,14)
 for j in range(12):g.rect(967+j*15,182,11,14,[grid,blue,teal,vio][(j+1)//4],2)
 g.dot(490,122);g.ar((490,122),(490,242),(704,242))
 g.ar((1056,204),(1056,242),(952,242))
 g.box(828,242,248,55,'M = (F + C) / √2',c=blue,sz=22)
 g.t(592,233,'fine skip',18,gray);g.l(32,250,'E, F, C, M    [T × d]',20,gray,1)
def main():
 g=G('01_lexical_value','Two-scale causal transformer with a lexical value path',837)
 trunk(g);g.rule(290);g.band(311,'Decoder attention','B')
 g.t(1174,336,'Q and K select positions. V carries lexical content.',18,gray,0,'end')
 g.src(66,410,'M',blue);g.src(66,514,'E',amb)
 g.ar((100,410),(166,410),(166,387),(226,387),c=blue)
 g.dot(166,410,c=blue);g.ar((166,410),(166,451),(226,451),c=blue)
 g.ar((100,514),(226,514),c=amb)
 for j,(lab,y) in enumerate(zip(['Q','K','V'],[387,451,514])):
  co=amb if j==2 else blue;g.box(319,y,186,46,lab+' projection',c=co)
 g.ar((412,387),(453,387),(453,398),(493,398),c=blue)
 g.ar((412,451),(453,451),(453,442),(493,442),c=blue)
 g.box(633,420,280,92,'Causal softmax','QKᵀ / √dₕ  +  mask',blue)
 g.ar((412,514),(802,514),(802,451),(828,451),c=amb)
 g.ar((773,420),(828,420),c=blue)
 g.box(912,435,168,91,'Read','mix V, then O',teal)
 g.ar((996,435),(1048,435),c=teal);g.t(1022,420,'A',19,teal,1)
 g.src(1068,373,'M',blue);g.ar((1068,394),(1068,415),c=blue);g.plus(1068,435)
 g.ar((1088,435),(1109,435));g.src(1140,435,'X',teal,60)
 g.t(1027,509,'X = M + A',22,teal,1)
 g.rule(555);g.band(574,'Flat routing and full-state experts','C')
 g.t(1174,599,'Top-2 of four FFNs   ·   selection shown schematically',18,gray,0,'end')
 g.src(67,704,'X',teal)
 g.ar((101,704),(138,704),(138,664),(185,664),c=teal);g.dot(138,704,c=teal)
 g.ar((138,704),(138,751),(185,751),c=teal)
 g.box(294,664,218,59,'Linear router',c=blue);g.box(294,751,218,59,'Expert FFNs',c=teal)
 g.ar((403,664),(455,664),c=blue);g.ar((403,751),(455,751),c=teal)
 for i in range(4):
  x=474+i*46;col=blue if i in [0,2] else grid
  g.rect(x-16,645,32,38,col,4);g.t(x,671,'α'+str(i+1) if i in [0,2] else '0',17,ink if col==blue else gray,1)
  g.rect(x-16,727,32,48,teal if col==blue else grid,4)
  g.t(x,758,str(i+1),19,ink if col==blue else gray,1)
 g.ar((629,664),(667,664),(667,686),(700,686),c=blue);g.ar((629,751),(667,751),(667,727),(700,727),c=teal)
 g.box(790,706,180,92,'Weighted','sum of FFNs',teal);g.ar((880,706),(952,706),c=teal)
 g.src(972,645,'X',teal);g.ar((972,666),(972,686),c=teal);g.plus(972,706)
 g.ar((992,706),(1020,706));g.box(1096,706,152,86,'LM head','RMSNorm first',N,21,True)
 g.l(28,814,'Pre-normalization omitted.  Each FFN applies two linear maps with GELU between them.',18,gray)
 g.store()
main()


def desc(m):
 e=m.get('engine','std');route=m.get('route','flat');stack=m.get('trunk')=='stack'
 if e in ['multiscale','group_route']:
  def pair(s):
   a,b=s.upper().replace('L','E').replace('R','A')
   return a if a==b else a+'|'+b
  q,k,v,exp=[pair(m[t+'src']) for t in 'qkve']
 else:
  q,k=m.get('source','mm').upper()
  v={'merged':'M','fine':'F','lexical':'E'}[m.get('carrier','merged')]
  exp='X' if m.get('use','state')=='state' else 'A'
 r=dict(flat='X',coarse='C',nested='X + C',product='X × C',self='X × X').get(route,route)
 if e=='group_route':
  z={'state':'Xg','read':'Ag','coarse':'Cg','product':'Prod.'}[m['detail']]
  r={'coarse':'C + '+z,'state':'X + '+z,'independent':z,'shared':'X'}[m['prior']]
 if 'cue'in m:r='Cue '+m['cue']['ask'][0].upper()
 if 'guide' in m:
  g=m['guide'];a=[q,k,v]
  for j,key in enumerate(['query','key','value']):
   if g[key]:a[j]+= ('+.5C' if g['mode']=='add' else '×F' if g['mode']=='fscale' else 'Gate' if g['mode']=='candidate' else '×C')
  q,k,v=a
 return q,k,v,r,exp
def panel(g,x,y,lab,m,num='',lett='',small=False):
 q,k,v,r,e=desc(m)
 g.l(x+8,y+28,(lett+'   ' if lett else '')+lab,23,N,1,limit=376)
 if num:g.t(x+565,y+28,num,21,blue,1,'end')
 if m.get('site')=='qk':
  g.src(x+42,y+102,'M',blue)
  g.ar((x+76,y+102),(x+107,y+102));g.box(x+183,y+102,152,68,'Top-2 MoE','M and C' if m.get('route')=='nested' else 'on M',teal,19)
  g.ar((x+259,y+102),(x+288,y+102));g.plus(x+306,y+102,r=18)
  g.ar((x+42,y+81),(x+42,y+51),(x+306,y+51),(x+306,y+84))
  g.ar((x+324,y+102),(x+404,y+102),c=blue)
  g.t(x+364,y+91,'Q, K',17,blue,1)
  g.box(x+461,y+121,114,88,'Attend','+ O',blue,19)
  g.src(x+188,y+182,'E',amb)
  g.ar((x+222,y+182),(x+366,y+182),(x+366,y+145),(x+404,y+145),c=amb)
  g.t(x+294,y+173,'V',18,amb,1)
  g.ar((x+518,y+121),(x+544,y+121));g.plus(x+561,y+121,r=17)
  g.dot(x+336,y+102,c=blue);g.ar((x+336,y+102),(x+336,y+52),(x+561,y+52),(x+561,y+104),c=blue)
  g.t(x+286,y+227,'Local address terms also enter Q and K.' if m.get('engine')=='ranked' else ('Router on M and C. Experts transform M.' if m.get('route')=='nested' else 'Router and experts both receive M.'),18,gray)
  return
 for i,(key,s) in enumerate(zip('QKV',[q,k,v])):
  co=amb if 'E'in s else blue if s!='M' else gray
  yy=y+71+i*54
  g.src(x+53,yy,s,co,90);g.ar((x+98,yy),(x+158,yy),c=co)
  g.t(x+128,yy-7,key,17,co,1)
 g.box(x+213,y+125,110,148,'Attend','+ O',blue,19)
 g.ar((x+268,y+125),(x+321,y+125),c=teal);g.t(x+293,y+114,'A',18,teal,1)
 g.plus(x+340,y+125,r=19);g.src(x+340,y+69,'M',gray);g.ar((x+340,y+90),(x+340,y+106))
 g.ar((x+359,y+125),(x+396,y+125));g.t(x+378,y+113,'X',17,N,1)
 g.box(x+480,y+125,168,68,'Top-2 MoE','+ X',teal,20)
 g.ar((x+564,y+125),(x+579,y+125))
 g.t(x+480,y+69,'Route   '+r,18,vio,1,limit=178)
 g.ar((x+480,y+74),(x+480,y+91),c=vio)
 g.t(x+480,y+205,'FFN   '+e,18,teal,1)
 g.ar((x+480,y+185),(x+480,y+159),c=teal)
 g.t(x+184,y+230,'X = M + A',17,gray)
def compare(name,ls):
 g=G(name,'Decoder variants on the same two-scale backbone',890)
 for i,(label,key) in enumerate(ls):
  x=12+600*(i%2);y=23+259*(i//2)
  panel(g,x,y,label,configs['n1',key],key,chr(65+i))
  if i%2==0:g.path(f'M601 {y-4}v238',grid,1.5)
  if i%2==1:g.rule(y+244)
 g.l(28,821,'E   lexical input       F   fine features       C   coarse context       M   fused state       A   attention output',19,gray,1,limit=1140)
 g.l(28,858,'A vertical bar splits channels. Route denotes router input. FFN denotes expert input. Normalization omitted.',18,gray,limit=1145)
 g.store()
compare('02_attention',[('Fused values','std_aux'),('Lexical values','std_l'),('Experts read A','mm'),('Cross-scale lookup','cf_aux'),('Split query','q'),('Experts before QK','joint')])
compare('03_routing',[('Flat','cf_aux'),('Coarse only','cfr'),('Nested','cfn'),('Nested with split Q','q_n'),('Independent groups','ind'),('Shared coarse scores','cs')])
def detail():
 g=G('04_router_detail','Where coarse context enters the router',804)
 for i,(lab,txt) in enumerate([('Flat router','Normalize the post-attention state.'),('Nested router','Add the normalized coarse context before projection.')]):
  y=18+196*i;g.band(y,lab,'AB'[i]);g.t(1170,y+26,txt,18,gray,0,'end')
  g.src(86,y+100,'X',teal)
  if i:
   g.ar((120,y+100),(298,y+100));g.plus(318,y+100);g.src(218,y+151,'C',blue);g.ar((252,y+151),(318,y+151),(318,y+120),c=blue)
   g.ar((338,y+100),(433,y+100));g.t(382,y+89,'/ √2',18,gray)
  else:g.ar((120,y+100),(433,y+100))
  g.box(523,y+100,180,66,'Linear map',c=blue)
  g.ar((613,y+100),(692,y+100));g.box(778,y+100,172,66,'Top-2',c=vio)
  g.ar((864,y+100),(943,y+100));g.box(1049,y+100,212,75,'One mixture','all channels',teal,20)
  g.rule(y+184)
 g.band(410,'Grouped router with a shared coarse score','C')
 g.src(75,512,'C',blue);g.ar((109,512),(161,512),c=blue)
 g.box(270,512,218,73,'Shared scores','first d / 2 channels',blue,20)
 g.src(75,663,'X',teal);g.ar((109,663),(161,663),c=teal)
 g.box(270,663,218,76,'Group scores','last d / 2 channels',teal,20)
 g.ar((379,512),(448,512),(448,691),c=blue,arr=False)
 g.ar((379,663),(480,663),(480,481),c=teal,arr=False)
 g.path('M448 505V512',blue,2.6);g.path('M480 663V667',teal,2.6)
 for j in range(4):
  y=491+j*62
  g.dot(448,y+14,c=blue);g.ar((448,y+14),(568,y+14),(568,y+9),c=blue,arr=False)
  g.dot(480,y-10,c=teal);g.ar((480,y-10),(562,y-10),c=teal)
  g.plus(578,y,r=18);g.ar((596,y),(655,y))
  g.box(738,y,166,43,'Top-2',c=vio,sz=19)
  g.ar((821,y),(878,y));g.box(1008,y,260,43,'FFN channels  '+str(j+1),c=teal,sz=19)
 g.l(27,751,'All three variants transform the same read A. Four groups select independently after score addition.',18,gray,limit=1140)
 g.l(27,780,'X and C denote normalized inputs here. Group score scaling and the final sum over groups are omitted.',18,gray,limit=1140)
 g.store()
detail()
def correction():
 g=G('05_sparse_correction','Stage-specific correction of retrieved content',737)
 g.band(18,'Shared prediction path','A')
 g.t(1174,44,'Synthetic task   ·   96 dimensions   ·   8 experts',19,gray,0,'end')
 for j,(s,lab,c) in enumerate([('C','Q',blue),('F','K',blue),('E','V',amb)]):
  y=95+55*j;g.src(70,y,s,c);g.ar((104,y),(207,y),c=c);g.t(153,y-8,lab,19,c,1)
 g.box(314,150,214,144,'Attention','mix V, then O',blue)
 g.ar((421,150),(494,150),c=teal);g.t(458,137,'A',21,teal,1)
 g.plus(514,150);g.src(514,87,'M',gray);g.ar((514,108),(514,130))
 g.ar((534,150),(617,150));g.t(574,138,'X',19,N,1)
 g.box(731,150,228,86,'Flat MoE','route X, transform A',teal)
 g.ar((845,150),(952,150));g.box(1053,150,202,86,'Base logits','residual + head',c=N,solid=True)
 g.l(29,270,'Training only  ·  Update new embedding rows using the uncorrected prediction with a 0.1 noise floor.',19,gray,limit=1140)
 g.rule(297);g.band(318,'Local correction path','B')
 g.t(1174,344,'sample16   ·   frozen backbone after step 3,024',18,gray,0,'end')
 g.src(66,416,'A',teal);g.ar((100,416),(151,416),c=teal)
 g.box(278,416,254,77,'384 directions','past attention outputs',blue)
 g.ar((405,416),(460,416),c=blue);g.box(564,416,208,77,'ReLU, top 8','L2 norm = 16',blue)
 g.box(170,543,280,76,'Local word context','mean of last 8 embeddings',amb)
 g.ar((310,543),(460,543),c=amb);g.box(564,543,208,76,'Linear gate','rank-24 protection',amb)
 g.ar((668,416),(753,416),(753,458),c=blue);g.ar((668,543),(753,543),(753,502),c=amb)
 g.plus(753,480,teal,'×',22);g.ar((775,480),(838,480),c=teal)
 g.box(922,480,168,80,'Project','384 → 96',teal)
 g.ar((1006,480),(1092,480),c=teal);g.t(1048,467,'ΔA',19,teal,1)
 g.src(1112,416,'A',gray);g.ar((1112,437),(1112,460));g.plus(1112,480)
 g.ar((1112,500),(1112,551),(1041,551));g.box(934,551,214,44,'A′ = A + ΔA',c=teal,sz=20)
 g.rect(25,610,1150,65,pale,8)
 g.t(600,650,'Corrected prediction     X′ = M + A′      →      route X′, transform A′      →      same residual and LM head',19,N,1,limit=1115)
 g.l(29,710,'The corrected loss updates only the gate and projection. The sampled dictionary stays fixed.',18,gray)
 g.store()
correction()


def depth():
 g=G('06_depth','Depth, resolution and parameter sharing',830)
 for i,(tag,sub,left,low,out) in enumerate([
   ('Full-resolution stack','N1  ·  stack_aux','Global block','2 global blocks','Q, K, V from M'),
   ('Two-scale encoder','N1  ·  std_l','Local block','2 coarse blocks','Q,K from M  ·  V from E'),
   ('Two attention operations','U28  ·  signed_cf','Causal filter','1 coarse block','Q(C)   K(F)   V(E)')]):
  y=15+i*257;g.band(y,tag,'ABC'[i]);g.t(1170,y+26,sub,19,gray,1,'end')
  yy=y+101;g.src(63,yy,'E',amb);g.ar((97,yy),(156,yy));g.box(263,yy,214,75,left,'12 taps, no attention' if i==2 else '1 attention + FFN',gray if i==2 else blue,20)
  g.ar((370,yy),(424,yy),c=blue,arr=False)
  if i==0:
   g.ar((424,yy),(468,yy),c=blue)
   g.box(583,yy,230,75,low,'all T positions',blue,20)
   g.ar((698,yy),(816,yy),c=blue);g.t(755,yy-11,'M',19,blue,1)
   g.track(190,yy+65,12,slate,9,15);g.track(507,yy+65,12,slate,9,15);g.track(851,yy+65,12,slate,9,15)
  else:
   g.dot(424,yy,c=blue);g.ar((424,yy),(733,yy),c=blue)
   g.t(579,yy-10,'F    fine skip',18,blue,1)
   g.ar((424,yy),(424,yy+91),(470,yy+91),c=blue)
   g.t(400,yy+68,'÷4',19,blue,1)
   g.box(583,yy+91,226,70,low,'block resolution',blue,20)
   g.ar((696,yy+91),(753,yy+91),(753,yy+20),c=blue)
   g.t(817,yy+99,'align C',18,blue,1)
   g.plus(753,yy,blue);g.ar((773,yy),(816,yy),c=blue);g.t(793,yy-12,'M',17,blue,1)
  g.box(936,yy,240,75,'Decoder attention',out,teal,20)
  g.ar((1056,yy),(1091,yy));g.box(1134,yy,75,56,'MoE',c=teal,sz=18)
  if i<2:g.rule(y+243)
 g.l(26,805,'Each block has its own weights. The merge adds F and C with a factor of 1 / √2. Direct Q, K and V links are labeled.',17,gray,limit=1145)
 g.store()
depth()
def results(run,order,filename,axes,subtitle):
 d=nat[run];h=242+len(order)*52
 g=G(filename,'Next-token loss by decoder variant',h)
 g.band(14,'Next-token prediction on DCLM',run.upper())
 g.t(1171,42,'Development set   ·   lower is better',18,gray,0,'end')
 g.l(30,88,'Model',21,N,1)
 for j,(bucket,label,lo,hi) in enumerate(axes):
  x=225+318*j
  g.l(x,87,label,21,N,1);g.l(x,114,'n = '+format(d[order[0]]['n_'+bucket],','),17,gray)
  for z in [lo,(lo+hi)/2,hi]:
   xx=x+181*(z-lo)/(hi-lo)
   g.t(xx,146,'%.2f'%z,16,gray);g.path(f'M{xx} 158V{h-78}',grid,1.2)
  g.t(x+256,146,'NLL',16,gray,1)
 for i,k in enumerate(order):
  y=183+52*i
  g.l(30,y+6,k,20,N,1)
  for j,(bucket,label,lo,hi) in enumerate(axes):
   x=225+318*j;val=d[k][bucket];ref=d['std_aux'][bucket]
   assert lo<=val<=hi,(bucket,k,val)
   a=x+181*(val-lo)/(hi-lo);b=x+181*(ref-lo)/(hi-lo)
   col=blue if val<ref else amb if val>ref else slate
   g.path(f'M{b} {y-22}v44',slate,1.5,'3 4')
   if k!='std_aux':g.path(f'M{a} {y}H{b}',col,3.4)
   if val>ref:g.rect(a-6.5,y-6.5,13,13,col,1)
   else:g.dot(a,y,7,col)
   best=val==min(d[z][bucket] for z in order)
   g.t(x+256,y+6,'%.4f'%val,20,col,int(best))
  if i<len(order)-1:g.path(f'M25 {y+26}H1175',pale,1.5)
 g.rule(h-68)
 g.l(30,h-39,subtitle,18,N,limit=1140)
 g.l(30,h-12,'Dashed line = std_aux.   Circles improve on the reference, squares worsen it.   Column scales differ.   NLL in nats.',17,gray,limit=1134)
 g.store()
results('n1',['std_aux','std_l','mm','cf_aux','state','q','q_n','qe','joint','stack_aux'],'07_language',
 [('all','All tokens',4.3,4.7),('tail_first','First rare tokens',6.94,7.06),('tail_seen','Repeated rare tokens',5.2,6.8)],
 'N1   ·   1 seed   ·   16,777,216 training targets per model. Bold marks the minimum among the displayed variants.')
def heat():
 g=G('08_transfer','Generalization and retention across six synthetic worlds',729)
 g.band(19,'Transfer during learning','A');g.t(1171,45,'Higher is better   ·   plan-pair accuracy (%)',19,gray,0,'end')
 ds=[('u30a' if w<82404 else 'u30b',w) for w in range(82401,82407)]
 for i,(u,w) in enumerate(ds):g.t(393+142*i,96,str(w),21,N,1)
 def row(y,s,k,metric,goal=80,low=False):
  g.l(30,y+6,s,20,N,1,limit=284)
  for j,(u,w) in enumerate(ds):
   val=syn[u,w,k][metric];x=393+j*142
   color=(teal if val>=goal else amb) if not low else gray
   g.rect(x-67,y-28,134,56,tint[color],4)
   g.t(x,y+7,format(val,'.1f'),23,color,1)
 row(141,'Old rule at entry','orig','min_before',90)
 row(206,'Original continuation','orig','H_auc_held',low=True)
 row(271,'Sparse correction','sample16','H_auc_held')
 g.rule(324);g.band(344,'After further training','B')
 g.t(1173,370,'Sparse correction   ·   same six worlds',18,gray,0,'end')
 for i,(u,w) in enumerate(ds):g.t(393+142*i,418,str(w),21,N,1)
 row(461,'Unseen combinations','sample16','H_late_tail_held')
 row(526,'New exceptions','sample16','H_late_tail_flip')
 row(591,'Old rules retained','sample16','min_retained',90)
 g.l(30,657,'Green meets the target (old rules ≥ 90%, new tasks ≥ 80%). Orange falls short. Gray is the reference.',18,gray,limit=1140)
 g.l(30,687,'Old rules use the worse of two exposure swaps. New tasks use their mean for high-exposure families.',18,gray,limit=1140)
 g.l(30,716,'Transfer averages eight checkpoints. The final three rows use step 3,408. U30a and U30b are development runs.',17,gray,limit=1140)
 g.store()
heat()
def replay():
 g=G('09_replay','Retention under replay',638)
 g.band(14,'Old rules and new exceptions after replay','A')
 g.l(28,86,'Same model, same update schedule. Only the number of replay draws changes.',20,gray)
 metrics=[('H_late_parent_policy','Old rules',blue),('H_late_tail_flip','New exceptions',amb),('H_late_tail_held','Unseen combinations',teal)]
 for j,(k,s,c) in enumerate(metrics):
  x=100+j*375;g.t(x+142,141,s,22,c,1)
  for z in range(0,101,25):
   y=490-z*3.15;g.path(f'M{x-5} {y}h303',grid,1.2)
   if j==0:g.t(x-20,y+6,str(z)+'%',17,gray,0,'end')
  for i,n in enumerate([0,1,8,32]):
   v=syn['u18f',82400,'e05_'+str(n)][k];xx=x+31+76*i;yy=490-v*3.15
   g.rect(xx-22,yy,44,490-yy,c,2);g.t(xx,yy-8,f'{v:.1f}',17,c,1);g.t(xx,520,n,18,N)
 g.t(600,565,'Old-stage draws per 1,024 examples',21,N,1)
 g.l(25,612,'U18f    ·    world 82400    ·    step 3,408    ·    mean paired accuracy over two high-exposure swaps',18,gray)
 g.store()
replay()


def pre():
 g=G('10_pre_attention','Flat and nested routing before attention',650)
 for j,(tag,label) in enumerate([('Flat QK','fq'),('Nested QK','nq')]):
  y=18+280*j;g.band(y,tag,chr(65+j));g.t(1170,y+24,'U3   ·   '+label,19,gray,1,'end')
  g.src(60,y+90,'M',blue)
  g.ar((94,y+90),(180,y+90),c=blue)
  g.box(274,y+90,188,62,'Router','M' if not j else '(M + C) / √2',vio,20)
  g.dot(130,y+90,c=blue);g.ar((130,y+90),(130,y+191),(180,y+191),c=blue)
  g.box(274,y+191,188,63,'Experts','transform M',teal,19)
  if j:
   g.src(60,y+144,'C',blue);g.ar((94,y+144),(269,y+144),(269,y+121),c=blue)
  g.ar((368,y+90),(417,y+90),(417,y+118),(451,y+118),c=vio)
  g.ar((368,y+191),(417,y+191),(417,y+163),(451,y+163),c=teal)
  g.box(523,y+141,144,91,'Mix two','experts',teal,20)
  g.ar((595,y+141),(681,y+141));g.t(639,y+128,'Δ',21,teal,1)
  g.plus(701,y+141);g.src(701,y+74,'M',blue);g.ar((701,y+95),(701,y+121))
  g.ar((721,y+141),(858,y+141),c=blue);g.t(788,y+128,'Q, K',19,blue,1)
  g.src(701,y+216,'E',amb);g.ar((735,y+216),(819,y+216),(819,y+183),(858,y+183),c=amb);g.t(771,y+201,'V',19,amb,1)
  g.box(966,y+157,216,94,'Attention','weighted V, then O',blue)
  g.dot(758,y+141,c=blue);g.ar((758,y+141),(758,y+73),(1129,y+73),(1129,y+137),c=blue)
  g.t(939,y+61,'M + Δ',18,blue,1);g.ar((1074,y+157),(1109,y+157));g.plus(1129,y+157);g.ar((1149,y+157),(1180,y+157))
  g.rule(y+259)
 g.l(27,608,'M denotes the fused state. Router inputs are normalized separately. Both models use the same sphere weighting rule.',17,gray,limit=1140)
 g.l(27,637,'Experts change the input to shared Q and K projections. V stays on the embedding path. Output normalization omitted.',17,gray,limit=1145)
 g.store()
pre()
def example():
 import numpy as np
 inputs=E/'inputs/books82400'
 v=js(inputs/'vocab.json')
 a=np.load(inputs/'arrays.npz');x=a['tail_x'];y=a['tail_y'];r=a['tail_raw'];pair=[9,2057]
 assert np.flatnonzero(x[9]!=x[2057]).tolist()==[43] and v[r[9]]==v[r[2057]]=='pink'
 d=E/'u7/train/82400_H_02_cf_fread'
 pred=[[v[p] for p in np.load(d/f'tail_{i}.npz')['pred'][pair]] for i in (3024,3152,3408)]
 write('example.csv',[dict(id=j,question=' '.join(v[z] for z in x[j]),raw=v[r[j]],gold=v[y[j]],before=pred[0][i],joint=pred[1][i],after=pred[2][i])for i,j in enumerate(pair)])
 g=G('11_example','Plan change on a fixed table',690)
 g.band(16,'One lookup, two shipping policies','A');g.t(1170,42,'U7   ·   cf_fread   ·   82400 H',18,gray,1,'end')
 shade={'pink':'#F8CADA','red':'#FFABA4','silver':'#D0D6E2','purple':'#C6B1E9','gray':'#A8B1BA'}
 for i in range(4):
  line=[v[z] for z in x[9,1+i*8:9+i*8]];y0=105+i*53
  g.rect(37,y0-25,423,48,tint[teal] if not i else pale,4)
  g.l(59,y0+6,line[1],21,N,i==0);g.l(190,y0+6,line[3],21,N,i==0)
  g.dot(321,y0,11,shade[line[6]]);g.l(349,y0+6,line[6],20,N,i==0)
 g.l(516,104,'Which code does the key use at River?',24,N,1,limit=640)
 g.l(516,147,'River refers to Elm. The table gives pink.',20,gray)
 g.src(561,226,'pink',teal,96);g.ar((609,226),(678,226),(678,196),(749,196));g.ar((678,226),(678,262),(749,262));g.dot(678,226)
 for i,j in enumerate(pair):
  yy=196+i*66
  g.box(851,yy,204,50,'For '+v[x[j,43]]+' send',c=blue,sz=19)
  g.ar((953,yy),(1010,yy));z=v[y[j]];g.rect(1010,yy-25,143,50,shade[z]);g.t(1081,yy+7,z,20,N,1)
 g.rule(324);g.band(344,'Measured next-token predictions','B')
 for i,tag in enumerate(['Before adaptation','After adaptation','After review']):
  x0=416+i*298;g.t(x0,427,tag,21,N,1)
  g.t(x0,457,'Step '+['3,024','3,152','3,408'][i],18,gray)
  for j,row in enumerate(pair):
   z=pred[i][j];ok=z==v[y[row]];yy=508+68*j
   g.rect(x0-128,yy-27,256,54,tint[teal if ok else amb])
   g.dot(x0-87,yy,12,shade[z]);g.t(x0-22,yy+7,z,20,N,1);g.t(x0+72,yy+6,'hit' if ok else 'miss',18,teal if ok else amb,1)
 for i,row in enumerate(pair):g.l(42,515+i*68,v[x[row,43]],22,N,1)
 g.rule(627);g.l(30,665,'Only the plan name changes. Rows 9 and 2,057 form one held-out pair. The lookup above shows task truth.',18,gray,limit=1140)
 g.store()
example()
if 'n2'in nat:
 order=['std_aux','lex_aux','fine_aux','mixed_aux','cond_aux','cf','cf_n','two','two_n','stack_aux']
 for name in sorted(nat['n2'],key=lambda k:nat['n2'][k]['all'])[:2]+[min(nat['n2'],key=lambda k:nat['n2'][k]['tail_first'])]:
  if name not in order:order.append(name)
 scales=[]
 for b,label in [('all','All tokens'),('tail_first','First rare tokens'),('tail_seen','Repeated rare tokens')]:
  v=[nat['n2'][k][b]for k in order];lo=math.floor((min(v)-.006)*10)/10;hi=math.ceil((max(v)+.006)*10)/10
  scales.append((b,label,lo,hi))
 results('n2',order,'12_replication',scales,'N2   ·   mean of two seeds on the same development set. Bold marks the minimum among the displayed variants.')


def hero():
 g=G('13_context','Context injection in a two-scale causal transformer',854)
 trunk(g)
 g.rule(291);g.band(307,'Query and key inputs','B')
 g.t(1174,333,'Two alternatives with the same projection widths',18,gray,0,'end')
 g.l(37,395,'fine_aux',23,blue,1);g.src(264,389,'F',blue)
 g.ar((298,389),(586,389),c=blue);g.src(621,389,'S',blue)
 g.l(37,486,'qk_add',23,blue,1)
 g.src(264,480,'F',blue);g.ar((298,480),(341,480),c=blue);g.box(413,480,144,46,'RMS norm',c=blue,sz=19)
 g.src(264,548,'C',blue);g.ar((298,548),(341,548),c=blue);g.box(413,548,144,46,'RMS norm',c=blue,sz=19)
 g.ar((485,548),(539,548),(539,500),c=blue);g.t(569,538,'× 0.5',17,blue,1)
 g.ar((485,480),(519,480),c=blue);g.plus(539,480,blue)
 g.ar((559,480),(587,480),c=blue);g.src(621,480,'S',blue)
 g.path('M691 356V573',grid,1.7)
 g.src(760,413,'S',blue);g.ar((794,413),(827,413),(827,381),(878,381),c=blue)
 g.dot(827,413,c=blue);g.ar((827,413),(827,443),(878,443),c=blue)
 g.src(760,529,'E',amb);g.ar((794,529),(878,529),c=amb)
 for y,lab,col in [(381,'Q',blue),(443,'K',blue),(529,'V',amb)]:
  g.box(912,y,68,44,lab,c=col);g.ar((946,y),(1004,y),c=col)
 g.box(1086,455,164,196,'Attend','mix V, then O',teal,23)
 g.t(1086,587,'Output A',19,teal,1)
 g.rule(605);g.band(620,'Residual and expert paths','C')
 g.t(1174,645,'Both variants route and transform X',18,gray,0,'end')
 g.src(71,738,'A',teal);g.ar((105,738),(163,738),c=teal)
 g.src(183,683,'M',blue);g.ar((183,704),(183,718),c=blue);g.plus(183,738)
 g.ar((203,738),(267,738));g.src(301,738,'X',teal)
 g.ar((335,738),(397,738),(397,700),(467,700),c=teal)
 g.dot(397,738,c=teal);g.ar((397,738),(397,778),(467,778),c=teal)
 g.box(562,700,190,56,'Flat router',c=vio);g.box(562,778,190,56,'Four FFNs',c=teal)
 g.ar((657,700),(698,700),(698,720),(733,720),c=vio);g.ar((657,778),(698,778),(698,758),(733,758),c=teal)
 g.box(812,738,158,85,'Top-2','weighted sum',teal);g.ar((891,738),(946,738));g.plus(966,738)
 g.src(966,682,'X',teal);g.ar((966,703),(966,718),c=teal)
 g.ar((986,738),(1024,738));g.box(1100,738,152,84,'LM head','RMSNorm first',N,21,True)
 g.l(26,838,'Both models retain M on the residual path. Shared pre-normalization steps omitted. The added term uses no learned gain.',17,gray,limit=1140)
 g.store()
hero()


import numpy as np
def synthetic_partial():
 # Read-only cross-check on paired predictions. Recompute the completed U28 cases when no sealed table exists.
 a=np.load(E/'inputs/books82400/arrays.npz');d=js(E/'inputs/books82400/truth.json')
 mask=np.asarray(d['by_source'])[a['tail_raw']-55]
 index={}
 for group,j in [('tail',4),('parent',8)]:
  y=a[group+'_y'];p=a[group+'_plan'];i=np.arange(len(y));n=len(y)//j
  match=(i//n^1)*n+i%n;idx=(((p-1)%4)//2)
  assert (y!=y[match]).all()
  index[group]=(match,i<match,idx,y)
 def extract(z,arm):
  def ok(g,st):
   match,keep,idx,gold=index[g]
   with np.load(z/(g+'_'+str(st)+'.npz'))as q:
    assert np.array_equal(q['gold'],gold)
    b=q['pred']==gold
   return b&b[match],keep&(idx==arm)
  ends=[]
  for t in [3024,3408]:
   b,sel=ok('parent',t);ends.append(b[sel].mean())
  r=[]
  for t in [*range(3040,3153,16),3408]:
   b,sel=ok('tail',t);r.append([b[sel&(mask==v)].mean()for v in (0,2)])
  return np.array([*ends,np.mean(r[:8],axis=0)[0],r[-1][0],r[-1][1]])*100
 out=[]
 for tag in ['u7','u17','u28']:
  for l in sorted((E/tag/'train').glob('82400_H_*')):
   k=l.name[11:]
   if tag!='u28' and k not in ('cf_fread','cf','q_n','q'):continue
   if tag=='u28' and (A/'u28/worlds.csv').exists() and k!='signed_cf':continue
   h=l.with_name(l.name.replace('_H_','_L_'))
   if not all((z/'metrics.json').exists() for z in (l,h)):continue
   a0,b0=extract(l,0),extract(h,1);vals=(a0+b0)*.5
   result=dict(min_before=min(a0[0],b0[0]),min_retained=min(a0[1],b0[1]),H_auc_held=vals[2],H_late_tail_held=vals[3],H_late_tail_flip=vals[4])
   if (tag,82400,k) in syn:
    assert max(abs(v-syn[tag,82400,k][n])for n,v in result.items())<.00001
   else:syn[tag,82400,k]=result
   out.append(dict(run=tag,model=k,**result))
 write('recalculated_percent.csv',out)
synthetic_partial()
data={}
def each(run,k,m,detail,mode):
 key=run.upper()+'/'+k
 g=G('tile',k,250,600);panel(g,9,4,k,m)
 trunk='等分辨率堆叠，M 为末层状态' if m.get('trunk')=='stack' else '双尺度 U-Net'
 if m.get('front'):trunk+=' · '+dict(identity='直接传递',signed='带符号卷积',local='正权卷积',center='中心化卷积')[m['front']]
 bal=dict(raw='无均衡',aux='辅助均衡',bal='偏置均衡')[m.get('balance','aux')]
 extra=[]
 if m.get('engine')=='ranked' or m.get('address')=='token':extra.append('Q、K 另加局部寻址信号')
 if 'cue'in m:extra.append('单独检索路由线索，查询来自'+('粗层' if m['cue']['ask']=='coarse' else '细层'))
 if m.get('engine')=='group_route':extra.append(str(m['pieces'])+' 组，公共项 '+m['prior']+'，细节 '+m['detail']+'，细节系数 '+str(m.get('gain_local',1)))
 if m.get('route')=='product':extra.append('X 乘以 1 + tanh(归一化 C)')
 if 'parts'in m and m['parts'][0]!=2:extra.append('Q 左段占 '+str(25*m['parts'][0])+'%')
 if 'match_width'in m:extra.append('QK 宽 '+str(m['match_width'])+'，VO 宽 '+str(m['dim']*2-m['match_width']))
 if 'decoder_rates'in m:extra.append('解码 QK / VO 学习率倍率 '+str(m['decoder_rates']['decoder_qk'])+' / '+str(m['decoder_rates']['decoder_vo']))
 if 'guide'in m:
  guide_mode=m['guide']['mode'];extra.append({'scale':'乘以 1 + 0.5 tanh(归一化 C)','fscale':'乘以 1 + 0.5 tanh(归一化 F)','candidate':'使用 F、C 的逐维乘积门控粗语境','add':'分别归一化后加半份 C'}[guide_mode])
 data[key]=[g.svg(True),detail,' · '.join([trunk,str(m.get('read_heads',4))+' 读头',str(m.get('experts',8))+' 选 2',bal]+extra),mode,m]
for (run,k),m in configs.items():
 d=nat[run][k]
 each(run,k,m,[d[t]for t in ('all','tail_first','tail_seen')],'语言')
for tag in ['u7','u15','u17','u19','u21','u28']:
 f=E/tag/'src/recipe.json'
 if not f.exists():f=E/'remote'/tag/'release'/(tag+'.json')
 conf=js(f)
 for x in conf['models']:
  k=x['label'];detail=[[w,*[r[t] for t in ('H_auc_held','H_late_tail_held','H_late_tail_flip','min_retained','min_before')]] for (run,w,l),r in syn.items()if run==tag and l==k]
  if detail:each(tag,k,conf['base']|x,detail,'合成')
save('architectures.json',json.dumps({k:v[4]for k,v in data.items()},indent=2,ensure_ascii=False))
def keyrow(k):
 r=nat['n1'][k]
 return '<tr><th>'+k+'</th>'+''.join('<td>%.4f</td>'%r[t]for t in ('all','tail_first','tail_seen'))+'</tr>'
def part(i,title,cue,caption):
 return f'<section id="f{i}"><h2>{title}</h2><p>{cue}</p><figure><div class="scroll">{figs[names[i-1]]}</div><figcaption>{caption}</figcaption></figure></section>'
def txt(s):return '<p>'+s+'</p>'
def table(head,body):return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+t+'</th>'for t in head)+'</tr></thead><tbody>'+body+'</tbody></table></div>'
def comparison():
 def one(s):
  return '<div><label for="'+s+'">'+('左图'if s=='left'else'右图')+'</label> <select id="'+s+'">'+''.join(f'<option value="{k}">{k}</option>'for k in data)+'</select><div id="'+s[0].upper()+'"></div></div>'
 return '''<section id="compare"><h2>选两个模型，找出哪条边变了</h2><p>默认只改 V 的来源。读图时先看 Q、K、V 三个入口，再看紫色的路由条件和绿色的专家输入。竖线表示同一头或同一专家内切分通道。加号省略了归一化与缩放。g 表示组别。</p><div id="controls" hidden><div class="actions"><button id="reset">只换 V</button><button data-a="N1/std_l" data-b="N1/mm">只换专家输入</button><button data-a="N1/q" data-b="N1/q_n">只换路由</button><button data-a="U17/cf" data-b="U17/mm">合成任务换 QK</button><button data-a="U19/cs" data-b="U19/ind">共享与独立</button>'''+('<button data-a="N2/fine_aux" data-b="N2/qk_add">最新两条路径</button><button data-a="N2/std_aux" data-b="N2/lex_aux">两种子复核</button>' if 'n2' in nat else '')+'''</div><div id="reading" aria-live="polite"></div><div class="pair">'''+one('left')+one('right')+'''</div></div><noscript>关闭脚本时可继续向下阅读各组静态图与数值。</noscript><details><summary>可切换范围与口径</summary>'''+txt('共 '+str(len(data))+' 项。语言训练列出已纳入的完整轮次。合成结构来自 U7、U15、U17、U19、U21 和 U28，有双向结果才展示。每次选择展示解码计算图，训练数据、头数、宽度和优化器等详见展开配置。不同实验可比较结构，不能用不同任务的分数判断优劣。')+txt('Route X 表示读取归一化的注意力后状态。FFN A 表示专家只看读回量。X + C 对应两个归一化输入之和再除以 √2。Xg 表示第 g 组状态分量。C|F 是两段投影分别来自粗层、细层，最终合用一次 softmax。')+'</details></section>'
head='''<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Attention 与专家分工｜结构对照图册</title><style>FONTS
*{box-sizing:border-box}body{margin:auto;background:#fafbfc;color:#142a42;font:17px/1.75 Atlas,CJK,sans-serif}main{max-width:1140px;margin:auto;padding:35px 28px 80px}h1,h2,h3{line-height:1.4;letter-spacing:-.025em}h1{font-size:clamp(28px,4vw,45px);margin:14px 0}h2{font-size:26px;margin:8px 0 10px}p{max-width:920px;margin:12px 0}section{margin:44px 0 0;padding-top:24px;border-top:1px solid #cbd7df}header>small,summary,a{color:#16558c}a{margin-right:16px}nav{line-height:2.4}figure,details{background:white;border:1px solid #d9e2eb;margin:18px 0;border-radius:10px;padding:14px}figcaption,.small{color:#476075;font-size:15px}svg{width:100%;height:auto;display:block}figure svg{min-width:760px}figcaption{padding:14px 8px 0;border-top:1px solid #dce5eb}.scroll{overflow:auto;max-width:100%}table{width:100%;border-collapse:collapse;font:15px/1.6 Atlas,CJK,sans-serif}td,th{text-align:right;padding:7px 10px;white-space:nowrap;border-bottom:1px solid #e1e9f0}th:first-child,td:first-child{text-align:left}tbody tr:hover{background:#eaf3fc}button,select{max-width:100%;font:inherit;font-size:15px;padding:7px 12px;background:white;color:#145186;border:1px solid #afc7de;border-radius:6px;cursor:pointer}summary{cursor:pointer}button:hover{background:#e6f0fb}button:focus-visible,select:focus-visible{outline:3px solid #ae5514}.actions{display:flex;gap:7px;flex-wrap:wrap}#reading{background:#e6f0fb;padding:10px 15px;margin:12px 0;font-size:16px;color:#174169}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}.pair>div{min-width:0;background:white;padding:13px;border:1px solid #d9e2eb;border-radius:9px}.pair td,.pair th{font-size:13px;padding:5px}.pair svg{margin:16px 0}.pair details{font-size:14px;padding:8px;margin-bottom:0}pre{overflow:auto;font-size:13px}.note{padding:12px 20px;border-left:4px solid #097972;background:#e1f4f0}b,strong{color:#114f80}code{overflow-wrap:anywhere} @media(max-width:880px){.pair{grid-template-columns:1fr}main{padding:18px 12px}figure{padding:4px}h2{font-size:22px}body{font-size:16px}figcaption{padding:10px}}@media print{section{break-inside:avoid}figure svg{min-width:0}button,nav{display:none}}
</style><main><header><small>小模型研究　 /　 2026.12.17　 /　 架构与证据</small><h1>读哪里，取什么，交给谁处理？</h1><p>同一段上下文可以影响三次计算。Q 和 K 决定从哪些位置读，V 决定那些位置带回什么，Router 决定由哪些专家处理。</p><p class="note"><b>最可复用的变化是橙色的 E → V。</b> 在 N2 的两个种子里，仅保留词与位置作为 V 的来源，就让整体损失从 4.48513 降到 4.35290。图中进一步比较 Q、K 要不要直接使用粗语境。</p><nav><a href="#compare">切换架构</a><a href="#f2">注意力</a><a href="#f3">路由</a><a href="#f6">层数</a><a href="#f7">真实英语</a><a href="#f11">例题</a><a href="#f5">稀疏修正</a><a href="#sources">核对数据</a></nav></header>'''


content=part(13,'01　最新候选只改动 Q 和 K 的输入','先看中间 B 的两行。上行把局部细节 F 送入 Q、K 投影。下行先分别归一化 F 和粗语境 C，再加上半份 C。两行都让 V 直接取 E，都用 M + A 做路由与专家输入。因此上行依然能在残差中使用粗信息。','N2 · DCLM 开发集。两个种子中，qk_add 对 fine_aux 的整体 NLL 分别为 4.33375 对 4.33850、4.34051 对 4.33652。胜负换向。平均只差 0.00038，尚不足以决定是否保留额外粗条件。')
content+=part(1,'01b　第一轮真实英文的参考结构','先沿上排由左到右看。词向量加位置得到 E，局部注意力得到 F。每四个位置做一次分头加权池化，粗层输出再对齐到每个位置得到 C。把 F 与 C 相加并缩放得到 M。第二排的 V 从 E 单独投影。第三排让路由器和专家都看读回后的完整状态 X。','N1 · std_l　每段 256 个输入位置，宽度 256。局部窗口 16，粗层 2 个独立块，解码 4 头。每个位置选 4 个专家中的 2 个。图中专家编号仅示意。上排色条表示长度与对齐关系，灰色前三格表示还没有完整块。')
content+=comparison()
content+=part(2,'02　把变化定位到一条边','从 A 到 B，V 的输入从融合状态 M 改成词与位置 E。B 到 C，专家从处理 X 改成只处理 A。C 到 D，Q 和 K 分别改用粗层和细层。E 将同一个头里的查询通道分成两半，再用一次 softmax。F 在匹配前先计算专家增量。','此图 A 到 F 是面板编号。箭头上的 A 才是注意力输出。F 的 joint 还使用局部寻址、单个读头和不同的混合权重，无法仅归因于前置专家。')
content+=part(3,'03　谁负责选择专家','先固定 Q 来自 C、K 来自 F、V 来自 E。A 用完整状态选专家，B 只看 C，C 额外叠加 C。D 同时改变 Q。E 和 F 把专家隐层分组，允许各组选择不同专家。','N1 的 cf_aux、cfr、cfn 整体损失分别是 4.6271、4.6462 和 4.6319。这里没有看到把粗语境再送一次给路由器的稳定优势。')
content+=part(4,'04　多组专家共享什么','Flat 每个位置做一次选择。Nested 将归一化的 X 和 C 相加再缩放。分组版 cs 让 C 先给出一份所有组共用的分数，再用 X 的不同通道逐组修正。各组各自选两个专家。','简图仅展示门控。原型使用完整专家计算再加权。门控稀疏程度不能直接换算成实测加速。')
content+=part(10,'05　回到最早的 Flat QK 与 Nested QK','这两个版本先用专家计算增量 Δ，再将 M + Δ 同时用于 Q 和 K。仍然只有一套共享 Q、K 投影。Flat 已通过 M 接触到粗层，Nested 再把 C 加给 Router。','U3 单别名查表，世界 82400。第 1,024 步双答率分别为 100% 和 0.84%，第 4,096 步都达到 100%。本次题目只要求查表，不涉及发货规则。')
content+=part(6,'06　两层和两个尺度如何区分','按实际发生的 Attention 次数看。上两行各有四次注意力。下排 U28 的细层使用可学习的因果卷积，只有粗层与解码各做一次 Attention。解码前的残差来自 M。没有循环复用同一套参数。','U28 · signed_cf　两次曝光对换中较差一侧的高频父规则起点仅 0.34%。这条配置没能可靠建立旧知识。不同前端和训练任务不可直接横比。')
content+=part(7,'07　真实语言上，哪条边带来收益','每列单独读，越靠左越好。N1 只把 V 改接 E，总体 NLL 从 4.4604 降到 4.3584。低频重复位置下降 0.7530，低频首见位置下降 0.0333。分开看，保留原始词信息的收益在重复位置更大。','DCLM 开发集，4,096 段。低频使用数据集预存分组 ≥ 2。首见按当前窗口内此前是否出现该词元划分，分母为预测位置。不同列坐标范围不同。每个模型仅一个种子，不推断显著性。')
if 'n2'in nat:
 d=nat['n2']
 win=min(d,key=lambda k:d[k]['all']);wt=min(d,key=lambda k:d[k]['tail_first'])
 content+=part(12,'08　两种子复核','N2 的 lex_aux 对应 N1 的 std_l。两次分别训练，每次 16,777,216 个预测目标。在 80 个配置中，整体最低为 '+win+'（%.4f），低频首见最低为 '%d[win]['all']+wt+'（%.4f）。'%d[wt]['tail_first'],'每列先按固定开发集计算，再平均两个训练种子。图中的 n 是一次评估的位置数。筛选使用同一开发集，未在独立留出集确认。')
for n,d in nat.items():
 content+='<details><summary>'+n.upper()+' 全部 '+str(len(d))+' 项，按整体损失排序</summary>'+table(['配置','整体','低频首见','低频重复'],''.join('<tr><th>'+k+'</th>'+''.join('<td>%.5f</td>'%d[k][b]for b in ('all','tail_first','tail_seen'))+'</tr>' for k in sorted(d,key=lambda k:d[k]['all'])))+'</details>'
content+=part(11,'合成任务　同一个 pink 为什么有两种答案','四行表格完全相同。River 是 Elm 的别名，所以钥匙原色是粉色。只换最后的方案名，Metro 应发紫色，Local 应发灰色。两题同时答对才计一对。这里粉色没有在这两个子方案的训练中出现。','上半幅是题目真值，下半幅是 U7 的实际预测。行号从 0 开始。该例展示遗忘的可能性，不能凭此判断是哪一位专家承担了功能。')
content+=part(9,'单靠回看旧题，学到的例外会怎样','U18f 固定模型和学习率，把每 1,024 个样本中的若干本色题换成从旧阶段抽取的题。在 32 题条件，旧规则最终达到 100%，例外只剩 2.91%。','每个柱子都是同一开发世界、两次曝光互换后高频家族的平均双答正确率。两次使用同一任务结构，不能视作两个独立世界。')
content+=part(5,'后续候选　对读回内容做稀疏修正','在训练到 3,024 步的模型上冻结已有计算。上路用未修正的预测更新新词嵌入。下路把归一化、中心化后的读回向量投到 384 个旧读回方向，ReLU 后保留最大 8 项。用最近 8 个词嵌入的均值控制这些特征，投影回 96 维，得到 ΔA。将它加到 A，再用同一套专家预测。','U26 / U30 · sample16　16 是稀疏向量的目标范数。字典来自旧读回样本，另有随机和 SAE 字典对照。修正后的交叉熵只更新门和输出投影，门另受旧输入子空间约束。训练知道切换时点，不能直接当成自然语言训练结果。')
content+=part(8,'六个世界　迁移变快后，还记得例外吗','每列是一个独立构造的方案世界。上半幅比较同一起点的原始续训和稀疏修正。下半幅只看修正版本。六个世界的学习期双答率都提高，只有 82406 同时通过全部门槛。82403 和 82405 在加入修正之前就没有充分学会父规则。','U30a/b。每个模型 8,192 道子方案题。每个世界固定表格、问题和原色，只换方案名。高频父规则组按两次对调等权平均，旧规则报告两次较低值。学习期取第 3,040 至 3,152 步间隔 16 步的均值，复习后取第 3,408 步。')
content+=txt('相邻对照 U30n 让粗细联合查询和 Nested 路由也接入同一修正。82404、05、06 的学习期双答率分别为 76.4%、94.4%、99.0%。只有 82405 同时过线。修正可以接到多种底座，尚未证明某一种路由必需。')
content+='<section id="sources"><h2>证据与限制</h2>'+txt('本图册记录当前 U-Net 研究线，数据截至 N2 与 U30 系列。N1 的对手有标准路由、不同负载均衡、普通堆叠和不同信息来源，这些结构均保留 MoE。稀疏修正支路的 dense 字典对照也保留 MoE。尚不能用这些结果证明专家比同计算量、同条件输入的 Dense 更好。')+txt('输入及执行存档位于 <code>'+str(E)+'</code>。N1、N2 分别读取 analysis 下的 scores.csv 和 cells.csv，前者记录分桶损失，后者核对每个种子的训练量与总损失。合成指标读取 analysis/u*/worlds.csv。U3 来自 arms.csv。U28 若尚未汇总，只计已完成两次曝光互换并经逐题复算的配置。配置取自各轮冻结配方。')+txt('代码核对范围包括 pyramid.py、cross.py、multiscale.py、group_route.py、binding.py、ranked.py、front.py、fine_read.py 与 functional.py。图中只画影响对照的主要张量通路。合成图内比例以百分数表示，synthetic.csv 使用 0 至 1 的原分数。')+'</section>'
script=r'''<script>
const records=DATA,$=id=>document.getElementById(id),l=$('left'),r=$('right')
function show(id,k){
 const [svg,z,note,mode,m]=records[k]
 const lang=mode==='语言'
 let body=lang?'<tr>'+z.map(v=>'<td>'+v.toFixed(5)+'</td>').join('')+'</tr>':z.map(a=>'<tr><td>'+a[0]+'</td>'+a.slice(1).map(v=>'<td>'+v.toFixed(1)+'</td>').join('')+'</tr>').join('')
 let cols=lang?['整体','低频首见','低频重复']:['世界','学习期','末次未教','末次例外','旧规则','旧起点']
 $(id).innerHTML=svg+'<div class="small">'+note+'</div><b>'+(lang?'NLL，越低越好':'双答率 %，越高越好')+'</b><div class="scroll"><table><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+'</tr>'+body+'</table></div><details><summary>模型配置</summary><pre></pre></details>'
 $(id).querySelector('pre').textContent=JSON.stringify(m,null,2)
}
function refresh(){
 show('L',l.value);show('R',r.value)
 let a=records[l.value],b=records[r.value],same=l.value.split('/')[0]===r.value.split('/')[0]
 $('reading').textContent=!same?'跨轮次只比较结构。请在同一个实验编号内判断性能。':a[3]==='语言'?'右图减左图的 NLL 变化（负值更好）　'+['整体','低频首见','低频重复'].map((s,i)=>s+' '+(b[1][i]-a[1][i]).toFixed(5)).join('　'):'学习期与末次未教衡量规则迁移。末次例外衡量特例。旧规则和旧起点都用两次换位的较低值。'
}
l.onchange=r.onchange=refresh
for(let btn of document.querySelectorAll('button'))btn.onclick=()=>{l.value=btn.dataset.a||'N1/std_aux';r.value=btn.dataset.b||'N1/std_l';refresh()}
$('controls').hidden=false;$('reset').click()
</script>'''.replace('DATA',json.dumps(data,ensure_ascii=False).replace('</','<\\/'))
ch=fontcss([Path('/data/250010109/tools/markdown-pdf/fonts/NotoSansCJKsc-Regular.otf')],''.join(set(head+content+script)),'CJK')
save('index.html',head.replace('FONTS',font+ch)+content+script+'</main></html>')
print('Models',len(data),'Figures',len(names))

