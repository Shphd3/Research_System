from recheck import *
from html import escape
out=Path('daily_research_reports/1222/reuse_mechanism')
out.mkdir(exist_ok=True)
ink,sub,blue,teal,grid,amber='#14283F','#49617A','#3657B5','#00796F','#DDE5EC','#AD5017'
def start(h,title,desc):
 global p
 p=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 {h}" width="1040" height="{h}" role="img"><title>{title}</title><desc>{desc}</desc><rect width="1040" height="{h}" fill="white"/>']
def text(x,y,s,size=18,color=ink,wt=400,anc='start'):
 p.append(f'<text x="{x:.2f}" y="{y:.2f}" font-family="Arial, DejaVu Sans, sans-serif" font-size="{size}" fill="{color}" font-weight="{wt}" text-anchor="{anc}" style="font-variant-numeric:tabular-nums">{escape(str(s))}</text>')
def ln(x,y,u,v,c=grid,w=1.3,dash=''):
 p.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{u:.2f}" y2="{v:.2f}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>')
def box(x,y,w,h,fill,stroke='none',rx=0):
 p.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
def dot(x,y,c,r=4,fill='white',sw=2.2):
 p.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" stroke="{c}" stroke-width="{sw}" fill="{fill}"/>')
def save(key):
 s='\n'.join(p+['</svg>']);(out/(key+'.svg')).write_text(s);return s

from functools import lru_cache
@lru_cache(None)
def tab(key,s):
 return read(L/f'{key}_{s}.csv')
def point(s,g=3,k='nll',block=1,panel='hold'):
 return find(tab('p0',s),measure=k,group=g,panel=panel,block=block)
def grad(s,k,what='p3_step',source='H'):
 if what=='p3_step':return find(tab(what,s),metric=k,eta='0.01',source=source)
 return find(tab(what,s),metric=k)
def tick(x):return ('0' if abs(x)<1e-8 else f'{x:+.2f}').replace('-','−')
def fmt(r,k='delta',d=4):return f'{float(r[k]):+.{d}f}'.replace('-','−')
def ci(r,k=''):
 return '['+fmt(r,k+'lo')+', '+fmt(r,k+'hi')+']'
def limits(entries,keys):
 v=np.array([float(r[k+n])for r in entries for k in keys for n in ['lo','hi']])
 return min(-1,int(np.floor(v.min()*100))),max(1,int(np.ceil(v.max()*100)))
def axis(x0,x1,ya,yb,m,M):
 def xp(z):return x0+(x1-x0)*(100*float(z)-m)/(M-m)
 for q in range(m,M+1):
  if M-m>7 and q%2:continue
  x=xp(q/100);ln(x,ya,x,yb,grid,1.2)
  text(x,yb+29,tick(q/100),16,sub,500,'middle')
 ln(xp(0),ya,xp(0),yb,sub,1.9)
 return xp
def mark(r,xp,y,c,prefix='',fill=False):
 a,b,u=[xp(r[k])for k in (prefix+'lo',prefix+'hi',prefix[:-1] or 'delta')]
 ln(a,y,b,y,c,2.4)
 for x in [a,b]:ln(x,y-5,x,y+5,c,1.9)
 dot(u,y,c,5,c if fill else 'white',2.3)
def fig1(steps):
 h=177*len(steps)+192
 start(h,'Where does the loss difference come from?','Differences on targets in the 95 to 99 percent band of cumulative token frequency. Negative values favor Reuse. Whiskers show paired 95 percent row bootstrap intervals.')
 text(30,44,'Loss decomposition for lower-frequency targets',29,ink,700)
 text(30,77,'Reuse minus Base, nats per target    /    Negative favors Reuse    /    Paired 95% intervals',18,sub)
 text(30,121,'Step',17,sub,700);text(139,121,'Loss term',17,sub,700);text(712,121,'Change',17,sub,700);text(822,121,'95% interval',17,sub,700)
 for j in range(len(steps)):
  if j%2==0:box(20,135+j*177,1000,170,'#F3F7FA',rx=8)
 xp=axis(331,667,137,h-60,*limits([point(s,k=k) for s in steps for k in ['nll','mass','within']],['']))
 for j,s in enumerate(steps):
  y=172+j*177
  text(30,y,f'{s:,}',21,ink,700);text(30,y+32,f"{int(point(s)['targets']):,}",16,sub,500)
  text(30,y+53,'targets',16,sub,500)
  for j2,(k,label,c) in enumerate([('nll','Total',ink),('mass','Group mass',blue),('within','Within group',teal)]):
   r=point(s,k=k);yc=y+j2*53
   text(139,yc,label,19,c,700 if not j2 else 500);mark(r,xp,yc-6,c,fill=not j2)
   text(705,yc,fmt(r),18,c,700);text(803,yc,ci(r),17,sub)
 return save('decomposition')
def fig2(s):
 data=[('Full loss',grad(s,'delta_T')),('Full, matched count',grad(s,'delta_T',source='equalH')),('Group mass only',grad(s,'Hm_to_T','p3_split')),('Within group only',grad(s,'Hi_to_T','p3_split'))]
 start(616,'Which high-frequency update changes lower-frequency loss?','Each update has norm 0.01. The effect is measured on different examples. Bars show the paired-batch bootstrap intervals within each model.')
 text(30,45,'Effect of one high-frequency update on other examples',28,ink,700)
 text(30,80,f'Step {s:,}   /   {data[0][1]["n_pairs"]} batch pairs   /   Fixed update norm 0.01   /   Positive means higher loss',18,sub)
 text(30,125,'Update objective',18,sub,700);text(301,125,'Model',18,sub,700);text(713,125,'Change',18,sub,700);text(821,125,'95% interval',18,sub,700)
 for i in range(0,4,2):box(20,140+i*102,1000,99,'#F3F7FA',rx=6)
 xp=axis(413,667,144,549,*limits([k[1] for k in data],['base_','reuse_']))
 for i,(label,r) in enumerate(data):
  y=177+i*102
  text(30,y+19,label,19,ink,600)
  for j,(k,c)in enumerate([('base',blue),('reuse',teal)]):
   yc=y+j*38
   text(301,yc,k.title(),18,c,600);mark(r,xp,yc-6,c,k+'_',j==1)
   text(705,yc,fmt(r,k),18,c,700);text(803,yc,ci(r,k+'_'),17,sub)
 text(515,603,'Change in lower-frequency loss (nats per target)',17,sub,500,'middle')
 return save('updates')
if __name__=='__main__':
 steps=list(map(int,sys.argv[1:]))
 fig1(steps);fig2(steps[-1])
def fig3(steps):
 def entry(s,eff):return find(tab('p2_cross',s),effect=eff,group=3,measure='within')
 start(512,'Within-group loss by training rule','Each point is reuse minus fresh under fixed weights. Matched texts are evaluated within the lower-frequency vocabulary. Lines denote paired row bootstrap intervals.')
 text(30,43,'The effect of switching to reuse depends on training',28,ink,700)
 text(30,78,'Within-group loss, reuse minus fresh   /   Lower favors reuse   /   Paired 95% intervals',18,sub)
 text(30,119,'Step',18,sub,700);text(145,119,'Weights',18,sub,700);text(704,119,'Change',18,sub,700);text(825,119,'95% interval',18,sub,700)
 for i in [0,2]:box(20,135+102*i,1000,99,'#F3F7FA',rx=7)
 def xp(z):return 302+350*(float(z)+.004)/.007
 for j in [-4,-2,0,2]:
  x=xp(j/1000)
  ln(x,138,x,440,grid if j else sub,1.3 if j else 2)
  text(x,467,('0' if j==0 else f'{j/1000:+.3f}'.replace('-','−')),17,sub,500,'middle')
 for i,s in enumerate(steps):
  y=170+i*102
  text(30,y+20,f'{s:,}',20,ink,700)
  for j,(name,k,c) in enumerate([('Base','B_on-B_off',blue),('Reuse','R_on-R_off',teal)]):
   r=entry(s,k);yy=y+j*39
   assert -.004<=float(r['lo'])<=float(r['hi'])<=.003
   text(145,yy,name,19,c,600)
   mark(r,xp,yy-6,c,'',j==1)
   text(699,yy,fmt(r,d=5),17,c,700);text(801,yy,ci(r),17,sub)
 text(476,497,'Change in nats per target',16,sub,500,'middle')
 return save('interaction')
