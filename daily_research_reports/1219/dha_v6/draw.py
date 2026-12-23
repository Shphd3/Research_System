from pathlib import Path
from html import escape as e
import csv, json, statistics
root=Path(__file__).resolve().parent
out=root
out.mkdir(exist_ok=True)
ink='#14283F'; grey='#4C6076'; blue='#3657B5'; teal='#00796F'; rust='#9F451C'
palette={'i':('#f1f4f8',ink),'k':('#eaf0ff',blue),'v':('#e5f6f2',teal),'g':('#fff0df',rust),'o':('#14283F','#fff')}
class Draw:
 def __init__(s,k,title,h,w=960,desc=''):
  s.k=k;s.a=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title-{k} desc-{k}" font-family="DejaVu Sans, sans-serif"><title id="title-{k}">{e(title)}</title><desc id="desc-{k}">{e(desc or title)}</desc><defs>']
  for i,c in enumerate([grey,blue,teal,rust,ink]):
   s.a.append(f'<marker id="{k}arrow{i}" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L7,4 L0,8 Z" fill="{c}"/></marker>')
  s.a.append(f'</defs><rect width="{w}" height="{h}" fill="white"/>')
 def text(s,x,y,t,n=18,c=ink,b=0,anc='middle'):
  s.a.append(f'<text x="{x}" y="{y}" font-size="{n}" fill="{c}" font-weight="{700 if b else 400}" text-anchor="{anc}">{e(str(t))}</text>')
 def r(s,x,y,w,h,c,rad=6,stroke='none'):
  s.a.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{c}" stroke="{stroke}"/>')
 def line(s,path,c=grey,arrow=True,dash='',lw=2):
  m=f' marker-end="url(#{s.k}arrow{[grey,blue,teal,rust,ink].index(c)})"' if arrow else ''
  ds=f' stroke-dasharray="{dash}"' if dash else ''
  s.a.append(f'<path d="M{path}" fill="none" stroke="{c}" stroke-linejoin="round" stroke-width="{lw}"{m}{ds}/>')
 def box(s,x,y,l,w=190,h=68):
  p=l[0];lines=l[1:].split('/');bg,fg=palette[p]
  s.r(x-w/2,y-h/2,w,h,bg,9)
  for j,z in enumerate(lines):
   s.text(x,y+6+(j-(len(lines)-1)/2)*27,z,17 if j else 18,fg,not j)
 def finish(s):
  a=''.join(s.a)+'</svg>';(out/(s.k+'.svg')).write_text(a);return a


# Diagram 1. Match three candidate positions and current weights to isolate the value path.
colors=['#4363AF','#C45A22','#008476']
mid='#536981'
mut='#7891A7'
def rule(d,x1,y,x2):
 d.line(f'{x1} {y} H{x2}','#d8e2ed',False,lw=1.3)
def band(d,x,y,w,h,v,name):
 a=x-w/2
 d.a.append(f'<defs><clipPath id="{d.k}-{name}"><rect x="{a}" y="{y}" width="{w}" height="{h}" rx="7"/></clipPath></defs><g clip-path="url(#{d.k}-{name})">')
 for j,q in enumerate(v):
  if q:
   d.r(a,y,q*w+0.25,h,colors[j],0);a+=w*q
 d.a.append('</g>')
def connect(d,px,py,tx,ty,c=grey):
 d.line(f'{px} {py} C {px} {(py+ty)/2+7} {tx} {(py+ty)/2-7} {tx} {ty}',c,True,lw=2.3)
def content():
 d=Draw('mixtures','Same weights, different value sources',600,1040,
 'Toy example for one source position. With identical final weights of 20, 50, and 30 percent, V1 contributes 12.5 percent through a previous mixture in DHA and 50 percent as a raw slot in V6.')
 t=d.text;r=d.r
 # The bar colors track explicit value paths, not learned channel dimensions.
 r(16,12,1008,575,'#F7F9FC',20)
 t(45,52,'One token  /  Three writes',23,ink,1,'start');t(994,52,'Illustrative weights',18,mid,0,'end')
 rule(d,44,72,995)
 d.line('520 95 V557','#d5dfeb',False,lw=1.5)
 for j,x in enumerate([266,774]):
  t(x,121,['DHA','Hengjie V6'][j],30,ink,1)
  t(x,154,['Reuse a previous mixture','Reuse the original values'][j],20,mid)
  for n,(z,name) in enumerate(zip([x-154,x,x+154],['V0',('F1' if not j else 'V1'),'V2'])):
   if n==1:r(z-68,177,136,85,'#FDEBD9',11)
   t(z,204,name,21,rust if n==1 else ink,1)
   shares=[[1,0,0],([0,1,0] if j else [.75,.25,0]),[0,0,1]][n]
   band(d,z,217,108,30,shares,'src'+str(j)+str(n))
   connect(d,z,266,z if n==1 else x+(n-1)*94,322,rust if n==1 else grey)
   tx=z+([-28,37,28][n]);t(tx,299,['20%','50%','30%'][n],17,rust if n==1 else grey,1)
  r(x-166,329,332,57,'white',10,'#CEDBEB')
  t(x,364,'Weighted sum',20,ink,1)
  d.line(f'{x} 387 V411',grey,True,lw=2.3)
  band(d,x,419,400,39,([.575,.125,.3] if not j else [.2,.5,.3]),'res'+str(j))
  t(x-235,446,'F2',18,ink,1,'start')
  q=(x+55 if not j else x-20)
  d.line(f'{q} 459 V475 H{x} V487',colors[1],False,lw=2.5)
  t(x,521,['12.5% from V1','50% from V1'][j],26,rust,1)
  t(x,555,['50% × 25%','50% × 100%'][j],19,mid)
 return d.finish()
def readout():
 d=Draw('readout','DHA and Hengjie V6  /  What can the next layer change?',651,1040,
 'DHA computes fresh K and V, then mixes values at the source. V6 holds the L6 memory, reuses K6 and attends to V0 and F6 with the same weights. The L7 receiver gates their normalized reads.')
 t=d.text;r=d.r;ln=d.line
 r(14,10,1012,631,'#F7F9FC',20)
 ln('520 36 V617','#d4dfeb',False,lw=1.5)
 def cell(x,y,w,h,bg,c,label,sz=19,stroke='none'):
  r(x-w/2,y-h/2,w,h,bg,10,stroke);t(x,y+sz*.34,label,sz,c,1)
 def arrow(x,y1,y2,c=grey):ln(f'{x} {y1} V{y2}',c,True,lw=2.5)
 for j,x in enumerate([267,773]):
  t(x,62,['DHA  (DWA)','Hengjie V6'][j],28,ink,1)
  t(x,94,['Mix at every layer','L6 writes, L7 reads'][j],19,mid)
  rule(d,x-219,113,x+219)
  t(x,145,'01    AT SOURCE POSITION i',16,grey,1)
  if not j:
   for n,name in enumerate(['Mixed A','Mixed B','New V']):
    z=x+(n-1)*142
    if n<2:
     band(d,z,168,104,12,[[.5,.5,0],[.25,.75,0]][n],f'ab{n}')
    else:band(d,z,168,104,12,[0,0,1],f'ab{n}')
    t(z,207,name,18,ink,1)
    connect(d,z,219,x+(n-1)*102,249)
  else:
   for n,k in enumerate([0,1,2,4,6]):
    z=x+(n-2)*88
    r(z-32,168,64,12,['#4363af','#c45a22','#008476','#7554a4','#3688ac'][n],6)
    t(z,207,'V'+str(k),18,ink,1)
    connect(d,z,219,x+(n-2)*61,249)
  cell(x,279,347,48,'#FCE8D7',rust,['Mix V by group Q · K scores','Mix V by a gate on state x6'][j],19)
  arrow(x,304,325)
  cell(x,355,370,49,'#E3F3F0',teal,['Current K   |   Mixed F','Latest K6   |   V0 and F6'][j])
  t(x,415,['Store K and F as a depth anchor','Reuse unchanged at L7–L9'][j],18,ink,1)
  rule(d,x-219,433,x+219)
  t(x,464,'02    AT READER POSITION j',16,grey,1)
  cell(x,508,377,46,'#E5ECFC',blue,['A = softmax(Q · current K)','A = softmax(Q7 · K6)'][j])
  if not j:
   arrow(x,532,555,blue)
   cell(x,584,292,50,ink,'white','A × F',21)
  else:
   for sign,v in [(-1,'V0'),(1,'F6')]:
    z=x+sign*125
    ln(f'{x} 532 V543 H{z} V553',blue,True,lw=2.2)
    cell(z,576,192,41,ink,'white','A × '+v,20)
   ln(f'{x-125} 597 V615 H{x-106}',teal,True)
   ln(f'{x+125} 597 V615 H{x+106}',teal,True)
   t(x,622,'Normalize & gate',18,teal,1)
 return d.finish()
if __name__=='__main__':
 content()
 readout()

