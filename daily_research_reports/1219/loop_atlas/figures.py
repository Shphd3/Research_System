from pathlib import Path
from html import escape as e
import csv, json, statistics
root=Path(__file__).resolve().parent
out=root/'figures'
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
def card(k,name,seq,subtitle=''):
 # Each column is either a single operation, or two explicitly parallel paths.
 cols=[c.split('+') for c in seq.split('>')]
 assert len(cols)==4,(k,cols)
 d=Draw(k,name,245,desc=' → '.join(' and '.join(l[1:].replace('/',' ') for l in col) for col in cols))
 d.text(20,31,name,21,ink,1,'start');d.text(940,31,subtitle,17,grey,0,'end')
 d.line('20 48 H940','#d3dee9',False,lw=1)
 for j,col in enumerate(cols):
  x=114+244*j
  for r,l in enumerate(col):
   y=146 if len(col)==1 else 101+r*90
   d.box(x,y,l,198,72)
   if not j:continue
   for i,a in enumerate(cols[j-1]):
    if len(cols[j-1])==len(col) and i!=r:continue
    yp=146 if len(cols[j-1])==1 else 101+i*90
    co=palette[a[0]][1] if a[0] in 'kvg' else grey
    x0=x-145
    d.line(f'{x0} {yp} H{x0+19} V{y} H{x-102}',co)
 return d.finish()
def overview():
 d=Draw('v6','V6  ·  compute, writes and reuse',418,desc='Ten queries and five projected KV pairs. Layer 6 is the last writer. Layers 7 to 9 still update the residual stream.')
 d.text(24,35,'V6   /   One token through ten attention calls',23,ink,1,'start')
 d.text(936,35,'d = 640     T ≤ 1,024',18,grey,0,'end')
 X=lambda i:177+i*78
 for a,b,t,col in [(0,0,'L0',ink),(1,3,'Block A',blue),(4,6,'Block B',teal),(7,9,'Block C',rust)]:
  d.text((X(a)+X(b))/2,79,t,18,col,1)
  d.line(f'{X(a)-32} 89 H{X(b)+32}',col,False,'6 4')
 for y,t in [(128,'Query'),(191,'KV write'),(255,'KV read'),(317,'Context'),(373,'Shared FFN')]:d.text(18,y+6,t,17,grey,1,'start')
 for i in range(10):
  x=X(i);b=i in [0,1,2,4,6]
  if b:last=i
  if i<9:d.line(f'{x+31} 128 h15',grey,False,'3 3')
  d.box(x,128,'iQ'+str(i),58,42)
  if b:
   d.line(f'{x} 150 V167',blue,False,'2 4');d.box(x,191,'kW'+str(i),62,42);d.line(f'{x} 212 V231',teal)
  else:
   d.text(x,197,'—',20,grey);d.line(f'{x-46} 255 h13',teal)
  d.box(x,255,'vR'+str(last),58,42)
  d.box(x,317,('gFull' if i in [4,7,9] else 'i256'),67,37)
  d.box(x,373,'i'+('A' if i<=3 else 'B' if i<=6 else 'C'),67,35)
 return d.finish()
def read():
 d=Draw('fusion','V6  ·  two different gates',525,desc='Softmax over five raw value vectors at the source. A new query reads the same positions in the raw and fused channels, then mixes normalized results.')
 d.text(22,34,'Source position i   /   L6 writes once',21,ink,1,'start');d.text(938,34,'4 KV heads × 128',17,grey,0,'end')
 for j,l in enumerate(['V0','V1','V2','V4','V6']):
  x=72+j*95
  d.box(x,94,'v'+l,74,45);d.line(f'{x} 117 V144',teal)
 d.box(262,180,'vWeighted sum over 5 raw values/F6(i) per KV head',456,67)
 d.box(650,180,'gSource softmax/4 × 5 weights',223)
 d.line('538 180 H494',rust)
 d.box(650,94,'iState at L6/x(i)',223,62);d.line('650 126 V143')
 d.box(863,94,'kK6(i)/RoPE',132,62);d.line('762 94 H795',blue)
 d.line('22 249 H938','#d3dee9',False,lw=1)
 d.text(24,284,'Reader position j   /   L7, L8 or L9',21,ink,1,'start')
 d.text(938,284,'8 Q heads × 128',17,grey,0,'end')
 d.box(104,355,'kQ(j) · K6(i)/mask, scale',171)
 d.line('929 94 H947 V304 H104 V319',blue)
 d.line('104 390 V422',blue);d.box(104,459,'kA(j, i)/softmax on i',171)
 d.line('190 459 H207 V356 H232',blue);d.line('190 459 H232',blue)
 d.box(338,356,'vA × V0/RMSNorm',204);d.box(338,459,'vA × F6/RMSNorm',204)
 d.line('35 94 H11 V310 H338 V319',teal)
 d.line('262 214 V229 H460 V403 H338 V422',teal)
 d.box(602,356,'gQuery gate/g(j) × raw scale',212);d.box(602,459,'gOutput gate/[1 − g(j)] × og',212)
 for y in [356,459]:d.line(f'441 {y} H493',teal);d.line(f'709 {y} H740 V408 H769',rust)
 d.box(855,408,'oSum then O/residual add',166)
 return d.finish()
def plot():
 d=Draw('flip','R4 value coding  ·  two disjoint sets',341,desc='Confidence intervals are paired by document. A positive difference favors contiguous groups.')
 d.text(22,34,'R4  /  NLL of interleaved minus contiguous coding',21,ink,1,'start')
 d.text(936,34,'1e-6 nat per target',17,grey,0,'end')
 x=lambda v:542+v*1.05
 for i in [-300,-200,-100,0,100,200,300]:
  d.line(f'{x(i)} 72 V263',grey if not i else '#d3dee9',False,lw=1)
  d.text(x(i),288,i,16,grey)
 rows=list(csv.DictReader((root/'effects.csv').open()))
 for j,row in enumerate(rows):
  y=95+j*48;c=blue if j%2==0 else teal
  d.text(20,y+6,('First' if j<2 else 'New')+'  ·  '+('body' if j%2==0 else 'summary'),17,c,1,'start')
  m,l,h=[float(row[a])*1e6 for a in ['mean','ci95_low','ci95_high']]
  d.line(f'{x(l)} {y} H{x(h)}',c,False,lw=4);d.r(x(m)-7,y-7,14,14,c,7)
  d.text(934,y+6,f'{m:+.0f}',18,c,1,'end')
 d.text(223,325,'Interleaved better',17,teal,1,'start');d.text(859,325,'Contiguous better',17,blue,1,'end')
 return d.finish()
def mainfigs():
 return dict(v6=overview(),fusion=read(),flip=plot(),moe=card('moe','V6   /   two FFN branches','iFFN input/x at round t>gStage gate/sigmoid+gRouter t/bias in top 3>vShared A, B, C/width 512+k3 of 224/width 1,024>oWeighted sum/residual add','d = 640'),
 tok=card('tok','V6   /   hidden-state bypass','iEmbedding/unit RMS+iEarlier states/unit RMS>gToken mixer/softmax depth>vAttention input/scale A+vFFN input/scale F>oResidual path/next state','Two separate sets of scores'),
 v3=card('v3','K1   /   slots compete for attention','iEarlier slots/K and V+kCurrent query/position j>kScores per slot/token × depth>gSlot bias/joint softmax>vValue read/all visible slots','Multi-slot path'),
 v7=card('v7','V7-A   /   U-Net branch','iStage A/T positions>kChunk mean/T ÷ s+iFine skip/T positions>vStage B/expand delta+iFine skip/T positions>oAdd at C/T positions','s = 2 or 4'),
 gate=card('gate','E48   /   conditional read strength','iCurrent token/per layer>kEarlier matches/same token+gState gate/read strength>vRetrieved V/per head+gScale/each head>oExtra read/residual path','Separate MoE study'))

def trainplot():
 d=Draw('training','Ten rounds  /  training evidence',346,desc='Final paired differences against Latest at 16,744,448 training targets, 130,816 validation targets. Negative values favor the alternative.')
 d.text(20,34,'Validation NLL relative to Latest',21,ink,1,'start');d.text(940,34,'1e-3 nat per target',17,grey,0,'end')
 x=lambda z:655+z*13
 for v in [-30,-20,-10,0,10]:
  d.line(f'{x(v)} 64 V278',grey if not v else '#d3dee9',False,lw=1);d.text(x(v),303,v,17,grey)
 data={a['arm']+a['seed']:float(a['nll']) for a in csv.DictReader((root/'training.csv').open())}
 for i,s in enumerate(['1213','1214','1215']):
  y=98+72*i
  d.text(18,y+6,'Seed '+s,17,ink,1,'start')
  for j,(a,t,c) in enumerate([('v6','Fusion',teal),('full','Refresh',blue)]):
   z=1000*(data[a+s]-data['latest'+s]);w=y-14+j*28
   d.text(131,w+6,t,17,c,1,'start')
   d.r(min(x(z),655),w-7,abs(x(z)-655),14,c,3);d.text(930,w+6,f'{z:+.2f}',18,c,1,'end')
 d.text(260,334,'Lower loss',17,teal,1,'start');d.text(785,334,'Higher loss',17,grey,1,'end')
 return d.finish()
def morefigs():
 return dict(training=trainplot(),aligned=card('aligned','Readback   /   128 prefix positions to 4 slots','i4 groups/32 tokens each>kQ6 at group end/K0 in group+vGroup means/K6 and F6>vRead V0/within group+kPreserve group/mass bias>o4 slots/L6 to L9','Frozen origin, then adaptation'),
  code=card('code','R4   /   8,448 FP16 numbers per head','iPrefix V/256 × 64>kTop 32 axes/256 × 32+vLast 32 axes/256 × 32>kKeep per token/8,192+g8 group means/256>oRestore V/256 addresses','Contiguous or interleaved'),
  schedules=card('schedules','Proposed   /   hold the number of writes fixed','iTen-write/parent weights>gSearch 126 sets/calibration+kFixed schedules/reference>vFreeze winner+vFreeze baselines>oHeld-out loss/and cost','No new training results'),
  v4=card('v4','V4 to V5   /   changing support paths','iToken state>kHybrid read/windows+vEarlier states/same position>gToken mixer/in V5+gGated MoE/shared branch>oResidual state/next round','Design changes only'))
if __name__=='__main__':
 mainfigs();morefigs()
 for line in (root/'atlas.tsv').read_text().splitlines():
  if not line.strip(): continue
  group,id,title,grade,section,path,method,compare=line.split('|')
  card('p'+id.replace('.',''),title,path,'   /   '+id)

def variants():
 return dict(narrow=card('narrow','V7-A   /   narrow sublayer','iResidual/512>kRead/512 to 256>vAttention or FFN/work at 256>oWrite and add/256 to 512','Separate maps per sublayer'),
 kv128=card('kv128','V7-A   /   KV bottleneck','iWriter state/512>gProjection/128>kFull key heads+vFull value heads>oStandard read/expanded KV','Low-rank weights'),
 hash=card('hash','V7-A   /   lexical features','iInput tokens>kCausal n-grams/2 or 2 and 3+iEmbedding>vGated lookup/64 per hash+iToken state>oSum at entry/before L0','65,536 hash rows'),
 exit=card('exit','V7-A   /   adaptive exit','iAfter L3>gConfidence/early logits>vConfident/keep logits+kActive tokens/later FFN>oToken outputs','Auxiliary weight 0.2'))
if __name__=='__main__':variants()
def zooms():
 d=Draw('banks','Three memory policies  /  same token',418,desc='At a single source position, Replay references a writer. V6 mixes raw values. Depth-Attention scores prior keys and reads mixed values.')
 d.text(18,33,'Which values reach the next sequence read?',22,ink,1,'start')
 d.text(932,33,'Schematic source sets',17,grey,0,'end')
 for j,(name,bank,rule,z) in enumerate([('KV Replay',['W1','W2','W3'],'kLatest writer/one KV pair','oNew Q reads/K3 and V3'),('V6 at L6',['V0','V1','V2','V4','V6'],'gMix by gate/from state x6','oK6 with V0/and mixture F6'),('Depth-Attn',['Mix 1','Mix 2','New V'],'gDepth scores/Q vs stored K','oCurrent K/and mixed V')]):
  y=103+120*j
  d.text(20,y-8,name,19,ink,1,'start');d.text(20,y+19,['Hold','Raw slots','Mixed slots'][j],17,grey,0,'start')
  for n,a in enumerate(bank):
   w=350/len(bank);x=176+w*(n+.5)
   d.box(x,y-14,('i' if j==0 and n<2 else 'v')+a,w-8,45)
   if j or n==2:d.line(f'{x} {y+9} V{y+30} H535',teal,False)
  d.line(f'535 {y+30} V{y} H554',teal)
  d.box(644,y,rule,174,78);d.line(f'731 {y} H752')
  d.box(849,y,z,187,78)
  if j<2:d.line(f'18 {y+60} H937','#d3dee9',False,lw=1)
 d.finish()
 d=Draw('semantic','Two independent axes of compression',424,desc='Sharing coordinates across positions retains separate addresses. Group pooling replaces many addresses with one and changes attention probabilities.')
 d.text(20,34,'Coordinate sharing and address merging',22,ink,1,'start')
 d.text(935,34,'One group of four tokens',17,grey,0,'end')
 for j,title in enumerate(['Full memory','Shared coordinates','Merged address']):
  x=25+j*313
  d.text(x+140,84,title,19,ink,1)
  d.box(x+140,133,'kQuery',142,44)
  count=4 if j<2 else 1
  for n in range(count):
   a=x+140+(n-1.5)*69 if count==4 else x+140
   d.line(f'{x+140} 156 L{a} 202',blue)
   d.box(a,226,'k'+('K'+str(n+1) if count==4 else 'Group K'),57 if count==4 else 173,42)
   d.line(f'{a} 248 V262',teal)
   if j==0:
    d.box(a,306,'vV'+str(n+1),57,79)
   if j==1:
    d.box(a,286,'vV'+str(n+1),57,39)
   if j==2:
    d.box(a,306,'vGroup V',173,79)
  if j==1:d.box(x+140,326,'gShared tail coordinates',264,38)
  d.text(x+140,389,['4 distinct addresses','4 distinct addresses','1 address and count'][j],17,grey,1)
  if j<2:d.line(f'{x+296} 69 V401','#d3dee9',False,lw=1)
 d.finish()
if __name__=='__main__':zooms()

