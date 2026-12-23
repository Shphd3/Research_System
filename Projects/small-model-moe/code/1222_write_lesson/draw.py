"""Numerical replay of saved aggregates for plotting. No model execution."""
from pathlib import Path
import numpy as np, math, csv, json
from html import escape
root=Path(__file__).resolve().parents[4]
m=root/'.research/runtime/1219_write'
out=root/'daily_research_reports/1222/write_lesson'
out.mkdir(parents=True, exist_ok=True)
def recheck(src,summary,col,keys,n):
    with np.load(m/src) as a:
        assert a['seeds'].tolist()==[1213,1214,1215]
        names=a['names'].tolist()
        diff=lambda key: a['loss'][:,names.index(key)].astype(float)-a['loss'][:,names.index('full')].astype(float)
        dr={r[col]:r for r in csv.DictReader((m/summary).open())}
        ix=np.random.default_rng(1219).integers(0,n,(10000,n))
        for key in keys:
            arr=diff(key); assert arr.shape==(3,n,255)
            per=arr.mean((0,2))
            lo,hi=np.quantile(per[ix].mean(1),(.025,.975))
            stats=[arr.mean(),lo,hi,*arr.mean((1,2))]
            ref=dr[key+'-full' if key.startswith('skip') else key]
            np.testing.assert_allclose(stats,[float(ref[t]) for t in ('mean','lo','hi','1213','1214','1215')],atol=1e-9)
            yield [key,n,255,*stats]
full=list(recheck('run/test.npz','policy.csv','candidate_minus_baseline',[f'skip_KV_{i}' for i in range(1,10)],128))
proj=list(recheck('project.npz','project.csv','contrast',['KV66','KV67','KV76'],31))
with open(out/'values.csv','w') as fp:
    w=csv.writer(fp); w.writerow(['contrast','docs','targets_per_doc','mean','lo','hi','1213','1214','1215'])
    w.writerows(full+proj)
print('Fraction recovered:',1-proj[1][3]/proj[0][3]);print('Loss changes',[(r[0],round(r[3],6)) for r in full])
ink='#14283f';muted='#4c6076';blue='#3657b5';teal='#00796f';warm='#a14915';grid='#cedce8';green='#e3f5f0';cold='#eaf0ff'
def start(h,title,desc):
    global s
    s=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {h}" role="img"><title>{escape(title)}</title><desc>{escape(desc)}</desc><rect width="1000" height="{h}" fill="white"/>']
    tx(20,37,title,30,ink,700)
def tx(x,y,v,fs=19,c=ink,b=400,a='start',extra=''):
    s.append(f'<text x="{x}" y="{y}" text-anchor="{a}" font-family="Arial, sans-serif" font-weight="{b}" font-size="{fs}" fill="{c}" {extra}>{escape(str(v))}</text>')
def line(x,y,X,Y,c=grid,w=1.4,extra=''):
    s.append(f'<path d="M{x} {y} L{X} {Y}" stroke="{c}" stroke-width="{w}" {extra}/>')
def box(x,y,w,h,c,rad=4,extra=''):
    s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{c}" {extra}/>')
def dot(x,y,r,c,extra=''):
    s.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" {extra}/>')
def save(name):
    (out/(name+'.svg')).write_text(''.join(s)+'</svg>')
def arrow(x,y,X,Y,c=muted,extra=''):
    line(x,y,X,Y,c,2.4,extra)
    ang=math.atan2(Y-y,X-x)
    for b in [-.47,.47]:line(X,Y,X-11*math.cos(ang+b),Y-11*math.sin(ang+b),c,2.4)
start(484,'What does one skipped KV write cost?','Frozen d160 Full. Within each group of three layers, switching to the previous key and value is most costly at the group boundary. Each point is a separate intervention.')
tx(21,71,'Extra NLL per target (nats, log scale)  ·  Lower means less harm from using the previous KV.',20,muted)
def pos(i):return 165+94*(i-1)
def height(x):return 153+78*math.log10(.1/x)
for j in range(3):
    x=pos(j*3+1)-46
    box(x,90,280,315,'#f4f7fb' if j!=1 else '#edf3f9',9)
    tx(x+140,115,'Stage '+('ABC'[j]),20,ink,700,'middle')
for v in [.1,.01,.001,.0004]:
    y=height(v)
    line(118,y,961,y)
    tx(102,y+6,str(v),18,muted,400,'end')
for j,row in enumerate(full):
    _,_,_,mean,lo,hi,*_=row
    x=pos(j+1);y=height(mean)
    c=blue if j%3==0 else teal
    if j%3!=0:line(x-94,height(full[j-1][3]),x,y,'#96adbf',2.3)
    line(x,height(lo),x,height(hi),c,3)
    for h in (height(lo),height(hi)):line(x-6,h,x+6,h,c,2)
    dot(x,y,6.8,c)
    tx(x,height(hi)-12,f'{mean:.5f}',17,c,700,'middle')
    tx(x,396,f'L{j+1}',20,c,700,'middle')
for j in range(9):dot(pos(j+1),height(full[j][3]),6.6,blue if j%3==0 else teal)
tx(20,432,'Layer tested',18,muted,600)
dot(199,426,6,blue);tx(213,432,'New projection group',18,blue)
dot(477,426,6,teal);tx(491,432,'Within group',18,teal)
tx(21,469,'DCLM  ·  3 seeds  ·  128 shared articles × 255 targets per seed  ·  95% paired article intervals',18,muted)
save('cost')
start(361,'Why is reusing L6 costly at L7?','Only the input to the KV projections and the projection group are crossed. The full model uses L7 input with L7 projection.')
tx(20,70,'L7 query fixed  ·  Extra NLL vs. the original L7  ·  Lower is better',20,muted)
tx(28,110,'Input',19,muted,600);tx(133,110,'Projection',19,muted,600)
def sx(v):return 315+13800*v
for tick in [0,.01,.02,.03,.04]:
    line(sx(tick),121,sx(tick),269)
    tx(sx(tick),293,f'{tick:.2f}',18,muted,400,'middle')
for i,row in enumerate(proj):
    key,_,_,v,lo,hi,*_=row;y=146+53*i
    c=teal if i==1 else blue
    tx(49,y+6,'L'+key[-2],22,ink,700,'middle')
    tx(179,y+6,'L'+key[-1],22,c,700,'middle')
    arrow(89,y,130,y)
    box(315,y-9,13800*v,18,c,2)
    line(sx(lo),y,sx(hi),y,ink,2.2)
    for p in [hi,lo]:line(sx(p),y-6,sx(p),y+6,ink,2)
    tx(974,y+7,f'{v:.6f}',21,c,700,'end')
tx(590,319,'Extra NLL (nats per target)',18,muted,500,'middle')
tx(21,350,'d160 Full  ·  3 seeds  ·  31 shared articles × 255 targets per seed  ·  95% paired article intervals',18,muted)
save('projection')
start(404,'V7-C: what changes when L8 reads a different memory?','Proposed four interventions on the same reader. Q8 always scores the selected keys. The same weights read V0 and the selected fused values. All subsequent L9 reads use the original cache.')
tx(20,69,'Proposed intervention  ·  Keep the L8 query, mask and output gates fixed. Recompute the experts.',20,muted)
box(26,105,115,57,cold);tx(83,141,'Q8',25,blue,700,'middle')
box(26,187,115,57,green,6,'id="kfill"');tx(83,223,'K8',25,teal,700,'middle','id="klabel"')
arrow(141,135,207,162);arrow(141,214,207,189)
box(210,137,160,79,'#eef2f6')
tx(290,168,'Attention',20,ink,600,'middle');tx(290,195,'weights',20,ink,600,'middle')
arrow(370,175,454,175)
line(455,122,455,245,muted,2.4);arrow(455,122,535,122);arrow(455,245,535,245)
box(539,94,155,56,cold);tx(616,130,'Read V0',21,blue,700,'middle')
box(539,217,155,56,green,5,'id="ffill"');tx(616,253,'Read F8',21,teal,700,'middle','id="flabel"')
arrow(694,122,775,158);arrow(694,245,775,201)
box(779,139,194,83,'#eef2f6')
tx(876,171,'L8 update',21,ink,600,'middle');tx(876,200,'and experts',20,ink,600,'middle')
arrow(876,222,876,301)
box(776,305,200,53,cold);tx(876,338,'L9 → loss',22,blue,700,'middle')
line(22,294,710,294)
tx(23,324,'K selects positions. F supplies fused content.',20,ink,600)
tx(23,352,'The direct V0 path stays on. Changing K affects both reads.',19,muted)
tx(24,390,'L9 receives the changed state but reads the original K8 and F8. No write is deleted.',19,muted)
save('switch')
start(438,'A large update can cancel in the readout','Two-token arithmetic example. Opposite redirections along the first axis cancel at equal attention weights. The smaller second component survives. No model measurements.')
tx(21,70,'Illustration  ·  Two positions, one head, fixed keys  ·  The same change in F is used throughout.',19,muted)
line(345,95,345,365);line(674,95,674,365)
tx(179,115,'1   Change by position',21,ink,700,'middle')
tx(509,115,'2   Update energy',21,ink,700,'middle')
tx(839,115,'3   Weighted change',21,ink,700,'middle')
for j,x in enumerate([180,835]):
    y=256;sc=40
    arrow(x-145,y,x+145,y,'#8799ad')
    arrow(x,y+42,x,158,'#8799ad')
    tx(x-18,161,'u2',18,teal,600,'end')
    tx(x+125,280,'u1',18,blue,600)
    tx(x-5,278,'0',16,muted,400,'end')
    for t in [-3,3]:
        line(x+t*sc,y-4,x+t*sc,y+4,muted)
    if j==0:
        arrow(x,y,x+120,y-40,blue);arrow(x,y,x-120,y-40,blue)
        for t in [-1,1]:line(x+120*t,y-40,x+120*t,y,teal,2,'stroke-dasharray="4 3"')
        tx(x-85,200,'B (−3, 1)',18,ink,600,'middle');tx(x+85,200,'A (3, 1)',18,ink,600,'middle')
        tx(x,334,'Opposite along u1',20,blue,600,'middle')
        tx(x,360,'Aligned along u2',20,teal,600,'middle')
    else:
        line(x,y-40,x+0.01,y-40,blue,2,'id="readGuide" stroke-dasharray="4 3"')
        line(x,y,x,y-40,teal,4,'id="readArrow"')
        dot(x,y-40,7,teal,'id="readTip"')
        tx(x+66,175,'(0.0, 1.0)',20,teal,700,'middle','id="readText"')
        tx(x,333,'50% A  +  50% B',20,ink,600,'middle','id="weights"')
        tx(x,360,'Only u2 remains',19,teal,600,'middle','id="outtip"')
for i,(tag,num,c,detail) in enumerate([('u1',.9,blue,'3² + (−3)² = 18'),('u2',.1,teal,'1² + 1² = 2')]):
    y=151+109*i
    tx(373,y+20,tag,21,c,700)
    tx(645,y+20,f'{num*100:.0f}%',21,c,700,'end')
    box(374,y+32,270,19,'#e9eff5');box(374,y+32,270*num,19,c)
    tx(375,y+76,detail,18,muted)
line(24,382,977,382)
tx(22,416,'Energy sums squared changes. Attention averages signed changes before the model makes a prediction.',18,muted)
save('spectrum')
