"""Plot the preselected Q2 reader from existing per-document bootstrap summaries."""
from pathlib import Path
from csv import DictReader
D=Path(__file__).resolve().parent
data=D.parent/'kv_overlap/data'
with open(data/'reads.csv') as f:
    raw={(r['metric'],r['panel']):r for r in DictReader(f) if r['layer']=='2' and r['pair']=='hi-lo' and r['group']=='all'}
with open(data/'matched_tv.csv') as f:
    matched={r['panel']:r for r in DictReader(f) if r['layer']=='2'}
navy='#14283F';ink='#455C74';blue='#3657B5';green='#00796F';grid='#D7E1EC'
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="342" viewBox="0 0 1080 342" role="img" font-family="Arial, Helvetica, sans-serif"><title>Weakening Q2 along K2 directions aligned with K1</title><desc>Paired contrasts for higher minus lower alignment under two matching controls, reported in two web samples. Points show means with 95% confidence intervals.</desc><rect width="1080" height="342" fill="white"/>']
def t(x,y,a,n=19,c=navy,w=500,anchor='start'):
    s.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{n}" text-anchor="{anchor}" font-weight="{w}">{a}</text>')
def line(x,y,x1,y1,c=grid,w=1):
    s.append(f'<line x1="{x}" y1="{y}" x2="{x1}" y2="{y1}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>')
def point(x,y,i):
    if i==0:s.append(f'<circle cx="{x}" cy="{y}" r="6.5" fill="{blue}" stroke="white" stroke-width="1.5"/>')
    else:s.append(f'<path d="M{x} {y-8} l8 8 -8 8 -8 -8 Z" fill="{green}" stroke="white" stroke-width="1.5"/>')
t(24,33,'Q2 reading K2',26,navy,700)
t(226,33,'Higher minus lower alignment with K1',21,ink)
for i,(x,c,n) in enumerate([(702,blue,384),(893,green,256)]):
    point(x,26,i);t(x+16,33,str(n)+' articles',19,c,700)
line(24,54,1056,54)
for j,(name,unit,ran,ticks,coef) in enumerate([
    ('Attention shift','TV gap (percentage points)',(-.5,4.5),[0,1,2,3,4],100),
    ('Prediction loss','NLL gap (0.001 nat / token)',(-3,7),[-2,0,2,4,6],1000),
    ('Loss at equal attention shift','NLL gap (0.001 nat / token)',(-3,7),[-2,0,2,4,6],1000)]):
    x0=26+j*354
    t(x0+159,85,name,21,navy,700,'middle');t(x0+159,111,unit,17,ink,500,'middle')
    X=lambda v:x0+234*(v-ran[0])/(ran[1]-ran[0])
    for a in ticks:
        line(X(a),130,X(a),243,navy if not a else grid,1.6 if not a else 1)
        t(X(a),268,str(a).replace('-','−'),18,ink,500,'middle')
    if j<2:line(x0+336,68,x0+336,273)
    for i,p in enumerate(['main','hold']):
        r=(raw['tv',p],raw['delta',p],matched[p])[j]
        m,l,h=(float(r[k])*coef for k in ('difference','lo','hi'))
        assert ran[0]<l<=m<=h<ran[1]
        y=158+i*55;c=[blue,green][i]
        line(X(l),y,X(h),y,c,3)
        for a in [l,h]:line(X(a),y-5,X(a),y+5,c,2)
        point(X(m),y,i);t(x0+315,y+7,f'{m:+.2f}',21,c,700,'end')
line(24,283,1056,283)
t(24,308,'Left and center match the equivalent K perturbation. Right matches the attention shift per head and position.',17,ink)
t(24,332,'V7-Base, step 61,036. Last 32 targets per article. Paired 95% bootstrap intervals by article.',17,ink)
(D/'query2.svg').write_text(''.join(s)+'</svg>',encoding='utf-8')
