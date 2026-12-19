"""Rebuild both N9w figures and the contact sheet from the paired measurements."""
import csv
from json import loads
from math import isclose
from pathlib import Path
from statistics import mean
import subprocess
import sys
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'figure_gallery/n9w.csv'
with SOURCE.open(encoding='utf-8-sig', newline='') as f:
    rows = list(csv.DictReader(f))
assert [r['condition'] for r in rows] == ['rare','transfer']
for r in rows:
    assert [r[k] for k in ('model','ref','bucket','metric')] == ['h_stack_fg','hl_gg','tail_first','nll']
    for k in ('lo', 'delta', 'hi'):
        r[k] = float(r[k])
    assert r['lo'] < r['delta'] < r['hi']
    for key, count, n in [('per_domain','domains_lower',9), ('per_seed','seeds_lower',3)]:
        r[key] = loads(r[key])
        assert len(r[key]) == n and sum(v < 0 for v in r[key]) == int(r[count])
        assert isclose(mean(r[key]), r['delta'], abs_tol=1e-12)
        assert all(abs(v)<.018 for v in r[key])
assert rows[0]['hi'] < 0 and rows[1]['lo'] < 0 < rows[1]['hi']
assert [r['domains_lower'] for r in rows] == ['9','4']

NAVY, SLATE, LIGHT = '#14283F','#4C6076','#DDE5EE'
INDIGO, TEAL = '#3657B5','#00796F'
WHITE = '#FFFFFF'
FACES = 'Lexend, Arial, sans-serif'
SERIF = 'Roboto Serif, Georgia, serif'
elements=[]
add=elements.append
def txt(x,y,s,size=17,c=NAVY,w=400,align='start',font=FACES):
    add(f'<text x="{x}" y="{y}" font-size="{size}" font-family="{font}" fill="{c}" font-weight="{w}" text-anchor="{align}">{escape(str(s))}</text>')
def rect(x,y,w,h,c,rx=0):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{c}"/>')
def line(x,y,b,d,c=LIGHT,sw=1.25):
    add(f'<line x1="{x}" y1="{y}" x2="{b}" y2="{d}" stroke="{c}" stroke-width="{sw}" />')
def dot(x,y,r,c):
    add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" stroke="white" stroke-width="1.7"/>')
def diamond(x,y,r,c):
    add(f'<polygon points="{x-r},{y} {x},{y-r} {x+r},{y} {x},{y+r}" fill="{c}" stroke="white" stroke-width="1.6"/>')
def fmt(v,n=5):
    return f'{v:+.{n}f}'.replace('-','−') if v else '0'
def interval(x,y,row,c):
    a,b=x(row['lo']),x(row['hi'])
    line(a,y,b,y,c,5)
    for p in (a,b):line(p,y-9,p,y+9,c,2.5)
    diamond(x(row['delta']),y,11,c)
def heading(h,title,kind,desc):
    elements.clear()
    add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 {h}" width="1120" height="{h}" role="img" xml:lang="en">')
    add(f'<title>{title}</title><desc>{desc}</desc>')
    rect(0,0,1120,h,WHITE)
    add('<g id="header">')
    txt(38,36,'N9w    /    LOW-FREQUENCY TOKENS AT FIRST OCCURRENCE',14,INDIGO,600)
    txt(1082,36,kind,14,SLATE,600,'end')
    txt(36,87,title,32,NAVY,600,'start',SERIF)
    txt(38,123,'Candidate (h_stack_fg) minus baseline (hl_gg). Negative values favor the candidate.',17,SLATE)
    add('</g>')
def finish(name):
    add('</svg>')
    (HERE/name).mkdir(exist_ok=True)
    (HERE/name/'figure.svg').write_text('\n'.join(elements)+'\n',encoding='utf8')

def paired():
    heading(762,'Lower loss in all nine topics, but mixed transfer gains','PAIRED COMPARISONS',
            'A circle and a diamond pair the two estimates for one topic. Topics are sorted by the change in loss.')
    x=lambda v: 501+17500*v
    line(38,146,1082,146)
    dot(49,176,7.5,INDIGO)
    txt(66,182,'Loss',18,INDIGO,600)
    diamond(153,176,9,TEAL)
    txt(171,182,'Change in loss',18,TEAL,600)
    txt(1082,182,'9 topics, equally weighted   /   3 seeds',16,SLATE,400,'end')
    rect(33,201,1054,50,'#EFF3FE',5)
    rect(33,255,1054,50,'#E9F6F3',5)
    for i in (-15,-10,-5,0,5,10):
        xx=x(i/1000)
        for a,b in ((201,305),(351,666)):
            line(xx,a,xx,b,'#6B7D93' if i==0 else LIGHT,2 if i==0 else 1.1)
        txt(xx,335,fmt(i/1000,3),15.5,NAVY if not i else SLATE,600 if not i else 400,'middle')
    for r,c,title,y in zip(rows,[INDIGO,TEAL],['Mean loss','Mean change'],[226,280]):
        add(f'<g id="mean-{r["condition"]}">')
        txt(46,y+6,title,17,c,600)
        interval(x,y,r,c)
        txt(878,y+6,fmt(r['delta']),19.8,c,600,'end')
        txt(1076,y+6,f"[{fmt(r['lo'])}, {fmt(r['hi'])}]",16.2,SLATE,400,'end')
        add('</g>')
    txt(47,335,'Topic',16,SLATE,600)
    txt(884,335,'Loss',16,INDIGO,600,'end')
    txt(1075,335,'Change in loss',16,TEAL,600,'end')
    line(38,351,1082,351)
    for j,i in enumerate(sorted(range(9),key=rows[1]['per_domain'].__getitem__)):
        y=369+j*35
        u,v=[r['per_domain'][i] for r in rows]
        a,b=x(u),x(v)
        dy=6.6 if abs(a-b)<16 else 0
        add(f'<g id="topic-{i}">')
        txt(68,y+6,i,17,SLATE,600,'middle')
        line(a,y-dy,b,y+dy,'#ABBDCF',2.4)
        dot(a,y-dy,7.3,INDIGO)
        diamond(b,y+dy,9,TEAL)
        txt(884,y+6,fmt(u),17,INDIGO,400,'end')
        txt(1075,y+6,fmt(v),17,TEAL,400,'end')
        if j==3:line(38,y+17,1082,y+17,'#CAD7E3')
        add('</g>')
    line(38,667,1082,667)
    txt(38,702,'Loss change compares training with and without related text at a fixed budget and topic exposure.',16,SLATE)
    txt(38,733,'Loss is measured in nats per token. Brackets show paired 95% bootstrap intervals for the means.',16,SLATE)
    finish('a')

def distribution():
    heading(575,'Lower loss across topics, mixed gains from related text','TOPIC DISTRIBUTIONS',
            'Each numbered circle represents one topic. Diamonds show means. Only the interval for the change in loss spans zero.')
    x=lambda v: 568+19500*v
    for j,(r,title,sub,c,bg) in enumerate(zip(rows,['Loss','Loss change'],['Low exposure','With vs. without'],[INDIGO,TEAL],['#F0F4FF','#EAF7F4'])):
        t=151+j*199
        add(f'<g id="{r["condition"]}">')
        rect(28,t,1064,148,bg,9)
        for tick in (-15,-10,-5,0,5,10,15):
            xx=x(tick/1000)
            line(xx,t+9,xx,t+139,'#6C7D90' if not tick else '#D6E1EC',2 if not tick else 1)
            if not j:txt(xx,330,fmt(tick/1000,3),16,NAVY if not tick else SLATE,600 if not tick else 400,'middle')
        txt(48,t+42,title,22,c,600)
        txt(48,t+71,sub,16,SLATE)
        if not j:txt(48,t+93,'256 per topic',16,SLATE)
        if j:txt(48,t+93,'related text',16,SLATE)
        txt(48,t+127,'Mean',16,c,600)
        # Stack close points vertically. No jitter on the measurement axis.
        points=[]
        for i in sorted(range(9),key=r['per_domain'].__getitem__):
            xx=x(r['per_domain'][i])
            yy=next(t+55+off for off in [0,-30,30] if all((xx-u)**2+(t+55+off-v)**2>=29**2 for u,v in points))
            points.append((xx,yy))
            add(f'<g id="{r["condition"]}-topic-{i}"><title>Topic {i}  {fmt(r["per_domain"][i])}</title>')
            dot(xx,yy,11.5,c)
            txt(xx,yy+5,i,14,WHITE,600,'middle')
            add('</g>')
        interval(x,t+121,r,c)
        txt(1068,t+28,'Below zero',15.5,SLATE,400,'end')
        txt(1068,t+55,r['domains_lower']+' of 9 topics',20,c,600,'end')
        txt(1068,t+79,r['seeds_lower']+' of 3 seeds',16,SLATE,400,'end')
        txt(1068,t+127,fmt(r['delta']),22,c,600,'end')
        add('</g>')
    txt(48,330,'Nats per token',16,SLATE)
    txt(38,535,'Circles identify the same nine topics in both rows. Diamonds show equally weighted means.',16,SLATE)
    txt(38,561,'Bars show paired 95% bootstrap intervals. Training budget and tail exposure are fixed.',16,SLATE)
    finish('b')

if __name__ == '__main__':
    paired()
    distribution()
    adapter = HERE.parents[2]/'.agents/skills/visual-research-explanation/scripts/paperdraw.py'
    cli = [sys.executable, '-B', str(adapter)]
    for name in ('a', 'b'):
        subprocess.run([*cli, 'screen', name+'/figure.svg', '--pixels', '1120'], cwd=HERE, check=True)
    subprocess.run([*cli, 'compare', 'choices.png', 'a/figure.png', 'b/figure.png', '--columns', '1'],
                   cwd=HERE, check=True)
