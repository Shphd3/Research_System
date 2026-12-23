"""python plot.py redraws both SVG and PNG pairs from the two frozen CSV files."""
from pathlib import Path
import csv,math,sys,subprocess
from datetime import datetime
from html import escape
P=Path(__file__).resolve().parent
R=P.parents[3]
pal={'base':('Base · L2','#182d4a','8 4','circle'),'l5':('L5','#008378','','square'),'l8':('L8','#ce490b','','tri'),'full':('Full','#743ad2','','diamond'),'reuse':('V0 reuse','#1179d4','','circle'),'nomix':('NoMix','#a06900','13 5','tri'),'unet2':('U-Net2','#a74278','4 5','diamond')}
states={r['arm']:r for r in csv.DictReader((P/'status.csv').open())}
stamp=datetime.fromisoformat(states['base']['snapshot_cst']).strftime('%d %b %Y  %H:%M UTC+8')
ink='#142842';soft='#405772';guide='#d7e0ea';white='#fff'
def render(split,fn):
    data={k:{} for k in pal}
    for r in csv.DictReader((P/(split+'.csv')).open()):
        data[r['arm']][int(r['step'])]=float(r['nll'])
    ev=split=='validation'
    header='Validation loss' if ev else 'Training loss'
    units='1,047,552 targets per evaluation' if ev else '100-step means, 13,094,400 targets per point'
    a=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="992" viewBox="0 0 1080 992" font-family="Lexend,Arial,sans-serif" role="img">',f'<title>V7 d384. {header} and difference to Base for seven runs.</title>']
    def text(x,y,word,size=17,color=ink,weight=400,anchor='start'):
        a.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(word)}</text>')
    def rect(x,y,w,h,col):
        a.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{col}"/>')
    def line(x,y,x1,y1,col=guide,width=1,dash=""):
        d=f' stroke-dasharray="{dash}"' if dash else ''
        a.append(f'<path d="M{x} {y} L{x1} {y1}" stroke="{col}" stroke-width="{width}"{d}/>')
    def point(k,x,y,r=5):
        name,c,_,m=pal[k]
        attr=f'fill="{c}" stroke="white" stroke-width="1.2"'
        if m=='circle':a.append(f'<circle cx="{x}" cy="{y}" r="{r}" {attr}/>')
        elif m=='square':a.append(f'<rect x="{x-r}" y="{y-r}" width="{2*r}" height="{2*r}" {attr}/>')
        else:
            pts=[(0,-1.26),(1.2,1),(-1.2,1)] if m=='tri' else [(0,-1.35),(1.35,0),(0,1.35),(-1.35,0)]
            seq=' '.join(f'{x+i*r:.1f},{y+j*r:.1f}' for i,j in pts)
            a.append(f'<polygon points="{seq}" {attr}/>')
    rect(0,0,1080,992,white)
    text(28,38,'V7 d384   /   '+header+' by training progress',27,ink,700)
    text(1050,36,stamp,16,soft,400,'end')
    text(28,68,'DCLM    ·    Seed 42    ·    '+units+'    ·    Lower is better',17,soft)
    for x,k in zip([31,217,335,451,578,762,913],['base','l5','l8','full','reuse','nomix','unet2']):
        name,c,d,m=pal[k]
        line(x,101,x+37,101,c,3,d);point(k,x+18,101,5.3)
        text(x+46,107,name,17,c,600)
    left,right=103,1046
    def panel(diff,top,bot,lo,hi,ticks):
        xs=lambda s: left+(right-left)*math.log(s/lo)/math.log(hi/lo)
        vmin,vmax=ticks[0],ticks[-1]
        ys=lambda v:bot-(bot-top)*(v-vmin)/(vmax-vmin)
        text(28,top-20,'B    Difference from Base at the same step  (nat / target)' if diff else 'A    Mean negative log-likelihood  (nat / target)',19,ink,600)
        text(1048,top-20,'Below zero favors the variant' if diff else 'Solid = running     Dashed = paused',16,soft,400,'end')
        if diff: rect(left,ys(0),right-left,bot-ys(0),'#eef8f6')
        for v in ticks:
            y=ys(v)
            line(left,y,right,y,'#96aabe' if v==0 else guide,1.3 if v==0 else 1)
            text(left-13,y+6,(f'{v:+.2f}' if v else '0') if diff else f'{v:.1f}',16,soft,400,'end')
        xmarks=([1000,1500,3000,5000,9000,15000,23000,40000,61000] if diff else [250,500,1000,3000,9000,23000,61000] if ev else [100,250,500,1000,3000,9000,23000,61000])
        for s in xmarks:
            x=xs(s);focus=s in (3000,9000,23000,61000)
            line(x,top,x,bot,'#bccbdb' if focus else '#e7edf4',1.1,'4 4')
            label=f'{s/1000:g}k' if s>=1000 else str(s)
            text(round(x,2),bot+23,label,16,ink if focus else soft,600 if focus else 400,'middle')
        text(573,bot+48,'Training steps  (log scale)    ·    130,944 effective targets per step',16,soft,400,'middle')
        traces=[]
        for k in ('nomix','unet2','base','reuse','l8','l5','full'):
            name,c,d,m=pal[k];seq=[]
            for s,v in sorted(data[k].items()):
                if s<lo or (diff and s not in data['base']):continue
                if diff:v-=data['base'][s]
                assert vmin<=v<=vmax and s<=hi,(k,s,v)
                seq.append((xs(s),ys(v)))
            pts=' '.join('%.2f,%.2f'%xy for xy in seq)
            ds=f' stroke-dasharray="{d}"' if d else ''
            a.append(f'<polyline points="{pts}" stroke="{c}" fill="none" stroke-width="{2.5 if diff else 2.2}" stroke-linejoin="round" stroke-linecap="round"{ds}><title>{name}</title></polyline>')
            traces.append((k,*seq[-1]))
        for k,x,y in traces:point(k,x,y,5.5 if diff else 4.8)
    panel(False,155,310,250 if ev else 100,69000,[3,3.5,4,4.5,5,5.5,6] if ev else [3,4,5,6,7,8,9,10])
    panel(True,410,647,1000,66000,[-.02,-.01,0,.01,.02,.03,.04,.05,.06])
    rect(25,715,1030,33,'#e8eff6')
    text(42,738,'Model',16,soft,600)
    for x,s in zip([398,590,786,1018],[3000,9000,23000,61000]):text(x,738,f'{s:,} steps',16,soft,600,'end')
    for i,(k,(name,c,d,m)) in enumerate(pal.items()):
        y=771+i*29
        if i%2==1:rect(25,y-21,1030,29,'#f5f8fb')
        point(k,48,y-5);text(66,y,name,17,c,600)
        for x,s in zip([398,590,786,1018],[3000,9000,23000,61000]):
            v=data[k].get(s);best=min(data[b][s] for b in data if s in data[b])
            text(x,y,f'{v:.5f}' if v else '—',17,ink if v else '#8998ac',700 if v==best else 400,'end')
    text(29,978,'Bold denotes the lowest observed loss at that step. StageFirst and FixedHistory have no scores yet.',16,soft)
    a.append('</svg>')
    svg=P/(fn+'.svg');svg.write_text('\n'.join(a))
    subprocess.run([sys.executable,str(R/'.agents/skills/visual-research-explanation/scripts/paperdraw.py'),'screen',str(svg)],check=True)
render('validation','v7_loss')
render('training','v7_train')
