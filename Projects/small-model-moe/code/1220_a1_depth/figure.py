"""Readable plots of measured, per-article paired results."""
from pathlib import Path
import numpy as np,os,json
from html import escape
D=Path(os.environ['A'])/'results'
F=Path(os.environ['F'])
F.mkdir(exist_ok=True,parents=True)
S=[1000,50000,1422500]
hues=['#405CBA','#008068','#A24C04']
ink='#182f48'
secondary='#52647b'
items=[]
def start(w,h,title,desc):
    items.clear()
    items.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img"><title>{title}</title><desc>{desc}</desc><rect width="100%" height="100%" fill="#fff"/><g font-family="Arial, sans-serif" fill="{ink}">')
def txt(x,y,s,size=16,c=ink,bold=False,anchor='start'):
    items.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{c}">{escape(s)}</text>')
def line(x,y,X,Y,c='#d9e3ee',width=1,attrs=''):
    items.append(f'<line x1="{x}" y1="{y}" x2="{X}" y2="{Y}" stroke="{c}" stroke-width="{width}" {attrs}/>')
def point(x,y,c,i):
    if i==0: items.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{c}" stroke="white" stroke-width="1.3"/>')
    if i==1: items.append(f'<rect x="{x-5}" y="{y-5}" width="10" height="10" fill="{c}" stroke="white" stroke-width="1.3"/>')
    if i==2: items.append(f'<path d="M{x} {y-7} l7 7 -7 7 -7 -7z" stroke="white" stroke-width="1.3" fill="{c}"/>')
def end(name):
    (F/(name+'.svg')).write_text('\n'.join(items+['</g></svg>']))
def stat(step):return json.loads((D/f'stats_{step}.json').read_text())
def value(step,r,k,field='mean'):
    return stat(step)['rounds'][r-1]['metrics'][k][field]
def frame():
    start(1080,456,'Depth and value compression','Four applications of the same layer at three training checkpoints. Error bars show 95% paired article bootstrap intervals for each mean.')
    txt(23,36,'Value representations across four shared rounds',25,ink,True)
    for j,s in enumerate(S):
        x=28+223*j
        line(x,71,x+35,71,hues[j],3)
        point(x+17.5,71,hues[j],j)
        txt(x+45,77,'Step '+format(s,','),17,hues[j],True)
    txt(1057,77,'1,024 articles   /   64 targets each',16,secondary,False,'end')
    line(20,95,1060,95)
    for col,(key,title,unit,fac,fmt) in enumerate([('pr','Effective dimension','Centered participation ratio',1,'.1f'),('x','Local shared energy','Adjacent minus interleaved (%)',100,'.2f'),('A256_delta','PCA 256: prediction cost','Extra NLL per token (millinats)',1000,'.1f')]):
        a=20+col*352
        txt(a,128,title,20,ink,True)
        txt(a,152,unit,16,secondary)
        x0=a+74
        def x(r):return x0+78*(r-1)
        vals=np.array([[[value(s,r,key,t)*fac for t in ('mean','lo','hi')] for r in range(1,5)] for s in S])
        low,high=min(0.,vals.min()*1.08),vals.max()*1.08
        def y(v):return 367-185*(v-low)/(high-low)
        for t in np.linspace(low,high,5):
            line(x0-13,y(t),x(4)+13,y(t))
            txt(x0-20,y(t)+5,format(t,fmt),15,secondary,False,'end')
        for r in range(1,5):txt(x(r),395,'R'+str(r),17,ink,False,'middle')
        for j,s in enumerate(S):
            c=hues[j]
            xx=lambda r:x(r)+5*(j-1)
            for r in range(1,4):
                line(xx(r),y(vals[j,r-1,0]),xx(r+1),y(vals[j,r,0]),c,2.7)
            for r,(m,l,h) in enumerate(vals[j],1):
                line(xx(r),y(l),xx(r),y(h),c,2)
                for k in [l,h]:line(xx(r)-4,y(k),xx(r)+4,y(k),c,1.6)
                point(xx(r),y(m),c,j)
    line(20,414,1060,414)
    txt(20,440,'One round changed at a time. Each token keeps 256 of 1,024 PCA coordinates. Bars show 95% bootstrap intervals.',16,secondary)
    end('depth')
def gain():
    start(1080,440,'Value fidelity and next-token prediction','Local blocks and interleaved blocks have identical storage. Positive values favor local blocks.')
    txt(20,34,'Does local sharing improve the next prediction?',24,ink,True)
    txt(20,66,'Step 1,422,500   /   Matched storage per prefix   /   Positive values favor local blocks',17,secondary)
    line(20,85,1060,85)
    for i,(key,title,unit,scale) in enumerate([('L_v','Value reconstruction','Error saved (% of value energy)',100),('L_kl','Output distribution','KL saved (millinats)',1000),('L_delta','True next token','NLL saved (millinats)',1000)]):
        a=20+i*352
        txt(a,118,title,20,ink,True)
        txt(a,142,unit,16,secondary)
        d=np.array([[value(S[-1],r,key,t)*scale for t in ['mean','lo','hi']] for r in range(1,5)])
        low=min(0.,d.min())
        high=max(0.,d.max())
        span=high-low
        def x(v):return a+56+199*(v-low)/span
        line(x(0),165,x(0),361,'#8099ae',1.6,'stroke-dasharray="5 4"')
        for r,(m,l,h) in enumerate(d):
            y=187+51*r
            txt(a,y+5,'R'+str(r+1),17)
            c='#00756D' if l>0 else '#A24C04' if h<0 else '#516276'
            line(x(l),y,x(h),y,c,2.6)
            for k in [l,h]:line(x(k),y+5,x(k),y-5,c,1.8)
            point(x(m),y,c,0)
            txt(a+330,y+5,f'{m:+.3f}',15,c,True,'end')
        txt(x(0),382,'0',15,secondary,False,'middle')
    line(20,398,1060,398)
    txt(20,424,'Each point compares interleaved and consecutive groups of 32 tokens. Whiskers show paired 95% intervals.',16,secondary)
    end('shared')
def contrast():
    p=json.loads((D/'paired.json').read_text())
    start(1080,429,'Compression sensitivity by training step','Values show R4 minus R1 in extra negative log likelihood. Each panel has a separate scale.')
    txt(22,34,'Which round is more sensitive to compression?',24,ink,True)
    txt(22,66,'R4 minus R1 in extra NLL (millinats per target). Positive values mean greater damage at R4.',16,secondary)
    line(20,85,1060,85)
    for j,(k,t) in enumerate([('A256_delta','PCA 256'),('A528_delta','PCA 528'),('A768_delta','PCA 768'),('4minus1_delta','3-bit quantization')]):
        a=176+j*222
        txt(a+101,116,t,18,ink,True,'middle')
        d=[(json.loads((D/f'q3_{s}.json').read_text())[k] if k=='4minus1_delta' else stat(s)['4minus1'][k]) for s in S]
        m=max(abs(e[f]*1000) for e in d for f in ['lo','hi'])
        rng=np.ceil(m*10)/10
        def x(v):return a+100+87*v/rng
        line(x(0),140,x(0),330,'#6b8296',1.5,'stroke-dasharray="4 4"')
        for i,e in enumerate(d):
            y=157+i*72
            if j==0: txt(22,y+6,'Step '+format(S[i],','),17,hues[i],True)
            c=hues[i]
            l,h=1000*e['lo'],1000*e['hi']
            line(x(l),y,x(h),y,c,2.6)
            for v in (l,h):line(x(v),y-5,x(v),y+5,c,1.8)
            point(x(1000*e['mean']),y,c,i)
            txt(x(0),y+25,format(1000*e['mean'],'+.3f'),16,c,True,'middle')
        for t in [-rng,0,rng]:
            txt(x(t),360,f'{t:g}',14,secondary,False,'middle')
        line(x(-rng),339,x(rng),339)
    line(20,381,1060,381)
    txt(20,408,'Each column has its own scale and fixed byte budget across rounds. Whiskers show paired 95% intervals.',16,secondary)
    end('contrast')
if __name__=='__main__':
    if (D/'stats_1422500.json').exists():gain()
    if all((D/f'stats_{s}.json').exists() for s in S):frame();contrast()

