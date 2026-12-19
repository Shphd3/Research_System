"""Generate editable SVG directly from archived independent-world measurements.
All element positions use native SVG units. Labels remain editable text.
"""
from pathlib import Path
from html import escape as esc
import csv,sys,math,json
import numpy as np
try:
    import pandas as pd
except ImportError:pd=None
INK='#172b40';DARK='#183552';BLUE='#1b5fa7';TEAL='#007b72';ORANGE='#b34a18';PLUM='#764984';GRAY='#526378';GRID='#dae2ea';MUTED='#495f75';BLACK='#172430'
WHITE='#fff';BASE='#889fb3'
W=1120
def e(x):return esc(str(x),quote=True)
def N(x):return f'{x:.3f}'.rstrip('0').rstrip('.')
def spaced(values,axis,delta=11,swing=18,step=6):
    # identical values get deterministic separation on both sides.
    old=[]; dec=[]
    for i,v in sorted(enumerate(values),key=lambda k:(k[1],k[0])):
        best=None;bs=-1
        choices=[0]+[j for k in range(1,1+int(swing//step)) for j in [step*k,-step*k]]
        for d in choices:
            sep=min([(xx-v)**2+(yy-d)**2 for xx,yy in old] or [9999999])
            if sep>bs:best=d;bs=sep
            if sep>=delta**2:break
        old.append((v,best));dec.append((i,best))
    return [a for k,a in sorted(dec)]
class Fig:
    def __init__(self,title,sub,letter,height=594):
        self.h=height;self.title=title;self.sub=sub
        self.nodes=[];self.vals=[]
        self.rect(0,0,W,height,WHITE)
        self.rect(34,24,5,34,TEAL)
        self.text(54,52,title,28,INK,weight=700)
        self.text(W-36,50,letter,18,MUTED,'end',600)
        self.text(52,88,sub,19,MUTED)
    def rect(self,x,y,w,h,c,opacity=1,rx=0):
        self.nodes.append(f'<rect x="{N(x)}" y="{N(y)}" width="{N(w)}" height="{N(h)}" rx="{rx}" fill="{c}" opacity="{opacity}"/>')
    def text(self,x,y,s,size=20,c=INK,align='start',weight=400,rot=0):
        t=f' transform="rotate({rot} {N(x)} {N(y)})"' if rot else ''
        self.nodes.append(f'<text x="{N(x)}" y="{N(y)}" font-size="{size}" font-weight="{weight}" text-anchor="{align}" fill="{c}"{t}>{e(s)}</text>')
    def line(self,x1,y1,x2,y2,c=BASE,width=1.5,dash='',alpha=1):
        dash=f' stroke-dasharray="{dash}"' if dash else ''
        self.nodes.append(f'<line x1="{N(x1)}" y1="{N(y1)}" x2="{N(x2)}" y2="{N(y2)}" stroke-width="{width}" stroke="{c}" opacity="{alpha}"{dash}/>')
    def dot(self,x,y,r,c,shape='circle',fill=WHITE,sw=2,a=1):
        style=f'fill="{fill}" stroke="{c}" stroke-width="{sw}" opacity="{a}"'
        if shape=='circle':v=f'<circle cx="{N(x)}" cy="{N(y)}" r="{r}" {style}/>'
        elif shape=='square':v=f'<rect x="{N(x-r)}" y="{N(y-r)}" width="{2*r}" height="{2*r}" {style}/>'
        else:
            vec=[(0,-1.2),(1,0),(0,1.2),(-1,0)] if shape=='diamond' else [(0,-1.2),(1,1),(-1,1)]
            points=' '.join(N(x+dx*r)+','+N(y+dy*r) for dx,dy in vec)
            v=f'<polygon points="{points}" {style}/>'
        self.nodes.append(v)
    def foot(self,text):
        self.line(36,self.h-55,W-36,self.h-55,GRID,1.4)
        self.text(39,self.h-19,text,18,MUTED)
    def save(self,folder,slug):
        xml=f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{self.h}" viewBox="0 0 {W} {self.h}" role="img" aria-label="{e(self.title)}"><title>{e(self.title)}</title><desc>{e(self.sub)}</desc><g font-family="Inter, Arial, Noto Sans CJK SC, Source Han Sans SC, PingFang SC, Microsoft YaHei, sans-serif" style="font-variant-numeric:tabular-nums">'+''.join(self.nodes)+'</g></svg>'
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        (folder/(slug+'.svg')).write_text(xml+'\n')
        if self.vals:
            with (folder/(slug+'.csv')).open('w') as out:
                writer=csv.DictWriter(out,fieldnames=list(self.vals[0]),lineterminator='\n')
                writer.writeheader();writer.writerows(self.vals)
        return xml
    def add(self,panel,cat,series,world,value,unit):
        self.vals.append(dict(panel=panel,condition=cat,series=series,world=world,value=float(value),unit=unit))
def vaxis(f,x0,x1,y0,y1,ticks,ylab,den=False):
    sy=lambda y:y1-(y1-y0)*(y-ticks[0])/(ticks[-1]-ticks[0])
    for t in ticks:
        y=sy(t);f.line(x0,y,x1,y,GRID if t else BASE,1.5)
        f.text(x0-12,y+6,f'{t:g}'.replace('-','−'),18,GRAY,'end')
    f.line(x0,y0,x0,y1,BASE)
    if ylab:f.text(x0-66,(y0+y1)/2,ylab,20,INK,'middle',550,-90)
    return sy
def distribution(f,values,labels,colors,worlds,y_title,x_title,unit='%',digits=1,ticks=(0,20,40,60,80,100),area=None,panel='main',lines=None,legend=True,meanbelow=False,shape=None):
    x0,x1,y0,y1=area or (106,1080,161,f.h-158)
    sy=vaxis(f,x0,x1,y0,y1,ticks,y_title)
    width=(x1-x0)/len(values);xs=[x0+(j+.5)*width for j in range(len(values))]
    if legend:
        f.dot(W-350,y0-35,5,GRAY,a=.78)
        f.text(W-336,y0-28,'一个世界',17,MUTED)
        f.line(W-218,y0-35,W-181,y0-35,BLUE,5.8)
        f.text(W-169,y0-28,'世界等权均值',17,MUTED)
    if lines:
        for level,c,note in lines:
            f.line(x0,sy(level),x1,sy(level),c,1.5,'6 6')
            if note:f.text(x0+5,sy(level)-5,note,16,c)
    for j,(items,lab,color,center) in enumerate(zip(values,labels,colors,xs)):
        a=np.array(items,dtype=float)
        assert len(a)==len(worlds) and np.isfinite(a).all()
        assert min(a)>=ticks[0]-1e-7 and max(a)<=ticks[-1]+1e-7
        for w,v in zip(worlds,a):f.add(panel,lab,'value',w,v,unit)
        # Narrow panels may have twelve identical points. Never draw a mean over them.
        r=4.7 if width>130 else 4
        ys=np.array(list(map(sy,a)))
        for rad in np.arange(r,1.4,-.12):
            edge=min(1.8,rad*.48)
            pitch=2*rad+edge+.4
            jitter=np.array(spaced(ys,1,delta=pitch-.05,swing=width*.45,step=pitch))
            ii,jj=np.triu_indices(len(ys),1)
            if np.all(np.hypot(ys[ii]-ys[jj],jitter[ii]-jitter[jj])>=pitch-.06):break
        else:
            pitch=width*.87/len(a);edge=.95;rad=(pitch-edge-.2)/2
            jitter=(np.arange(len(a))-(len(a)-1)/2)*pitch
        m=a.mean();y=sy(m)
        half=min(40,width*.44)
        f.line(center-half,y,center+half,y,WHITE,8)
        f.line(center-half,y,center+half,y,color,4.2)
        for d,v in zip(jitter,a):f.dot(center+d,sy(v),rad,color,shape=shape[j] if shape else 'circle',fill=WHITE,sw=edge,a=.94)
        txt=f'{m:.{digits}f}'
        chosen=y0-18 if meanbelow else y-14
        if not meanbelow and any(-35<(sy(v)-y)<-6 for v in a):
            chosen=y+29 if y+31<y1-5 and not any(6<(sy(v)-y)<35 for v in a) else y-15
        if not meanbelow:f.rect(center-28,chosen-20,56,25,WHITE,.96,3)
        f.text(center,chosen,txt,21,color,'middle',700)
        for t,row in enumerate(lab.split('\n')):f.text(center,y1+32+22*t,row,19,INK,'middle',500)
    if x_title:f.text((x0+x1)/2,f.h-72,x_title,20,INK,'middle',550)
def forest(f,rows,ticks,xlab,ylab,unit='百分点',digits=2,uncertainty='区间',left=230,right=818,top=155,step=64,legend=True):
    x0,x1,y0,y1=left,right,top-2,top-2+step*len(rows)
    sx=lambda x:x0+(x1-x0)*(x-ticks[0])/(ticks[-1]-ticks[0])
    if legend:
        f.dot(x0+17,122,4.3,GRAY);f.text(x0+29,128,'一个世界',17,MUTED)
        f.line(x0+155,122,x0+205,122,BLUE,3)
        f.dot(x0+180,122,6,BLUE,'diamond',BLUE)
        f.text(x0+218,128,'均值和'+uncertainty,17,MUTED)
    f.text(left-20,128,ylab,18,MUTED,'end',550)
    f.text((x1+W-35)/2,128,'均值  [下限, 上限]',18,MUTED,'middle',550)
    for i in range(len(rows)):
        if i%2==0:f.rect(28,y0+i*step,W-56,step,'#f5f8fb')
    for t in ticks:
        x=sx(t);f.line(x,y0,x,y1,BASE if t==0 else GRID,2 if t==0 else 1.2)
        f.text(x,y1+27,f'{t:g}'.replace('-','−'),18,MUTED,'middle')
    for j,(label,data,color,bounds) in enumerate(rows):
        assert len(data)>0
        a=np.asarray(data,float)
        m=a.mean();lo,hi=bounds
        assert min(a)>=ticks[0]-1e-6 and max(a)<=ticks[-1]+1e-6,(label,a,ticks)
        sy=y0+(j+.5)*step
        f.text(x0-20,sy+6,label,19,INK,'end',550)
        worldid=list(data.index) if hasattr(data,'index') and not callable(data.index) else range(1,len(a)+1)
        jitter=spaced(list(map(sx,a)),0,delta=8,swing=step*.34,step=8.5)
        for w,v,d in zip(worldid,a,jitter):
            f.add('paired',label,'difference',w,v,unit)
            f.dot(sx(v),sy+d,3.85,color,fill=WHITE,sw=1.7,a=.69)
        f.line(sx(lo),sy,sx(hi),sy,color,3)
        for x in (sx(lo),sx(hi)):f.line(x,sy-6,x,sy+6,color,2.2)
        f.dot(sx(m),sy,7,color,'diamond',color,1.5)
        fmt=lambda v:f'{v:+.{digits}f}'.replace('-','−')
        f.text(x1+16,sy+6,fmt(m),19,color,weight=700)
        f.text(W-36,sy+6,'['+fmt(lo)+', '+fmt(hi)+']',17,INK,'end')
        for k,v in [('mean',m),('low',lo),('high',hi)]:f.add('paired',label,k,'all',v,unit)
    f.line(x0,y1,x1,y1,BASE)
    f.text((x1+x0)/2,y1+60,xlab,20,INK,'middle',550)

def curves(f,series,xvals,labels,colors,shapes,y_title,x_title,ticks,xticks=None,area=None,panel='main',unit='%',legend=True,highlight=None,endlabels=False):
    # A series contains one trace per independent world.
    x0,x1,y0,y1=area or (110,W-(148 if endlabels else 60),160,f.h-147)
    sy=vaxis(f,x0,x1,y0,y1,ticks,y_title)
    sx=lambda x:x0+(x-xvals[0])*(x1-x0)/(xvals[-1]-xvals[0])
    for x in (xvals if xticks is None else xticks):
        f.line(sx(x),y1,sx(x),y1+6,GRAY)
        f.text(sx(x),y1+30,str(x),18,MUTED,'middle')
    f.line(x0,y1,x1,y1,BASE)
    f.text((x0+x1)/2,y1+67,x_title,20,INK,'middle',550)
    if highlight is not None:
        for t in highlight:f.line(sx(t),y0,sx(t),y1,BASE,1.5,'5 6')
    last=[];pattern=['','8 5','2 5','9 4 2 4']
    for q,(raw,label,c,shape) in enumerate(zip(series,labels,colors,shapes)):
        v=np.asarray(raw,dtype=float)
        assert v.ndim==2 and v.shape[1]==len(xvals)
        idx=list(raw.index) if hasattr(raw,'index') and not callable(raw.index) else list(range(1,len(v)+1))
        for w,entries in zip(idx,v):
            for x,y in zip(xvals,entries):f.add(panel,x,label,w,y,unit)
        a=v.mean(0)
        assert a.min()>ticks[0]-1e-7 and a.max()<ticks[-1]+1e-7
        if legend:
            legend_w=(x1-x0+60)/(len(series))
            x=x0+q*legend_w
            f.line(x,122,x+39,122,c,3,pattern[q])
            f.dot(x+19.5,122,5,c,shape,WHITE,2.5)
            f.text(x+49,128,label,18,INK,weight=550)
        for j in range(1,len(a)):
            f.line(sx(xvals[j-1]),sy(a[j-1]),sx(xvals[j]),sy(a[j]),c,3.6,pattern[q])
        for j,(x,y) in enumerate(zip(xvals,a)):
            if len(xvals)>12 and j!=len(a)-1 and j%8:continue
            f.dot(sx(x),sy(y),5.5,c,shape,WHITE,2.8)
        last.append((sy(a[-1]),a[-1],c))
    if endlabels:
        pos=y0-30
        for y,val,c in sorted(last):
            yp=max(pos+27,y)
            f.line(x1+6,y,x1+28,yp,c,1.4)
            f.text(x1+36,yp+6,f'{val:.1f}',18,c,weight=600);pos=yp
def grid(f,rows,xlab,ylab,unit='%',left=235,right=982,top=158,step=56,digits=0,split=()):
    # Cell shading is linear in 0..100, labels keep small and high values readable without colour.
    n=len(rows[0][1])
    assert n==12 or n==4
    width=(right-left)/n
    f.text(left-20,top-18,ylab,19,MUTED,'end')
    f.text((W+right-20)/2,top-18,'均值',19,MUTED,'middle',600)
    for row,(lab,raw,c) in enumerate(rows):
        a=np.asarray(raw,dtype=float);assert a.min()>=0 and a.max()<=100+1e-7
        y=top+step*row
        inds=list(raw.index)
        f.text(left-18,y+step/2+6,lab,19,INK,'end',500)
        for j,v in enumerate(a):
            f.add('rate',lab,'value',inds[j],v,unit)
            x=left+j*width
            f.rect(x+1,y+1,width-2,step-2,'#f2f6fa',1,3)
            f.rect(x+1,y+1,width-2,step-2,c,(v/100)**1.15,3)
            z=f'{v:.{digits}f}' if not (0<v<.5*10**-digits) else ('<0.1' if digits==1 else '<1')
            if (100-.5*10**-digits)<=v<100:z='>99' if digits==0 else '>99.9'
            f.text(x+width*.5,y+step/2+6,z,18,WHITE if v>61 else BLACK,'middle',550)
        f.text((W+right-20)/2,y+step/2+7,f'{a.mean():.1f}',21,c,'middle',700)
        if row in split:f.line(32,y-1,W-36,y-1,WHITE,6)
    end=top+step*len(rows)
    f.line(left,end,right,end,BASE)
    for j,w in enumerate(inds):
        f.text(left+(j+.5)*width,end+28,str(w)[-2:],18,MUTED,'middle')
    f.text((left+right)/2,end+65,xlab,20,INK,'middle',550)
