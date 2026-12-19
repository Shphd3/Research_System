"""Paired contrasts. Rebuild from the signed model outputs, never transcribe plot coordinates."""
from pathlib import Path
import sys, re, html, json, csv, hashlib, math, unicodedata
import numpy as np
from functools import lru_cache
HERE=Path(__file__).resolve().parent
# This module contains only the renderer and font logic for the audited paper drawing.
sys.path.append(str(HERE.parents[1]/'ph_heads_paper'))
from build import fonts
ROOT=Path('/data/250010109/MoE_Router/experiments/1217_unet_moe')
A=ROOT/'analysis'
S=ROOT/'synthetic_structure'/'analysis'
DEST=HERE/'figures'
DEST.mkdir(exist_ok=True)
SOURCE={}
OUT=[]
ink='#172d41'
ink2='#354d62'
muted='#53697b'
teal='#006957'
brick='#ac3c22'
blue='#2158a1'
rule='#cbd6d9'
def paths(f):
    f=Path(f)
    SOURCE[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
    return f
def rows(f):
    return list(csv.DictReader(paths(f).open()))
def single(t,**keys):
    vals=[q for q in t if all(q[key]==val for key,val in keys.items())]
    if len(vals)!=1: raise ValueError((keys,len(vals)))
    return vals[0]
def entry(label,d,lo,hi,scale=1):
    a,b,c=map(lambda x:float(x)*scale,(d,lo,hi))
    assert all(map(math.isfinite,(a,b,c))) and b<=a<=c,(label,a,b,c)
    return (label,a,b,c)
def signed(x,n=2,yes=True):
    if x==0:return f'{x:.{n}f}'
    v=f'{abs(x):.{n}f}'
    return ('−' if x<0 else '+' if yes else '')+v
class Panel:
    def __init__(self,name,height,title):
        self.name=name
        self.H=height;self.W=1152
        self.title=title
        self.s=[];self.chars=[]
        self.box(0,0,self.W,height,'#ffffff')
    def line(self,x1,y1,x2,y2,col=rule,w=1.4,dash=''):
        self.s.append(f'<line x1="{x1:.3f}" y1="{y1}" x2="{x2:.3f}" y2="{y2}" stroke="{col}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>')
    def txt(self,x,y,t,size=24,col=ink,b=False,pos='start'):
        t=str(t)
        self.chars.extend(t)
        self.s.append(f'<text x="{x:.2f}" y="{y}" font-size="{size}" font-weight="{700 if b else 400}" fill="{col}" text-anchor="{pos}">{html.escape(t)}</text>')
    def box(self,x,y,w,h,col,rad=0):
        self.s.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" rx="{rad}" fill="{col}"/>')
    def point(self,x,y,col,kind=0,r=8):
        if kind==0:self.s.append(f'<circle cx="{x:.3f}" cy="{y}" r="{r}" fill="{col}" stroke="#fff" stroke-width="1.4"/>')
        elif kind==1:self.box(x-r,y-r,2*r,2*r,col,1)
        else:self.s.append(f'<path d="M{x-r-2} {y}l{r+2} {-r-2}l{r+2} {r+2}l{-r-2} {r+2}Z" fill="{col}"/>')
    def save(self):
        t=self.title
        body=''.join(self.s)
        text=f'<svg width="100%" viewBox="0 0 {self.W} {self.H}" role="img" aria-label="{html.escape(t)}" xmlns="http://www.w3.org/2000/svg"><title>{html.escape(t)}</title><style>/*FONTS*/text{{font-family:FigureLatin,FigureHan,sans-serif}}</style>{body}</svg>'
        out=DEST/(self.name+'.svg')
        # Preserve embedded fonts in unchanged standalone SVGs.
        if not out.exists() or re.sub(r'<style>.*?text\{font-family:',r'<style>/*FONTS*/text{font-family:',out.read_text(),flags=re.S)!=text:
            out.write_text(text.replace('/*FONTS*/',fonts(self.chars)))
        return text.replace('/*FONTS*/','')
def forest(key,group,axis,ticks,data,footer,positive=False,digits=2,absval=False):
    assert ticks[0]<=min(a[2] for a in data) and ticks[-1]>=max(a[3] for a in data), (key,ticks,data)
    t=62;step=57;b=t+step*len(data)
    q=Panel(key,b+151,axis)
    xl=319;xr=928
    X=lambda v:xl+(xr-xl)*(v-ticks[0])/(ticks[-1]-ticks[0])
    for j in range(0,len(data),2):q.box(15,t+j*step,1122,step,'#f3f7f8',4)
    q.txt(29,39,group,23,ink2,True)
    q.txt((xl+xr)/2,39,'越右越常见' if key=='coverage' else '越右越好' if positive else '越左越好',22,muted,False,'middle')
    q.txt(1114,39,'均值' if absval else '差值',23,ink2,True,'end')
    for tick in ticks:
        x=X(tick)
        q.line(x,t-2,x,b,ink2 if not absval and tick==0 else rule,2.3 if not absval and tick==0 else 1.4)
        q.line(x,b,x,b+7,ink2)
        q.txt(x,b+33,('%g'%tick).replace('-','−'),21,ink2,False,'middle')
    q.line(xl,b,xr,b,ink2)
    for j,(label,d,l,h) in enumerate(data):
        y=t+j*step+step/2
        col=teal if (absval or (l>0 if positive else h<0)) else brick if (h<0 if positive else l>0) else blue
        q.txt(29,y+9,label,24,ink,False)
        q.line(X(l),y,X(h),y,col,4)
        for x in [X(l),X(h)]:q.line(x,y-9,x,y+9,col,3)
        q.point(X(d),y,col,0 if col==teal else 1 if col==blue else 2,8)
        q.txt(1114,y+9,signed(d,digits,not absval),25,col,True,'end')
        OUT.append(dict(figure=key,label=label,estimate=d,lo=l,hi=h,axis=axis))
    q.txt((xl+xr)/2,b+74,axis,24,ink,True,'middle')
    q.line(26,b+94,1126,b+94)
    q.txt(27,b+130,footer,20,muted)
    return q.save()

def fig_all():
    global OUT
    OUT=[]
    h={}
    lm=rows(A/'n11a/paired.csv')
    def natural(title,m,r,model='ph_heads',data=lm,b='all'):
        p=single(data,model=model,method=m,ref=r,bucket=b)
        return entry(title,p['delta'],p['lo'],p['hi'],1000)
    h['cluster']=forest('cluster','同簇借用减去对照','每词损失差（毫 nat）',[-8,-4,0,4,8,12,16],[
        natural('只看当前词','cluster','token'),
        natural('近频打乱簇','cluster','cluster_wrong'),
        natural('分别用两路特征','cluster','additive'),
        natural('模型原生路由','cluster','native'),
    ],'DCLM 留出 262,144 词元  ·  2 个模型种子，各 2 个字典种子  ·  线为配对 95% 区间')
    h['signals']=forest('signals','对照项','每词损失差（毫 nat）',[-10,-8,-6,-4,-2,0,2],[
        natural('局部 − 当前词','fine','token'),
        natural('全局 − 当前词','common','token'),
        natural('两路 − 当前词','additive','token'),
        natural('两路 − 全局','additive','common'),
        natural('加配对 − 两路','nested','additive'),
        natural('加配对 − 错配对','nested','shuffled'),
    ],'DCLM 同一批位置  ·  横线为配对 95% 区间  ·  每个选择器都能看当前输入词')
    h['zoom']=forest('zoom','对照项','每词损失差（毫 nat）',[-.6,-.3,0,.3,.6,.9],[
        natural('两路 − 全局','additive','common'),
        natural('加配对 − 两路','nested','additive'),
        natural('加配对 − 错配对','nested','shuffled'),
    ],'与上一图后三行相同的实测量  ·  横轴放大  ·  线为配对 95% 区间',digits=3)
    cov=rows(A/'n11a_nested/coverage.csv')
    a=[]
    for k,s in [('observed','预测的父候选'),('same_input_expected','同词条件下的期望')]:
        p=single(cov,model='ph_heads',metric=k)
        assert int(p['n_exposures'])==4081840
        a.append(entry(s,p['mean'],p['lo'],p['hi'],100))
    h['coverage']=forest('coverage','全局特征是否同位出现','每百次局部特征激活中的共现次数',[0,4,8,12,16],a,'4 份字典配对，共 4,081,840 次正激活  ·  固定拟合，按篇重抽的 95% 区间',True,2,True)
    guard=rows(A/'n11br/paired.csv')
    h['gate']=forest('gate','借用簇减去对照','每词损失差（毫 nat）',[-.08,-.06,-.04,-.02,0,.02,.04,.06],[
        natural('原生选择','cluster','native',data=guard),
        natural('只用分差','cluster','margin',data=guard),
        natural('近频打乱簇','cluster','cluster_wrong',data=guard)
    ],'另一批 524,288 个评估位置  ·  只允许改动分差较小的一组  ·  线为 95% 区间',digits=3)
    old=rows(S/'p6b_swap/intervals.csv')
    control=rows(S/'p6b_direct/intervals.csv')
    a=[]
    for f,k,s in [(old,'first_old','一级换旧方案'),(old,'second','二级换整组权重'),(control,'fixed_mass','只换改写变换'),(control,'only_mass','只换改写总概率')]:
        v=single(f,mode='serial_cap',cell='c1n1',scope='modified',branch=k,key='gain')
        a.append(entry(s,v['delta'],v['low'],v['high'],100))
    h['swap']=forest('swap','同功能减去错功能','未见改写的正确率差（百分点）',[0,10,20,30,40,50,60],a,'SS2 复习后  ·  6 个开发世界  ·  一级 288 组，二级匹配 273 组  ·  横线为配对 95% 区间',True,1)
    n=rows(A/'eval_n10/contrasts.csv')
    a=[]
    for m,who in [('ph_heads_gg','深层查'),('ph_heads_fg','浅层查')]:
        for b,group in [('all','全部'),('tail_first','低频首见'),('tail_seen','低频重复')]:
            v=single(n,plus='ph_heads',minus=m,bucket=b)
            a.append(entry(who+' · '+group,v['delta'],v['lo'],v['hi'],1000))
    h['query']=forest('query','双来源查询减去对照','每词损失差（毫 nat）',[-60,-50,-40,-30,-20,-10,0,10],a,'DCLM 2,097,152 个目标  ·  首见 338,456，重复 81,685  ·  五种初始化配对，95% 区间')
    return h
def export():
    with (HERE/'plotted.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(OUT[0]))
        w.writeheader()
        w.writerows(OUT)
    (HERE/'sources.json').write_text(json.dumps(SOURCE,indent=2,ensure_ascii=False))
if __name__=='__main__':
    fig_all()
    export()

