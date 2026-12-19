"""Rebuild the three editable meeting plots from the audited values.json."""
import json
from pathlib import Path
from html import escape
home=Path(__file__).resolve().parent
data=json.loads((home/'values.json').read_text())
ink='#142D45';blue='#165792';gray='#788B9B';amber='#B95719';muted='#435B70'; light='#E6EEF4'
def add(s):parts.append(s)
def t(x,y,s,size=17,color=ink,anchor='start',weight=400):
    add(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(str(s))}</text>')
def line(x,y,x2,y2,color=light,width=1,dash=''):
    add(f'<path d="M{x} {y}L{x2} {y2}" fill="none" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash or "none"}"/>')
def bar(x,y,length,height,color):
    add(f'<rect x="{x:.3f}" y="{y}" width="{length:.3f}" height="{height}" fill="{color}" rx="1.5"/>')
def axis(x,y,w,top,labels,maximum,sz=15):
    for u,s in labels:
        X=x+w*u/maximum
        line(X,top,X,y,'#D8E4ED')
        t(X,y+19,s,sz,muted,'middle')
    line(x,y,x+w,y,'#678197')
def start(a,b,h):
    parts.clear()
    add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 {h}" width="900" height="{h}" role="img" aria-label="{escape(a)}"><title>{escape(a)}</title><desc>{escape(b)}</desc><rect width="900" height="{h}" fill="white"/><g font-family="Noto Sans CJK SC, Microsoft YaHei, PingFang SC, Arial, sans-serif">')
def save(name):
    add('</g></svg>')
    (home/(name+'.svg')).write_text('\n'.join(parts))
parts=[]
start('四轮共享模型，压缩本轮计算和沿用旧结果有什么区别？','DCLM 51k 单头模型。左图按平均损失增加不超过 0.010 选档。右图为末轮沿用第三轮结果的额外损失。',212)
t(10,22,'A　达到容差的最小已测档（方向数）',18,ink,'start',700)
t(463,22,'B　第四轮沿用第三轮的结果（nat / 词元）',18,ink,'start',700)
axis(114,149,256,41,[(v,v) for v in [0,160,320,480,640]],640)
axis(545,149,259,41,[(v,('0' if v==0 else f'{v:.3f}')) for v in [0,.005,.01,.015,.02,.025]],.025,14)
line(445,8,445,174,'#CEDCE8')
for i,(lab,n) in enumerate([('第一轮 Q',data['grid'][0][0]),('第四轮 Q',data['grid'][3][0]),('第四轮 V',data['grid'][3][2])]):
    y=61+34*i
    t(10,y+5,lab,17)
    bar(114,y-10,n/640*256,18,[gray,blue,gray][i])
    t(422,y+5,str(n),18,blue if i==1 else ink,'end',700)
for j,(s,k) in enumerate([('旧 Q','344'),('旧 K','434'),('旧 V','443')]):
    y=61+34*j
    v,l,u=data['cd'][k];z=lambda val:545+val/.025*259
    col=blue if j==1 else amber
    t(466,y+5,s,17)
    line(z(l),y,z(u),y,col,3)
    for q in (l,u):line(z(q),y-6,z(q),y+6,col,2)
    add(f'<circle cx="{z(v)}" cy="{y}" r="5" fill="{col}" stroke="white" stroke-width="1"/>')
    t(890,y+5,f'+{v:.5f}',17,col,'end',700)
line(z(.01),35,z(.01),149,amber,1.5,'4 3')
t(10,198,'两批各 64 条序列。最小只测到 16。',15,muted)
t(463,198,'另 128 条序列，线段为 95% 区间。虚线为容差。',15,muted)
save('01-loop')
start('首轮四个口令位置可以看到哪些词？','每个世界 4096 对换分部题和 4096 对换物品题。短柱重复展示每个世界的双对率。',211)
t(10,23,'第一轮口令看哪里',18,ink,'start',700)
t(214,23,'改问题前后都答对的比例（%）',18,ink,'start',700)
t(661,23,'12 个世界逐一对照（%）',18,ink,'start',700)
axis(214,149,320,39,[(s,s) for s in [0,25,50,75,100]],100)
for i,(a,b) in enumerate([('J','全部可见前文'),('Pad','只看 the 和 code'),('Rec','只看分部和物品')]):
    y=56+37*i
    r=data['panels']['e15'][a];p=r['paired'];col=[gray,amber,blue][i]
    t(10,y+6,b,17)
    bar(214,y-10,3.2*p,20,col)
    t(623,y+6,f'{p:.2f}%',18,col,'end',700)
    for j,(_,n,m,_) in enumerate(r['counts']):
        x=667+18*j
        bar(x,y-13,13,26,light)
        h=26*(n+m)/8192
        if h:bar(x,y+13-h,13,h,col)
for j in range(12):t(673.5+18*j,168,j+1,13,muted,'middle')
t(10,198,'每个世界有换分部题 4,096 对、换物品题 4,096 对。两项等权。',15,muted)
t(661,198,'小柱范围 0–100，列为世界编号。',13,muted)
save('02-pairs')
start('先选分部时，正确记录还在吗？','同一 Qwen3 注意力头，256 对共 512 问。灰条为候选中选错，橙条为选组时丢掉。',216)
t(10,23,'筛选方法',18,ink,'start',700)
t(192,23,'每次查询的结果（题）',18,ink,'start',700)
for x,s,col in [(424,'选对位置',blue),(553,'细读选错',gray),(677,'先被排除',amber)]:
    bar(x,10,14,14,col);t(x+21,23,s,15)
t(889,23,'命中率',16,ink,'end',700)
axis(192,154,531,40,[(s,s) for s in [0,128,256,384,512]],512)
direct,gold,kept,auto=data['hits']
for j,(name,a,k) in enumerate([('直接从四条选',direct,512),('给对分部再选',gold,512),('自行选分部再选',auto,kept)]):
    y=59+j*36
    t(10,y+5,name,17)
    x=192
    for n,col in [(a,blue),(k-a,gray),(512-k,amber)]:
        w=531*n/512
        if n:bar(x,y-12,w,24,col)
        if w>37:t(x+w/2,y+5,n,16,'white','middle',700)
        x+=w
    t(887,y+5,f'{a} / 512　{a/512:.1%}',17,ink,'end',700)
t(10,203,'256 对提问。自行筛选相对直接读少 8.20 个百分点，按题对重抽的 95% 区间为 −11.72 至 −4.69。',15,muted)
save('03-retrieval')
