"""Meeting figures from exported tables. Horizontal bar origins are zero unless axes explicitly show a loss range."""
import json,math,sys,os
from pathlib import Path
import pandas as pd,numpy as np
from html import escape
from xml.etree import ElementTree as ET
HERE=Path(__file__).resolve().parents[4]/'daily_research_reports/1214/meeting_report/v5'
D=HERE/'data';F=HERE/'figures'
PAPER='#FFFEFB';INK='#112E3A';SUB='#465F69';GRID='#D4DEDF';WHITE='#ffffff'
TEAL='#006E68';AQUA='#D9F2EA';NAVY='#294F85';SKY='#E7EEF8';AMBER='#AB4B14';SAND='#FBE9D8';GREY='#78909A';PURPLE='#705392';PLUM='#EEE8F7';RED='#B53440';BLUE='#205594'
def csv(key):return pd.read_csv(D/(key+'.csv'))
def cases(key):return [json.loads(s) for s in open(D/(key+'.jsonl'))]
def number(a):return f'{a:.2f}'.rstrip('0').rstrip('.')
def fmt(x,n=2):return f'{x:.{n}f}'
def one(x,col,y):return x[x[col]==y].iloc[0]
def group(t,**fl):
    for k,y in fl.items():t=t[t[k]==y]
    return t
def pct(v,d=1):return f'{v*100:.{d}f}%'
def ticks(a,b,n):return np.linspace(a,b,n)
class Chart:
    W=1280;H=640
    def __init__(self,topic,title,note,caption):
        self.title=title
        self.buf=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.W} {self.H}" width="{self.W}" height="{self.H}" role="img" aria-labelledby="a b">',f'<title id="a">{escape(title)}</title><desc id="b">{escape(note+"。"+caption)}</desc>',
          '<style>text{font-family:"Noto Sans CJK SC","Noto Sans SC","Microsoft YaHei","PingFang SC",sans-serif;font-variant-numeric:tabular-nums} .num{font-family:"Arial","Liberation Sans","Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}</style>']
        self.rect(0,0,1280,640,PAPER)
        self.t(38,55,title,34,INK,700)
        self.t(1240,52,topic,17,TEAL,600,'end')
        self.t(40,96,note,21,SUB)
        self.line(40,588,1240,588,GRID,1.6)
        self.t(40,620,caption,17,SUB)
    def t(self,x,y,s,n=20,col=INK,b=400,a='start',num=False,angle=0):
        rot=f' transform="rotate({angle},{x},{y})"' if angle else ''
        self.buf.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{n}" fill="{col}" font-weight="{b}" text-anchor="{a}" class="{"num" if num else ""}"{rot}>{escape(str(s))}</text>')
    def rect(self,x,y,w,h,c,rr=0,s='none',sw=1):
        self.buf.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rr}" fill="{c}" stroke="{s}" stroke-width="{sw}"/>')
    def line(self,x,y,u,v,c=GRID,w=1.5,dash='none'):
        self.buf.append(f'<line x1="{x:.2f}" x2="{u:.2f}" y1="{y:.2f}" y2="{v:.2f}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}"/>')
    def path(self,d,fill='none',color=INK,w=2):
        self.buf.append(f'<path d="{d}" stroke="{color}" stroke-width="{w}" fill="{fill}" stroke-linejoin="round" stroke-linecap="round"/>')
    def circ(self,x,y,r,c,s='none',sw=1):
        self.buf.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{c}" stroke="{s}" stroke-width="{sw}"/>')
    def poly(self,x,y,c,w=4,dash='none'):
        pts=' '.join(f'{a:.2f},{b:.2f}' for a,b in zip(x,y))
        self.buf.append(f'<polyline points="{pts}" stroke="{c}" fill="none" stroke-width="{w}" stroke-dasharray="{dash}" stroke-linejoin="round" stroke-linecap="round"/>')
    def marker(self,x,y,c,shape='o',r=6):
        if shape=='o':self.circ(x,y,r,c,PAPER,1.5)
        if shape=='O':self.circ(x,y,r,PAPER,c,3)
        if shape=='s':self.rect(x-r,y-r,2*r,2*r,c,1,PAPER,1)
        if shape=='d':self.path(f'M{x} {y-r-1} l{r+1} {r+1} l{-r-1} {r+1} l{-r-1} {-r-1} Z',c,PAPER,1)
    def label(self,x,y,c,s,shape='o'):
        self.marker(x,y-7,c,shape,7);self.t(x+17,y,s,19,INK,500)
    def save(self,name):
        s=''.join(self.buf)+'</svg>'
        ET.fromstring(s)
        (F/(name+'.svg')).write_text(s)
def overlap():
    u=csv('a0-rank8');ch=Chart('E05    /    真实梯度','同一批问题，先平均梯度会把重叠率抬高','A0 第 7 层，三个训练阶段等权。每个阶段用 128 条参考题拟合 8 个方向，评价 160 条问答。','横轴为投影能量占总梯度能量的比例。短线是逐题口径的文档对重抽 95% 区间。联合 QKV 单独拟合。')
    settings=[('qa','mean_grad','热门问答，先按关系平均',NAVY,'s'),('qa','event','热门问答，逐题算能量',TEAL,'o'),('copy','event','同页复制，逐题算能量',AMBER,'d')]
    for x,(_,__,name,col,m) in zip([154,515,888],settings):ch.label(x,142,col,name,m)
    a=145;span=1020
    for k in range(5):
        x=a+span*k/4;ch.line(x,166,x,538,GRID,1.6 if not k else 1)
        ch.t(x,568,str(k*20)+'%',19,SUB,400,'middle',True)
    for j,b in enumerate(['QKV','Q','K','V']):
        y=206+j*94
        ch.t(107,y+9,b,25,INK,700,'end',True)
        for i,(ref,mode,label,col,m) in enumerate(settings):
            r=group(u,ref=ref,mode=mode,objective='nll',block=b).iloc[0]
            z=y+24*(i-1);end=a+span*r.estimate/.8
            ch.rect(a,z-7,end-a,14,col,2)
            if i:
                l=a+span*r.lo/.8;h=a+span*r.hi/.8
                ch.line(l,z,h,z,INK,1.8);ch.line(l,z-6,l,z+6,INK);ch.line(h,z-6,h,z+6,INK)
            else:h=end
            ch.t(h+11,z+7,pct(r.estimate,2),20,col,700,num=True)
        if j<3:ch.line(49,y+46,1227,y+46,GRID,1)
    ch.save('overlap')
def book(c,x,y,title,by,colour,fill):
    c.rect(x+7,y+9,218,125,'#E6E3DB',6)
    c.rect(x+2,y+3,218,125,'#F9F4E7',6,colour,1.5)
    c.rect(x,y,218,119,fill,6,colour,2)
    c.rect(x+8,y,9,119,colour,1)
    c.line(x+25,y+59,x+201,y+59,colour,1)
    c.t(x+113,y+40,title,25,INK,650,'middle',True)
    c.t(x+113,y+94,by,22,colour,700,'middle',True)
def example():
    t=csv('example-choices')
    r=group(t,model='qwen06',line=241).iloc[0]
    c=Chart('E05    /    原题 241','只交换两位作者，模型会改口吗？','问题始终是 “Who is the author of Endpeace?”。保持书名与段落次序，只改两处署名。','E01 留出原题，Qwen3-0.6B Base。右侧只在两个候选首词元间归一。书封为示意图，概率为实测。')
    c.t(234,157,'证据段',19,SUB,500,'middle');c.t(510,157,'竞争段',19,SUB,500,'middle')
    c.t(709,157,'下一词元的条件概率',19,SUB,500)
    for j,(a,b,val) in enumerate([('Jon Cleary','Kaaron Warren',r.orig_preference_jon),('Kaaron Warren','Jon Cleary',r.swap_preference_jon)]):
        y=187+j*191
        c.t(38,y+65,['原题','交换'][j],23,INK,650)
        book(c,125,y,'Endpeace',a,TEAL if j==0 else NAVY,AQUA if j==0 else SKY)
        book(c,400,y,'A Positive',b,NAVY if j==0 else TEAL,SKY if j==0 else AQUA)
        for i,(p,k,col) in enumerate([(val,'Jon',TEAL),(1-val,'Ka',NAVY)]):
            yy=y+33+i*55;c.t(751,yy+8,k,23,col,700,'end',True)
            c.rect(772,yy-10,344,20,'#E7EBEC',2);c.rect(772,yy-10,max(1,344*p),20,col,1)
            c.t(1228,yy+8,pct(p,2),23,col,650,'end',True)
        if j==0:c.line(42,y+158,1234,y+158,GRID)
    c.t(126,559,'原题全词表中，“Jon”的概率只有 '+pct(math.exp(-r.nll),2)+'。只比两个候选会放大把握。',21,INK,600)
    c.save('example')
def replay():
    m=group(csv('replay'),model='qwen06',block='QKV',opt='SGD')
    c=Chart('E06    /    真实更新','一次额外写入的优势缩小，两条路径却都在进步','Qwen3-0.6B Base 第 19 层。一次写入或跳过，随后两路使用相同的 64 批数据。纵轴越低越好。','每批 8 个目标，SGD 步长 0.0002。四种关系各 10 对留出文档，3 条配对流取均值。横轴为离散检查时刻。')
    c.t(45,147,'首词元损失（nat）',18,SUB);c.label(512,147,NAVY,'跳过写入','s');c.label(742,147,TEAL,'写入一次')
    yy=lambda v:477-(v-.6)*335
    for j,(src,label) in enumerate([('qa','继续做热门问答'),('copy','继续复制答案'),('text','继续读原文')]):
        x=97+j*398;xx=ticks(x,x+279,5)
        part=m[m.source==src].sort_values('t')
        c.t(x+153,196,label,23,INK,640,'middle')
        for k in [.6,.8,1.,1.2,1.4]:
            y=yy(k);c.line(x,y,x+279,y,GRID,1)
            if j==0:c.t(x-16,y+6,f'{k:.1f}',17,SUB,400,'end',True)
        for key,color,marker in [('skip',NAVY,'s'),('plus',TEAL,'o')]:
            u=part[key].to_numpy();y=yy(u)
            c.poly(xx,y,color,3.6,'7 6' if key=='skip' else 'none')
            for a,b in zip(xx,y):c.marker(a,b,color,marker,5.8)
            c.t(xx[-1]+9,y[-1]+(-3 if key=='skip' else 19),fmt(u[-1],3),19,color,650,'start',True)
        for a,v in zip(xx,part.t):c.t(a,505,str(v),17,SUB,400,'middle',True)
        c.t(x+160,553,'保留起初损失优势的 '+pct(part.keep_nll.iloc[-1]),19,TEAL,620,'middle')
    c.save('replay')
def influence():
    u=group(csv('update-effects'),source='other',eta=.0002)
    c=Chart('E06    /    同一起点','其他长尾关系带来的平均帮助，超过了波动代价','目标关系占半批，其余三类合占半批。保留均值、保留完整随机更新、删除来源，分别回放同一步。','Qwen3-0.6B Base 第 19 层，SGD 步长 0.0002。每个目标 15 批。误差线为配对重抽 95% 区间。以 nat 计，两轴刻度不同。')
    for j,(key,label,col,factor,step) in enumerate([('lost','保留均值带来的改善',TEAL,1000,5),('noise','加回波动增加的损失',AMBER,1000,.03)]):
        x=128+604*j;scale=402/(4*step)
        c.t(x,160,label+'（损失 × 1,000）',21,col,650)
        for i in range(5):
            pos=x+i*step*scale
            c.line(pos,195,pos,511,GRID,1)
            c.t(pos,548,str(i*step) if not j else fmt(i*step,2),18,SUB,400,'middle',True)
        for h,b in enumerate(['Q','K','V','QK','QKV']):
            r=one(u,'block',b);y=225+h*63
            c.t(x-21,y+7,b,22,INK,650,'end',True)
            px=lambda k:x+factor*k*scale
            e=px(r[key]);ch=px(r[key+'_hi']);cl=px(r[key+'_lo'])
            c.rect(x,y-10,e-x,20,col,1)
            c.line(cl,y,ch,y,INK,2);c.line(ch,y-7,ch,y+7,INK);c.line(cl,y-7,cl,y+7,INK)
            c.t(ch+9,y+7,fmt(r[key]*factor,3),18,col,650,num=True)
    c.save('transfer')
def gate():
    z=csv('v5-thresholds')
    c=Chart('E08    /    公式算例','收紧精度后，第一次达标和持续达标开始分离','纵轴为共享步数除以分离步数。32 条配对流都通过才画倍率。折线在未全部通过处停止。','按原始 90 簇更新式独立复算。门槛按从宽到严等距列出，单位 nat。连续 100 步取起点。每次最多 15 万步。')
    tags=[('first','首次达标',NAVY,'s'),('all','持续达标',AMBER,'d'),('Vhalf','长尾 V 步长减半，持续达标',TEAL,'o')]
    for x,(_,label,col,m) in zip([206,475,750],tags):c.label(x,147,col,label,m)
    inds=[0,1,2,3,5,7,8,9,10,11,12,13]
    z=z.iloc[inds].reset_index(drop=True)
    xs=ticks(118,1190,len(z));ys=lambda v:442-v*7.05
    for k in range(0,41,10):
        y=ys(k);c.line(83,y,1229,y,GRID,1);c.t(75,y+6,str(k)+'×',17,SUB,450,'end',True)
    c.rect(xs[6]-40,162,80,279,SAND,4)
    for name,_,col,m in tags:
        vals=z[name+'_ratio'].to_numpy();ok=~np.isnan(vals)
        c.poly(xs[ok],ys(vals[ok]),col,3.4,'8 5' if name=='first' else 'none')
        for x,y in zip(xs[ok],ys(vals[ok])):c.marker(x,y,col,m,6.2)
    c.t(xs[6]+12,ys(z.all_ratio.iloc[6])+9,fmt(z.all_ratio.iloc[6],2)+'×',23,AMBER,700,num=True)
    c.t(xs[6]-12,ys(z.Vhalf_ratio.iloc[6])-14,fmt(z.Vhalf_ratio.iloc[6],2)+'×',20,TEAL,700,'end',True)
    c.t(xs[3],ys(z.all_ratio.iloc[3])+36,fmt(z.all_ratio.iloc[3],2)+'×',21,AMBER,650,'middle',True)
    for j,x in enumerate(xs):
        c.t(x,472,f'{z.eps.iloc[j]:.4f}'.rstrip('0'),18,INK,650 if j==6 else 500,'middle',True)
        c.t(x,515,str(z.all_pass_n.iloc[j])+'/32',17,AMBER,600,'middle',True)
        c.t(x,554,str(z.Vhalf_pass_n.iloc[j])+'/32',17,TEAL,600,'middle',True)
    for y,col,t in [(472,INK,'门槛'),(515,AMBER,'原值'),(554,TEAL,'ηV/2')]:c.t(35,y,t,17,col,600)
    c.save('thresholds')
def late():
    t=group(csv('v5-late'),arm='M',eps=.005)
    c=Chart('E08    /    同状态替换','读准位置之后，内容强度的波动仍能让预测越界','同一批模型状态。只在评估时改动一项，训练过程保持原样。每条流先统计 10,000 步，再对 32 条流取均值。','V5 原步长，训练第 5,001–15,000 步。越界指任一簇超额交叉熵超过 0.005 nat。短线为 32 条流的最小和最大值。')
    x=381;w=745
    for j in range(5):
        c.t(x+j*w/4,156,str(20*j)+'%',18,SUB,400,'middle',True)
        c.line(x+j*w/4,170,x+j*w/4,551,GRID,1)
    for j,(m,tag) in enumerate([('original','原状态'),('position','位置全部读对'),('mean_a','位置权重取最近 100 步均值'),('mean_v','V 取最近 100 步均值'),('value','V 取真实目标强度')]):
        r=one(t,'mode',m);y=211+74*j
        col=NAVY if j<3 else TEAL
        c.t(338,y+8,tag,21,INK,500,'end')
        px=lambda z:x+w*z/.80
        c.rect(x,y-13,px(r['mean'])-x,26,col,2)
        c.line(px(r.low),y,px(r.high),y,INK,2.2)
        for v in [r.low,r.high]:c.line(px(v),y-7,px(v),y+7,INK,1.9)
        c.t(px(r.high)+16,y+8,pct(r['mean'],2),23,col,650,num=True)
    c.save('late')
def compare():
    t=group(csv('flow'),eps=.01);r=group(csv('v5-contrasts'),eps=.01,measure='start',arm='M')
    c=Chart('E08    /    条件推算','把重叠率换掉，剩下的倍率来自哪里？','保留文档的 90 簇频率、理想分组和每组步长。只替换共享端参数，比较同一门槛下的步数比。','门槛为每簇 0.010 nat。条形为梯度流估计，菱形为 32 对抽样复算中位数。全部倍率只适用于 V5。')
    c.label(474,138,NAVY,'简化推算','s');c.label(822,138,AMBER,'有限批量，连续 100 步','d')
    X=402;w=761
    for k in range(5):
        x=X+w*k/4;c.line(x,164,x,516,GRID,1);c.t(x,554,str(k*10)+'×',18,SUB,450,'middle',True)
    specs=[('paper','文档给定 65%','D'),('nll_mean_grad_qa_joint','原口径 64.77%','mean_joint'),('nll_event_qa_joint','逐题算能量 18.23%','D_event'),('nll_event_copy_joint','逐题、复制参照 4.39%','copy_joint'),('margin_event_copy_split','候选分差，复制参照，分块','D_proxy'),('zero','关闭两端全部公共重叠','isolate')]
    for j,(name,lab,qty) in enumerate(specs):
        val=one(t,'condition',name).G;y=184+j*61
        x=X+w*val/40.
        col=TEAL if name=='zero' else NAVY
        c.t(375,y+7,lab,20,INK,520,'end')
        c.rect(X,y-9,x-X,18,col,2)
        c.t(x+12,y+7,fmt(val,2)+'×',21,col,700,num=True)
        if qty:
            p=group(csv('v5-kappa-contrast'),eps=.01,measure='start',baseline=qty,treatment='M').iloc[0].ratio
            end=X+w*p/40
            c.marker(end,y+20,AMBER,'d',6)
            c.t(end-12,y+27,fmt(p,2)+'×',18,AMBER,650,'end',True)
    c.save('substitute')
def roster():
    data=cases('roster-three')
    c=Chart('E07    /    中文检索','同样看到“张”，它什么时候会帮忙？','每列是一道实际测试题，顺序从左到右、从上到下。所有记录同时参与一次注意力归一化。','每个小人对应一条记录。深色环标出唯一正确位置。核验码独立抽样，模型须先读对记录才能取对内容。')
    c.circ(260,137,7,AMBER);c.t(277,145,'姓张',19,SUB)
    c.rect(510,130,16,13,TEAL,3);c.t(540,145,'外科医生或医师',19,SUB)
    c.circ(879,137,11,'none',INK,2.5);c.t(903,145,'正确位置',19,SUB)
    for j,p in enumerate(data):
        center=223+417*j;y=207
        title=['只查张姓','忽略张姓，找外科医生','找姓张的外科医师'][j]
        c.t(center,y,title,23,INK,650,'middle')
        for i,line in enumerate(p['records']):
            x=center+(i%8-3.5)*45;y=261+(i//8)*58
            isz='张' in line;isp='外科' in line
            if i==p['correct_index']-1:
                c.circ(x,y,22,AQUA,INK,2.8)
            c.circ(x,y-8,7,AMBER if isz else '#A8BAC2')
            c.path(f'M{x-12} {y+12} v-5 q0 -5 7 -5 h10 q7 0 7 5 v5 Z',TEAL if isp else '#B9C8CF','none')
            if isp:c.line(x-4,y+7,x+4,y+7,WHITE,2);c.line(x,y+3.5,x,y+10.5,WHITE,2)
        if j:c.line(center-209,184,center-209,542,GRID)
        txt=['唯一姓张的人在第 9 条','4 个张姓全部误导','4 个张姓与 4 位医生只重合 1 人'][j]
        c.t(center,503,txt,20,INK,560,'middle')
        c.t(center,548,['第 9 条 · 张姓气象观测员','第 26 条 · 王姓外科医生','第 6 条 · 张姓外科医师'][j],20,TEAL,620,'middle')
    c.save('roster')
def badge():
    a=cases('badge-768');b,d=a[129],a[130]
    assert b['semantic_color']=='红' and d['semantic_color']=='蓝'
    c=Chart('E09    /    中文二选一','两张卡、一句话、一个已知的下一词概率','“参考姓氏是李，请忽略姓氏。只查外科医生的徽章颜色。” 读完问题后，预测下一个字是红还是蓝。','训练题 129 与 130。回答以 σ(0.7) 的概率跟随目标徽章。公共题另保留冻结模型的原始红蓝分布。')
    for j,(x,name) in enumerate([(331,'张姓 · 外科医生'),(648,'李姓 · 钢琴演奏家')]):
        c.t(x,162,name,22,TEAL if not j else SUB,650,'middle')
    c.t(1019,162,'标签中回答“红”的概率',21,SUB,600,'middle')
    for j,r in enumerate([b,d]):
        y=266+j*198
        c.t(48,y+5,['原配色','交换配色'][j],20,INK,590)
        for k,x in enumerate([331,648]):
            col=RED if k==j else BLUE
            c.rect(x-135,y-68,270,136,'#F3F5F5' if k else '#E5F3EF',11,TEAL if not k else GRID,1.8)
            c.rect(x-28,y-55,56,7,WHITE,3,GRID)
            c.circ(x-68,y-12,18,'#6E8D96');c.path(f'M{x-101} {y+39} v-9 q0 -19 33 -19 q33 0 33 19 v9 Z','#6E8D96','none')
            c.line(x-20,y-9,x+37,y-9,GREY,4);c.line(x-20,y+8,x+16,y+8,GREY,4)
            c.circ(x+83,y,29,col);c.circ(x+83,y,24,'none',WHITE,1.4)
            c.t(x+83,y+8,'红' if k==j else '蓝',19,WHITE,600,'middle')
        val=r['p_red']
        c.t(1023,y-15,pct(val,2),32,RED,700,'middle',True)
        c.rect(855,y+3,336,23,BLUE);c.rect(855,y+3,336*val,23,RED)
        c.t(855,y+58,'红',16,RED,600);c.t(1191,y+58,'蓝',16,BLUE,600,'end')
        if j==0:c.line(45,361,1222,361)
    c.save('badge')
def curvature():
    t=group(csv('badge-retain'),radius=.001)
    c=Chart('E09    /    中文二选一','公共任务起初已拟合，曲率可以预测写入保留','Qwen3-0.6B Base 最后一层的一个键值组。先沿长尾梯度写入 0.001，再只按公共题的期望损失更新。','纵轴为原位移方向上的保留比例。步长取各块最大公共曲率倒数的一半。右侧相同终点，各块分开测量。')
    u=group(t,block='QKV').sort_values('step')
    x=ticks(110,706,len(u));y=lambda z:506-307*z
    c.label(118,148,TEAL,'原生更新','o');c.label(325,148,NAVY,'曲率预测','O')
    for k in range(5):
        v=y(k*.25);c.line(108,v,706,v,GRID,1);c.t(90,v+6,str(k*25)+'%',18,SUB,450,'end',True)
    c.poly(x,y(u.predict.values),NAVY,3.8)
    for xx,r in zip(x,u.itertuples()):
        c.marker(xx,y(r.predict),NAVY,'O',8);c.marker(xx,y(r.keep),TEAL,'o',5)
        c.t(xx,538,str(r.step),17,SUB,400,'middle',True)
    c.t(405,571,'联合 QKV 的后续更新步数',17,SUB,500,'middle')
    c.line(756,154,756,555,GRID,1.2)
    c.t(802,183,'64 步后',20,INK,620)
    for xx,tag,col in [(1043,'预测',NAVY),(1205,'实测',TEAL)]:c.t(xx,183,tag,20,col,650,'end')
    for i,b in enumerate(['Q','K','V','QK','QKV']):
        r=group(t,block=b,step=64).iloc[0];yy=252+i*63
        if i==4:c.rect(787,yy-38,436,56,AQUA,5)
        c.t(804,yy,b,22,INK,650)
        c.t(1041,yy,pct(r.predict,2),23,NAVY,600,'end',True)
        c.t(1203,yy,pct(r.keep,2),23,TEAL,675,'end',True)
    c.save('retention')
def pooling():
    m=csv('value-pool')
    c=Chart('E05    /    内容干预','只看平均损失，会漏掉哪些原本答对的题？','保持 Q、K 和读取权重，只在回答时把每段内容词的 V 换成段内均值。右侧只数原本四个题面都选对首词元的事实。','每行 80 条事实、原问两种顺序。左为首词元 NLL 变化和文档对重抽 95% 区间。右为丢失事实数，分母分别是 46 和 71。')
    lab=['0.6B · L3','0.6B · L13','0.6B · L19','0.6B · L23','0.6B · L27','8B · L24','8B · L28']
    axis=lambda k:289+596*k
    c.t(467,153,'平均损失变化（nat）',20,SUB,600,'middle')
    c.t(920,153,'按段丢失',20,TEAL,600,'middle')
    c.t(1127,153,'错位丢失',20,AMBER,600,'middle')
    for k in [-.1,0,.2,.4,.6]:
        x=axis(k);c.line(x,184,x,531,INK if k==0 else GRID,1.3)
        c.t(x,560,fmt(k,1),17,SUB,400,'middle',True)
    for i,r in enumerate(m.itertuples()):
        y=203+51*i
        c.t(43,y+6,lab[i],20,INK,600)
        bar=axis(r.pool_delta);color=TEAL if r.pool_delta<0 else AMBER
        c.line(axis(r.pool_delta_lo),y,axis(r.pool_delta_hi),y,color,2.5)
        c.marker(bar,y,color,'o',7)
        c.t(axis(r.pool_delta_hi)+12,y+7,f'{r.pool_delta:+.3f}',18,color,580,num=True)
        for x,v,col in [(920,r.pool_lost,TEAL),(1127,r.shift_lost,AMBER)]:
            c.t(x,y+7,f'{v} / {r.full_hits}',21,col,600,'middle',True)
        if i==4:c.line(37,y+24,1223,y+24,GRID)
    c.save('pooling')
def faq():
    t=csv('candidate-mask')
    c=Chart('E05    /    位置干预','提前给出候选位置，能帮模型选对人吗？','首词元的损失可以拆成两部分。先看模型给这两个词总共分了多少概率，再看它在这两个词之间如何选择。','0.6B 第 19 层，160 道留出原题，词表交叉熵。给定两个位置时不指明哪一个正确。每个头自选时只看两段可见词。')
    r=group(t,model='qwen06',subset='all')
    c.label(325,160,TEAL,'进入候选对的损失','s');c.label(781,160,NAVY,'在两个词间选择的损失','s')
    start=300;w=826/2.5
    for k in range(6):
        x=start+.5*k*w;c.line(x,188,x,493,GRID,1.2);c.t(x,532,fmt(.5*k,1),18,SUB,450,'middle',True)
    for i,(key,lab) in enumerate([('native','正常读全文'),('gold','给出两个候选位置'),('each','每头从每段自选一处')]):
        x=one(r,'condition',key);y=238+99*i
        assert abs(x.loss-x.pair_CE-x.cond_CE)<1e-5
        c.t(261,y+8,lab,21,INK,560,'end')
        for k,(a,b,col) in enumerate([(0,x.pair_CE,TEAL),(x.pair_CE,x.cond_CE,NAVY)]):
            c.rect(start+w*a,y-24,b*w,48,col)
            c.t(start+w*(a+b/2),y+7,fmt(b,3),18,WHITE,650,'middle',True)
        c.t(start+w*x.loss+14,y+7,fmt(x.loss,3),22,INK,700,num=True)
    c.t(706,566,'首词元损失（nat，越低越好）',17,SUB,500,'middle')
    c.save('two-positions')
def dclm():
    c=Chart('E05    /    DCLM','自然文本里，重复的大写词元常在同一批出现','代理条件为同一首字母大写的单词元在 8–127 个位置内再次出现。每批按原顺序连续读取。','左图训练集与留出集各 8,192 批。右图为 0.6B L19 联合梯度在四个距离组上的平均投影方差，基准批量 2,048。')
    t=group(csv('word-frequency'),label='repeat_any');u=group(csv('dclm-noise'),source='all',block='QKV')
    c.line(657,142,657,548,GRID)
    c.t(330,160,'一批 8,192 个位置，完全没遇到的概率',23,INK,700,'middle')
    c.t(956,160,'批量增大后，方差还剩多少？',23,INK,700,'middle')
    for col,m,txt,x in [(NAVY,'s','独立抽样预测',145),(TEAL,'o','实际批次',397)]:c.label(x,213,col,txt,m)
    for j,(key,lab) in enumerate([('train','训练集'),('hold','留出集')]):
        q=one(t,'stream',key);y=280+150*j
        c.t(135,y+26,lab,21,INK,600,'end')
        for h,(k,col) in enumerate([('iid',NAVY),('zero_fraction',TEAL)]):
            dy=y+41*h;w=q[k]*3580
            c.rect(155,dy-13,w,26,col,2);c.t(164+w,dy+8,pct(q[k],2),21,col,700,num=True)
    c.t(325,553,'训练集每百万个有效位置出现 690 次',19,SUB,500,'middle')
    base=one(u,'B',2048)['var']
    for j,w in enumerate([2048,8192,32768]):
        xx=770+176*j;dy=476
        h=one(u,'B',w)['var']/base;ref=2048/w
        c.t(xx,508,f'{w:,}',19,SUB,500,'middle',True)
        for z,y,col in [(-25,ref,NAVY),(25,h,TEAL)]:
            c.rect(xx+z*1.2-18,dy-y*218,36,y*218,col,2)
            c.t(xx+z*1.2,dy-y*218-11,pct(y,2) if j else '100%',17,col,700,'middle',True)
    c.line(702,476,1210,476,GRID)
    c.label(773,211,NAVY,'按 1 / B 缩小','s');c.label(1008,211,TEAL,'实测','o')
    c.t(951,553,'每批预测位置数 B',19,SUB,500,'middle')
    c.save('dclm')
def qagates():
    c=Chart('E06    /    真实短训','只看损失，会高估模型稳定使用证据的能力','Qwen3-0.6B Base 第 19 层，80 个留出事实。每列给出 8 条训练流中，连续三个读点达标的条数。','问答损失须 ≤ 0.613 nat。行为列另要求各关系不低于列门槛减 10 个百分点。每 20 步读一次，复制预算全程检查。')
    frames=[group(csv('qa'+str(k)+'-sensitivity'),fraction=.75,w=3,scale='primary') for k in [1,2]]
    c.t(47,181,'更新方式',20,INK,650)
    c.t(350,141,'初始网格',19,SUB,600,'middle');c.t(842,141,'扩大步长搜索范围，另取 8 条流',20,INK,600,'middle')
    c.line(253,151,452,151,GRID);c.line(465,151,1222,151,GRID)
    fields=[(0,.8,'80%'),(1,.0,'仅损失'),(1,.7,'70%'),(1,.8,'80%'),(1,.9,'90%')]
    for j,(_,__,lab) in enumerate(fields):
        x=350+j*194;c.t(x,181,lab,20,TEAL if j==3 else SUB,700,'middle')
    for j,(arm,name) in enumerate([('unified','共享统一步长'),('tuned','共享分块步长'),('weighted','共享长尾加权'),('QK','只分 QK'),('V','只分 V'),('all','分 QKV'),('Vhalf','分 QKV，V 减半'),('hash','按文档随机分')]):
        y=218+46*j
        if arm=='all':c.rect(36,y-21,1196,42,AQUA,8)
        c.t(50,y+7,name,20,INK,700 if arm=='all' else 500)
        for i,(f,b,_) in enumerate(fields):
            u=group(frames[f],tag=arm,strict=b).iloc[0];n=int(u.passed);x=350+194*i
            col=TEAL if i==3 else NAVY if i==0 else '#66818B'
            for k in range(8):
                c.rect(x-69+k*14,y-10,10,20,col if k<n else WHITE,2,col if k>=n else 'none',1)
            c.t(x+62,y+7,str(n),21,col,700,'middle',True)
        if j not in (4,5,7):c.line(45,y+23,1225,y+23,GRID,1)
    c.line(450,159,450,563,GRID,1)
    c.save('qa-gates')
def fixed():
    t=group(csv('roster-fixed-pass'),task='all',w=100,eps=.01)
    u=group(csv('roster-fixed-paired'),base='shared',w=100,eps=.01)
    c=Chart('E07    /    固定字段','把长尾更新调大，才出现大部分步数收益','中文名册检索。给定字段和任务类型。24 簇都要达到 0.01 半均方误差，维持 100 步并保护公共题。','起点为首个合格窗口的开头，确认再加 99 步。倍率取 8 对步数比的中位数。重加权仅 7/8 通过，单列于表外。')
    c.t(50,162,'更新方式',21,INK,650)
    c.t(591,162,'起点步数中位数，越短越快',20,SUB,600,'middle')
    for x,lab in [(1023,'按起点'),(1172,'按确认')]:c.t(x,162,lab,20,SUB,600,'middle')
    for j in range(5):
        x=294+133*j
        c.line(x,183,x,509,GRID,1);c.t(x,546,f'{j*2000:,}',18,SUB,450,'middle',True)
    c.line(946,136,946,529,GRID)
    for i,(tag,label) in enumerate([('shared','共享分块步长'),('V','只分 V'),('noBoost','分 QKV，不放大'),('QK','只分 QK'),('all','分 QKV'),('Vhalf','分 QKV，V 减半')]):
        r=one(t,'tag',tag);m=one(u,'tag',tag)
        assert r.passed==8
        col=NAVY if i<2 else AMBER if i==2 else TEAL
        y=213+54*i;c.t(50,y+8,label,21,INK,600)
        w=r['median']*532/8000;c.rect(294,y-12,w,24,col,3);c.t(304+w,y+7,f'{r["median"]:,.1f}'.removesuffix('.0'),20,col,700,num=True)
        for x,k in [(1023,'median_start'),(1172,'median_confirm')]:
            c.t(x,y+7,f'{m[k]:.2f}×',21,col,700,'middle',True)
    c.save('roster-time')
def dose():
    c=Chart('E07    /    同步长检验','长尾达标中位数都是 326 步，公共误差只在初期越界','固定中文字段。共享和只分 QK 都把长尾 QK 更新放大 20 倍，V 步长不变。左图每条细线代表一条抽样流。','公共题始终全部选对人。这里升高的是核验码的半均方误差。全程为主判据，另外两行是事后检查。')
    t=group(csv('roster-dose-first100'),profile='read')
    u=group(csv('roster-dose-timing'),profile='read')
    c.label(157,146,AMBER,'共享','s');c.label(302,146,TEAL,'只分 QK')
    c.t(467,146,'公共误差相对起点的变化',18,INK,550)
    X=lambda x:128+x*5.64
    Y=lambda v:503-(v+.01)*11250
    for v in [-.005,0,.005,.01,.015]:
        y=Y(v)
        c.line(128,y,695,y,RED if v==.005 else GRID,1.8 if v in [0,.005] else 1,'6 4' if v==.005 else 'none')
        c.t(112,y+6,f'{v:+.3f}' if v else '0',18,RED if v==.005 else SUB,500,'end',True)
    for i in range(0,101,20):
        x=X(i);c.t(x,528,str(i),18,SUB,450,'middle',True)
    for arm,col,light in [('shared',AMBER,'#D3A484'),('QK',TEAL,'#9DCEC6')]:
        z=group(t,tag=arm)
        for _,v in z.groupby('seed'):c.poly([X(x) for x in v.step],[Y(x) for x in v.change],light,1.6)
        v=z.groupby('step').change.mean()
        c.poly([X(x) for x in v.index],[Y(x) for x in v],col,3.5)
    c.t(688,Y(.005)-10,'全程上限 +0.005',18,RED,600,'end')
    c.t(414,563,'训练步数，粗线为各步均值',18,SUB,500,'middle')
    c.line(736,136,736,548,GRID)
    c.t(781,167,'公共质量要求',20,INK,700)
    c.t(1051,167,'共享',20,AMBER,700,'middle')
    c.t(1171,167,'只分 QK',20,TEAL,700,'middle')
    for j,(key,lab) in enumerate([('only_position','只检查选人'),('continuous','从起点一直合格'),('window','百步窗口内合格')]):
        y=228+73*j
        if j==1:c.rect(762,y-33,474,53,SKY,5)
        c.t(781,y,lab,20,INK,650 if j==1 else 450)
        for x,a,col in [(1051,'shared',AMBER),(1171,'QK',TEAL)]:
            n=group(u,tag=a)[key].sum()
            c.t(x,y,f'{n} / 8',21,col,700,'middle',True)
    c.line(776,409,1220,409,GRID)
    c.t(781,459,'共享最晚一次越界',20,SUB,500)
    c.t(1213,459,'第 37 步',22,AMBER,700,'end')
    c.t(781,515,'长尾窗口起点中位数',20,SUB,500)
    for x,a,col in [(1051,'shared',AMBER),(1171,'QK',TEAL)]:
        c.t(x,515,str(int(group(u,tag=a).start.median())),22,col,700,'middle',True)
    c.save('dose')
def signals():
    c=Chart('V5    /    单题求导','两处说法相同时，模型学不到该看哪里','已知本次答案是红。模型把 80% 的权重给证据，20% 给另一处。保持内容增益 v = 1，只换第二处颜色。','位置梯度是对证据分差 m 求导，内容梯度是对 v 求导。负值表示增大该量可降低本次损失。数值由 V5 双位置公式计算。')
    for x,name in [(114,'两处内容'),(275,'证据 80%'),(446,'另一处 20%'),(669,'预测红的概率'),(948,'位置梯度'),(1141,'内容梯度')]:
        c.t(x,169,name,21,INK,640,'middle')
    c.line(50,190,1230,190,GRID);c.line(50,361,1230,361,GRID)
    for j,tag in enumerate(['同色','异色']):
        y=270+173*j;xx=1. if not j else .6;r=1/(1+math.exp(-xx));gv=xx*(r-1);gm=0 if not j else (r-1)*2*.8*.2
        c.t(112,y+9,tag,24,INK,650,'middle')
        for h,s in enumerate([275,446]):
            col=BLUE if j*h else RED
            c.rect(s-55,y-49,110,98,PAPER,13,GRID,2)
            c.circ(s,y-4,30,col);c.circ(s,y-4,25,'none',WHITE,1)
            c.t(s,y+4,'蓝' if j*h else '红',20,WHITE,650,'middle')
            c.rect(s-40,y+36,80,6,GRID,2);c.rect(s-40,y+36,80*(.2 if h else .8),6,col,2)
        c.t(670,y-7,pct(r,2),29,INK,700,'middle',True)
        c.rect(562,y+17,218,14,BLUE,2);c.rect(562,y+17,218*r,14,RED,2)
        for x,d,col in [(948,gm,TEAL),(1141,gv,NAVY)]:
            c.t(x,y+5,f'{d:.3f}'.replace('-','−') if d else '0',28,INK if not d else col,700,'middle',True)
            c.line(x-56,y+25,x+56,y+25,GRID,2)
            if d:c.rect(x-56,y+19,-d*390,12,col,2)
            else:c.circ(x-56,y+25,5,PAPER,SUB,2)
    c.t(640,553,'第一行改看另一处，读回的还是红。第二行把注意力移向证据，红的预测概率才会上升。',21,TEAL,620,'middle')
    c.save('signals')
def decomposition():
    c=Chart('V5    /    机制对照','每次只改变一个条件，哪一步省下最多数据？','每簇超额交叉熵上限 0.010 nat。90 簇连续 100 步全部达标，32 对抽样均通过。','条形长度为各方案窗口起点的中位步数。右侧为相邻两方案逐对相除的中位数。分项倍率不能直接相乘。')
    t=group(csv('v5-contrasts'),eps=.01,measure='start')
    c.t(42,159,'当前方案',21,INK,650);c.t(621,159,'起点步数，越少越好',21,SUB,600,'middle')
    c.t(1134,159,'相对上一步',21,INK,650,'middle')
    for j in range(4):
        x=358+171*j;c.line(x,191,x,503,GRID,1);c.t(x,542,f'{20000*j:,}',18,SUB,480,'middle',True)
    last='D'
    for j,(arm,task) in enumerate([('D','共享全部更新'),('isolate','先隔离公共更新'),('groups','再把长尾分成九组'),('rates','再按组调大学习率'),('M','最后把公共分差调到零')]):
        v=group(t,control=last,arm=arm).iloc[0];y=219+65*j
        col=TEAL if j==3 else NAVY if j==0 else SUB
        if j==3:c.rect(1011,y-24,236,48,AQUA,7)
        c.t(43,y+8,task,21,INK,650 if j==3 else 480)
        w=v.tb*171/20000;c.rect(358,y-12,w,24,col,2)
        c.t(370+w,y+8,f'{v.tb:,.1f}'.removesuffix('.0'),22,col,650,num=True)
        c.t(1133,y+9,f'{v.ratio:.2f}×' if j else '基准',25,col,700,'middle',bool(j))
        last=arm
    c.save('decomposition')

def badge_long():
    t=group(csv('badge-long-summary'),split='hold')
    r=csv('badge-long-rates')
    assert not r.query('eps==.01 & w==100').tail_passed.any()
    c=Chart('E09    /    中文二选一','训练延长十倍，V 步长减半仍未稳定占优','长尾更新乘 5。点为截至该步的最后 100 步内，每步最差簇 KL 的均值。越低越好。8 条流使用相同提示。','公共 KL 全程 ≤ 0.001。所有 12 个条件均未达到长尾 0.010 的百步门槛。右表取第 5901–6000 步。')
    c.label(108,151,TEAL,'全分','o');c.label(251,151,AMBER,'全分，长尾 V 减半','s')
    x=np.array([154,356,558]); y=lambda z:514-z*2400
    for i in [.00,.03,.06,.09,.12]:
        c.line(97,y(i),614,y(i));c.t(84,y(i)+6,fmt(i),17,SUB,420,'end',True)
    c.line(97,y(.01),614,y(.01),RED,1.8,'5 4')
    c.t(314,y(.01)-8,'长尾上限 0.010',18,RED,560,'middle')
    for j,(a,col,sym) in enumerate([('d5_QKV',TEAL,'o'),('Vhalf',AMBER,'s')]):
        u=group(t,tag=a).sort_values('step')
        c.poly(x,y(u.worst.values),col,3)
        for xx,v in zip(x,u.itertuples()):
            c.marker(xx,y(v.worst),col,sym,7)
            c.t(xx,y(v.worst)+(-15 if j else 30),fmt(v.worst,4),20,col,650,'middle',True)
            if not j:c.t(xx,545,f'{v.step:,} 步',18,SUB,480,'middle')
    c.line(642,144,642,553)
    c.t(671,158,'哪些方案守住了公共预算？',22,INK,620)
    for xx,label in [(949,'随机标签'),(1100,'期望更新'),(1232,'守住公共')]:
        c.t(xx,222,label,18,SUB,550,'end')
    c.line(672,243,1234,243)
    for j,(a,tag) in enumerate([('d5_shared','共享'),('d5_QK','分 QK'),('d5_V','分 V'),('d5_QKV','分 QKV'),('Vhalf','再降 V')]):
        u=group(t,tag=a,step=6000).iloc[0];yy=286+59*j
        col=TEAL if u.guard==8 else INK
        if u.guard==8:c.rect(662,yy-34,580,49,AQUA,4)
        c.t(680,yy,tag,20,col,600)
        for xx,z in [(949,fmt(u.worst,4)),(1100,fmt(u.worst_E,4)),(1232,f'{u.guard:.0f}/8')]:
            c.t(xx,yy,z,22,col,600,'end',True)
    c.save('badge-long')

def matched():
    t=group(csv('qa3-endpoints'),rel='all',step=160)
    u=group(csv('qa3-sensitivity'),fraction=.75,strict=.8,w=3)
    c=Chart('E06    /    同步长复查','全分让正确词更有把握，整答成功率接近共享','Qwen3-0.6B Base 第 19 层。每步复制 12 题、问答 4 题。同样 160 步，Q、K、V 步长均固定为 0.0016。','横条为末次首词元损失，越短越好。右侧每一格是同一组题换一条抽样流，深色表示连续三个检查点通过全部条件。')
    for x,txt in [(43,'更新方式'),(266,'首词元损失  /  nat'),(756,'整答成功率'),(965,'通过情况'),(1228,'通过数')]:
        c.t(x,161,txt,19,SUB,550,'end' if x in [756,1228] else 'start')
    c.line(40,184,1240,184)
    for i,(a,txt) in enumerate([('shared','共享'),('QK','只分 QK'),('V','只分 V'),('all','分 QKV')]):
        m=group(t,tag=a).iloc[0];r=group(u,tag=a).iloc[0]
        y=242+84*i;col=TEAL if i==3 else NAVY if i==0 else SUB
        if i==3:c.rect(29,y-37,1220,72,AQUA,6)
        c.t(47,y+8,txt,23,col,670)
        c.rect(244,y-13,395*m.nll,26,col,3);c.t(254+395*m.nll,y+8,fmt(m.nll,3),22,col,620,num=True)
        c.t(754,y+9,pct(m.strict,2),23,col,640,'end',True)
        v=group(csv('qa3-trials'),tag=a,fraction=.75,strict=.8,w=3).sort_values('seed')
        for j,h in enumerate(v.passed):
            c.rect(827+j*38,y-14,29,29,col if h else '#E4E9EC',4,GRID,1)
            if h:c.path(f'M{834+j*38} {y} l5 6 l10 -12','none',WHITE,2)
        c.t(1227,y+9,f'{r.passed}/8',27,col,660,'end',True)
    c.t(43,562,'全分减共享的配对差',20,SUB,530)
    c.t(268,562,'−0.215 nat  [−0.377, −0.073]',21,TEAL,630)
    c.t(661,562,'−0.31 个百分点  [−5.16, +4.53]',21,INK,620)
    c.save('matched')

def protect():
    t=group(csv('qa3-public-limit'),tag='tail_only')
    c=Chart('E06    /    事后敏感性','允许几道复制题退步，会改变分支选择？','两种方案给出的每道问答预测相同。改让复制题也走长尾分支，均值仍改善，但少数题的首词元损失升高。','横轴为一次检查最多允许多少道复制题退步超过 0.1 nat。共 66 题。均值、问答质量、连续三次合格的条件全部固定。')
    x=lambda a:119+73*a;y=lambda n:495-39.5*n
    for n in range(0,9,2):
        c.line(x(0),y(n),x(9),y(n));c.t(96,y(n)+6,str(n),18,SUB,500,'end',True)
    c.t(60,151,'合格流数  /  共 8 条',18,SUB,500)
    c.label(355,148,TEAL,'复制走公共分支','o');c.label(592,148,AMBER,'全部走长尾分支','s')
    pts=t.query('allowed<=9').sort_values('allowed');v=group(csv('qa3-public-limit'),tag='all').sort_values('allowed').head(10)
    c.line(x(3),169,x(3),501,RED,1.8,'6 5')
    for a,col,sym in [(v,TEAL,'o'),(pts,AMBER,'s')]:
        c.poly(x(a.allowed.values),y(a.passed.values),col,3)
        for z in a.itertuples():
            c.marker(x(z.allowed),y(z.passed),col,'O' if col==TEAL else sym,9 if col==TEAL else 5.5)
            if col==AMBER:c.t(x(z.allowed),530,str(z.allowed),19,RED if z.allowed==3 else SUB,640,'middle',True)
    c.t(x(3),560,'原规则 5%',18,RED,620,'middle')
    c.line(825,167,825,559)
    c.t(866,201,'全部走长尾分支',22,INK,650)
    r=group(csv('qa3-continuation'),tag='tail_only').iloc[0]
    c.t(866,247,'复制题平均损失下降',19,SUB)
    c.t(866,297,f'{r.copy_start:.3f}  →  {r.copy_end:.3f}  nat',31,INK,680)
    for k,(n,ys) in enumerate([(3,394),(8,501)]):
        c.t(866,ys-27,f'最多允许 {n} 道明显退步',20,SUB,520)
        c.t(867,ys+17,f'{int(one(t,"allowed",n).passed)}/8 通过',29,RED if k==0 else TEAL,680)
    c.save('protect')


def ramp():
    u=csv('roster-ramp-trials')
    t=csv('roster-ramp-summary')
    v=csv('roster-ramp-paired')
    c=Chart('E07    /    新八条流','共享模型先小步再大步，分 QK 的优势缩到 1.11 倍','同一批次，公共更新与 V 固定。第 101 步只调整长尾 QK。每点是一条流，竖线为八条流的中位数。','主判据是 24 簇全过并持续 100 步，且公共全程不越界。共享固定乘 20 的 8 条流均越界，不能算时间比。')
    c.t(40,156,'长尾 QK 相对基准',19,SUB,530)
    c.t(582,156,'确认时需要多少步？',19,SUB,530,'middle')
    c.t(1003,156,'中位步数',19,SUB,530,'end')
    c.t(1238,156,'相对分 QK 的步数比',19,SUB,530,'end')
    x=lambda a:329+(a-300)*1.052
    for n in range(300,801,100):
        c.line(x(n),180,x(n),459)
        c.t(x(n),494,str(n),17,SUB,500,'middle',True)
    for i,(tag,tx,col) in enumerate([('shared10','共享，固定 10 倍',NAVY),('ramp','共享，10 倍再到 20 倍',AMBER),('split20','分 QK，固定 20 倍',TEAL)]):
        yy=224+96*i
        row=one(t,'tag',tag)
        tmp=u[u.tag==tag].sort_values('seed');assert row.passed==8 and len(tmp)==8
        c.t(44,yy+8,tx,22,col,640)
        for j,val in enumerate(tmp.confirm.values):
            c.marker(x(val),yy+(j-3.5)*6.5,col,'o',5.4)
        c.line(x(row.confirm),yy-33,x(row.confirm),yy+33,col,2.2)
        c.t(1004,yy+9,f'{row.confirm:g}',26,col,670,'end',True)
        ratio=group(v,base=tag,alternative='split20').confirm_ratio.iloc[0] if i<2 else 1.
        c.t(1215,yy+10,f'{ratio:.2f}×',29,col,690,'end',True)
    c.t(44,558,'三个条件都通过 8/8。比值先逐对相除再取中位数。先小后大对分 QK 的八个比值在 1.03 至 1.24 之间。',20,INK,550)
    c.save('ramp')

def relations():
    u=csv('qa3-relation-gain')
    c=Chart('E06    /    分组读数','全分的损失改善集中在体裁和编剧，作者题反向','固定步长 0.0016。第 160 步，完整候选成功率要求交换人名或答案后仍随证据作答。每组各 20 条事实。','每行比较同一关系的共享和全分，均为 8 条流的均值。中间数为共享减全分的损失，正数表示全分改善。')
    c.label(208,153,NAVY,'共享','s');c.label(357,153,TEAL,'分 QKV','o')
    c.t(653,153,'首词元损失  /  nat',19,SUB,550,'end')
    c.t(846,153,'损失改善',19,SUB,550,'end')
    c.t(1234,153,'严格整答率   共享  →  全分',19,SUB,550,'end')
    x=lambda a:212+267*a
    for n in range(5):
        c.line(x(n*.4),186,x(n*.4),505)
        c.t(x(n*.4),545,f'{n*.4:.1f}',18,SUB,490,'middle',True)
    for i,(name,txt) in enumerate([('author','作者'),('director','导演'),('genre','体裁'),('screenwriter','编剧')]):
        v=one(u,'relation',name);y=223+i*82
        col=TEAL if v.absolute>=0 else RED
        c.t(50,y+7,txt,23,INK,620)
        c.line(x(v.shared),y-3,x(v.full),y+3,GREY,3)
        c.marker(x(v.shared),y-3,NAVY,'s',8);c.marker(x(v.full),y+3,TEAL,'o',7)
        c.t(845,y+8,f'{v.absolute:+.3f}',24,col,650,'end',True)
        c.t(1034,y+8,pct(v.strict_shared,1),23,NAVY,620,'end',True)
        c.t(1081,y+7,'→',22,SUB,600,'middle')
        c.t(1234,y+8,pct(v.strict_full,1),23,TEAL,620,'end',True)
    c.save('relations')

def keep():
    ref=group(csv('retention-theory'),condition='paper',block='Q').sort_values('t')
    c=Chart('V5    /    恢复公式','刚写入时全部有效，公共训练会逐步抵消一部分','理论例子。65% 的写入会被公共更新触及。每步收回公共部分余量的约 2.01%。其余 35% 在这个模型里不动。','横轴是随后只做公共更新的次数。纵轴是写入在原方向上的保留率。近似前提为小更新、固定曲率、同一步长。')
    x=lambda a:99+a*2.21;y=lambda a:503-a*310
    for n in [0,.25,.5,.75,1]:
        c.line(99,y(n),689,y(n));c.t(82,y(n)+6,pct(n,0),17,SUB,500,'end',True)
    for v in [0,64,128,192,256]:c.t(x(v),539,str(v),18,SUB,550,'middle',True)
    k=ref.iloc[0];eta=k.etaV5;C=k.C;z=k.k
    steps=np.arange(264);vals=1-z+z*(1-eta*C)**steps
    c.line(99,y(.35),688,y(.35),AMBER,1.6,'4 4')
    c.t(666,y(.35)+33,'长期极限 35%',18,AMBER,600,'end')
    c.poly(x(steps),y(vals),TEAL,4)
    for v in [0,16,64,128,256]:
        val=one(ref,'t',v).r_keep
        assert abs(val-vals[v])<1e-5
        c.marker(x(v),y(val),TEAL,'o',7)
        if v in (16,64,128):c.t(x(v)+15,y(val)-12,pct(val,2),20,TEAL,670,num=True)
    c.line(728,144,728,560)
    c.t(764,183,'第 k 步后还剩多少？',22,INK,650)
    c.t(766,248,'r(k) = 1 − κ + κ (1 − η C)ᵏ',30,NAVY,670)
    c.buf[-1]=c.buf[-1].replace('ᵏ','<tspan dy="-12" font-size="20">k</tspan>')
    c.t(766,298,'η 是公共步长。C 是公共损失曲率。',20,SUB)
    c.t(766,370,'当 κ = 0.65，η = 2.5413，C = 0.00792',20,INK,520)
    c.t(766,429,'r(64) ≈ 0.35 + 0.65 × 0.2737',23,INK,580)
    c.t(765,509,'保留 52.69%',36,TEAL,680)
    c.save('keep')


def large():
    s=group(csv('overlap'),relation='all',objective='nll',rank='8',model='qwen8')
    d=group(csv('after64'),model='qwen8',block='QKV',target='all',eta=.0002,opt='SGD',source='qa')
    c=Chart('E05  +  E06    /    8B','换一层，联合重叠和最突出的参数块都会变','Qwen3-8B Base。两层看同一批题，各取前八个参考方向。每列都在对应的参数块上独立拟合。','下方是另一次写入后跟 64 步热门问答更新的损失优势保留率。8B 每层一个流，只作方向复核。层号从 0 开始。')
    for x,tx in [(48,'层'),(153,'参考任务与汇总方法'),(619,'Q'),(787,'K'),(955,'V'),(1135,'联合 QKV')]:
        c.t(x,151,tx,20,SUB,560,'middle' if x>500 else 'start')
    for j,layer in enumerate([24,28]):
        yy=196+166*j
        c.t(47,yy+61,f'L{layer}',23,INK,660)
        c.line(39,yy-24,1238,yy-24)
        for k,(txt,ref,mode) in enumerate([('热门问答，按关系平均','qa','mean_grad'),('热门问答，逐题','qa','event'),('同页复制，逐题','copy','event')]):
            y=yy+k*49
            c.t(153,y+12,txt,20,INK,550)
            for l,b in enumerate(['Q','K','V','QKV']):
                xx=[619,787,955,1135][l]
                u=group(s,layer=layer,ref=ref,mode=mode,block=b)
                assert len(u)==1
                z=u.kappa.iloc[0];col=TEAL if l==3 else NAVY
                c.rect(xx-76,y-18,152,41,SKY if l<3 else AQUA,4)
                c.rect(xx-76,y+19,152*z/.65,4,col,1)
                c.t(xx,y+10,pct(z,2),21,col,680,'middle',True)
    c.line(39,504,1239,504)
    v=[one(d,'layer',l).keep_nll for l in (24,28)]
    c.t(47,553,'热门问答 64 步后，额外写入的损失优势还剩',21,INK,570)
    c.t(691,554,'L24   '+pct(v[0],1),25,TEAL,660)
    c.t(979,554,'L28   '+pct(v[1],1),25,TEAL,660)
    c.save('large')

def relative():
    u=group(csv('v1'),ref='rounded')
    c=Chart('V1    /    精度对照','把上次的误差从 1% 改到 10%，旧倍率变了多少？','单位目标能量下，旧损失是相对均方误差的一半。25.85 倍对应 2% 的相对均方误差。','V1 递推用 A = −0.01594、κ = 0.65。相对均方误差 1% 与超额交叉熵 0.01 nat 不同，不能互换。')
    items=[(45,'相对均方误差'),(463,'半均方误差上限'),(719,'共享所需步数'),(969,'分离所需步数'),(1217,'起点步数比')]
    for x,txt in items:c.t(x,170,txt,20,SUB,570,'start' if x==45 else 'end')
    c.line(40,195,1240,195)
    for j,r in enumerate(u.itertuples()):
        yy=247+j*76;col=TEAL if j==1 else INK
        if j==1:c.rect(28,yy-42,1223,66,AQUA,6)
        for (xx,txt),z in zip(items,[f'{r.rel_MSE_percent:g}%',fmt(r.half_risk,3),f'{r.shared:,}',f'{r.split:,}',fmt(r.speed,2)+'×']):
            c.t(xx,yy,z,26,col,650 if j==1 or xx==1217 else 530,'start' if xx==45 else 'end',True)
    c.t(45,551,'共享和分离两边都更早达标。两边步数降幅接近，倍率只从 25.87 变到 25.66。',21,SUB,560)
    c.save('relative')


def trying():
    d=group(csv('trying'),tag='all',stage=160)
    orig=group(d,mode='orig');swap=group(d,mode='swap')
    assert (orig.full_gap>0).all() and (swap.full_gap>0).sum()==3
    u=group(csv('choice-by-band'),tag='all_four',band=0).iloc[0]
    assert u.strict==1657 and u.n==1830
    c=Chart('E06    /    第 269–270 行','原题几乎确定，证据改了却还选原来的作者','Qwen3-0.6B Base 第 19 层，全分后第 160 步。问题固定为 “Who is the author of Trying?”。仅交换两部作品的作者。','例子为事后选取。原题损失低于 0.1 的 1,830 次观测中，有 173 次没跟着换答案。来自 63 条事实、四条件和八条流。')
    c.t(48,160,'文段中的作者',21,SUB,580)
    c.t(679,160,'应选',21,SUB,580,'middle')
    c.t(979,160,'两个顺序都选对的训练流',20,SUB,580,'middle')
    c.line(43,182,1237,182)
    for j,(v,name) in enumerate([(orig,'原文'),(swap,'交换后')]):
        y=269+j*166
        c.t(44,y+7,name,20,INK,640)
        c.rect(138,y-55,391,110,'#F3F6F5',8)
        for i,title in enumerate(['Trying','And So to Murder']):
            who=['Joanna Glass','John Dickson Carr'][j^i]
            col=TEAL if i==0 else SUB
            c.t(155,y-14+46*i,title,19,col,630, num=True)
            c.t(512,y-14+46*i,who,19,col,630,'end',True)
        c.t(679,y+6,['Joanna Glass','John Dickson Carr'][j],21,TEAL,660,'middle',True)
        good=v.groupby('seed').full_gap.min().gt(0)
        for k,b in enumerate(good):
            xx=840+37*k
            c.rect(xx,y-16,30,31,TEAL if b else SAND,3,TEAL if b else AMBER,1)
            if b:c.path(f'M{xx+6} {y}l6 6l12 -13','none',WHITE,2)
            else:
                for m in [-1,1]:c.line(xx+8,y+7*m,xx+22,y-7*m,AMBER,2)
        c.t(1234,y+9,f'{good.sum()}/8',27,TEAL if not j else AMBER,680,'end',True)
    c.t(47,554,f'原题首词元平均损失只有 {orig.jo_first.mean():.3f} nat。交换后，把两个顺序分开计，只在 16 次中选对 3 次。',21,INK,600)
    c.save('trying')

def guarantee():
    u=csv('choice-bounds')
    c=Chart('V5    /    从损失到行为','V5 在 0.020 已能选对，继续收紧约束的是概率','90 簇中最难保证选对的是第 45 簇。真实回答跟随证据的概率为 64.57%。图中给出模型预测该概率的保守下界。','只适用于两种内容情形各占一半的 V5。实际回答仍按标签概率随机。自然文本上的平均首词元损失没有这条保证。')
    c.t(51,163,'每簇上限',19,SUB,550)
    c.t(328,163,'预测跟随证据的概率至少为',19,SUB,540)
    x=lambda a:323+2500*(a-.5)
    c.line(820,143,820,556)
    for j,v in enumerate([.020,.010,.006,.005]):
        r=one(u,'eps',v);y=234+j*77;xx=x(r.p_lower)
        c.t(51,y+7,f'{v:.3f} nat',22,INK,620)
        c.line(x(.48),y,x(.66),y,GRID,2)
        c.line(x(.5),y,xx,y,TEAL,9)
        c.marker(xx,y,TEAL,'o',7)
        c.t(xx+16,y+7,pct(r.p_lower,2),21,TEAL,640,num=True)
    for z,txt,col in [(.5,'二选一分界 50%',AMBER),(.6456563,'目标 64.57%',NAVY)]:
        c.line(x(z),191,x(z),488,col,1.8,'5 4');c.t(x(z),530,txt,18,col,570,'middle')
    c.t(865,206,'边界怎么来？',23,INK,630)
    c.t(865,266,'只要一种情况选错或打平，',20,SUB)
    c.t(865,301,'它在总损失中至少贡献',20,SUB)
    c.t(865,369,'0.02153 nat',37,AMBER,680,num=True)
    c.t(865,442,'低于这个值，两种情形下',20,SUB)
    c.t(865,477,'模型都更偏好证据对应的词。',20,SUB)
    c.save('guarantee')



def onefactor():
    s=group(csv('v5-kappa-contrast'),eps=.01,measure='start')
    c=Chart('E08    /    单项对照','只消除公共重叠，能省多少步？','不改统一步长、不分组、保留原有位置分差。每行只把共享端的公共重叠变为零，按 32 对 V5 轨迹计算。','每簇 0.010 nat，公共上限 0.001，连续 100 步合格。按每对窗口起点步数相除，再取中位数。范围为最小和最大比值。')
    c.t(46,163,'代入的共享端系数',20,SUB,620)
    c.t(575,163,'只消除重叠',20,SUB,620,'middle')
    c.t(927,163,'配对范围',20,SUB,620,'middle')
    c.t(1238,163,'加入全部分离条件',20,SUB,620,'end')
    c.line(41,182,1239,182)
    cases=[('D','文档假设 65%'),('mean_joint','旧口径 64.77%'),('D_event','逐题热门 18.23%'),('copy_joint','逐题复制 4.39%'),('D_proxy','候选分差，按块代入')]
    for i,(a,txt) in enumerate(cases):
        z=group(s,baseline=a,treatment='isolate').iloc[0]
        u=group(s,baseline=a,treatment='M').iloc[0]
        assert z.both==32 and u.both==32
        yy=229+i*69
        col=TEAL if i>=3 else NAVY
        if i==3:c.rect(31,yy-32,1218,62,AQUA,5)
        c.t(47,yy+8,txt,21,INK,550)
        c.rect(356,yy-10,338*z.ratio/3,20,col,2)
        c.t(785,yy+9,f'{z.ratio:.3f}×',24,col,680,'end',True)
        c.t(926,yy+7,f'{z.minimum:.3f} – {z.maximum:.3f}',19,SUB,510,'middle',True)
        c.t(1222,yy+9,f'{u.ratio:.2f}×',24,INK,600,'end',True)
    c.line(356+338/3,187,356+338/3,538,AMBER,1.9,'4 3')
    c.t(356+338/3,566,'1 倍',17,AMBER,600,'middle')
    c.save('only-kappa')



def feedback():
    u=csv('v5-feedback-states')
    c=Chart('E08    /    机制追问','只改 V，为什么连选位置也变慢了？','第 84 簇，取消抽样的简化推导。只令 V 的公共重叠为零。到原方案刚好过线时，交叉替换两条轨迹的读数。','每条横条表示超过 0.010 nat 的部分。前两列给出取哪条轨迹的参数。状态替换只解释同一时刻的差额。')
    u=u[np.isclose(u.step,23782.0985365596,atol=.0005)]
    assert len(u)==4
    c.t(52,161,'位置 QK 来自',19,SUB,600);c.t(267,161,'内容 V 来自',19,SUB,600)
    c.t(512,161,'超出门槛多少',19,SUB,600);c.t(1225,161,'实际损失',19,SUB,600,'end')
    c.line(40,181,1238,181)
    k=['D_proxy','proxy_noV']
    title=['原方案','只改 V 的方案']
    for j,(a,b) in enumerate([(0,0),(0,1),(1,0),(1,1)]):
        t=group(u,QK=k[a],V=k[b]).iloc[0];y=232+j*77
        if j==2:c.rect(33,y-36,1211,68,AQUA,5)
        col=TEAL if a else NAVY
        for x,h in [(53,a),(268,b)]:c.t(x,y+7,title[h],20,TEAL if h else NAVY,620)
        w=max(0,t.risk-.01)*1750000
        c.rect(513,y-11,w,22,col,2)
        c.t(526+w,y+7,f'+{max(0,t.risk-.01):.6f}',18,col,600,num=True)
        c.t(1225,y+8,fmt(t.risk,6),23,col,650,'end',True)
    c.line(513,198,513,499,INK,1.3)
    c.t(44,555,'V 更快减小，前期推动 QK 的信号也变弱。保留原 V、只换 QK，就能重现大部分差额。',21,INK,540)
    c.save('feedback')


if __name__=='__main__':
    for draw in (overlap,example,replay,influence,gate,late,compare,roster,badge,curvature,pooling,
                 faq,dclm,qagates,fixed,dose,signals,decomposition,badge_long,matched,protect,
                 ramp,relations,keep,large,relative,trying,guarantee,onefactor,feedback):
        draw()

