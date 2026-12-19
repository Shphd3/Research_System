"""Figures with data from the per-world audit. No model inference."""
from pathlib import Path
import csv, json
from html import escape
root=Path(__file__).resolve().parent
d=json.loads((root/'results.json').read_text())
ink='#132E45';muted='#455F74';blue='#125A8F';amber='#A1441E';grey='#728799';pale='#DFE9F1';teal='#146862'
def begin(title,desc,h):
    svg.clear()
    svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="880" height="{h}" viewBox="0 0 880 {h}" role="img" aria-label="{title}"><title>{title}</title><desc>{desc}</desc><rect width="880" height="{h}" fill="white"/><g font-family="Noto Sans CJK SC,PingFang SC,Microsoft YaHei,sans-serif">')
def t(x,y,s,sz=17,c=ink,b=400,a='start'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{b}" fill="{c}" text-anchor="{a}">{escape(str(s))}</text>')
def rect(x,y,w,h,c):
    svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h}" rx="1" fill="{c}"/>')
def finish(f):
    svg.append('</g></svg>');(root/f).write_text('\n'.join(svg))
svg=[]
begin('首轮只读店名和商品，常规题和低频题各提高多少？','E15 末步 12 个世界等权，原问题与只换一个条件的问题都答对才计分。短柱为每个世界的结果。',260)
t(7,24,'题目与训练条件',17,ink,700);t(207,24,'两问都对的比例（%）',17,ink,700);t(626,24,'各世界的结果（%）',17,ink,700)
for q in range(0,101,25):
    x=211+q*3.05;rect(x,36,1,164,pale);t(x,218,q,14,muted,400,'middle')
read=list(csv.DictReader((root/'paired-read.csv').open()))
for j,(f,l) in enumerate([('regular_J','常规 · 普通训练'),('regular_Rec','常规 · 限定两词'),('rare_J','低频 · 普通训练'),('rare_Rec','低频 · 限定两词')]):
    x=d['read'][f]['mean'];y=56+39*j+9*(j//2);c=grey if j%2==0 else blue
    t(8,y+6,l);rect(211,y-10,x*3.05,20,c);t(604,y+6,f'{x:.2f}%',18,ink if j%2==0 else c,600,'end')
    for i,r in enumerate(read):
        v=float(r[f])*.25
        rect(631+i*20,y-12,14,25,pale);rect(631+i*20,y+13-v,14,v,c)
for i in range(12):t(638+i*20,218,i+1,14,muted,400,'middle')
t(7,249,'E15 每个世界按两种切换等权。每种切换约 6,144 对常规题、4,096 对低频题。',15,muted)
t(866,249,'柱高 0–100%',15,muted,400,'end')
finish('10-read.svg')
begin('同容量改分组，是否能更早达标并保住旧题？','E09，左为随机组等待轮数减同职业分开组等待轮数。右为同职业分开减随机的常规物品损失差，单位 nat。',268)
t(8,23,'每个世界少等几轮？',17,ink,700);t(450,23,'旧题损失增加多少？（nat）',17,ink,700)
t(8,48,'两版均为 12/12 个世界提前',15,muted);t(450,48,'交换规则时，第 9 个世界增加约 0.233',15,amber)
rs=list(csv.DictReader((root/'paired-write.csv').open()))
for x0,lo,hi,lines in [(56,0,22,[0,5,10,15,20]),(514,-.02,.25,[0,.05,.10,.15,.20,.25])]:
    fy=lambda v:192-124*(v-lo)/(hi-lo)
    for y in lines:
        yy=fy(y);rect(x0,yy,350,1,grey if y==0 else pale)
        t(x0-8,yy+5,str(y),14,muted,400,'end')
    if x0>100:
        yy=fy(.01)
        svg.append(f'<path d="M{x0} {yy}h350" stroke="{amber}" stroke-dasharray="5,3" stroke-width="1.5"/>')
        t(519,yy-10,'平均增量上限 0.010',14,amber)
    for j,r in enumerate(('Native','Rotated')):
        idx={(z['world'],z['arm']):z for z in rs if z['rule']==r}
        for n,w in enumerate(sorted(set(k[0] for k in idx))):
            left=idx[w,'Rand'];right=idx[w,'Col']
            value=float(left['wait'])-float(right['wait']) if x0<100 else float(right['old_ce'])-float(left['old_ce'])
            x=x0+14+n*29+(2*j-1)*5
            c=blue if j==0 else amber
            if x0<100:rect(x-4,fy(value),8,fy(0)-fy(value),c)
            elif j==0:svg.append(f'<circle cx="{x}" cy="{fy(value)}" r="3.4" fill="{c}"/>')
            else:rect(x-3,fy(value)-3,6,6,c)
            if not j:t(x+5,213,n+1,14,muted,400,'middle')
    t(x0+171,233,'世界编号',14,muted,400,'middle')
t(8,259,'E09　蓝色左柱与圆点为原规则，橙色右柱与方点为交换规则。每个世界 42 条例外，三套分组先取均值。',15,muted)
finish('11-write.svg')
begin('冻结模型，取消本次回答的输出修正','E09 留出问法的首选物品正确率。每个世界三套分组先平均。蓝色为正常，橙色为关闭。',268)
rr=list(csv.DictReader((root/'branch-check.csv').open()))
t(8,24,'原规则 · 第 32 轮',18,ink,700)
t(253,24,'物品答对率（%）',17,ink,700)
t(659,24,'正常',17,blue,700,'end');t(752,24,'关闭',17,amber,700,'end');t(866,24,'下降（点）',16,ink,600,'end')
for q in range(0,101,25):
    x=257+q*3.05;rect(x,39,1,161,pale);t(x,217,q,14,muted,400,'middle')
for i,(arm,kind,lab) in enumerate([('Col','old','定向分组 · 常规题'),('Col','rare','定向分组 · 例外题'),('Rand','old','随机分组 · 常规题'),('Rand','rare','随机分组 · 例外题')]):
    z=next(q for q in rr if q['rule']=='Native' and q['epoch']=='32' and q['arm']==arm)
    v,u=[float(z[kind+'_'+j+'_pct']) for j in ('on','off')]
    y=56+39*i+9*(i//2)
    t(8,y+6,lab,17,ink,600 if kind=='rare' else 400)
    rect(257,y-10,v*3.05,9,blue);rect(257,y+1,u*3.05,9,amber)
    for xj,zj,c in [(659,v,blue),(752,u,amber),(860,v-u,ink)]:
        t(xj,y+6,f'{zj:.2f}',17,c,600,'end')
t(8,251,'每个世界 150 道常规题、42 道例外题。先平均三套分组，再平均 12 个世界。数值按未舍入读数相减。',15,muted)
finish('12-switch.svg')
