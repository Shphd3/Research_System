"""Write the two meeting figures from measured rates. No simulation or fit."""
from pathlib import Path
from html import escape
import csv,os,sys,json,shutil
from decimal import Decimal,ROUND_HALF_UP
import numpy as np
ROOT=Path(os.environ['COND_DIR'])
D=Path(sys.argv[1]);D.mkdir(exist_ok=True,parents=True)
for folder,tag in [('r1','endpoint'),('r2','positions'),('r4x','timing')]:
    for key in ('rates','paired'):
        shutil.copyfile(ROOT/folder/(key+'.csv'),D/f'{tag}_{key}.csv')
def rates(tag):
    return list(csv.DictReader((D/f'{tag}_rates.csv').open(encoding='utf-8-sig')))
def get(tag,panel,arm,metric,step=24):
    row,=[r for r in values[tag] if r['arm']==arm and r['panel']==panel and r['metric']==metric and int(r.get('step',24))==step]
    return tuple(float(row[q])*100 for q in ('diff','lo','hi'))
values={t:rates(t) for t in ('positions','timing')}
INK='#142f47';BLUE='#135887';OCHRE='#bd610e';GRN='#087569';MUTED='#52667b'
def pct(x):
    return str(Decimal(str(x)).quantize(Decimal('.1'),rounding=ROUND_HALF_UP))+'%'
def build(file,title,subtitle,labels,xlabel,groups,foot):
    width=1040; height=160+len(labels)*77+87
    g=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{title}"><rect width="100%" height="100%" fill="#fff"/><g font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif" font-size="20" fill="{INK}">']
    def txt(x,y,s,sz=19,c=INK,weight=400,align='start'):
        g.append(f'<text x="{x}" y="{y}" font-size="{sz}" fill="{c}" font-weight="{weight}" text-anchor="{align}">{escape(s)}</text>')
    def line(x,y,u,v,c='#d5e1eb',w=1):
        g.append(f'<path d="M{x} {y}L{u} {v}" fill="none" stroke="{c}" stroke-width="{w}"/>')
    txt(24,39,title,26,INK,700);txt(24,72,subtitle,18,MUTED)
    txt(24,113,xlabel,17,MUTED,600)
    for j,(label,col,_) in enumerate(groups):
        x=255+j*354
        g.append(f'<rect x="{x}" y="98" width="22" height="13" rx="3" fill="{col}"/>')
        txt(x+31,112,label,18,col,650)
    y0=157
    for ix in range(5):
        x=255+ix*159
        line(x,y0,x,y0+77*len(labels))
        txt(x,146,str(ix*25)+'%',16,MUTED,400,'middle')
    for i,lab in enumerate(labels):
        y=y0+i*77
        txt(24,y+44,lab,20,INK,600)
        for j,(gname,col,entries) in enumerate(groups):
            v,lo,hi=entries[i];cy=y+23+j*29
            x=255
            end=x+6.36*v
            g.append(f'<g><title>{gname} {lab} {v:.2f}% [{lo:.2f}, {hi:.2f}]</title>')
            if v>0:g.append(f'<rect x="{x}" y="{cy-9}" width="{end-x:.2f}" height="18" rx="2" fill="{col}"/>')
            else:g.append(f'<circle cx="{x}" cy="{cy}" r="3" fill="{col}"/>')
            a=x+6.36*lo;b=x+6.36*hi
            line(a,cy,b,cy,INK,2.2)
            for z in (a,b):line(z,cy-5,z,cy+5,INK,2)
            txt(1011,cy+6,pct(v),19,col,700,'end')
            g.append('</g>')
        line(24,y+77,1014,y+77,'#e7edf2')
    end=y0+77*len(labels)
    txt(24,end+31,foot,17,MUTED)
    txt(24,end+60,'误差线为按表配对重抽 2,000 次的 95% 区间，仅反映本组表格间的波动。',16,MUTED)
    g.append('</g></svg>')
    s=''.join(g);(D/file).write_text(s)
    return s
A=['shop','item','end','randboth','both']
fig1=build('01-transfer.svg','两项都要换，改哪些词位才能答出新码？','Ouro-1.4B　第一轮末干预。所有柱都只认新店、新商品对应的同一个目标。',['只换店名','只换商品','双改只加到末词','两词位等幅随机','分别改两个条件词'],'干预方式 / 新码命中率',
 [(lab,col,[get('positions',p,b,'diag') for b in A]) for p,lab,col in [('rare','历史中出现 1 次',BLUE),('common','历史中出现 21 次',GRN)]],
 '32 张表 × 4 问。每个频次 128 问，随机干预每问 4 次取平均。请求史中不含答案。')
B=['old','second','early','fourth','all']
fig2=build('02-timing.svg','第二轮看向新记录，最后就会答出新码吗？','Ouro-1.4B　只换问题中的店名。指定轮次提供新店名的 K、V，其他轮提供旧值。',['全程旧值','只在第二轮','仅第二、三轮','只在第四轮','第二至四轮'],'提供新值的轮次 / 比例',
 [(lab,col,[get('timing','repeat',b,k) for b in B]) for lab,col,k in [('第二轮新码位置排第一',OCHRE,'selected2'),('最后答出新码',BLUE,'new')]],
 '独立复核的 32 张表 × 4 问。排第一指四个码词中，跨 24 层与 16 个头的平均注意力最高。')
C=['K4','V4','fourth','noV4','all']
fig3=build('03-values.svg','到第四轮，店名位置的 K 和 V 分别起什么作用？','Ouro-1.4B　新旧值只在提问中的店名位置切换。第四轮包含全部 24 层。',['仅第四轮 K 新','仅第四轮 V 新','仅第四轮 KV 新','仅第四轮 V 旧','第二至四轮全新'],'干预方式 / 新码命中率',
 [(lab,col,[get('timing',p,b,'new') for b in C]) for p,lab,col in [('repeat','原句补全',BLUE),('wording','改成直接提问',GRN)]],
 '同一组 32 张表，每种问法各 128 问。第四行以外各轮都给新值的条件仅见最后两行。'.replace('第四行以外各轮都给新值的条件仅见最后两行。','第四行仅把第四轮的 V 恢复为旧店名的值。'))
