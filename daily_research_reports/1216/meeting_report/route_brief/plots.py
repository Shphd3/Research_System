"""Rebuild the three figures from the dated measurements. No training or model replay."""
from pathlib import Path
from collections import Counter
from html import escape
import csv, json, statistics as st
d=Path(__file__).resolve().parent
def read(p):
    with (d/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def one(rows, **keys):
    z=[r for r in rows if all(str(v)==r[k] for k,v in keys.items())]
    assert len(z)==1,(len(z),keys)
    return z[0]
ink='#142d42';blue='#105789';grey='#617d8f';amber='#ad5018';grid='#d3dfe7';light='#eaf3f9';pale='#fdf1e5'
W=1080
def init(H,title,desc):
    global data
    data=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img"><title>{escape(title)}</title><desc>{escape(desc)}</desc><rect width="{W}" height="{H}" fill="white"/><g font-family="Noto Sans CJK SC, Microsoft YaHei, PingFang SC, sans-serif" fill="{ink}">']
def t(x,y,s,size=21,color=ink,weight=400,align='start'):
    data.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{align}">{escape(str(s))}</text>')
def line(x,y,a,b,c=grid,sw=1,more=''):
    data.append(f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="{c}" stroke-width="{sw}" {more}/>')
def rect(x,y,w,h,c,r=2):
    if w>0:data.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" rx="{min(w/2,r)}" fill="{c}"/>')
def finish(key):
    (d/(key+'.svg')).write_text('\n'.join(data+['</g></svg>']))
def axis(x,w,y0,y1,ticks):
    for i,z in enumerate(ticks):
        q=x+w*i/(len(ticks)-1)
        line(q,y0,q,y1)
        t(q,y1+25,z,18,grey,400,'middle')
def center(x,y,s,size=20,color=ink,weight=400):t(x,y,s,size,color,weight,'middle')
ops=read('../loop_evidence/focus_operations.csv')
ex=read('../loop_evidence/focus_exposure.csv')
case=json.loads((d/'../loop_evidence/focus_case.json').read_text())
assert (case['world'],case['table'],case['gold'])==(82201,22,'pink')
assert sorted(set(int(r['pair_questions']) for r in ex))==[256,5376]
assert all(int(r['pair_questions'])==256 for r in ex if r['world']=='82201' and r['store'] in ('Elm','Birch') and r['item'] in ('lamp','ring'))
assert [case['ops']['1_'+key+'_delta']['word'] for key in ('branch','item','joint')]==['white','red','blue']
init(390,'两项一起改，能否答出新店新商品的码？','自训小模型 E13 Rec。只按双改目标计分。左侧四格来自同一张表。')
t(12,31,'一张留出表',24,ink,700);t(12,69,'甲店的戒指  →  乙店的灯',22,blue,700)
for x,v in [(155,'戒指'),(279,'灯')]:center(x,114,v,21,grey)
for j,(s,v1,v2) in enumerate([('甲店','pink','red'),('乙店','white','blue')]):
    y=131+j*66;t(13,y+36,s,21)
    for k,v in enumerate((v1,v2)):
        x=96+124*k
        rect(x,y,118,59,(blue if j==k==1 else '#dfeaf1' if j==k else '#f1f5f7'),5)
        center(x+59,y+38,v,24,('white' if j==k==1 else ink),700)
t(12,297,'原问题答 pink。四种改法',19,grey)
t(12,325,'都只按是否答出 blue 计分。',19,grey)
line(370,13,370,336,grid,1.3)
t(395,31,'第一轮后改末词',21,ink,700);t(592,31,'新店新商品命中率（%）',21,ink,700)
axis(595,338,55,282,[0,25,50,75,100])
ranges=[];scores=[]
for j,(field,tag,label) in enumerate([('joint','random','等幅随机'),('branch','delta','只换店'),('item','delta','只换商品'),('joint','delta','同时换两项')]):
    sel=[r for r in ops if r['field']==field and r['tag']==tag and r['after']=='1']
    assert len({r['world'] for r in sel})==12 and len(sel)==12
    h=sum(int(r['fourth_cell']) for r in sel); n=sum(int(r['trials']) for r in sel)
    assert (h,n)==[(640,196608),(526,12288),(10,12288),(11763,12288)][j]
    s=h*100/n;scores.append(s);ranges.append([int(r['fourth_cell'])/int(r['trials'])*100 for r in sel])
    y=84+j*55;c=blue if j==3 else grey
    t(396,y+7,label,22,c,700 if j==3 else 400)
    rect(595,y-12,s*3.38,24,c,1)
    t(1060,y+8,f'{s:.2f}%',23,c,700,'end')
assert all(row[3]>max(row[:3]) for row in zip(*ranges))
t(396,339,'12 组独立训练中，每组都是双改命中率最高。',19,blue,600)
line(12,352,1068,352)
t(12,380,'E13 · Rec 补充实验　每组 1,024 问，共 12,288 问。每题随机 16 次。左图取自第 1 组第 22 号表。',18,grey)
finish('01-combine')
ps=read('../ouro_retention/paths.csv'); pairs=read('../ouro_retention/paths_paired.csv')
items=read('../ouro_retention/repeat_items.csv')
def r6(p):return one(ps,panel='repeat',path=p,exit=4)
def sw(p,i):return one(items,row=i,path=p)
def strict_change(i):
    o,n,b=(sw(p,i) for p in ('OMM','NMM','NOO'))
    return o['exit4']==o['old'] and n['exit4']==n['new'] and b['exit4']==b['old']
assert sum(map(strict_change,range(128)))==32
cmp=one(pairs,panel='repeat',lhs='NMM',rhs='OMM',metric='new')
assert (float(cmp['diff']),int(cmp['n_gt']),int(cmp['n_lt']))==(.25,32,0)
assert float(one(read('../ouro_transfer/positions_rates.csv'),panel='main',step=24,arm='shop',metric='joint')['diff'])*256==208
init(392,'后两轮看不见店名，第二轮的换店还有影响吗？','冻结 Ouro-1.4B。第 2、3、4 轮只控制问题中店名位置的键和值。新码指新店同一商品的码。')
t(12,31,'提问里的店名信息',22,ink,700)
t(446,31,'第四轮答出新店取货码的题数（共 128 问）',22,ink,700)
for j in range(3):center(74+j*129,70,f'第 {j+2} 轮',19,grey)
axis(449,488,83,298,[0,32,64,96,128])
for j,p in enumerate(['OMM','NMM','NOO','OON']):
    n=int(r6(p)['new']); assert n==[44,76,0,126][j]
    c=[grey,blue,amber,blue][j];y=110+j*54
    for k,m in enumerate(p):
        cx=74+k*129
        rect(cx-57,y-19,114,39,{'O':pale,'N':light,'M':'#eff2f4'}[m],5)
        center(cx,y+7,{'O':'旧店','N':'新店','M':'遮住'}[m],21,{'O':amber,'N':blue,'M':grey}[m],600)
    rect(449,y-12,n*488/128,24,c)
    t(1053,y+9,f'{n} 题',24,c,700,'end')
t(13,324,'前两行只改变第二轮。',19,blue,700)
line(12,344,1068,344)
t(12,376,f'Ouro-1.4B · 32 张表，每表 4 问。前两行相差 25.0 个百分点，按表配对重抽 95% 区间为 {100*float(cmp["lo"]):.1f} 到 {100*float(cmp["hi"]):.1f} 点。',18,grey)
finish('02-retain')
curves=read('../../ouro_rank/curves.csv')
ranks=read('../../ouro_rank/rows.csv')
init(381,'把 Q、K 或 V 都截到秩 1024，会损失多少预测能力？','Ouro-1.4B，DCLM 两批独立短文，第四轮的 24 层联合截断。条长表示最终交叉熵增量。')
t(12,30,'第四轮 · 保留秩 1024',21,ink,700)
t(295,30,'相对原模型的平均交叉熵增量（nat / 词元）',21,ink,700)
axis(296,625,65,287,['0','0.02','0.04','0.06','0.08'])
x=296+625/8
line(x,55,x,287,amber,2.5,'stroke-dasharray="6,5"')
t(x+10,64,'容许增量 0.010',18,amber,600)
for j,block in enumerate(['Q','K','V']):
    y=110+j*72;t(12,y+4,block+'　'+['提问','匹配','传递内容'][j],22,ink,700)
    for k,panel in enumerate('AB'):
        r=one(curves,panel=panel,layer=0,loop=4,block=block,rank=1024)
        rank=one(ranks,panel=panel,layer=0,loop=4,block=block,tolerance=0.01)['stable']
        assert int(rank)==[[1024,768],[1024,1024],[1536,1536]][j][k]
        val=float(r['delta']);h=y-13+26*k;c=[blue,grey][k]
        t(267,h+6,'样本 '+panel,18,c,500,'end')
        rect(296,h-8,625*val/.08,16,c,1)
        t(1060,h+7,f'{val:.4f}',21,c,600,'end')
line(12,330,1068,330)
t(12,362,'Ouro-1.4B · DCLM　A、B 各 16 篇，每篇 128 个预测位置。每次仅对该轮 24 层同一种权重做截断。',18,grey)
finish('03-rank')
