from pathlib import Path
import csv
D=Path(__file__).resolve().parent
R=Path('/data/250010109/MoE_Router/experiments/1217_unet_moe/analysis')
def read(p):return list(csv.DictReader((R/p).open()))
a={r['bucket']:r for r in read('a13p_mid/paired.csv')}
s=[r for r in read('n15/contrasts.csv') if r['bucket']=='hard' and r['measure']=='C']
v=[a[k] for k in ('tail_first','tail_seen')]
n=[int(r['n']) for r in v];gain=[-float(r['delta'])*i for r,i in zip(v,n)]
assert sum(n)==int(a['tail']['n']) and abs(sum(gain)/sum(n)+float(a['tail']['delta']))<1e-6
ink='#142d46';blue='#155DA1';amber='#A84E08';grey='#52667b';light='#e3ebf4'
g=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 754" style="font-family:Arial,Noto Sans CJK SC,Microsoft YaHei,sans-serif"><rect width="1200" height="754" fill="white"/>']
def txt(x,y,t,sz=24,col=ink,w=400,anchor='start'):
 g.append(f'<text x="{x}" y="{y}" fill="{col}" font-weight="{w}" font-size="{sz}" text-anchor="{anchor}">{t}</text>')
def bar(x,y,width,h,c):
 g.append(f'<rect x="{x}" y="{y}" width="{width}" height="{h}" fill="{c}"/>')
def dot(x,y,r,c):
 g.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
txt(30,46,'A    长尾损失的下降集中在哪里？',31,ink,700)
txt(30,87,'八层 A13p 与历史 A0  ·  各训练 5 亿词元  ·  236,751 个低频目标',23,grey)
for y,k,z in [(118,'目标数量占比',n),(196,'损失降幅占比',gain)]:
 txt(30,y+37,k,24,ink,700)
 x=233
 for i in range(2):
  f=z[i]/sum(z);w=936*f
  bar(x,y,w,56,[light,blue][i]);txt(x+w/2,y+37,['首见','重复'][i]+f'  {f:.1%}',24,[ink,'white'][i],700,'middle');x+=w
txt(30,301,'首见  167,779 个 × 0.117 nat',24,grey)
txt(643,301,'重复  68,972 个 × 1.190 nat',24,blue)
bar(30,331,1140,2,light)
txt(30,385,'B    最近的低频词是错的，模型还能选对吗？',31,ink,700)
txt(30,428,'三层 N15  ·  77,543 个困难位置  ·  在已出现的低频候选中，正确词的条件损失变化',23,grey)
x=lambda val: 365+1350*(val+.4)
for i in [-.4,-.3,-.2,-.1,0]:
 bar(x(i)-1,469,2,156,grey if i==0 else light);txt(x(i),658,('%.1f'%i if i else '0'),22,grey,400,'middle')
for j,r in enumerate(s):
 y=508+82*j;c=[blue,amber][j]
 val,lo,hi=[float(r[k]) for k in ('estimate','lo97_5','hi97_5')]
 txt(30,y+8,['全旋转 → 半数头旋转','纯深层 Q → 双来源 Q'][j],24,ink,700)
 bar(x(lo),y-2,x(hi)-x(lo),4,c)
 for z in [lo,hi]:bar(x(z)-2,y-11,4,22,c)
 dot(x(val),y,8,c)
 txt(1166,y+8,f'{val:+.5f}',26,c,700,'end')
txt(30,715,'向左代表改善。横线为配对 97.5% 区间。两行各固定另一项，不能相加。',23,grey)
g.append('</svg>')
fig=''.join(g)
(D/'evidence.svg').write_text(fig)

import json,math
def start(h):
 g.clear();g.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 {h}" style="font-family:Arial,Noto Sans CJK SC,Microsoft YaHei,sans-serif"><defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#536780"/></marker></defs><rect width="1200" height="{h}" fill="white"/>')
def end(key):
 g.append('</svg>');(D/(key+'.svg')).write_text(''.join(g))
def line(points,col=grey,w=3,arr=False):
 m='marker-end="url(#arrow)"' if arr else ''
 g.append(f'<path d="{points}" fill="none" stroke="{col}" stroke-width="{w}" {m}/>')
teal='#007970'
start(957)
txt(28,44,'八层逐层 MoE   /   每层的 Q、K、V 从哪里取？',32,ink,700)
txt(29,88,'E 为输入词嵌入，H1 到 H8 为各层输出。表内标出归一化与投影之前的来源。',23,grey)
for j in [0,1]:
 x=28+595*j
 txt(x,153,['A0    标准注意力','A13p    末层跨层读取'][j],30,[grey,blue][j],700)
 for dx,t in [(52,'层'),(163,'可见范围'),(289,'Q'),(403,'K'),(492,'V')]:
  txt(x+dx,204,t,23,grey,700,'middle')
 for i in range(8):
  y=222+57*i;src='H'+str(i) if i else 'E'
  bar(x,y,542,53,'#f2f6fa' if i%2==0 else '#f9fafc')
  for dx,t,col,ww in [(52,str(i+1),ink,69),(163,'前缀',grey,117),(289,src,ink,120),(403,src,ink,82),(492,src,ink,82)]:
   if j and i==0 and dx==163:t,col='最近 16',amber
   if j and i==7 and dx==289:t,col='H1 │ H7',amber
   if j and i==7 and dx==492:t,col='E',teal
   if col in (amber,teal):bar(x+dx-ww/2,y,ww,53,'#ffedcf' if col==amber else '#d4f4ed')
   txt(x+dx,y+35,t,23,col,700 if col in (teal,amber) else 400,'middle')
  if i<7:line(f'M{x+52} {y+41}v21',grey,1.7,True)
 if j:
  line(f'M{x+515} 248 H1181 V648 H{x+535}',teal,3,True)
  for yy in (248,648):dot(x+516,yy,4,teal)
 txt(x,722,['末层 16 个 Q 头全部应用 RoPE','末层 8 个 Q 头应用 RoPE，另 8 个不旋转'][j],22,[grey,blue][j],700)
bar(28,755,1141,2,light)
txt(28,801,'第 8 层',25,ink,700)
txt(168,801,'A13p 每个 Q 头从 H1、H7 各取 64 维，拼成 128 维。K 全部来自 H7。',23)
txt(28,853,'共同计算',24,ink,700)
txt(168,853,'每头一次 softmax → 加权读取 V → 输出投影与残差 → 8 选 2 MoE 与残差',23)
txt(28,907,'共同训练',24,ink,700)
txt(168,907,'同一初始权重与数据顺序，全参数更新。每层独立投影，跨层复用的是输入表示。',22,grey)
end('layers')
p=R.parent/'remote/a13p/results/train'
q=R.parents[1]/'20261031_dense_order_aligned_moe_baseline/runs/formal'
assert json.load(open(p/'data_identity.json'))['validation']==json.load(open(q/'data_identity.json'))['validation']
rows=[]
with open(q/'metrics.jsonl') as old:
 for i,l in enumerate(open(p/'metrics.jsonl')):
  if not l.endswith('\n') or i>=2250:break
  r=json.loads(l);o=json.loads(next(old))
  for k in ('tokens_seen','global_sample_mask_sha256','global_sample_id_sha256','optimizer_step'):assert r[k]==o[k]
  assert r['original_a0']==o['lm_loss']
  rows.append([r['tokens_seen'],r['effective_tokens_per_update'],r['original_a0'],r['lm_loss']])
assert len(rows)==2250
with open(D/'loss.csv','w') as f:
 w=csv.writer(f);w.writerow(['tokens','increment','A0','A13p']);w.writerows(rows)
start(914)
txt(24,46,'训练损失    /    同一批有效目标，按词元数对齐',31,ink,700)
for x,t,c in [(884,'A0',grey),(1020,'A13p',blue)]:
 bar(x,33,40,5,c);txt(x+52,44,t,24,c,700)
txt(24,89,'DCLM  ·  前 2,250 步  ·  50 步后向加权平均，开头不足 50 步时使用已有步数',22,grey)
data=[]
for i,row in enumerate(rows):
 t=rows[max(i-49,0):i+1];data.append([row[0]/1e8]+[sum(z[1]*z[k] for z in t)/sum(z[1] for z in t) for k in [2,3]])
for j,(left,lo,hi,ticks) in enumerate([(0,3.4,12.6,[4,6,8,10,12]),(4,3.7,4.4,[3.8,4,4.2,4.4])]):
 x=91+592*j;W=465
 txt(x,151,['全程    NLL（nat）','后段放大    NLL（nat）'][j],25,ink,700)
 X=lambda t:x+(t-left)/(6-left)*W
 Y=lambda t:185+318*(hi-t)/(hi-lo)
 for t in ticks:
  bar(x,Y(t),W,2,light);txt(x-14,Y(t)+7,str(t),21,grey,400,'end')
 for t in ([0,1,2,3,4,5,6] if not j else [4,4.5,5,5.5,6]):
  txt(X(t),541,str(t),21,grey,400,'middle')
 bar(x,503,W,2,grey)
 for k,c in [(1,grey),(2,blue)]:
  vals=[(X(d[0]),Y(d[k])) for d in data if d[0]>=left]
  assert min(v[1] for v in vals)>178 and max(v[1] for v in vals)<506
  line('M'+'L'.join(f'{x1:.2f} {y1:.2f}' for x1,y1 in vals),c,3.5)
  dot(*vals[-1],6,c)
  if j:txt(vals[-1][0]-9,vals[-1][1]-14 if k==1 else vals[-1][1]+28,f'{data[-1][k]:.3f}',23,c,700,'end')
 txt(x+230,581,'有效训练词元（亿）',21,grey,400,'middle')
bar(25,612,1150,2,light)
txt(24,662,'独立评估    /    同样训练 5 亿词元，损失越低越好',27,ink,700)
z={(r['model'],r['bucket']):float(r['nll']) for r in read('a13p_mid/summary.csv')}
for j,(k,label) in enumerate(zip(('all','common','tail_first','tail_seen'),('全部','高频','低频首见','低频重复'))):
 x=27+j*293
 txt(x,720,label,23,grey,700)
 for m,c,dx in [('historical',grey,0),('paired',blue,153)]:txt(x+dx,767,f'{z[m,k]:.3f}',30,c,700)
 txt(x+100,766,'→',26,grey)
 txt(x,812,f'变化  {float(a[k]["delta"]):+.3f}',23,blue)
txt(25,877,'左数为历史 A0，右数为 A13p。共 1,024 段，每段 2,048 个位置。单次初始化。',22,grey)
end('loss')

import base64
def svg(name):
 return '<div class="chart"><img alt="'+name+'" src="data:image/svg+xml;base64,'+base64.b64encode((D/(name+'.svg')).read_bytes()).decode()+'"></div>'
page="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A13p 如何读取低频词</title><style>
body{margin:30px auto;padding:0 16px;max-width:1000px;font:18px/1.7 system-ui,sans-serif;color:#142d46}h1,h2{line-height:1.35}h2{border-top:1px solid #bdd0df;padding-top:25px;margin-top:40px}b{color:#155DA1}button{font:inherit;padding:5px 14px;background:white;border:1px solid #aabcca;border-radius:6px;cursor:pointer}button[aria-pressed=true]{background:#155da1;color:white}section{background:#eff5fa;padding:18px}img{width:100%;min-width:680px}.chart{overflow:auto}small{color:#52667b}summary{cursor:pointer} @media print{img{min-width:0}h2{break-before:page}}
</style><small>12 月 17 日　/　DCLM　/　8 层 MoE Transformer</small><h1>第八层重新读取词嵌入，有什么用？</h1>
<p>A13p 在 5 亿词元时的整体损失比历史 A0 低 <b>0.139 nat</b>。低频词的总改善中，80.7% 来自段内重复。以下拆开看查询、内容和位置三件事。</p>
<h2>01　从上往下读，注意最右侧的 V</h2>"""+svg('layers')+"""
<p>第一层自然从 E 起步。中间六层逐层处理上下文。末层用自己的 V 投影重新读取归一化的 E。绿色线标记相同的输入来源，第一层算出的 V 不会直接交给第八层。</p>
<section><b>教学例子 · 改变提问，候选词保持不变</b><p>北站的代号是 <strong>苍鹭</strong>。南站的代号是 <strong>雨燕</strong>。现在要填写哪一站的代号？</p>
<button aria-pressed="true">北站</button> <button aria-pressed="false">南站</button><p id="answer">应答苍鹭。最近的代号雨燕会误导直接复制策略。</p>
<small>这里只展示正确答案和检索要求，未测量例句的注意力权重。中文词可能跨多个词元。</small></section>
<h2>02　用上下文找位置，用词嵌入提供内容</h2>"""+svg('../attn_reading/attn_zh')+"""
<p>橙色表示局部上下文，蓝色表示深层上下文。每头的两个半查询分别与同一把 K 的对应部分做内积，合并打分后只选一次位置。浅 V 提供更直接的词身份线索，仍需输出投影、残差和专家共同形成预测。</p>
<h2>03　相同训练数据，损失相差多少？</h2>"""+svg('loss')+"""
<p>两条线按每步目标 ID、掩码和累计有效词元核对。右图放大左图末段，终点为 589,653,248 词元。下面是固定留出集的独立测量。首见仅表示本段前缀没出现过。低频指训练库词频排名超过 10,000。</p>
<h2>04　哪些改动最有解释力？</h2>"""+svg('evidence')+"""
<p>上图 A 按位置数乘以每位置损失下降计算贡献。B 换用三层小模型做干预，固定双来源 Q，半数头不应用 RoPE 后，困难组正确低频旧词排名第一的比例从 51.10% 升至 62.31%。固定头的位置处理后，单独换 Q 的区间跨零。</p>"""+svg('../attn_reading/results_zh')+"""
<p>上图前三列的横轴尺度不同。逐步改动时，浅 V 的整体降幅最大。头的位置处理有权衡，重复获益而首见变差。消融结果依赖顺序与模型规模，无法按同一比例分摊八层版收益。</p>
<details open><summary>V5 还需检验什么？</summary>现有模型让不同深度的表示共同选位置，所有样本仍更新同一套 QK。V5 测试还要按功能隔离更新，对齐公共任务表现，对比调优共享 QK 的长尾持续达标时间和复习后的遗忘。</details>
<p><small>依据为 a0_bridge.py、ph_gqa.py、a13p_mid/paired.csv、N15 contrasts.csv 与三层 paired_nll.csv。A13p 仅一个初始化，N15 五个。示例为教学构造。</small></p>
<script>let bs=document.querySelectorAll('button');bs.forEach((b,i)=>b.onclick=()=>{bs.forEach(x=>x.setAttribute('aria-pressed',x===b));document.getElementById('answer').textContent=i?'应答雨燕。最近的代号碰巧正确，单看这题无法区分检索与复制。':'应答苍鹭。最近的代号雨燕会误导直接复制策略。'})</script></html>"""
(D/'index.html').write_text(page)
