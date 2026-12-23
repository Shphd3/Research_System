"""Rebuild the standalone meeting brief and its SVG plots from the archived CSVs."""
import os,shutil,html
from pathlib import Path
import pandas as pd
import numpy as np
O=Path(os.environ['KOUT']); V=Path(os.environ['KVIEW'])
for name in ('data','figures'):(V/name).mkdir(exist_ok=True,parents=True)
for file in O.glob('*.csv'):shutil.copyfile(file,V/'data'/file.name)
def read(n):return pd.read_csv(O/(n+'.csv'))
geom=read('geometry');common=read('common');d=read('reads');freq=read('tv_frequency');match=read('matched_tv');cross=read('reader_contrasts')
def G(i,j,m='overlap_raw',q='subject',p='m32',T=20,k='K'):
    a=geom
    return a[(a.panel==p)&(a['T']==T)&(a.kind==k)&(a.metric==m)&(a.grouping==q)&(a.early==i)&(a.late==j)].value.item()
def R(t,p='main',metric='delta',group='all',pair='hi-lo'):
    return d[(d.panel==p)&(d.layer==t)&(d.metric==metric)&(d.group==group)&(d.pair==pair)].iloc[0].to_dict()
def F(t,p,group):
    return freq[(freq.layer==t)&(freq.panel==p)&(freq.group==group)].iloc[0].to_dict()
def C(t,p,part,metric):
    return common[(common.panel==p)&(common.writer==t)&(common.part==part)][metric].mean()
ink='#14283F';grey='#4C6076';blue='#3657B5';teal='#00796F';grid='#D8E2EB';orange='#A54A17'
def txt(x,y,s,size=19,c=ink,a='start',w=400):
    svg.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" text-anchor="{a}" font-weight="{w}">{html.escape(str(s))}</text>')
def line(x,y,u,v,c=grid,r=1.3):
    svg.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{r}" stroke-linecap="round"/>')
def dot(x,y,j,r=6):
    svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{blue}"/>' if not j else f'<path d="M{x},{y-r-1} l{r+1},{r+1} l-{r+1},{r+1} l-{r+1},-{r+1} Z" fill="{teal}"/>')
def start(h,label):
    global svg
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{h}" viewBox="0 0 1080 {h}" role="img" aria-label="{label}" font-family="Arial, Helvetica, sans-serif"><title>{label}</title><rect width="1080" height="{h}" fill="white"/>']
def end(key):
    v=''.join(svg)+'</svg>'; (V/'figures'/(key+'.svg')).write_text(v);return v
def axis(x1,x2,lo,hi,ticks,y1,y2):
    pt=lambda v:x1+(v-lo)/(hi-lo)*(x2-x1)
    for t in ticks:
        line(pt(t),y1,pt(t),y2,grey if t==0 else grid,1.9 if t==0 else 1.2)
        txt(pt(t),y2+24,t,17,grey,'middle')
    return pt
def legend(x,y,s,j):dot(x,y-6,j);txt(x+15,y,s,18,blue if not j else teal,'start',600)
def pairrow(pt,y,arr):
    line(pt(arr[0]),y-5,pt(arr[1]),y+5,'#9AACBF',2.1)
    for j,val in enumerate(arr):dot(pt(val),y-5+10*j,j,5.5)
start(194,'V7-Base key writes and reads across depth')
for a,b,s in [(0,0,'Input'),(1,3,'Stage A'),(4,6,'Stage B'),(7,9,'Stage C')]:
    x=108*a+54;z=108*b+54
    txt((x+z)/2,25,s,18,grey,'middle',600);line(x-38,38,z+38,38,grid,2)
for i,k in enumerate([0,1,2,2,4,4,4,7,7,7]):
    x=i*108+54
    txt(x,68,'L'+str(i),21,ink,'middle',650)
    if i!=k:line(x-108+33,104,x-33,104,teal,2.3)
    color=teal if i!=k else blue
    svg.append(f'<rect x="{x-34}" y="82" width="68" height="44" rx="6" fill="{color if i==k else "#EDF8F5"}" stroke="{color}" stroke-width="2"/>')
    txt(x,111,'K'+str(k),21,'white' if i==k else teal,'middle',600)
    txt(x,157,'Write' if i==k else 'Reuse',17,color,'middle')
txt(540,188,'A new query is computed at every layer.',18,grey,'middle')
arch=end('00_writes')
start(347,'MMLU K subspace overlap by question grouping')
txt(12,26,'Depth pair and sample',18,grey,w=600)
txt(443,26,'Top-8 overlap (%)',19,ink,'middle',600)
legend(710,26,'Same subject',0);legend(885,26,'Across fields',1)
pt=axis(240,655,0,100,[0,20,40,60,80,100],44,295)
for j,(i,k,op,lab) in enumerate([(2,2,0,'K2 vs K2'),(1,2,0,'K1 vs K2'),(1,2,1,'K1 vs K2')]):
    for idx,pan in enumerate(['m32','m24']):
        y=65+86*j+idx*35
        pair=[100*(G(i,k,q=cond,p=pan) if op else G(i,k,'other_raw_'+cond,p=pan)) for cond in ['subject','mixed']]
        txt(12,y+6,lab if idx==0 else ('Same batch' if op else 'Different batches'),18,ink if not idx else grey,w=600 if not idx else 400)
        txt(208,y+6,'A' if idx==0 else 'B',18,grey,'middle')
        pairrow(pt,y,pair)
        for h,v in enumerate(pair):txt(778+174*h,y+6,f'{v:.2f}',20,[blue,teal][h],'middle',600)
    if j!=2:line(12,y+26,1050,y+26)
txt(12,342,'A: 512 questions     B: 256 questions     8 questions per batch     4 KV heads     5 regroupings',17,grey)
fig1=end('01_questions')
start(340,'Projection onto the mean and centered principal subspace of independent data')
txt(12,25,'K pair',18,grey,w=600);txt(160,25,'Test data',18,grey,w=600)
for j,label in enumerate(['Mean captured (%)','PC1–8 alignment (%)']):
    x=344+384*j
    txt(x+153,25,label,19,ink,'middle',600)
    pt=axis(x,x+310,0,100,[0,25,50,75,100],43,264)
    for i,(t,lab) in enumerate([(2,'K1 to K2'),(7,'K4 to K7')]):
        for p,pan in enumerate(['m24','main','hold']):
            y=63+118*i+35*p
            if not j:
                if p==0:txt(12,y+6,lab,19,ink,w=600)
                txt(160,y+6,['MMLU B','Web A','Web B'][p],18,grey)
            pairrow(pt,y,[100*C(t,pan,h,['mean_capture','pop_pc8'][j]) for h in ['hi','lo']])
line(12,155,1050,155)
legend(12,325,'More aligned (4D)',0);legend(252,325,'Less aligned (4D)',1)
txt(530,325,'MMLU B: 256 items     Web A / B: 384 / 256 documents',17,grey)
fig2=end('02_common')
start(389,'Q reading intervention with matched key perturbations')
txt(12,24,'Layer / key',18,grey,w=600)
for j,(field,unit,x1,x2,lo,hi,ticks,factor) in enumerate([('tv','Attention TV gap (pp)',193,535,-.25,5,[0,1,2,3,4,5],100),('delta','NLL gap (0.001 nat / token)',658,1040,-30,70,[-30,-10,0,20,40,60],1000)]):
    txt((x1+x2)/2,24,unit,19,ink,'middle',600)
    pt=axis(x1,x2,lo,hi,ticks,42,311)
    for t,writer in enumerate([1,2,2,4,4,4,7,7,7],1):
        y=58+29.4*(t-1)
        if not j:
            txt(17,y+6,'L'+str(t),19,ink,w=650)
            txt(90,y+6,'K'+str(writer),18,grey)
        for p,pan in enumerate(['main','hold']):
            z=R(t,pan,field);yy=y-5+10*p
            line(pt(z['lo']*factor),yy,pt(z['hi']*factor),yy,[blue,teal][p],2.3)
            dot(pt(z['difference']*factor),yy,p,4.3)
for i in [1,3,6]:line(12,58+29.4*(i-.5),1050,58+29.4*(i-.5))
legend(12,374,'Web A (384)',0);legend(198,374,'Web B (256)',1);txt(406,374,'More minus less aligned     95% paired intervals by document',17,grey)
fig3=end('03_readers')
start(335,'Frequency split at L9 with matched attention shifts')
txt(12,26,'Target group',18,grey,w=600)
txt(505,26,'NLL change (0.001 nat / token)',19,ink,'middle',600)
legend(800,26,'More aligned',0);legend(947,26,'Less aligned',1)
pt=axis(262,752,-20,120,[-20,0,20,40,60,80,100,120],45,254)
for j,group in enumerate(['low','head']):
    for idx,pan in enumerate(['main','hold']):
        z=F(9,pan,group);y=72+106*j+idx*43
        txt(12,y+6,['Low','High'][j]+'  /  '+['A','B'][idx],19,ink,w=600)
        txt(221,y+6,'n = '+str(z['targets']),17,grey,'end')
        arr=[z[n]*1000 for n in ['first','second']]
        pairrow(pt,y,arr)
        for k,v in enumerate(arr):txt(865+139*k,y+6,f'{v:+.2f}',19,[blue,teal][k],'middle',600)
line(12,146,1050,146);txt(12,321,'Web A / B: 384 / 256 documents     n: scored tokens in each group     Positive values indicate higher loss.',17,grey)
fig4=end('04_frequency')
def table(head,rows):
    return '<table><thead><tr>'+''.join('<th>'+str(h)+'</th>' for h in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(s)+'</td>' for s in row)+'</tr>' for row in rows)+'</tbody></table>'
pages=[]
def page(section,title,body,foot):
    count=len(pages)+1
    pages.append(f'<section id="p{count}"><div class="top"><b>{section}</b><span>LOOP TRANSFORMER　 /　 V7-BASE　　 {count:02d}</span></div><h1>{title}</h1><div class="body">{body}</div><footer>{foot}</footer></section>')
def p(s):return '<p>'+s+'</p>'
def note(s):return '<div class="note">'+s+'</div>'
def sub(s):return '<h2>'+s+'</h2>'
def cue(s):return '<div class="cue">'+s+'</div>'
def f(s):return '<div class="formula">'+s+'</div>'
page('目的　/　12 月 23 日组会','不同深度的 K 重合在哪里，Q 又用到了什么？',
p('同样八道物理题，在两次循环里会用到相似的方向吗？如果换成来自不同学科的八道题，两层之间还会一样像吗？我们进一步问，<b>弱化这些方向，会让模型预测下一个词更困难吗？</b>')+
sub('先分清模型在何处写入，在哪些层读取')+arch+
cue('蓝色格生成新 K，绿色格继续读上一份 K。每一层都会重新计算 Q。以最后三层为例，L7、L8、L9 读的是同一份 K7。')+
note('<b>本次要做的判断</b>　如果跨层重合能提示哪些方向对预测重要，应该能从“对得有多齐”推断“削弱后损失增加多少”。我们在同一模型中逐步检查这一推断。'),
'问题来源　12 月 21 日组会第一段 03:49、05:55　·　12 月 23 日会前讨论 04:06、05:43、09:08　·　V7-Base d384，第 61,036 步')
page('结论  1　/　题目构成','混合学科后，K1 与 K2 的重合率变化不到一个百分点',
fig1+
cue('横轴越靠右，两个八维子空间越相似。上四行固定每包为同科，蓝点比较同科的两包，绿菱形比较跨大类的两包。末两行固定同一包，改变包内题目搭配。A、B 是两批题。')+
p('<b>同一组题跨层比。</b> 把同科换成四个大类各两题，K1 和 K2 的重合率只上升 0.49、0.81 个百分点。两批都没有出现同科更高的现象。')+
p('<b>换成两组不同题。</b> 固定 K2，同科比跨类高 10.95、11.14 个百分点。连深度也改为 K1 对 K2，差距仍有 5.48、5.47 个百分点。题材效应取决于比较方式。'),
'图 1　MMLU 16 科，每题前 20 个位置。每批五次重分组后取平均。差值使用未舍入数值。题材同时包含词面和题型差异。　/　geometry.csv')
page('结论  2　/　共同方向','跨层更对齐的方向，未必更接近另一批题的主要变化方向',
fig2+
cue('在当前 K 的八个主方向组成的空间内，按与上次写入的对齐程度分成两组，各四维。左图看独立样本的均值方向落入各组的比例，右图看与去均值后前八个主方向的重合率。')+
p('<b>以 K1 和 K2 为例。</b> 在另一批题上，较对齐组捕获了 67.11% 的均值能量，另一组为 32.86%。换成去均值后的主空间，前者重合 85.12%，反而低于后者的 88.76%。')+
p('网页上的顺序又发生变化。用“平均向量”“主要变化方向”或“跨层重合”来表示共同成分，要说明具体测了哪一个。'),
'图 2　方向只在首批 512 道题上确定，每个 KV 头分别计算后平均。右侧的两个比例有各自的四维分母，不能相加。　/　common.csv')
page('结论  3　/　单层读取干预','注意力变得更多，预测损失有时反而增加得更少',
fig3+
cue('每次只改一层。横轴均为削弱较对齐组的结果减去削弱较不对齐组的结果。左图衡量注意力移动量之差，右图衡量增损之差。两组对可见 K 造成等量扰动。')+
p('<b>看最后一行。</b> L9 的注意力多移动 3.80、4.31 个百分点，但损失少增加 0.01951、0.01040 nat／词元。预先关注的 L2 和 L3 在第二批网页上，增损差的区间都包含零。'),
'图 3　网页 A、B 各 384、256 篇，每篇末 32 个目标。短线为逐篇配对 95% 区间，未做多重比较校正。　/　reads.csv')
page('结论  4　/　事后探索','L9 读 K7 时，削弱较不对齐的方向让低频词损失增加更多',
fig4+
cue('这次逐查询、逐头配平两种干预移动的注意力总量。按行比较两种干预相对原模型的增损，向右越远代表预测越差。低频和高频分别按语料累计词频的末约 5% 和前约 50% 取样。')+
p('<b>低频词。</b> 较不对齐组比另一组多增损 0.04388 和 0.05606 nat／词元。<b>高频词。</b> 两种干预的平均损失都略降，削弱较不对齐组时下降得更多。')+
note('这提示同一读取方向对不同目标的作用可能不同。这里只改变推理时的读取，尚未测量训练中的梯度或学习速度。'),
'图 4　两批样本都用于发现这一现象，还需独立验证。低频词元是长尾的一种近似指标。图中数值需乘 0.001。　/　tv_frequency.csv')
page('假设　/　按测前记录逐条核对','什么结果会让我们改变判断？',
sub('H1　同一组题跨深度比较时，同科题组会比混合题组更重合。')+
p('如果两批都相近或反向，就削弱这个判断。图 1 的 K1 与 K2 在两批中都是混合组略高。题目构成影响同层比较，但未呈现预期的跨层优势。')+
sub('H2　较对齐的四个方向会更多地落在独立材料的主要变化空间内。')+
p('如果换一批题或换成网页后，前后顺序改变，就不能把这两个概念混用。图 2 中 K2 在另一批题上为 85.12% 对 88.76%，网页 A 为 32.96% 对 29.75%。')+
sub('H3　削弱较对齐的四个方向会让注意力和预测损失都变得更多。')+
p('如果注意力改变更多而损失增加更少，就否定这一普遍判断。图 3 的 L9 提供了这样的反例。图 4 的等注意力移动量检查在看到结果后追加。')+
note('下一步要判断的是，固定词和上下文后，改变需要检索的事实，L9 对这组方向的依赖是否跟着变化。'),
'测前记录　1223_k_overlap / protocol.md　·　H1 至 H3 为本次复做的具体预测。会前讨论给出了问题，实验判据由本次复做补充。')
PANS=['m32','m24']
pairs=[(0,1),(1,2),(2,4),(4,7)]
page('分析  1　/　如何计算重合','每题单独前向，再把同一个头的八道题拼成一张矩阵',
p('每道题取前 20 个位置，每个位置有 128 个数。沿行拼出 160 × 128 的矩阵。每道题的位置从头计算，题与题之间看不到彼此。四个 KV 头各算一次。')+
f('O = ‖U<sub>1</sub><sup>T</sup> U<sub>2</sub>‖²<sub>F</sub> / 8　　U 为各矩阵前八个右奇异向量')+
p('把第二组的八个单位方向逐个投影到第一组空间，求投影长度平方的平均。100% 表示两个空间相同，0% 表示正交。下表每行始终比较同一包题在两处的 K。')+
table(['写入对','同科 A / B','同大类异科 A / B','四类混合 A / B','按位置打散 A / B'],[[f'K{i} → K{j}']+[' / '.join(f'{100*G(i,j,q=h,p=r):.2f}' for r in PANS) for h in ['subject','broad','mixed','shuffled']] for i,j in pairs])+
cue('单位为 %。同大类异科取四科各两题。混合取四大类各两题。打散组在相同题内位置重新配对。64 或 32 包使用全部题，重分组五遍只检查分组的影响。')+
note('K1 和 K2 共用投影参数，K2 到 K4、K4 到 K7 会换投影。跨段的低值可能来自坐标系变化，不能据此推断深层语义差异更大。'),
'每头均取 RoPE 后的 K。若两个八维空间在 128 维中独立、均匀取向，期望重合为 8 / 128，即 6.25%。这是几何参照，模型未必满足均匀假设。')
page('分析  2　/　层内的共同成分','一层内部的能量集中程度，和两层的方向重合分开计算',
p('把一组 K 的每一行都替换成行均值，查看它能保留原矩阵多少平方和。再把均值减掉，统计前八个方向解释多少剩余方差，以及解释 80% 方差需要多少维。')+
table(['同科组','均值能量 A / B（%）','去均值后前八占比 A / B（%）','达到 80% 所需维数 A / B'],[[f'K{i}']+[' / '.join(f'{G(i,i,m,p=r)*scale:.2f}' for r in PANS) for m,scale in [('mean_energy',100),('centered_top8',100),('rank80',1)]] for i in [0,1,2,4,7]])+
p('例如 K7 的均值能量接近 68%。即使两层都有这个数值，均值向量也可能指向完全不同的方向。')+
sub('如何划分图 2 至图 4 的两组方向')+
p('把首批 512 题的 K 汇总，每头分别取前八个主方向。将当前八维空间内的轴旋转到和上次空间最对齐的顺序，取前四与后四。K2 两组平均对齐度为 92.38% 和 60.26%。K7 只有 9.20% 和 0.76%，两组都是相对命名。'),
'均值能量 = 行数 × ‖行均值‖² / ‖K‖²F。按包及头取均值，所以维数可以是小数。图 1 分包测量，图 2 至图 4 合并首批题固定方向。')
def CI(z):return f"{z['difference']:+.5f}　[{z['lo']:+.5f}, {z['hi']:+.5f}]"
def row(t):
    q=R(t);r=R(t,'hold')
    return [f'L{t}　K{q["writer"]}']+[f"{z['first']:.5f} / {z['second']:.5f}" for z in [q,r]]+[f"{q['difference']:+.5f} / {r['difference']:+.5f}"]
page('分析  3　/　Q 如何使用这些方向','一次只弱化一层 Q 在四个方向上的分量',
p('以 L9 为例。先原样读取 K7。然后分别削弱 Q9 落在两组方向上的部分，保留原本的 K7、V0 和融合值 F7。其他层沿用模型的计算规则，受影响的隐状态继续向后传播。')+
f('q′ = q − α Pq　　　(q′)<sup>T</sup> k = q<sup>T</sup> (k − α Pk)')+
p('P 表示投影到选定的四维空间。按每个可见前缀调小较强一侧的 α，使两侧引起的去均值 K 改变量范数相同。每个查询只看前文和当前位置，前 96 个位置保持原样。')+
table(['读取层及 K','网页 A　较齐 / 较不齐','网页 B　较齐 / 较不齐','增损差 A / B'],[row(t) for t in [2,3,4,5,6,8,9]])+
cue('单位为 nat／词元。先算每种干预相对原模型的损失增量，再算较齐减较不齐。原模型平均 NLL 为 3.03228、3.26375，分别计 12,288 和 8,192 个目标。'),
'注意力移动量 TV = ½ Σ |新权重 − 旧权重|。每篇输入 128 个位置，计末 32 个真实目标。L0 的注意力计算方式不同，读取消融限 L1 至 L9。')
def zrow(t):
    return [f'L{t}']+[CI(match[(match.panel==r)&(match.layer==t)].iloc[0]) for r in ['main','hold']]
def crow(j,k):
    return [f'L{j} − L{k}']+[CI(cross[(cross.panel==r)&(cross.matched=='TV')&(cross['first']==j)&(cross.second==k)].iloc[0]) for r in ['main','hold']]
page('分析  4　/　事后对照','如果两组方向移动的注意力一样多呢？',
p('在图 3 的每个查询头和位置，取两次注意力移动量中较小的值。缩小另一侧的干预，直到移动量相同。每层都做这项对照。下表为增损差，括号内是按篇配对 95% 区间。')+
table(['读取层','网页 A　较齐减较不齐','网页 B　较齐减较不齐'],[zrow(t) for t in [2,3,4,8,9]]+[crow(4,5),crow(8,9)])+
p('<b>L4 的提醒。</b> 配平后，原来 0.05712、0.05150 的增损差缩至 0.00318、−0.00083。原实验不足以证明 L4 更依赖那一组方向提供的内容。')+
p('<b>同一份 K7。</b> L9 单层在网页 B 的区间含零。直接按篇比较 L8 和 L9，两层增损差之差为 0.00530、0.00334。两批同号，值得复核。')+
cue('每层内部配平总量，层与层之间的总量仍可不同。配平同时减小了干预强度，移动到哪些位置也可能不同。'),
'单位为 nat／词元。每篇内部先作差，再对篇重采样 5,000 次。L8 − L9 指两层干预效应之差。　/　matched_tv.csv、reader_contrasts.csv')
page('分析  5　/　把长尾问题问准','改变低频词的预测，与影响低频词的学习还有一步距离',
p('仍看等注意力移动量的 L9。每个真实目标按已有语料频次分桶。在同一频率组内，比较两种方向干预对该词负对数概率的影响。')+
table(['频率组','网页 A　增损差及 95% 区间','网页 B　增损差及 95% 区间'],[[lab]+[CI(F(9,r,h)) for r in ['main','hold']] for h,lab in [('low','低频'),('head','高频'),('low_minus_head','低频 − 高频')]])+
cue('增损差仍按较对齐减较不对齐。低频行的负号表示，削弱较不对齐方向后，低频词损失增加更多。频率表统计训练语料和原验证集，低频合并第 3、4 桶，高频用第 0 桶，中间桶不参与两组对比。')+
sub('最需要排除的另一种解释')+
p('低频目标中，名称、数字、分词片段或原本就难预测的词可能更多。K4 到 K7 还换过投影。仅凭这些数字，无法给较不对齐的方向贴上“长尾语义”标签。')+
note('<b>下一步建议</b>　先在未看过的网页上固定方向，匹配词类、上下文位置和原模型预测难度，加入同一八维空间内随机四四分组。若随机分组也常有同样差距，就放弃“跨层对齐可以解释该差异”的说法。'),
'若进一步问学习是否受阻，还需跟踪训练中公共方向与低频目标的梯度或更新，检验干预后的独立低频损失曲线。　/　tv_frequency.csv')
css="""
@page{size:1200px 800px;margin:0}
*{box-sizing:border-box}
html{background:#e7edf1;scroll-behavior:smooth}
body{margin:0;color:#14283f;font-family:Arial,'Noto Sans CJK SC','PingFang SC','Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
section{position:relative;margin:24px auto;background:white;padding:35px 60px 40px;width:1200px;height:800px;break-after:page}
section:last-child{break-after:auto}
.top,footer{display:flex;align-items:center;justify-content:space-between}
.top{color:#3657b5;font-size:19px;font-weight:600;border-bottom:1.5px solid #c6d2dd;padding-bottom:12px}
.top span{font-size:16px;color:#526478;letter-spacing:1.5px}
footer{position:absolute;bottom:22px;left:60px;right:60px;font-size:15px;color:#51647b;line-height:1.55;border-top:1px solid #c6d2dd;padding-top:9px}
h1{font-size:34px;line-height:1.35;letter-spacing:-.55px;margin:18px 0 12px;color:#102940}
h2{font-size:23px;color:#175a75;margin:18px 0 6px}
p,.cue,.note,.formula{margin:12px 0 0;font-size:21px;line-height:1.55}
.cue{font-size:18px;color:#42566b}
.note{background:#ecf6f5;color:#164a48;border-left:5px solid #00796f;padding:13px 20px;margin-top:18px;font-size:20px}
.formula{background:#f1f5fa;text-align:center;font-size:23px;padding:10px}
p b{color:#184e80}
svg{width:100%;display:block;height:auto}
table{width:100%;border-collapse:collapse;font-size:18px;margin:15px 0 9px}
td,th{padding:8px 14px;text-align:right;border-bottom:1px solid #d6e1eb;line-height:1.35}
td:first-child,th:first-child{text-align:left;font-weight:bold}
th{background:#edf3f8;color:#34526c}
#p8 td,#p8 th{padding:6px 12px}
#p1 h1{font-size:39px;margin-top:28px}
#p1 p{font-size:24px}
#p1 h2{margin:26px 0 15px}
#p6 h2{margin-top:26px}
#p6 p{margin-top:7px}
#p7 p,#p8 p,#p9 p{font-size:20px}
#p8 td,#p9 td{font-size:17.5px}
#p10 h2{margin-top:30px}
#p11 td{padding:11px}
#p7 td,#p7 th,#p9 td,#p9 th,#p10 td,#p10 th{padding:5px 12px}
#p7 .note{margin-top:13px;padding:9px 15px;font-size:19px}
#p7 .formula,#p9 .formula{padding:6px;font-size:22px}
#p7 p,#p9 p,#p10 p{font-size:19px;line-height:1.45;margin:9px 0 0}
#p10 .cue,#p9 .cue,#p7 .cue{font-size:17px;line-height:1.4}
#p10 table,#p9 table{font-size:17px;margin-top:12px}
#p8 td,#p8 th{padding:9px 12px}
#p6 h2{margin-top:35px}

@media screen and (max-width:760px){html{background:white}section{width:100%;height:auto;min-height:0;margin:0;padding:25px 16px;border-bottom:6px solid #e7edf1}h1,#p1 h1{font-size:25px}.top{font-size:15px}.top span{font-size:10px;letter-spacing:0}footer{position:static;margin-top:28px;font-size:13px}p,#p1 p,#p7 p,#p8 p,#p9 p,.cue,.note,.formula{font-size:16px}h2{font-size:19px}table{display:block;overflow-x:auto;white-space:nowrap}svg{cursor:zoom-in}svg.expanded{width:940px;cursor:zoom-out}.body{overflow:auto}}
@media print{html,body{background:white}section{margin:0;zoom:1!important;overflow:hidden}svg.expanded{width:100%}}
"""
js="""
const pages=[...document.querySelectorAll('section')];
function fit(){for(const p of pages)p.style.zoom=innerWidth>760?Math.min(1,innerWidth/1200):1}
fit();addEventListener('resize',fit);
document.addEventListener('keydown',e=>{
const d=({'ArrowRight':1,'PageDown':1,'ArrowLeft':-1,'PageUp':-1})[e.key];
if(!d)return;e.preventDefault();const i=pages.map(p=>Math.abs(p.getBoundingClientRect().top)).reduce((a,v,i,arr)=>v<arr[a]?i:a,0);
pages[Math.max(0,Math.min(i+d,pages.length-1))].scrollIntoView()});
document.querySelectorAll('svg').forEach(s=>s.addEventListener('click',()=>s.classList.toggle('expanded')));
"""
(V/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>不同深度的 K 重合在哪里，Q 又用到了什么？</title><style>'+css+'</style><body>'+''.join(pages)+'<script>'+js+'</script></body></html>')
