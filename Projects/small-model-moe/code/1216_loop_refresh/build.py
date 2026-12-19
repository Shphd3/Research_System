"""Render the offline reading page and publication SVGs from local measurements."""
from pathlib import Path
from html import escape
import csv,json,re

target=Path(__file__).resolve().parents[4]/'daily_research_reports/1216/loop_literature'
data={}
for path in ['pooled','token']:
    for row in csv.DictReader((target/(path+'.csv')).open(encoding='utf-8-sig')):
        p,g,k=map(row.get,('panel','group','condition'))
        data.setdefault(p,{}).setdefault(g,{})[k]=dict(n=int(row['n']),**{f:float(row[f]) for f in ('mean','lo','hi')})
r=data['CD']
blue='#164D78'; amber='#A14506'; slate='#50637A'; ink='#172C3F';gray='#9AAAB7'
minus=lambda s:s.replace('-','−')
def text(x,y,s,size=16,c=ink,a='start',bold=400):
    return f'<text x="{x}" y="{y}" text-anchor="{a}" font-size="{size}" fill="{c}" font-weight="{bold}">{escape(str(s))}</text>'
def line(x,y,x1,y1,c='#DAE1E8',w=1):
    return f'<line x1="{x}" y1="{y}" x2="{x1}" y2="{y1}" stroke="{c}" stroke-width="{w}"/>'
def figure(name,h,title,desc,body):
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 {h}" role="img" aria-labelledby="{name}T {name}D" style="font-family:Arial,Noto Sans CJK SC,Microsoft YaHei,sans-serif;font-variant-numeric:tabular-nums"><title id="{name}T">{title}</title><desc id="{name}D">{desc}</desc><rect width="780" height="{h}" fill="white"/>{body}</svg>'
    (target/(name+'.svg')).write_text(svg)
    return svg
def point(x,y,lo,hi,c,quad=False):
    s=line(lo,y,hi,y,c,2.4)+line(lo,y-5,lo,y+5,c,1.8)+line(hi,y-5,hi,y+5,c,1.8)
    return s+(f'<rect x="{x-5.1}" y="{y-5.1}" width="10.2" height="10.2" fill="{c}"/>' if quad else f'<circle cx="{x}" cy="{y}" r="5.8" fill="{c}"/>')
def contrast():
    xs=lambda v:208+(v+.04)*443/.06
    s=text(14,28,'同样只留 16 个新版位置，哪种选法损失更小？',21,ink,bold=700)
    s+=text(14,58,'预测目标',15,slate)+text(183,58,'位置数',15,slate,'end')+text(221,58,'← 累计更好',16,blue,bold=700)+text(641,58,'即时更好 →',16,amber,'end',700)+text(760,58,'差值',15,slate,'end')
    s+=line(12,69,767,69)
    for v in [-.04,-.03,-.02,-.01,0,.01,.02]:
        s+=line(xs(v),70,xs(v),341,gray if v==0 else '#E6EBF1',1.8 if v==0 else 1)
        s+=text(xs(v),363,minus(f'{v:.2f}') if v else '0',15,slate,'middle')
    s+=line(12,239,767,239)
    for g,t,y in [('all','全体',92),('high','高频',134),('mid','中频',176),('low','低频',218),('low_seen','低频 · 已出现',267),('low_new','低频 · 未出现',316)]:
        row=r[g]['cum-instant']
        v=row['mean']
        c=blue if row['hi']<0 else amber if row['lo']>0 else slate
        s+=text(14,y+6,t,16,ink,bold=700 if g in ('low','all') else 400)+text(183,y+6,f'{row["n"]:,}',16,slate,'end')
        s+=point(xs(v),y,xs(row['lo']),xs(row['hi']),c,v>0)
        s+=text(760,y+6,minus(f'{v:+.4f}'),17,c,'end',700)
    s+=text(425,391,'累计策略损失 − 即时策略损失（nat / 目标词元）',16,ink,'middle')
    s+=text(14,426,'DCLM · 复核 C+D  ·  128 条序列配对  ·  横线为 95% 区间  ·  出现指同文档可见前缀中有相同词元',14,slate)
    return figure('frequency',445,'按词频和前文是否出现分层的损失差','点越靠左，按累计保留越好。低频且前文未出现时，累计比即时减少约 0.0293 nat。',s)
def replace():
    xs=lambda v:170+(v+.025)*480/.22
    s=text(14,28,'让第四轮沿用第三轮结果，哪一项最难替代？',21,ink,bold=700)
    s+=point(22,56,14,30,amber)+text(41,62,'全体 262,144 个位置',15,amber)+point(249,56,240,258,blue,True)+text(269,62,'低频 4,768 个位置',15,blue)+text(760,62,'损失增量',15,slate,'end')
    for v in [0,.05,.10,.15]:
        s+=line(xs(v),82,xs(v),294,gray if v==0 else '#E7ECF2',1.5)+text(xs(v),318,f'{v:.2f}' if v else '0',15,slate,'middle')
    for i,(k,name) in enumerate([('344','Q  如何提问'),('434','K  如何匹配'),('443','V  读回的内容')]):
        y=113+i*72
        s+=text(14,y+6,name,17,ink,bold=600)+line(12,y-35,767,y-35)
        for dy,g,c in [(-12,'all',amber),(12,'low',blue)]:
            z=r[g][k];v=z['mean']
            s+=point(xs(v),y+dy,xs(z['lo']),xs(z['hi']),c,g=='low')
            s+=text(760,y+dy+5,minus(f'{v:+.4f}'),16,c,'end',700)
    s+=text(401,347,'相对完整第四轮的额外损失（nat / 目标词元）',16,ink,'middle')
    s+=text(14,378,'DCLM · 复核 C+D  ·  仅退回一项，另两项取第四轮  ·  横线为 128 条序列配对的 95% 区间',14,slate)
    return figure('components',396,'第四轮各分量的替换代价','全体上退回 Q 代价最大，低频上 Q 和 V 代价接近。',s)
def decomposition():
    with (target/'decomposition.csv').open(encoding='utf-8-sig') as f:
        rows={z['component']:z for z in csv.DictReader(f) if (z['panel'],z['group'],z['contrast'])==('CD','low','total')}
    with (target/'bias.csv').open(encoding='utf-8-sig') as f:
        ctrl=next(z for z in csv.DictReader(f) if (z['panel'],z['group'],z['metric'])==('CD','low','nll'))
    rows['control']={dest:ctrl[src] for dest,src in [('mean','B-I'),('lo','B-I_lo'),('hi','B-I_hi')]}
    assert abs(float(rows['mass_low']['mean'])+float(rows['within_low']['mean'])-float(rows['nll']['mean']))<1e-10
    xs=lambda v:187+(v+.036)*460/.052
    s=text(14,28,'低频预测的收益从哪里来？',22,ink,bold=700)
    s+=text(14,58,'相对即时策略',15,slate)+text(202,58,'← 损失降低',16,blue,bold=700)+text(637,58,'损失升高 →',16,amber,'end',700)+text(766,58,'损失差',15,slate,'end')
    s+=line(12,69,767,69)
    for v in [-.03,-.02,-.01,0,.01]:
        s+=line(xs(v),69,xs(v),306,gray if v==0 else '#DFE7EE',1.8 if v==0 else 1)+text(xs(v),328,minus(f'{v:.2f}') if v else '0',15,slate,'middle')
    for k,name,y in [('mass_low','分给低频词整体',99),('within_low','在低频词中选答案',150),('nll','两项相加 · 累计',205),('control','只调低频词分数',275)]:
        z=rows[k];v=float(z['mean'])
        c=blue if v<0 else amber
        s+=text(14,y+6,name,17,ink,bold=700 if k in ('nll','control') else 400)
        s+=f'<rect x="{min(xs(0),xs(v))}" y="{y-10}" width="{abs(xs(v)-xs(0))}" height="20" fill="{c}" fill-opacity="0.14"/>'
        s+=point(xs(v),y,xs(float(z['lo'])),xs(float(z['hi'])),c,k=='control')
        s+=text(766,y+6,minus(f'{v:+.5f}'),17,c,'end',700)
    s+=line(11,176,766,176)+line(11,239,766,239)
    s+=text(417,357,'平均损失差（nat / 低频目标词元）',16,ink,'middle')
    s+=text(14,390,'DCLM · C+D · 4,768 个低频目标 · 横线为配对 95% 区间 · 最后一行是单独对照，不参与相加',14,slate)
    return figure('decomposition',410,'累计保留的低频收益来自整组概率','累计保留降低整组损失 0.02610，增加组内损失 0.00612。只调低频词分数就降低 0.02909。',s)
decomp=decomposition()
fig=contrast();qkv=replace()
source=(target/'literature.md').read_text()
refs={};sections=[]
for l in source.splitlines():
    if l.startswith('## ') and '六、' not in l:sections.append([l[3:],[]])
    if not l.startswith('| ['):continue
    n,name,url,section,author,comment=re.fullmatch(r'\| \[(\d+)　(.*?)\]\((.*?)\) (.*?) \| (.*?) \| (.*?) \|',l).groups()
    refs[int(n)]=(name,url)
    sections[-1][1].append(f'<div class="paper"><a href="{url}">{n}　{escape(name)} ↗</a> <small>{escape(section)}</small><p>{escape(author)}</p><p class="take">借鉴　{escape(comment)}</p></div>')
assert list(refs)==list(range(1,41))
def cite(n,name):
    return '<a href="'+refs[n][1]+'">'+name+' ↗</a>'
reading=''.join('<details><summary>'+title+f'（{len(items)}）</summary>'+' '.join(items)+'</details>' for title,items in sections)
css="""
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;color:#172c3f;font:17.5px/1.76 -apple-system,BlinkMacSystemFont,"Noto Sans CJK SC","Microsoft YaHei",Arial,sans-serif;background:#fff}main{max-width:830px;margin:auto;padding:36px 25px 92px}
h1,h2,h3{line-height:1.4;text-wrap:balance;color:#122e47}h1{font-size:clamp(29px,4vw,39px);letter-spacing:-1px;margin:10px 0 16px}h2{font-size:25px;margin:43px 0 10px}h3{font-size:19px;margin:23px 0 5px}p{margin:10px 0}a{color:#155886;text-underline-offset:4px;text-decoration-thickness:1px;overflow-wrap:anywhere}strong{color:#153e62}small,figcaption,.sub,.note{font-size:14px;line-height:1.7;color:#4f6477}.eyebrow{color:#236383;font-size:14px;font-weight:650;letter-spacing:1px}nav{font-size:15px;border-top:1px solid #d6e0e8;padding:13px 0 0;margin-top:21px;display:flex;flex-wrap:wrap;gap:5px 22px}nav a{text-decoration:none}.lead{font-size:20px;line-height:1.7}figure{margin:19px 0}figure svg{display:block;width:100%;height:auto;margin:0 auto}.wide{overflow-x:auto}figcaption{margin-top:7px}.insight{padding:6px 0 6px 17px;border-left:4px solid #205783;margin:21px 0;background:#f6f9fb}.insight p{margin:6px 14px 6px 0}summary{font-weight:650;color:#154e76;cursor:pointer;padding:11px 2px;line-height:1.6}details{border-top:1px solid #d7e0e9}details p{font-size:16px}details:last-child{border-bottom:1px solid #d7e0e9}.paper{padding:10px 5px 16px;margin-bottom:9px;border-bottom:1px solid #e5edf3}.paper a{font-weight:bold}.take{color:#204e68}.teal{color:#12517b}.brown{color:#974008}
select,button{font:inherit;font-size:15px;color:#194665;background:white;border:1px solid #a1b5c6;padding:7px;border-radius:6px;cursor:pointer}button:hover,select:hover{background:#f0f6fa}label{display:inline-flex;align-items:center;gap:6px;font-size:15px;flex-wrap:wrap}form{margin:12px 0 6px}form:not([hidden]){display:flex;align-items:center;gap:10px;flex-wrap:wrap}table{border-collapse:collapse;margin:10px 0;width:100%;font-variant-numeric:tabular-nums;font-size:16px}td,th{text-align:right;padding:8px 9px;border-bottom:1px solid #dae3eb;line-height:1.55}th{font-weight:500;color:#466176;font-size:14px}th:first-child,td:first-child{text-align:left}td span{white-space:nowrap}tr.pick{background:#f2f7fa;font-weight:bold}.math{font-family:Georgia,"Noto Sans CJK SC",serif;font-size:19px;text-align:center;letter-spacing:.2px;padding:6px;overflow-wrap:anywhere;background:#f5f8fb}ul,ol{padding-left:1.5em}li{margin:9px 0}.num{font-family:Georgia,serif;color:#35698b;padding-right:10px}.reading{border-top:1px solid #d7e0e9;padding-top:20px}.quote{font:21px/1.6 Georgia,serif;padding:5px 0;color:#254766}.quote b{border-bottom:2px solid #b4682e}.meta{color:#52667c;font-size:14px}
@media(max-width:660px){main{padding:21px 17px 55px}body{font-size:16.5px}h1{font-size:29px}h2{font-size:22px}.lead{font-size:18px}.wide svg{min-width:685px}td,th{font-size:14px;padding:7px 3px}nav{gap:5px 14px}.math{font-size:16px}.sm{display:none}.note{font-size:14px}.wide:before{content:'左右滑动查看整图';color:#546a7a;font-size:13px}}@media print{form,nav,.wide:before{display:none!important}body{font-size:12pt}main{max-width:none;padding:0}figure,table,.paper{break-inside:avoid}.wide{overflow:visible}.wide svg{min-width:0}h2,h3{break-after:avoid}}
"""
def pairrows(group='all'):
    return ''.join(f'<tr><td>{name}</td><td>{z["mean"]:.5f}</td><td>{z["lo"]:.5f} ～ {z["hi"]:.5f}</td></tr>' for k,name in [('instant16','即时'),('cum16','累计')] for z in [r[group][k]])
body=f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>循环注意力该保留什么？从低频词预测到长尾学习</title><style>{css}</style></head><body><main>
<header><div class="eyebrow">长尾学习　 /　文献对照与冻结模型检验　 /　12 月 16 日</div>
<h1>低频词预测变好，模型更懂细节了吗？</h1>
<p class="lead"><strong>还不能这样说。</strong> 换一种保留 KV 的方法，低频词的预测损失确实下降了。但收益来自分给低频词整体的概率增加。模型在这组词里挑出正确答案的能力没有随之改善。</p>
<p>我们在同一个四轮模型上只改第四轮的读取方式。用一个更简单的对照，连 KV 都不用换，只要同时调高低频词的分数，就能取得更大的低频损失降幅。论文需要检验模型能否借用公共信息，学会具体的少见组合。</p>
<nav><a href="#example">读一句话</a><a href="#result">看实测</a><a href="#probability">关键对照</a><a href="#qkv">分开看 Q、K、V</a><a href="#model">定义 Common</a><a href="#novel">论文定位</a><a href="#papers">40 篇原文</a></nav></header>
<section id="example"><h2><span class="num">01</span>模型要补出哪个词？</h2>
<div class="quote">“… organic carbon, nitrogen or secondary <b>metabolites</b>”</div>
<p>句子在说“有机碳、氮或次生代谢物”。模型只看见 secondary 及之前的文字。它要预测下一个词元 metabolites。这个词元此前没有在可见的同一文档中出现。</p>
<p>同一个注意力块读四遍。第三遍已有每处的匹配信息 K 和内容 V。第四遍会再加工一次。我们让它继续读同一文档的全部可见前文，但只准在有限的地方用第四遍的版本。</p>
<table><thead><tr><th>第四轮的读法</th><th>给正确词的概率</th></tr></thead><tbody><tr><td>每处都用新版本</td><td>20.76%</td></tr><tr><td>只留最近 16 处</td><td>12.96%</td></tr><tr><td>最近 8 处 ＋ 即时选 8 处</td><td>13.12%</td></tr><tr class="pick"><td>最近 8 处 ＋ 累计选 8 处</td><td>20.43%</td></tr></tbody></table>
<p>新版本一旦淘汰，该位置以后只能读第三轮。<strong>即时</strong>看第三轮当前问题对哪些位置最关注。<strong>累计</strong>把从该位置出现到当前的关注加起来。两者都只在仍可用的候选里挑，都不看答案。</p>
<p class="note">这是事后选出的例子，用来读懂操作。来源为 DCLM 留出批 C，序列索引 61，列 3349，目标 ID 49574。单例不能说明究竟保留了哪条语义线索。</p></section>
<section id="result"><h2><span class="num">02</span>平均结果掩盖了什么？</h2>
<p>在另外两批文本中，每 100 个预测位置约有 93 个目标属于高频组，只有不到 2 个属于低频组。高频组足以主导总体结论。</p>
<figure><div class="wide">{fig}</div><figcaption>先看零线。右边是即时更好，左边是累计更好。低频组再按前文是否出现过这个词元分成两行。横线跨过零，表示这组差异还不能定方向。</figcaption></figure>
<h3>换一批文本或换一个分组</h3><p class="note">下表是相对完整第四轮增加的平均损失。单位为 nat / 目标词元，越小越好。只有下表会随选择改变。</p>
<form id="choice" hidden><label>文本<select id="panel"><option value="CD">C + D　复核</option><option value="C">C　复核</option><option value="D">D　复核</option><option value="A">A　探索</option><option value="B">B　探索</option></select></label><label>目标<select id="group"><option value="all">全体</option><option value="high">高频</option><option value="mid">中频</option><option value="low">低频</option><option value="low_new">低频 · 未出现</option><option value="low_seen">低频 · 已出现</option><option value="high_new">高频 · 未出现</option><option value="high_seen">高频 · 已出现</option></select></label><button type="reset">恢复默认</button></form>
<div aria-live="polite"><div class="meta" id="support">复核 C + D　全体　262,144 个位置</div><table><thead><tr><th>选法</th><th>额外损失</th><th>95% 区间</th></tr></thead><tbody id="values">{pairrows()}</tbody></table>
<p id="diff">累计减即时为 +0.00267，配对区间 [+0.00213, +0.00320]。即时更好。</p></div>
<div class="insight"><p><strong>一个被推翻的猜想</strong></p><p>我原先猜，累计保留的好处主要来自复制前文出现过的低频词。实际优势主要在前文没出现过的目标上。两组优势相差 0.02772 nat，95% 区间为 0.01214 至 0.04330。</p></div>
<p>因此，复制相同词元不足以解释这件事。模型可能从前文读回了相关背景。另一种可能是保留方式改变了模型给罕见词的整体概率。下面把这两项分开。</p><h3 id="probability">决定结论的一步 · 把概率分开</h3>
<p>回到 metabolites。把所有低频词的概率加在一起。再看正确词占其中多少。两个比例相乘，就还原了正确词在整个词表中的概率。</p>
<table><thead><tr><th>这一个位置</th><th>给低频组</th><th>组内选对词</th><th>正确词概率</th></tr></thead><tbody><tr><td>即时</td><td>14.02%</td><td>93.58%</td><td>13.12%</td></tr><tr><td>累计</td><td>21.37%</td><td>95.58%</td><td>20.43%</td></tr></tbody></table>
<p>这个例子两项都升了。把 4,768 个低频位置全部算上，结论就变了。把概率转成负对数，乘法变加法。下面前两行相加，恰好得到第三行。</p>
<figure><div class="wide">{decomp}</div><figcaption>累计策略给低频集合分到的概率增加，平均损失下降 0.02610。只在这些候选中比较，正确词的条件损失反而升了 0.00612。合计下降 0.01998。这里讲的是负对数损失，没有统计第一名命中率。</figcaption></figure>
<div class="insight"><p><strong>一个更便宜的对照就能得到同样方向的好处。</strong></p><p>仍用即时策略。给全部 16,728 个低频词的输出分数统一加 0.03509。低频词之间的相对顺序完全不变。低频目标平均损失仍能下降 0.02909，超过换成累计策略的 0.01998。</p></div>
<p>这个对照说明，只看低频损失就可能误判模型更懂具体知识。它没有证明网络内部只做了一次统一平移。</p>
<details><summary>怎样确定偏移量？其他词付出了什么代价？</summary>
<p>受 {cite(39,'Stolfo 等对词频神经元的研究')} 启发，只在探索批 A/B 上调一个数。使即时策略对所有前缀给低频集合的平均概率，从 1.5806% 达到累计策略的 1.6247%。不用下一词答案。随后固定这一数值，在 C/D 上计分。</p>
<table><thead><tr><th>相对即时策略</th><th>累计</th><th>即时加偏移</th></tr></thead><tbody><tr><td>低频目标</td><td>−0.01998</td><td>−0.02909</td></tr><tr><td>其他目标</td><td>+0.00308</td><td>+0.00045</td></tr><tr><td>全体目标</td><td>+0.00267</td><td>−0.00009</td></tr></tbody></table>
<p>单位为 nat / 目标词元。统一偏移与累计策略的低频差为 −0.00911，合并 95% 区间 [−0.01634, −0.00188]。两批各自点估计同向，C 单批区间跨零。全体上统一偏移相对原即时方案变化极小。判断下一个词是否落在低频组的二分类损失，偏移与累计之差的区间跨零。不能主张两者等价。</p>
<p>在低频且前文未出现的 3,167 处，将候选限制成低频且未出现的词元。累计减即时，预测集合的损失差为 −0.03331，集合内选词为 +0.00402，合计 −0.02929。这里的分解、K/V 交叉和输出偏移是观察到反转后的探索。需要换模型与独立数据复核。</p></details>

<details><summary>查看分组、门槛和证据边界</summary>
<p>模型为 DCLM 上的 R4 训练终点，51,000 步，119,709,696 个参数。单头，宽 1,024，同一块重复四次。冻结所有参数。四批打包序列互不重叠。每批 64 条，每条 4,096 个输入位置，评估其中与教师对齐的 2,048 个。A、B 用于探索，C、D 用于检验预先写下的方向。都来自同一留出库和同一模型。</p>
<p>按 GPT-2 词元在训练文件中的总出现次数排序。把出现过的非分隔符词元类型近等分为三档。各档按实际预测位置求平均。前文含当前位置，止于同文档可见边界。未出现只对这一段前缀成立。该划分不提供知识被直接教过几次的信息。</p>
<p>损失是正确词概率的负自然对数。每处减去同精度完整第四轮，再取平均。区间按打包序列聚类，使用配对 t 近似，属于逐项区间。两策略直接相减时按同一批位置计算。没有控制多重比较，也没有跨训练种子检验。</p>
<p>沿用整体额外损失 0.010 nat 的参考线。要求两批各自的区间上界都不超线。即时在 C、D 的上界为 0.00892 和 0.00751，达到整体要求。累计没有稳定通过。两者在低频目标上的平均代价分别为 0.07981 和 0.05983。原先没有给低频单设合格线。</p>
<p>模拟保留规则时仍预先计算全部张量。第三轮全部 KV 保留，第四轮同时可用的新版位置最多 16 个。对每个查询，每处只用一个版本，重新计算完整注意力。没有测 GPU 加速、总显存节省或训练效率。</p>
<p>另一个更宽松的实验允许每次查询重新取回 16 个新版 V。按第三轮分数选的效果好，但一整条序列用过的位置并集约占 94%。因此要区分“每次读哪些”和“始终留哪些”。并集也不能直接当成峰值。</p></details></section>
<section id="qkv"><h2><span class="num">03</span>末轮需要重新提问，还是重新整理内容？</h2>
<p><strong>先拆开两种保留规则。</strong> 固定 Q。让 K 和 V 分别选即时或累计。若 K 一直用即时，只改 V 为累计，低频损失降 0.01467。若 K 一直用累计，同样改 V，降 0.03242。更换 V 的保留位置确实起作用，作用大小也取决于 K。</p><p>以两种先后顺序的平均贡献计，V 为 −0.02355，K 为 +0.00357。两者相加还原 −0.01998。V 的贡献主要来自分给低频组的概率，无法据此认定 V 专门存了低频知识。</p><h3>如果整项退回上一轮呢？</h3><p>这次撤去 16 个位置的限制。让第四轮单独沿用第三轮的 Q、K 或 V。另两项保持第四轮原值。预测变差越多，说明这项新计算越难用旧版本替代。</p>
<figure><div class="wide">{qkv}</div><figcaption>全体位置退回 Q 的代价最高。低频组中退回 Q、V 的代价接近。Q 减 V 为 −0.00578，95% 区间跨零。退回 K 在低频组的区间也跨零。</figcaption></figure>
<p>同一套矩阵在不同轮接收不同输入。替换的是算出来的结果，权重一直共享。因此，<strong>保留新的 Q 和 V 有价值</strong>，还不能推出复制两套参数的收益。K 的旧版本可用，也不能据此删除 K。</p>
<p>这给组会里“粗条件先帮助定位，再读细节”的直觉加了一条限制。重新提问和重新组织内容都可能影响最后的预测。仅凭损失无法判定其中哪处是公共条件，更无法推出 V 的学习率该减半。</p></section>
"""
body+=f"""<section id="model"><h2><span class="num">04</span>Common 和 Long-tail 分别问什么？</h2>
<p>拿 1213 对话的口令题来讲。两处分部各有瓶子和钥匙，表中四个口令不同。问“Dale 分部的瓶子用什么口令？”换一张表，口令会重新抽取。</p>
<ol><li><strong>监督稀不稀？</strong> 这里数“Dale × 瓶子”被直接问过几次。在一遍 65,536 题中，每个分部都被问 8,192 次，每种物品都被问 4,096 次。32 个低频组合各问 32 次，96 个常规组合各问 672 次。差 21 倍。这些数字按原始联合题的一遍计。这里的长尾是少练的组合查询。口令随表变化，不能用它衡量事实记忆。</li>
<li><strong>计算能否复用？</strong> 查瓶子、钥匙和别的物品时，都可能用到“先认出 Dale”。削弱候选计算，多个物品的预测都变差。再从另一张表、另一件物品移入同一分部的线索，能恢复正确预测。错误分部和等幅随机替换做不到。这才支持该计算在这些问题中是 Common。</li>
<li><strong>哪些更新互相伤害？</strong> 换到固定规则任务。木工通常领锤子，在 Ivy 镇领指南针。学习例外后，测其他镇木工的损失变化。反过来，再测常规训练是否冲掉例外。能一起用的识别步骤也可能遭遇相反的更新要求。</li></ol>
<p class="insight"><strong>记住三个动词就够了。</strong> 数监督，换信息，试更新。一个低频问题完全可以借用公共计算。一个常见默认答案也可能阻碍学习例外。</p>
<details><summary>建模时保留哪三个量？</summary>
<p><strong>次数。</strong> p = n / N。分子为这条知识或组合被直接监督的次数。分母为事先指定的全部监督机会。自然文本只知道训练文件词元频率，另报为代理。教师特征激活频率是第三种统计。</p>
<p><strong>功能。</strong> 对每个组，先算去掉某个候选步骤后损失增加多少，再减去等幅随机扰动的代价。报告超过实质门槛且优于随机扰动的组占比。只有跨样例恢复正确功能，才进一步主张复用。组在干预前定义，不能按结果挑组。</p>
<p><strong>迁移。</strong> T(A→B) = 在 A 上更新一步后 B 的损失 − 更新前 B 的损失。B 使用留出例题。正值表示伤害。以同一起点、实际优化器和配对批次测均值、波动及反向迁移。小步 SGD 下，一阶项是负学习率乘以两组梯度内积。批量波动、曲率和自适应步长都可改变实际效果。平均重叠度无法单独决定是否值得拆开。</p>
<p>理论里的条件均值是给定基础信息和粗条件后，对细条件作加权平均。剩余量是每个细条件相对平均的概率差。随机口令任务如果连具体表格也平均掉，每个答案都可能等概率。模型却仍须在每张表里识别正确分部。保留表格、换问题，才能检验计算复用。</p>
<p>现行生成器还让干扰物与目标来自同一频组。低频可从另外 3 件中抽，常规可从另外 11 件中抽。若要归因给监督次数，须在固定测试表上轮换哪些组合少练，并配平干扰物的分布。只比较原来两组不足以隔离这个原因。</p></details>
<details><summary>与组会和 1215 计划怎样对齐？</summary>
<p>12 月 14 日主讨论 15:39–17:21 把 QK 匹配和 V 内容区别开。21:39–23:34 讨论已有背景能否帮助下一次读取。19:11 提到效率及强基线。12 月 15 日会前对接 13:02–16:53 要把可复用的公共功能与各轮具体作用接起来。</p>
<p>计划 H1 询问粗条件是否积累。还需追踪固定条件，分开 Attention 与 FFN 写回。H2 询问它能否改变下一轮选择，是计划的主判断。1213 方法线的 P0、P1 正在检验组合查询和条件交换。H3 询问选对之后 V 的内容是否重要。本次发现 V 难替换，但没有已知的正确证据位置，故只给出 H3 的线索。该线 E12 还要撤掉目标组合的提问和记录，检查能否复用其他格学到的查表步骤。只要答案在眼前表里，即使没练过这一格也可能查对。固定例外必须从训练中记住，属于另一个任务。P2、P3 的顺序和更新分配仍由原对话推进。</p>
<p>原来的 448 与 ≤16 指在指定容差下截断第一轮、第四轮 Q 的维数档位。本页 16 是允许保留新版的历史位置数。一个维度很低的查询仍可能需要随问题变化。这解释了为什么末轮 Q 的截断较容易，整个退回上一轮却很伤。</p>
<p>在探索面板 A/B 上，按教师低频特征等权求“累计减即时”后再减高频组，结果为 −0.00593 / −0.00723。先去掉每个目标词元 ID 的均值，差变为 +0.00302 / +0.00089。词的构成会改变这项比较，本文没有将其解释成低频语义的因果效应。</p></details></section>
<section id="novel"><h2><span class="num">05</span>论文可以主张什么？</h2>
<p><strong>按轮拆开 Attention 已有直接实验。</strong> {cite(4,'Foil')} 的 16 轮设置把训练损失从 2.548 降至 2.499，总参数也从 490.8M 增至 553.7M。{cite(28,'分轮低秩修正')} 给出了更省参数的对照。我们需要解释在同等预算下，究竟哪些更新值得分开。</p>
<p><strong>用上一轮挑位置也已有先例。</strong> {cite(2,'FlashLoop')} 用上一轮的注意力挑出重算列。{cite(34,'H₂O')} 保留近期与累计高关注位置。我们问的是保留哪一轮的版本。失去新版后仍读旧版。我们的切入点是解释为什么同一预算下，全体与低频词对两种策略的排序相反，以及低频损失下降能否经受组内选词检验。</p>
<p><strong>最值得借的实验来自 {cite(3,'LPT')}。</strong> 仍准后轮读取共享 KV，只在反向时切断这条梯度。作者五轮小模型在 20B 词元训练后的困惑度从 14.91 升到 33.21。说明这条回传在该设定下有用。直接堵住它有风险。训练初期规则相同，更新后权重和前向结果会分化。</p>
<p><strong>最值得借的反例来自 {cite(1,'跨轮查询移植')}。</strong> 在首轮错、第三轮对的合成题上，移植后轮 Q 救回 96.9%，随机供体救回 20.6%。换自然题后为 31.8% 和 23.6%。因此要把“恢复条件”与“带入答案或行号”拆开测，还要在真实文本上复核。</p>
<p><strong>公共主干加专门记忆也有先例。</strong> {cite(5,'分层记忆预训练')} 报告了稀有事实收益。其冻结主干试验中 FFN 记忆优于受测 KV 记忆。若没有等预算 FFN 或共享调步长对照，就难把学习收益归给 Attention。</p>
<h3>最值得检验的论文命题</h3>
<p class="lead">能跨任务复用的信息，能否继续共享读取，同时只把会伤害旧知识的那部分更新分开？</p>
<p>这条命题有清楚的失败条件。如果不拆分、只缩小共享更新就能同样快地学会例外，并同样好地保住旧知识，论文就不应宣称分离有独特收益。</p>
<ol><li><strong>先查是否有超出词频调整的收益。</strong> 固定同一输入、Q 和 K。只动累计独有位置的 V，先将它们退回旧版，再把新版相对旧版的变化换成别处的变化。比较同主题和异主题供体，配平位置、前缀长度、词形、改动幅度及原始难度。在题面预先确定、答案词频相近的配对题上，同时测组内损失和正确词相对低频错词的优势。统一平移在这个比较里严格抵消。若异主题同样有效，先查词表概率偏移。相比分更多频率桶，这个实验能改变解释，且可复用冻结模型。</li>
<li><strong>再接更新问题。</strong> 在同一个通过基础检索的循环模型上，用同一组例题测前向复用和后轮回传。对照完整回传、只断 K 或 V 的跨轮回传、共享且等更新量、等容量分轮修正。配对记录每一步对新旧题的损失影响。仅在已有方法线发现值得追踪的收益时再安排训练。</li>
<li><strong>最后报学习效率。</strong> 同一起点、同一训练序列和独立评估。固定旧知识损伤及整体质量门槛，比较达到并保持要求需要几次直接监督。另报失败比例、参数、计算量和时间。如强共享对照追平，则保留机制结果，停止宣称架构优势。</li></ol>
<p class="note">以上三步是 AI 建议。未执行这些新对照。当前只支持一个模型的前向效应，不能外推到所有语言模型，也没有新的训练加速倍率。</p></section>
<section id="papers" class="reading"><h2>原文对照</h2><p>2026 年 12 月 16 日上海时间整理。先读第一组和第 39 篇。每项分别列作者比较和我们能借的做法。预印本结论按作者报告引用。本文按问题选读，不能保证首创。阅读本页不需联网，跳转原论文需要联网。</p>{reading}</section>
<footer><p class="note">复核入口　Research_System / daily_research_reports / 1216 / loop_literature。图与交互表来自 pooled.csv、token.csv、decomposition.csv 和 bias.csv。探索分解见 results.csv、coverage.json 和 frequency.json。预先预测及追加比较见 small-model-moe / explore / 1216_loop_refresh。生成程序位于同项目 code / 1216_loop_refresh。</p><a href="#example">回到第一个例子 ↑</a></footer></main>"""
subset={p:{g:{k:x for k,x in rows.items() if k in ['instant16','cum16','cum-instant']} for g,rows in groups.items() if g in ('all','high','mid','low','high_seen','high_new','low_seen','low_new')} for p,groups in data.items()}
js='const scores='+json.dumps(subset,separators=(',',':'),allow_nan=False)+';\n'+"""
const by=id=>document.getElementById(id), form=by('choice'), panel=by('panel'), group=by('group');
const f=x=>x.toFixed(5).replace('-','−'), signed=x=>(x>=0?'+':'')+f(x);
function show(){
  const rows=scores[panel.value][group.value], d=rows['cum-instant'];
  by('support').textContent=panel.selectedOptions[0].text+'　'+group.selectedOptions[0].text+'　'+d.n.toLocaleString('en-US')+' 个位置';
  by('values').innerHTML=['instant16','cum16'].map((key,i)=>{
    const z=rows[key];
    return '<tr><td>'+['即时','累计'][i]+'</td><td>'+f(z.mean)+'</td><td>'+f(z.lo)+' ～ '+f(z.hi)+'</td></tr>';
  }).join('');
  const result=d.hi<0?'累计更好。':d.lo>0?'即时更好。':'区间跨零，暂不能定方向。';
  by('diff').textContent='累计减即时为 '+signed(d.mean)+'，配对区间 ['+signed(d.lo)+', '+signed(d.hi)+']。'+result;
}
form.hidden=false; form.onchange=show; form.onreset=e=>{e.preventDefault();panel.selectedIndex=0;group.selectedIndex=0;show()};show();
"""
(target/'index.html').write_text(body+'<script>'+js+'</script></body></html>')
