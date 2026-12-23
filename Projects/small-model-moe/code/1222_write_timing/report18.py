from evaluate import L,O,arms
from pathlib import Path
from html import escape
import os,math,csv,json
T=Path(os.environ['TW_FIG'])
def records(s):return list(csv.DictReader(open(L/(s+'.csv'))))
es=records('effects');arm=records('arms')
examples=json.loads((L/'examples.json').read_text())
def num(x,pc=False):return f'{100*float(x):.2f}%' if pc else f'{float(x):.5f}'
def ci(x,pc=False):return f"{num(x['mean'],pc)}　[{num(x['lo'],pc)}, {num(x['hi'],pc)}]"
def table(header,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in header)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table></div>'
def fig(name,caption):
    return '<figure><div class="scroll">'+(T/(name+'.svg')).read_text()+'</div><figcaption>'+caption+'</figcaption></figure>'
def display(s,p):
    return {e['metric']:e for e in es if e['step']==s and e['panel']==p}
g=display('15259','main')
def sample(x,prefix):
    return f'<h3>{prefix}　<small>文章行号 {x["row"]}，目标位置 {x["target_index"]}，从 0 起计</small></h3><blockquote>…{escape(x["prefix"])} <b>{escape(x["target"].strip())}</b></blockquote>'+table(['条件','第一候选','真实下一个词的概率','损失'],[[k,escape(x['first'][k].strip()),num(math.exp(-x['nll'][k]),True),num(x['nll'][k])] for k in ['A','B','C','D','Past','Self']])
summaries=[]
panels=[]
for i,(s,p) in enumerate([('15259','main'),('15259','confirm'),('30518','main'),('30518','confirm')]):
    r=display(s,p); a=[x for x in arm if x['step']==s and x['panel']==p]
    label=f"第 {int(s):,} 步 · "+('主测 512 词元' if p=='main' else '复核 1,024 词元')
    summaries.append([label,num(r['C-A']['mean']),num(r['D-A']['mean']),ci(r['recovery'],True)])
    content=table(['条件','平均损失','相对 A 增损和 95% 区间','首选改变','由对变错','由错变对'],[[x['arm'],num(x['mean']),ci(r[x['arm']+'-A']) if x['arm']!='A' else '参照',x['changed'],x['broken'],x['fixed']] for x in a])
    content+=table(['配对差','估计及 95% 区间','增损文章数'],[[k,ci(r[k]),r[k]['docs_positive']] for k in ['B-C','B-D','D6-D','Drop-D','Past-Self']])
    panels.append(f'<div class="panel" id="set{i}"><h3>{label}</h3><p>{int(a[0]["docs"]):,} 篇，{int(a[0]["targets"]):,} 个预测位置。D 的恢复率为 {ci(r["recovery"],True)}。</p>{content}</div>')
page=f"""
<header><div class="eyebrow">H18　/　Loop Transformer　·　KV 写入策略</div>
<h1>为什么值得等 L6 算完再写 KV？</h1>
<p class="lead"><strong>当前 V7 保留 L7。</strong>把最后一次写入提前到 L6，平均每词元多损失 0.09450 nat。拿早一层的状态，按 L7 的方式整理，只追回 27.26% 的损失。最值得追问的是，后面的词在读取历史时，为什么依赖这一次更新？</p>
<p class="meta">2026 年 12 月 22 日　·　恒杰 V7 Base d384　·　冻结模型　·　主测 1,024 篇，32,768 个目标</p></header>
<nav><a href="#why">研究起点</a><a href="#route">四条路径</a><a href="#near">多近算近</a><a href="#past">历史与当前</a><a href="#sample">词例</a><a href="#tests">复核数据</a></nav>
<section id="why"><h2>01　为什么换了这么多次表征，还不能决定写入位置？</h2>
<p>尚老师在 12 月 21 日 KV 讨论第二部分 03:05 问，几层 Loop 共用一份 KV？13:20 又要求给恒杰的现有设计找依据。写入策略需要我们选一个动作。先固定写入次数，只比较最后一次写在 L6 还是 L7。</p>
{table(['走到哪一步','获得的证据','还差哪一步'],[
['旧 KV 能补出深层 KV 吗','H16 用旧记忆预测 L7 的键和融合值，只换前 128 词，平均增损 0.03588。','只知道这个预测器补不全，不知道要等到第几层。'],
['共用 KV 还要继续算吗','H16 跳过 L8 增损 0.48889，沿用上一轮读出、保留加工增损 0.02113。','计算有价值与写入有价值需要分别衡量。'],
['末次写入可否提前','本次把 L4 到末次写入的间隔从 3 层改为 2 层。','找出等一轮和多用一轮各自带来的影响。']])}
<p class="note">前两行各为 1,024 篇 × 32 个目标的旧实验，干预与文章集合不同。仅用于解释选题，不与本轮直接相减。</p></section>
<section id="route"><h2>02　生成得早和用得早，分开测</h2>
<p>L 指展开层。原版在 L0、L1、L2、L4、L7 写入。L6 正常读取 L4 留下的键和值，随后由专家加工。到 L7，才有机会将这次加工结果写入给后续词位读取的记忆。前移后仍然写五次。</p>
{fig('paths','先看 B 与 C 共用的橙色记忆，再看 B 与 D 共有的早期输入。箭头绕过灰框表示这份新记忆暂存到 L7 才启用。所有层都运行。')}
<p><b>本轮假设</b>　等 L6 算完再写，能给后续读取留下更合用的结果。若 C 稳定胜过 A，就推翻当前模型保留 L7 的预测。</p>
<p><b>竞争解释</b>　训练时 L7 的写入器一直配合 L6 算完的状态，L6 的查询一直配合 L4 的记忆。即使模型只是改变了表示方式，提前写也可能出错。</p>
{table(['比较','只改什么','预测损失差及 95% 区间','认识更新'],[
['B − A','同到 L7 启用，用较早状态生成',ci(g['B-A']),'早生成的记忆较难被后续层使用。'],
['C − B','同一份早生成的记忆，让 L6 立即读',ci(dict(mean=-float(g['B-C']['mean']),lo=-float(g['B-C']['hi']),hi=-float(g['B-C']['lo']))),'提前使用还多付一笔代价。'],
['C − A','完整前移一层',ci(g['C-A']),'872/1,024 篇增损。保留 L7。']])}
<p class="formula">前移净代价 = 早生成的代价 + 早启用的代价<br>0.09450 ≈ 0.07061 + 0.02390</p>
<p>这个等式把相同文章上的差值沿 B 拆开。两段都允许后续层自然响应。它们各自依赖接收条件，不能当作两种独立的语义量。</p></section>
<section id="near"><h2>03　把早期状态交给 L7 自己处理，能补回来吗？</h2>
{fig('branch','沿上面的线看，A 和 D 都将真实 L6 输出传给后续计算。沿下面的线看，D 只让写入器回到 L6 开始前，其他通路不动。')}
<p>在 B 中，写入器收到 L6 自己准备的输入。D 保留同一阶段的原料，却用 L7 对历史状态的混合方式和归一化。为避免偷偷用到 L6 的计算结果，写入支路的当前状态和历史列表末槽都换成 L5 末态。D 与 A 一样到 L7 才启用。</p>
<p>我们在测前定了两个互补的标准。它们是本次工作的选择，不能当作通用常数。</p>
{table(['问题','预设门槛','实测','判断'],[
['质量能接受吗','D−A 区间上界 ≤ 0.001',ci(g['D-A']),'即使看下界，也超过预算。'],
['追回大部分了吗','恢复率区间下界 ≥ 90%',ci(g['recovery'],True),'有恢复，但远未补足。']])}
<p>0.001 nat 沿用 H16 的质量预算，约等于容许困惑度增加 0.10%。这一关允许 D 比 A 好。只有区间完全落在 ±0.001 里面，才说双向等效。90% 是要求最多还剩十分之一的原损伤。</p>
<p class="formula">恢复率 = (B − D) / (B − A)<br>≈ (3.345168 − 3.325916) / (3.345168 − 3.274558) = 27.26%</p>
<p>这里的分母是提前生成造成的损失。B 和 D 都在 L7 启用，故用 B 作参照。若 B−A 区间下界不超过 0.001，就不解释这个比例。恢复率没有测量语义信息的百分比。</p>
<form id="demo" hidden><h3>自己算一次　<small>教学算例，非实测</small></h3>
<label>设 B 比 A 多损失 0.020。拖动 D 的剩余增损 <input id="delta" type="range" min="0" max="0.02" step="0.0005" value="0.002"></label><br><output id="answer"></output> <button type="reset">复原</button></form>
<p class="note">若 B 多损失 0.020，D 多损失 0.002，点估计已追回 90%，却超出 0.001 的预算。正式判断还要看区间。</p></section>
<section id="past"><h2>04　哪部分记忆被换掉时，预测最受影响？</h2>
{fig('effects','横轴是相对原版 A 的平均增损，单位为 nat/词元。点越靠右越差。横线为按文章配对重抽得到的 95% 区间。最下两行把 D 拆到不同词位。')}
<p><strong>只替换已读过的历史词位</strong>，当前词位仍用原版，增损 0.04625。<strong>只替换当前词位</strong>，历史仍用原版，增损 0.00296。两者之差为 {ci(g['Past-Self'])}。这把研究对象缩小到后续查询所读的历史记忆。</p>
<p>历史包含许多词，当前位只有一个。它们共用注意力分母，不能把两项损伤相加或当作每个词的贡献。Self 也超过了质量预算，不能直接省掉。</p>
<p><b>另外两项反证。</b> 如果 D 的问题主要是重复使用 L5 槽，删掉重复槽应明显改善。实际 Drop 比 D 多损失 0.00185。若 D 的内容适合早读，提前启用它应有收益。实际 D6 比 D 多损失 0.01980。两种处理都没能让前移成功。</p></section>
<section id="sample"><h2>05　看两个真实词，避免把平均规律套到每一句话</h2>
<p>粗体为真实下一个词，模型只看其左边。两个案例按预先规定从首选改变的位置取出，展示相反方向，不估计总体效果。Past 和 Self 分别只替换历史与当前词位。</p>
{sample(examples['lost'],'从命中变为失误')}
<p>原文接 of。D 让 that 排到了第一。单改历史或单改当前位置都没翻转，这也是为什么两个局部效应不能简单相加。</p>
{sample(examples['fixed'],'从失误变为命中')}
<p>原文接 though。D 提高了它的概率，提前到 L6 启用后第一候选又变回 if。一个词位上更合适的写入内容，不保证适合所有读者。</p>
<p>全部 32,768 个目标中，D 有 724 个从命中变为失误，504 个反向改变。首选改变还包括两边都错的情况。上述位置是续写概率的证据，不足以说明推理关系发生变化。</p></section>
<section id="tests"><h2>06　换文章、换训练阶段，判断还成立吗？</h2>
{table(['比较范围','前移 C−A','残留 D−A','恢复率和 95% 区间'],summaries)}
<p>主测和复核共 1,536 篇独立选取的文章、49,152 个目标。两个检查点用同一批目标，来自同一次训练。不能当成独立训练重复。两份材料的文本和长度一起变化，也不能认定长度导致差异。</p>
<div id="switch" hidden><label>查看完整实测数据　<select id="pick"><option>15,259 步 · 主测</option><option>15,259 步 · 复核</option><option>30,518 步 · 主测</option><option>30,518 步 · 复核</option></select></label> <button id="first">复原</button></div>
{''.join(panels)}</section>
<section><h2>07　下一步只解决一个问题</h2>
<p><strong>不重新读取邻词，只用每个词自己在 L6 之前已有的状态，能否预测出后续查询需要的历史 KV？</strong></p>
<p>现有结果支持冻结模型保留 L7。最强的另一种解释仍然成立。L6 可能把已有线索换成 L7 熟悉的表示，尤其是键的变化会影响两条值路径，未必生成了新关系。</p>
<p>建议先在独立文章上学习同等容量的逐词映射，分别从 L5、L6 末态预测原版写入输入。只替换严格历史位置，固定当前位，比较未参与拟合的文章。若早态适配后保住质量，就有理由尝试让较早状态承担写入。若只有晚态通过，说明这类局部映射仍不足，再定位键与值的差别。即使早态通过，也需单独验证提前启用的读者和总成本。此项未运行。</p>
<p>要区分自然形成的层间分工与训练安排塑造的分工，最终需要在可比预算下换写入位置重新训练。本轮没有改动任何在训模型，写入次数和 KV 数量都没减少。</p></section>
<footer><details><summary>数学定义、重放方式与复算入口</summary>
<p>每个词元的写入输入是本层注意力前，将上轮残差与同词位历史状态按 TokMix 权重组合，再进行 RMS 归一化所得的 384 维向量。三组和 D 都沿用 L7 的 K、V 投影、键归一化、旋转位置编码及五来源门。融合值是 V0、V1、V2、V4、新 V 的逐头加权和。K 与融合值各 4 头 × 128 维，另有 V0 直读。8 个查询头。L6、L8 有 256 词窗口，L7、L9 读因果全窗。</p>
<p>各篇取末 32 个真实目标的负对数概率，先篇内平均，再跨篇等权。按文章成对重抽 10,000 次取分位区间。恢复率在每次重抽后以均值差相除。实测区间逐项给出。主比较固定为 C−A。技术校验用完整前向对照选定预测位置的重放，未用后文构造候选。模型用 FP32 冻结重放，不主张与训练混合精度逐位一致。</p>
<p>来源为 12 月 21 日 KV 组会第二部分 03:05 与 13:20，H16 P4c、P2 与 P3 及 H18。工作区记录位于 research/small-model-moe/main/explore/1222_write_timing/，判据在 protocol.md，统计在 effects.csv、arms.csv，逐篇值见 articles.csv。代码在 Projects/small-model-moe/code/1222_write_timing/。原数组在 MoE_Router/experiments/1222_write_timing/。当前页面内嵌所有图与四个面板，不依赖外部文件。</p></details></footer>"""
Path(os.environ['TW_OUT'],'body.html').write_text(page)
