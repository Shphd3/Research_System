"""Build the offline H19 companion and its compact table from the recorded measurements."""
import os,csv
from pathlib import Path
L=Path(os.environ['SW_LOG'])
D=Path('daily_research_reports/1222/stage_write')
def table(file):return list(csv.DictReader(open(L/file)))
effects=table('effects.csv');age=table('age.csv');alignment=table('align.csv')
def fmt(row,key='delta',places=4):
    f=lambda k:f'{float(row[k]):.{places}f}'
    return f'{f(key)} [{f("lo")}, {f("hi")}]'
def arm(p,k):return next(i for i in effects if i['arm']==k and i['panel']==p)
def cell(p,k):return fmt(arm(p,k))
def fig(name):return '<div class="scroll">'+(D/(name+'.svg')).read_text()+'</div>'
def grid(labels,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{v}</th>' for v in labels)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def path(p,tag,j,t):
    return fmt(next(a for a in age if a['panel']==p and a['prep']==tag and a['lag']==str(j) and a['layer']==str(t)))
def al(p,key,contrast):
    return fmt(next(x for x in alignment if x['panel']==p and x['key']==key and x['group']=='low' and x['comparison']==contrast and x['metric']=='nll'),'estimate',5)
panels=['main','hold','long']
ids=[2,4,7]
stages=['A 内 · L1 → L2–3','A 到 B · L2 → L4–6','B 到 C · L4 → L7–9']
summary=[[s]+[cell(p,f'drop{t}_KF') for p in panels] for s,t in zip(stages,ids)]
heads=['省去写入后谁服务谁','主测 384 篇','复核 256 篇','长窗 128 篇']
with open(D/'decisions.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f);w.writerow(['bank_use','article_panel','docs','targets','arm','NLL_difference','CI_low','CI_high','decision'])
    for s,t in zip(stages,ids):
        for panel in panels:
            r=arm(panel,f'drop{t}_KF');assert float(r['lo'])>.001
            w.writerow([s,panel]+[r[v] for v in ('docs','targets','arm','delta','lo','hi')]+['保留写入'])
def write(s): (D/'index.html').write_text(s)
intro="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>一份 KV 能服务几轮？</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#fff;color:#17334a;font:17px/1.78 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}main{width:min(1040px,92vw);margin:3rem auto 6rem}h1,h2,h3{line-height:1.36;letter-spacing:-.02em}h1{font-size:clamp(30px,5vw,47px);margin:.32em 0 .6em}h2{font-size:26px;margin:2em 0 .6em;border-top:1px solid #becfd9;padding-top:1em}h3{font-size:20px;margin:1.7em 0 .2em}p{max-width:54em}a{color:#075e9c;text-underline-offset:.22em}label,small,.eyebrow{font-size:15px;color:#456478}strong,.eyebrow{color:#006a5f}.eyebrow{font-weight:700;letter-spacing:.09em}.lead{font-size:20px}aside{padding:.8em 1.15em;background:#eaf5f1;border-left:4px solid #007668;margin:1.2em 0}.scroll{overflow-x:auto;margin:1em 0}svg{display:block;width:100%;min-width:820px;height:auto}table{font-size:15px;white-space:nowrap;width:100%;border-collapse:collapse;text-align:left}td,th{padding:.6em .8em;border-bottom:1px solid #d3dee7}th{background:#eaf0f5}summary{cursor:pointer;color:#10568c;font-weight:bold}details{margin:.8em 0;padding:.6em 0}nav{display:flex;gap:1.25em;flex-wrap:wrap}code{font-size:.94em}small{display:block} @media(max-width:600px){main{margin-top:1.6em}h2{font-size:23px}body{font-size:16px}.lead{font-size:18px}}@media print{.scroll{overflow:visible}svg{min-width:0}table{font-size:10px}svg,table{break-inside:avoid}nav{display:none}}
</style></head><body><main>
<div class="eyebrow">KV 写入策略　/　H18 → H19　/　2026.12.22</div>
<h1>一份 KV 能服务几轮？</h1>
<p class="lead">保留 V7 Base 的 L2、L4、L7 写入。末段能容忍稍早的写入输入，但直接拿上一阶段的 KV 给它读，损失仍然很大。</p>
<p>12 月 21 日 KV 讨论第二部分 03:05，尚老师将星宇的问题明确为“几层 loop 一个 KV”。我们用自训 d384 的第 61,036 步衡量现有模型的依赖。决定间隔前，要分清三件事，状态是否够新、是否还需要本阶段的写入器、写好以后能否继续对准有用的内容。</p>
<nav><a href="#time">前移</a><a href="#skip">少写</a><a href="#age">提前取状态</a><a href="#match">键与内容</a><a href="#next">下一项判断</a></nav>
<small>所有损失为干预减对照的下一词负对数似然，单位 nat/目标词元。越低越好。方括号是按文章配对重抽的 95% 区间。手机上图表可以横向滑动。</small>
"""
s=intro+f"""
<h2 id="time">起点　D 要多接近 A？</h2>
<p>如果正常做法 A 的损失是 3.27456，我们允许替代方案的平均损失多 0.001，相当于困惑度多约 0.10%。还要检查样本波动。只有 <b>D−A 区间上界 ≤ 0.001</b> 才判保质。若区间全在 ±0.001 里才能说双向等效。第二道门槛另问解释力度，要求 D 追回 B 相对 A 损失的比例，其区间下界达到 90%。两个数都是事先约定的研究预算。</p>
{grid(['H18 · 第 15,259 步','用于写入的状态','何时开始读','相比 A 的预测增损'],[['A 原生','L6 结束','L7','0'],['B 提早生成','L5 结束，经 L6 输入处理','L7','+0.07061'],['C 同时提前读','与 B 完全相同','L6','+0.09450'],['D 修正输入处理','L5 结束，经 L7 输入处理','L7','+0.05136 [0.04707, 0.05560]']])}
<p>H18 用 1,024 篇、32,768 个目标，四组都写五次。D 在写入支路把历史混合的末槽也改用 L5 末态，仍运行完整 L6。它只追回 27.26% [22.04%, 32.09%]。按 B 的平均增损算，即使追回 90% 仍剩 0.00706，超过预算。两个门槛都没过。<a href="../write_timing/index.html">展开四条计算路径</a>。下文使用后期权重和其他材料，两次结果不能直接相减。</p>
<h2 id="skip">一　保留当前写入安排。直接少写一次，三个位置都超出预算。</h2>
{fig('stages')}
<small>上半图蓝色表示写入，绿色表示已有的复用。下半图只撤销一处写入。L4 服务 L4、L5、L6 共三层，其中两层复用。所有层都继续做查询、注意力和专家计算。</small>
<p><b>假设</b>　浅层频繁写、深层多复用。若这能直接决定写入，延长深层已有 KV 的使用范围应能保住预测。如果跨阶段直接替换大幅增损，就不能将这条经验当成可直接执行的规则。</p>
{grid(heads,summary)}
<p>主测、复核各用 128 个输入词元，每篇评末 32 个目标，分别是 12,288 和 8,192 个目标。长窗另用 512 个输入，4,096 个目标。三项主测的增损文章数为 347、384、384，分母均为 384。短文所有层看见相同历史范围。长窗 L4 若要读完整 L2，须额外保留 L2 在 256 词局部窗口外的内容，不能据此报净显存节省。</p>
<h3>用 B 段说明三种干预为什么不同</h3>
<p>把 L2 的键 K 和融合值 F 交给 L4 一次，测单次错用。再让 L4、L5、L6 都读它，仍生成 L4 原始值供未来融合，测整段错用。最后真正跳过 L4 的投影与融合，后续门删除该槽并按原编号归一，才测到少写。V0 是最初的逐词值，独立直读始终保留。换 K 也会改变这一路的读取权重。</p>
{grid(['主测增损','仅首层换读','整段换读','真正少写','旧输入重新写'],[[s]+[f"{float(arm('main',k)['delta']):.5f}" for k in (f'one{t}_{t}_KF',f'seg{t}_KF',f'drop{t}_KF',f'rewrite{t}_KF')] for s,t in zip(stages,ids)])}
<p>旧输入重新写指把上一写入点的标准化输入送给目标写入器，重新计算键、原值、门和后续可用的槽。L2 与 L1 同属 A，共用投影，主要还改变了融合。B 和 C 整段换读的损失差为 +2.30574 [2.21254, 2.40312]，重新写后变为 −0.17578 [−0.20434, −0.14710]。复核也从 +2.30542 变成 −0.18403。<b>排序会翻转</b>。此时 B 取早两层、C 取早三层，还需等间隔比较。</p>
<details><summary>分开换 K、换 F，或在原生复用处临时刷新，会怎样？</summary>
{grid(['整段替换','仅 K','仅 F','联合 K、F'],[[s]+[cell('main',f'seg{t}_'+c) for c in ('K','F','KF')] for s,t in zip(stages,ids)])}
<p>A 和 B 对旧融合内容更敏感，C 换哪一路都伤。联合结果有交互，不能把两列相加。B 只换 F 比两者一起换还多损伤 0.12141，说明错配本身可能有代价。</p>
{grid(['局部补写','主测','复核'],[[f'L{t}',cell('main',f'new{t}_KF'),cell('hold',f'new{t}_KF')] for t in (3,5,6,8,9)])}
<p>从本层输入经所属阶段投影，用最近写入点的门重新融合，替换最近的原值槽，只给当层读一次。五处都比原生复用差。这些层没有专为补写训练的门，不能推断重新训练的效果。</p></details>
<h2 id="age">二　相同间隔下，L7 比 L4 更能容忍较早的状态。</h2>
{fig('age')}
<p>同样早一层，L4 用 L3 的输入，L7 用 L6 的输入。仍由各自原写入器生成 KV，只改目标层一次读取。左图取早期的标准化输入。右图用目标层的 TokMix 混合当时已存在的状态，再做目标层归一化。既有历史 V 槽留在目标时点，故只能检验状态依赖。早取状态不等于省掉写入。</p>
{grid(['输入早几层','L4 增损，左图','L7 增损，左图','L4 减 L7，复核'],[[k,path('main','raw',k,4),path('main','raw',k,7),path('hold','raw',k,'4-7')] for k in [1,2,3]])}
<p>两种处理 × 三种间隔 × 两批网页，12 个 L4 减 L7 的区间都在零上方。这些比较重复使用同一模型和文章。所有 L7 方案仍然超出 0.001。若把 A 也算进来，早一层取标准化输入时 L2 的增损 0.06172 小于 L4 的 0.09943。改用目标层混合后 L2 的 0.48154 大于 L4 的 0.07555。<strong>全网从浅到深单调变化的证据不足。</strong></p>
<details><summary>为什么检查重复的历史槽？</summary><p>按 H18 的 D，把最后历史槽复制为前一个状态，三个单层损伤分别为 1.06719、0.06582、0.03866。若只混合实际存在的列表，L2 降为 0.48154。TokMix 会按来源数量缩放，因此重复一个槽会同时改变输入组成和尺度。不能把 L2 的差距全算到少一轮计算上。</p></details>
<h2 id="match">三　L9 仍靠键去找对位置的融合内容。</h2>
{fig('pairs')}
<small>上方用三个编号示意实际 64 个历史位置的轮换。下方使用真实 K7，分组依据是真实 K7 与候选 K9* 的重合度。主测最低四分之一为 96 篇、3,072 个目标，重合度均值 44.66%。</small>
<p>把历史的键向右挪一格。每个查询看到同一批分数，注意力熵、分母和这段总权重也不变，但权重落到了别的值上。让其中一路值跟着键挪，就能单独修复一路。V0 和融合值 F7 共享一张注意力表，F7 内部也可能含有 V0。</p>
{grid(['低重合组 · 真实 K7','主测 96 篇','复核 64 篇'],[[lab,al('main','K7',tag),al('hold','K7',tag)] for lab,tag in [('错开两路','wrong-base'),('只修复 V0','fixV0-base'),('只修复 F7','fixF-base'),('修复 V0 减修复 F7','fixV0-fixF')]])}
<p>低重合候选 K9* 也保留部分位置功能，错位后额外增加 0.01893 [0.00109, 0.03801]，复核 +0.02376 [0.00743, 0.04138]。但是未错位候选相对原生已增损 0.06396 [0.04721, 0.08229]。修复对应只能消除错位造成的损伤。不能声称两套键可互换，也不能删除 V0。</p>
<aside><b>真实网页例子</b>　前文有 “experienced horsemen”，后文出现 “She’s an experienced …”。原模型给下一词元 “ horse” 的概率为 69.11%。保持 L9 所有注意力权重不变，仅互换前文 “ horse” 与 “men” 的直读值，概率为 68.87%。只互换两处 F7，概率降为 35.18%。原生三次首选仍是 horse。这个后验例子定位到两个词元，不能说明模型掌握了语义绑定。</aside>
<details><summary>60% 重合到底在比什么？</summary>
<p>每篇每个 KV 头取词位 × 128 矩阵的前八个右奇异方向，平均主角余弦平方。键取旋转位置编码之后。星号代表额外计算的候选。原模型 L8、L9 都不重新写入。MMLU 16 科 512 道题前 32 词元，复算 K7 对 K8* 为 39.73%，K8* 对 K9* 为 61.28%，真正 K7 对 K9* 为 46.94%。另 256 题前 24 词元也是同方向。只测题干内部续写，未测答题准确率。</p>
<p>主测网页 K7 对 K9* 是 48.07%。换成候选键时，真实查询下中心化分数改变量的均方根均值 1.529，注意力总变差 0.475，两路加权内容相对误差 0.529，投影后为 0.569。重合度与预测增损的逐篇 Spearman 系数为 −0.002，复核 +0.053。主测中重合度、投影后误差与预测分布 KL 的相关分别为 0.047、0.416。后者需要做完计算，只适合解释。</p>
<p>给矩阵换行不改变其右奇异方向。即使重合度保持 100%，对应关系也可能被打乱。固定查询时，读出变化可分为 (a−a′)F′ + a(F−F′)，前项是重新分配权重，后项是读取的内容不同。两者都要经过门、输出投影和后续计算。分数和几何没有直接换算成可接受损失的公式。</p></details>
<h2 id="next">决策　如何区分模型需要写和训练教会它在这里写？</h2>
<p>保留五个原生写入点及每个词位的键与融合内容对应。下一项建议做等写入数的训练对照，L0 独立、每段首层写入固定，把额外一次写入分别给 A 的 L2、B 的 L5 或 C 的 L8。对齐数据顺序、窗口、总步数与参数预算，检查实际缓存和耗时。若额外写入移去深层后训练质量追平，当前冻结模型的依赖就不足以决定通用策略。该对照只决定额外一次写入给谁，跨阶段强制共享仍需另测。尚未启动训练。</p>
<small>主测按文章等权重抽 5,000 次，种子 122219，逐项区间不校正多重比较。H18 与 H19 使用同一次训练不同检查点。等间隔及分路修复均为后验诊断。首次重放及一次主测分组错误已归档，错误结果全部排除。下列相对链接在项目目录中可用，离线正文和三张图无需网络。</small>
<p><a href="../../../research/small-model-moe/main/problem_anchors/10_loop_mechanisms/H19_stage_write/anchor_cn.md">问题与测前判断</a>　<a href="../../../research/small-model-moe/main/explore/1222_stage_write/log.md">完整证据与复算</a>　<a href="decisions.csv">决策表</a>　<a href="../../../Projects/small-model-moe/code/1222_stage_write/run19.py">干预实现</a></p>
</main></body></html>"""
write(s)
