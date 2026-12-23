from pathlib import Path
import sys,json
L,D=map(Path,sys.argv[1:])
data=json.loads((L/'examples.json').read_text())
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>下一词值得重读吗？</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f9;color:#14283f;font:17px/1.75 system-ui,"Noto Sans CJK SC",sans-serif}main{max-width:1000px;margin:auto;padding:36px 20px 72px}
h1{font-size:clamp(30px,4.3vw,46px);margin:8px 0 14px;line-height:1.25}h2{font-size:24px;line-height:1.5;margin:0 0 12px}h3{margin:16px 0 6px;font-size:19px}p{margin:10px 0}
section{background:white;border-radius:14px;padding:clamp(16px,3vw,30px);margin:22px 0;border:1px solid #dee5ef}
.k{color:#17645e;letter-spacing:.06em;font-size:14px;font-weight:700}b{color:#214b99}small,.sub{font-size:15px;color:#4c6076}button{color:#25497f;background:white;border:1px solid #b7c7de;font:inherit;cursor:pointer;border-radius:8px;padding:6px 12px;margin:3px 6px 4px 0}button[aria-pressed=true]{background:#244a94;border-color:#244a94;color:white}
blockquote{margin:14px 0;padding:12px 16px;background:#f2f6fc;border-left:4px solid #3657b5;border-radius:4px}
aside{background:#e8f6f3;padding:15px 18px;margin:16px 0;border-radius:9px}svg{display:block;width:100%;height:auto}summary{font-weight:600;cursor:pointer}details{margin:14px 0}
.track{background:#e9eef6;height:14px;border-radius:6px;margin:3px 0 10px;overflow:hidden}.bar{height:100%;background:#3657b5}.r{display:flex;justify-content:space-between;gap:10px}.r strong{font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;font-size:16px;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:7px;border-bottom:1px solid #dce3ee}td:first-child,th:first-child{text-align:left}.scroll{overflow:auto}code{overflow-wrap:anywhere}mark{background:#ffeba9;padding:1px 4px}small{display:block}
@media(max-width:620px){body{font-size:16px}main{padding:20px 10px}h2{font-size:21px}.plot svg{min-width:670px}.plot{overflow:auto}td,th{white-space:nowrap}}
</style><main>
<div class="k">LOOP TRANSFORMER　/　12.21　/　冻结干预</div>
<h1>预测下一个词，值得再读一次吗？</h1>
<p>如果只能让一半的位置重读历史，V7 按查询方向变化选择，相对全重读的额外损失比随机选择低约 <b>46%</b>。按语料分配同样有帮助。两者谁更好，证据还不够。</p>
<section><h2>01　只改 L8 如何取得这一份内容</h2>
<p>模型读完新闻前文，准备猜下一个词元。第 7 层已经从历史取回一份内容。第 8 层拥有同一份历史记录，查询可以改变。我们在同一位置算两次。</p>
<p><b>A　重读</b>　用当前查询重新分配注意力，取回新的内容。<br><b>B　复用</b>　把前一层取回的两路内容交给当前层。</p>
<p>两条路径都执行当前层自己的归一化、门控、输出投影和专家计算，再执行 L9。比较同一个正确词元的概率，就能估计这次重新读取给最终预测带来多少帮助。</p>
<div id="buttons" hidden><button aria-pressed="true">人名换了搭配</button><button aria-pressed="false">短语原样重复</button><button aria-pressed="false">另一个反例</button></div>
<div id="sample" aria-live="polite"><blockquote>前文出现过 Calderwood。后文在 “A Brighton statement released on Friday said” 之后，模型需要预测姓氏的第一段 Calder。</blockquote><p>重读时概率为 43.43%，复用时为 8.74%。只把前文 Calder 所在位置的注意力权重调回 L7，概率降到 18.67%。</p></div>
<small>三个例子均来自 V7 Base 留出新闻，事后挑选用于理解。按第一个按钮复原。所有概率都来自全词表预测。</small>
<details><summary>为什么只调一个位置，其他位置也要变化？</summary>每个头的注意力总和为 1。把指定位置的权重调回 L7 后，剩余份额按 L8 的相对比例分给其他位置。把相同操作移到左邻和右邻，用两次的平均损失作对照。这里知道正确答案，可以找到它之前出现的位置。在线决策看不到答案。</details>
</section>
<section><h2>02　以前见过这个词，是否就更值得重读？</h2>
<p>要看它前面接的是什么。先限定正确词元在前文出现过。若连它前一个词元也一起出现过，就叫“词元对重复”。例如 <b>Electoral Committee</b> 之前也在一起。若早先是 gives Calder，后来是 said Calder，就叫“新搭配”。</p>
<p>同语料、同一目标词元、另一模型预测难度在同一档时，词元对重复组的重读收益比新搭配组低。V7 低 0.0264，V6 低 0.0407 nat/目标。这是分组关联。</p>
<h3>局部干预能否找到参与这次预测的历史位置？</h3>
<p>只看目标在前文恰好出现一次、两侧都有邻居的情况。图中点在零右边，说明调回旧权重比改邻居更伤，支持当前权重起了作用。零左边则表示调回旧权重相对更有利。</p>
<div class="plot">LOCATION_SVG</div>
<p>V7 在两组中方向相反。V6 只复现了词元对重复时旧权重有利。邻居和目标的改动幅度有差别。事后按语料和改动幅度分档，主要判断保持。局部干预和整体复用改动的范围不同。</p>
<aside>“可以从前文复制”只是一种解释。我们改变了读取权重，还没有证明模型理解了人物身份或指代。</aside>
</section>
<section><h2>03　推理时还不知道答案，怎么选？</h2>
<p>V7 的候选规则先算出 L8 的 Query，再与 L7 的 Query 比方向。若变化大，就优先重读。这个决定发生在用 Q 和所有历史 K 算分数之前。按语料的对照则用校准集的平均收益排序，优先给收益更高的语料。</p>
<div class="plot">POLICY_SVG</div>
<p>读图时越靠左越好。按 Query 减损 0.00606，较随机少 46.2%。比按语料少 0.00157，配对区间为 [−0.00099, 0.00410]，不能判断谁赢。强制每类文本分别重读一半，按 Query 仍比随机少损失 0.00438。</p>
<div class="scroll"><table><tr><th>V7 留出数据</th><th>目标数</th><th>按语料重读比例</th><th>按 Query 重读比例</th></tr>
<tr><td>网页</td><td>4096</td><td>0%</td><td>36.5%</td></tr><tr><td>新闻</td><td>4096</td><td>14.8%</td><td>39.6%</td></tr><tr><td>百科</td><td>4096</td><td>100%</td><td>62.1%</td></tr><tr><td>数学续写</td><td>2880</td><td>100%</td><td>66.8%</td></tr></table></div>
<p>被选位置中有 47.0% 重读后正确词概率提高，未选位置也有 46.8%。差别主要在平均收益大小。按 Query 选中的 7584 个位置中有 516 个重读获益超过 0.5 nat，未选位置有 195 个。选中组的负面极端也更多。</p>
<details><summary>如何计算与复核</summary><p>951 篇选规则，948 篇评估。每篇在 128 个历史词元后预测 16 次。每个查询序号横跨 948 篇文章，在 474 篇中重读。分数为 8 个头的 1 − cos(Q7,Q8) 的均值。比较按已知语料、简单词面和随机分配。随机与同分打平按期望计。先前已看过各语料总体结果，本次只对规则选择留出。固定分配，按语料分层重抽文章 5000 次。</p>
<p>V6 Mix 第 30518 步选中另一条规则，沿用 L7 读出后，L8 注意力更新范数占残差范数的比例。相同预算，随机 0.01125，按语料 0.00668，按这一比例 0.00641。V7 Base 第 6000 步和 V6 训练阶段不同。本文没有测长上下文和真实用时。</p></details>
</section>
<section><h2>04　给导师的结论能说到哪里？</h2>
<p>同一语料里也能利用模型状态分配重读次数。值得继续研究按位置选择读取。是否据此分配专家、能否在新文本上超过语料规则、能否真正节省时间，都需要另外验证。</p>
<p>同一人物、同一问题，只交换两人的地点。要求模型在交换前后都选对密码。V7 两套写法只有 8/1024 和 9/1024 对通过。单事实复述两套都是 1024/1024。直接把人名和密码绑定也只有 117/1024 和 213/1024。模型连这种题的基本能力都没过关，不能从重读增损推出“两跳推理”。</p>
<small>实验记录位于 research/small-model-moe/main/explore/1221_when/。对照见 policy.csv、matched.csv、patch.csv、relations.csv、examples.json。图中误差线为按文档重抽的 95% 点区间，未覆盖多种子差异。此页内含全部图文和交互，可离线打开。</small>
</section></main>
<script>
const cases=CASE_DATA;
const desc=['Calder 是 Calderwood 的第一段。复用时首选 that，重读后首选 Calder。','前面也出现过 Electoral Committee。两种办法都答对，旧读出让模型更有把握。','重读明显帮助预测 laboratory，但只改回前文这个词的权重几乎没有损伤。读别的位置可能同样重要。'];
let buttons=document.querySelectorAll('button');
function display(i){
const a=cases[i],p=a.prob;
buttons.forEach((b,j)=>b.setAttribute('aria-pressed',i===j?'true':'false'));
const bars=[['正常重读',p.A],['沿用 L7 读出',p.B],['只调回前文目标位置',p.same],['只调回左邻',p.left],['只调回右邻',p.right]];
document.getElementById('sample').innerHTML='<blockquote>前文片段　…'+a.prev+'…<br>当前片段　…'+a.context.split('\\n').pop()+' <mark>'+a.token+'</mark></blockquote>'+bars.map(([n,v])=>'<div class="r"><span>'+n+'</span><strong>'+(v*100).toFixed(2)+'%</strong></div><div class="track"><div class="bar" style="width:'+v*100+'%"></div></div>').join('')+'<p>'+desc[i]+'</p><b>重读收益 = ln('+(p.A*100).toFixed(2)+' / '+(p.B*100).toFixed(2)+') ≈ '+a.G.toFixed(3)+' nat</b>';
}
buttons.forEach((b,i)=>b.onclick=()=>display(i));document.getElementById('buttons').hidden=false;display(0)
</script></html>"""
for name in ('policy','location'):
    html=html.replace(name.upper()+'_SVG',(D/(name+'.svg')).read_text())
(D/'index.html').write_text(html.replace('CASE_DATA',json.dumps(data,ensure_ascii=False)))
