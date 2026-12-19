const fs=require("node:fs");const {render,make,save,page,json,figureData,blocks,a,r}=require("./chart.cjs");

const title='同一套 Attention，哪些计算要共用，哪些更新会冲突？';
const select=(id,opts,def)=>`<select id="${id}">${opts.map(([k,t])=>`<option value="${k}" ${k==def?'selected':''}>${t}</option>`).join('')}</select>`;
const proj=(id,b)=>select(id,blocks.map(b=>[b,b]),b);
const panels=(id)=>select(id,[[0,'原面板 A'],[1,'复核面板 B']],1);
const body=`<header><div class="eyebrow">组会讨论　/　共享计算与长尾学习</div>
<h1>${title}</h1>
<p class="lead"><strong>先看一道例外题。</strong> 木工通常领锤子。Glen 镇却规定木工领针。模型要理解“木工”，也要看见“Glen”。如果下一步继续学别处的木工领锤子，刚才那道题还答得好吗？</p>
<nav><a href="#case">城镇干预</a><a href="#loop">循环轮次</a><a href="#real">自然问答</a><a href="#next">会后取舍</a></nav></header>
<section id="case"><h2>常规题会把例外推回默认答案吗？</h2>
<p>在随机种子为 12152 的世界中，Glen 木工的例外答案在混训时出现 11 次。测的是整条条件规则得到的监督。针还可能是其他职业的常用物品。</p>
<div class="example"><small>原题中的第一种措辞 · 只给模型看空格之前的文字</small><p lang="en">In Glen , the carpenter visits the depot and receives the <strong>____</strong></p>
<p>原模型首选 <b>needle</b>。删掉第二层 Q 中在常规语料上高频响应的八对方向，首选改成 <b>hammer</b>。同秩随机删除仍答 <b>needle</b>。这是一个选来解释机制的例子。</p></div>
<p><strong>改成很小的一步。</strong> 取另外九个镇的常规木工题。让模型沿着降低这些题损失的方向更新 Q。Glen 的“针”损失增加 0.002414。换成同九个镇、同题量的其他常规职业，平均变化 −0.000008。两次仍答“针”。</p>
<p>在四个世界逐一重复。每次只改第二层的一个矩阵，位移长度均为 0.001。换职业时也排除把该例外答案当默认物品的职业。每题做八组匹配对照。这里只看同一起点的单步变化。</p>
<label>计入哪些题　${select('start',[['all','所有例外'],['correct','仅原先答对的措辞']],'all')}</label>
<figure><div id="cfig" class="scroll">${a}</div><figcaption>横线两端比较同一道题。橙点越靠右，学习同职业常规答案后，这条例外越难答。窄屏可以横滑。</figcaption></figure>
<p>V 的差异在 4 个世界分别覆盖 39、38、40、38 条规则，每个世界 42 条。合计 155/168 条。在原本答对的 209 个措辞中，194 个的默认答案相对真值的分数上升。单步没有改变首选答案。</p>
<p class="callout">固定城镇和题量后，<b>更新在强化哪条竞争规则</b>，比只说“它来自常规题”更有用。职业线索和物品标签仍然绑在一起。没有单独识别职业语义。</p>
<details><summary>这些诊断能说明多少？</summary>
<p>两层、四头、宽 96 的 Dense 模型。12 镇 × 16 个职业。常规 150 项，例外 42 项。40,960 句混训中有 1,024 句例外，按排名的 −0.8 次幂抽取。三种常见措辞在规则内平均，第四种未训练措辞另列。</p>
<p>旧混训结束后又喂了 128 步常规题。可恢复的四个终点常规正确率均为 100%，例外正确率为 50.0%、57.9%、19.0%、38.9%。都未达到 70% 准入线。故意保留这些结果作后期诊断。四个世界是重复单位，同一规则的三种措辞不独立。</p>
<p>每次从原参数重新出发。对来源常规题物品位的交叉熵求平均梯度 g。实际改动为 −0.001 g / ‖g‖。这测方向，普通 SGD 还会受梯度大小影响。原答对组只选干预前就答对的措辞。</p></details>
<h3>哪种“公共”定义能找到有用的计算？</h3>
<p>先从常规题里提名。F 看输入经常强响应，E 看输入平均平方响应，S 看权重的奇异值，T 看不同常规批次的梯度是否一致。各自取前八对方向。只删一次，分别测常规和例外。</p>
<label>城镇模型第二层　${proj('townblock','Q')}</label>
<div id="town">${render.details('Q')}</div>
<small>ΔL 为物品答案的额外损失，越大越依赖。最后一列对例外使用逐位置等长随机扰动，取八次平均。“随机”行随机抽八对奇异方向。原模型例外正确率 41.5%。</small>
<p>常规题的正确率已经饱和。要同时看置信度和答对率。一个候选方向被两边调用，仍可能出现一侧的更新损害另一侧。</p></section>
<section id="loop"><h2>用同一套权重做四轮，哪轮最怕少几维？</h2>
<p>把 Q 理解为要找什么，K 为拿什么匹配，V 为要读的内容，O 为如何把读到的东西写回去。循环四次，四块权重都不换。我们只在指定的一轮临时删除小奇异值对应的部分，然后让模型照常算完。</p>
<p>每块都是 1,024 × 1,024。按奇异值平方占比的熵取指数，参数有效秩为 Q 421.5、K 397.3、V 619.8、O 538.8。这个数字只和权重有关。换轮次后，答案对同一批方向的依赖可以变。</p>
<div class="controls"><label>序列 ${panels('panel')}</label><label>分组 ${select('grp',[['all','整体'],['high','高频特征'],['middle','中频特征'],['low','低频特征']],'all')}</label><label>允许新增 ${select('tol',[['0.005','0.005'],['0.010','0.010'],['0.020','0.020']],'0.010')}</label></div>
<figure><div id="rfig" class="scroll">${r}</div><figcaption>先比较同一行的两条柱。再看 V 与 Q、K。可以切换容差和特征分组。短线是按打包序列配对重抽的近似 95% 范围，重合成一个点时不画。</figcaption></figure>
<p>第四轮 Q 留 16 维是网格上的最低档。复核面板损失增加 0.00967。把 Q 置零，允许看到的位置全部等权，损失增加 0.04196。末轮仍需要选择位置。</p><p>低频组按另一个模型中的特征激活频率分组。它与高频组能落在同一个词位。两批序列中，V 在高、低频组的主门槛都为第一轮 704 维、第四轮 576 维。第四轮 Q 在低频组分别需要 128 和 16 维，波动较大。这里的低频只描述上下文，原训练中见过几次这条知识仍然未知。</p>
<h3>控制能量，判断差异来自哪里</h3>
<p>固定各块保留约 95% 的权重能量。测删减前后真实输出差的长度。做两道对照。先把同样大的改动换成随机方向。再沿原来的删减方向，把改变量设成每个位置原输出长度的 10%。</p>
<div id="ph">${render.phaseTab(1)}</div>
<small>与上方共用面板开关。此表始终统计整体。输出有效秩按各轮原生输出的中心化协方差计算。输出改动为每个位置相对改变量的均值。后三列为每目标新增 nat。</small>
<p id="phaseNote">PHASE_TEXT</p>
<details><summary>阈值、分母和可推断范围</summary>
<p>在 DCLM 留出库中，两个面板各 64 条打包序列。每条从 4,096 个位置中抽取 2,048 个对齐词位，共 131,072 个目标。两个面板序列编号不重合，仍来自同一旧库。原模型损失分别为 4.0771、4.0157。</p>
<p>教师为 Qwen3-0.6B-Base 零基第 27 层 MLP 输入，稀疏自编码器宽度 30,000，每位置保留 32 个特征。合格特征按校准频率取前后 20%。先平均同一特征的所有激活位置，再给每个特征等权。两面板低频各 3,802、4,103 个，高频各 5,819、5,812 个。整体则逐位置等权。</p>
<p>保留最大 k 个奇异值对应的成分。ΔL 是截断后的负对数似然减原值。只要该档及所有更高的统一实测档都通过就计入。它依赖基底、任务和容差。不能据此断言模型只需这些参数。更不能直接推得合适的训练步长。</p></details></section>

<section id="real"><h2>真实文本中，常用计算一定能帮到两项任务吗？</h2>
<p>同一页里给两段介绍。问 <i>Gone for Good</i> 的作者，原文支持 Harlan Coben。若交换两段的作者，问答就要改答 David Sedaris。若明确要求照抄 Harlan Coben，证据换了也要照抄。每种情况再把段落前后倒置。</p>
<p>先用三个独立文本分片各 256 篇，为 Qwen3-0.6B-Base 的第 19 层选方向。再在上述两项任务中，各删八对。268 个事实分成 134 对。下表的“四次答对”要求两种证据 × 两种顺序，整串目标词元每一位都排第一。</p>
<div class="controls"><label>第 19 层 ${proj('qblock','O')}</label><label>热度 ${select('split',[['all','所有题'],['common_eval','高热度'],['tail_eval','低热度']],'all')}</label></div>
<div id="qat">${render.qaTab('O','all')}</div>
<small>ΔL 先平均一个答案内的词元，再对题目等权。四次答对只考核参考答案长度内的词元，未检验停止符。热度不代表实际训练曝光。第 19 层按零起算。</small>
<p><strong>换到 Q 看 F 行。</strong> 问答通过数从 93 增加到 116，但平均损失的点估计增加 0.0111，区间跨零。过线题数和平均置信度可以朝不同方向变化。换回 O 看 F 行，问答和复制各有 5、6 道原本通过的题掉出，没有新增通过题。</p>
<p>AMPLITUDE_TEXT</p>
</section>
<section id="next"><h2>会后先决定什么</h2>
<p>建议保留三个独立问题。哪些计算在多种任务里有用？哪条规则在训练中很少得到监督？哪一种更新会把它推向错误答案？这三个问题的答案可以同时落在同一个位置。</p>
<p>下一项先做同镇、同职业、同曝光的对照。让一版低频规则顺着职业默认答案，另一版与之冲突。再改变曝光。保留混训结束时的权重。在相同起点比较常规续训后的例外损失。若只在冲突版出现持续伤害，考虑隔离冲突更新。若两版都受损，优先检查曝光和保持能力。</p>
<p>参数有效秩、截断代价和一步迁移还无法给出最优学习率。要验证 V 是否需要较小步长，仍须测相同方向上的平均梯度、批间波动和曲率，再从同一起点比较步长。</p></section>
<footer>讨论依据为 12 月 15 日对接 10:11、13:02–16:53，以及 12 月 14 日主讨论 16:39–17:21。这里是冻结模型诊断。设计、解释和会后建议由 AI 整理，待研究者判断。</footer>`;
const script=`const render=(${make.toString()})(${json(figureData)});
const el=id=>document.getElementById(id), value=id=>el(id).value;
function update(){
  el('cfig').innerHTML=render.conflictFig(value('start'));
  el('rfig').innerHTML=render.rankFig(+value('panel'),+value('tol'),value('grp'));
  el('qat').innerHTML=render.qaTab(value('qblock'),value('split'));
  el('town').innerHTML=render.details(value('townblock'));
  el('ph').innerHTML=render.phaseTab(+value('panel'));
}document.querySelectorAll('select').forEach(n=>n.onchange=update);update();`;
const css=`.eyebrow,nav{font-size:.93rem;color:#175c80;font-weight:650} nav,.controls{display:flex;gap:.7em 1.25em;flex-wrap:wrap;align-items:center}nav a{text-underline-offset:.25em} .lead{font-size:1.13em}.example{background:#eef5f8;padding:.8em 1.2em;border-radius:.35em}.example p{margin:.35em 0} .example [lang]{font:1.14em/1.5 Georgia,serif}.callout{border-left:4px solid #ae5224;padding:.1em 1em;background:#fff5eb}h3{margin-top:1.8em}label{font-size:.92em}select{padding:.24em .46em}table{width:100%;font-size:.95rem}th,td{white-space:nowrap;text-align:right}th:first-child,td:first-child{text-align:left} th{background:#eff4f6} .scroll>svg{min-width:610px}summary{font-weight:650}details{padding:.8em 0} small{display:block} @media print{nav,select{display:none}.scroll{overflow:visible}table{font-size:9pt}}`;
const notes=JSON.parse(fs.readFileSync(__dirname+'/notes.json','utf8'));
save('index.html',page({title,body:body.replace('PHASE_TEXT',notes.phase).replace('AMPLITUDE_TEXT',notes.amplitude),css,script}));

