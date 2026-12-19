function build(){
 const fs=require('node:fs'), path=require('node:path')
 const root=path.resolve(__dirname,'../../../..'),dir=path.join(root,'daily_research_reports/1216/learned_router')
 const {page,json}=require(path.join(root,'.agents/skills/visual-research-explanation/scripts/report.cjs'))
 const draw=require('./draw.cjs'),interactive=require('./interactive.cjs')
 const load=name=>JSON.parse(fs.readFileSync(path.join(dir,name+'.json'),'utf8'))
 const data=load('summary'), budget=load('budget'), D=data.results
 const pct=x=>(100*x).toFixed(2)+'%'
 const b=D.confirm_prefix_rewire, r=b.strong
 const taskNames=['单前缀 · 变换四位','同位置改写','前缀打乱','四条历史 · 变换四位','历史 · 三位多数','历史 · 随机表','去中心 · 新世界','去中心 · 同位置','去中心 · 旋转输入']
 const keys=['confirm_prefix_rewire','confirm_keys_same','confirm_keys_random_key','confirm_hist_rewire','confirm_other_majority','confirm_other_random','confirm_stable_rewire','confirm_stable_same','confirm_stable_mixed']
 const title='Router 怎样学会把同一种改法交给同一位专家'
 const svg=draw(data)
 fs.writeFileSync(path.join(dir,'evidence.svg'),svg)
 const body=`<div class="eyebrow">小模型研究　/　问题 12.12　/　合成实验</div>
 <h1>${title}</h1>
 <p>固定商品 92。只改前缀第 13 位，正确的仓位码就要从 42 变成 35。模型选择的专家也从 4 换到了 1。这个选择来自预测损失，训练中没有任何一条「应选专家 1」的标签。</p>
 <figure id="overview">${svg.replace('width="1040" height="576"','')}</figure>
 <p>第一组确认用 16 个独立生成的世界。每个世界做 4 次随机初始化，按训练损失留一个，改答题准确率 <strong>${pct(r.selected.tail)}</strong>。不挑起点，平均为 <strong>${pct(r.single.tail)}</strong>。模型在合成条件下可以学会分工，单次训练还有失败风险。</p>
 <section><h2>一件商品，四种改法</h2>
 <p>在普通情况下，每件商品都有一个默认仓位码。少数仓库会按本地规则改写其中四位。测试里有 64 种商品从未在任何特殊规则的训练题里出现过。输入商品与前缀，要求一次预测完整的八位仓位码。页面用十进制显示仓位码。</p>
 <p>下面一组题固定商品。前缀有 16 项，图上 0 和 1 分别代表模型里的 −1 和 +1。四项共同决定是否改写，另外两项决定用哪种改法。每个世界的属性位置和取值方向都由生成器重新打乱。真实角色只用于造题与评估。</p>
 <div class="box" id="demo">
 <div class="line"><label>对照 <select id="ex"><option value="0">原版 · 按训练损失选出</option><option value="1">减中心 · 固定起点 0</option><option value="2">减中心 · 失败起点 3</option></select></label>
 <select id="item" aria-label="商品"></select><button id="reset">复位</button></div>
 <small id="entity"></small><h3 id="question"></h3>
 <div id="bits"></div><div id="context" class="line"></div>
 <div class="line time"><label for="time">训练进度</label><input id="time" type="range" min="0" max="7" step="1" value="7"><output id="step"></output></div>
 <div class="gr"><small>路径</small><small>选路概率</small><small></small><small>预测码</small></div>
 <div id="paths"></div><p id="verdict" aria-live="polite"></p>
 <button id="auto">恢复模型选路</button></div>
 <p>把训练进度拖回第 0 步。公共路径最有把握，四个专家还没有分工。拖到第 96 步，切换改法或点击某一行强制换路。进度显示实际权重快照，未对中间步骤插值。换商品时 Router 选择保持不变，因为它只读前缀。</p>
 <h3>把同一组考题交给每位专家</h3>
 <div class="scroll"><table id="grid"></table></div>
 <small>沿行读。每格大数是固定该路径时，对这套改法中需要改变的题答对的百分比。小字是 16 个新前缀里有多少真的选了这位专家。本表固定在所选模型第 96 步。专家号只在同一个模型内有意义。</small>
 </section>
 <section><h2>哪些东西由我们给定</h2>
 <p><b>我们给定了任务结构。</b> 256 种商品，公共预测用其他训练记录按商品投票。我们预留一条公共路径和四位可学习的修正专家。训练中有 3,840 条普通题，每套特殊改法各 64 条。四套改法频率分别是公共规则的 1/60。每条前缀唯一，没有仓库编号、历史样例、触发标签和群组标签。</p>
 <p><b>训练得到三个判断。</b> 哪些前缀需要绕开默认答案，绕开后哪个专家更合适，各专家怎样改变八位码。公共码记为 x，每位取 ±1。每个专家有独立矩阵 W，输出八位分数 2x + xW。每个分数经 sigmoid 得到一位取正的概率。公共路径每位以 0.999 的概率保留默认值。</p>
 <p><b>唯一的全局初始化信息来自训练记录。</b> 用排除本条记录后的投票预测所有训练题，答对 c 道。公共门初始截距加上 2 log((c+0.5)/(4096−c+0.5))。这是一个数，不能告诉模型哪道题要去哪。公共门与四个子门的权重从随机值开始，截距也继续学习。</p>
 <p>令 p₀ 是公共门的 sigmoid 概率，q 是四个子门的 Softmax 概率。公共路径的权重是 p₀，专家 e 的权重是 (1−p₀)qₑ。五路都计算实际八位答案的概率，再求加权和。训练只最小化这个和的负对数。部署时取权重最大的一路。</p>
 <details><summary>为什么预测误差能教会 Router 分工</summary>
 <p>假设两个专家一开始各占一半，分别给正确整码 0.8 和 0.2 的概率。在这两路里，前者对正确预测的贡献占 80%。下次遇到相似前缀，梯度会倾向于提高前者的权重。这个数值例子只说明算式，不属于实验观测。</p>
 <p>定义 rₑ = πₑ Pₑ(y) / Σⱼ πⱼ Pⱼ(y)。π 是所有路径的先验概率，P 是每条路径给正确整码的概率。公共门分数的梯度为 p₀−r₀，子门分数的梯度为 (1−r₀) qₑ−rₑ。专家损失的梯度系数为 rₑ。所有样本共享路由权重，同一前缀方向上重复出现的优势能积累。某位专家早期碰巧领先也可能被放大，随机起点实验保留了这种失败。</p>
 <p>训练开始时，默认路径概率均值由 ${pct(b.nobal.single.initial_public)} 升至 ${pct(r.single.initial_public)}。子专家后验权重总和中，来自公共码答错题的份额从 ${pct(b.nobal.single.initial_error_share)} 升至 ${pct(r.single.initial_error_share)}。这是训练样本的梯度系数份额。它没有测量各参数实际移动的距离。系数 2 经开发集选择，单倍截距四选一也有 ${pct(b.prior.selected.tail)}，两者相差 0.62 点，配对区间跨零。</p>
 </details></section>
 <section><h2>分工能否迁移</h2><div class="line"><select id="task" aria-label="任务">${keys.map((k,i)=>`<option value="${k}">${taskNames[i]}</option>`).join('')}</select>
 <select id="mode" aria-label="随机起点口径"><option value="selected">训练损失四选一</option><option value="single">所有起点等权</option><option value="fixed">只取起点 0</option></select></div>
 <div class="scroll"><table id="metrics"></table></div><p id="note"></p>
 <p>世界等权，每个世界有 64 个特殊前缀，每种改法有 16 个。各考相同的 64 种商品。只在正确答案确实不同于公共码的题上算改答准确率。普通题只统计普通前缀。每种改法至少有 12 个前缀选择同一位子专家，且四种改法的首选互不相同，才记为稳定四路。打乱路由只在特殊前缀间置换，各路径总负载不变。</p>
 <p>主实验翻转决定改法的一位时，${pct(r.selected.swap_switch)} 的特殊前缀换路。对旧答案仍正确的比例为 ${pct(r.selected.swap)}，对新答案为 ${pct(r.selected.new_rule)}。只翻一位无关属性，换路率为 ${pct(r.selected.style_switch)}。这两种干预是相同考题上的配对比较。</p>
 <p>让四种改法都作用在同样的四位，四选一仍有 ${pct(D.confirm_keys_same.strong.selected.tail)}。将前缀与改法的配对随机打乱并重新训练，模型全部走公共路径，改答为 0%。换成真实语料时，能否从输入读出功能线索仍需验证。</p>
 <details><summary>另外两组实验的条件</summary>
 <p>历史任务中，仓库的规则随机分配。新仓库提供四条已知记录，无编号。训练时 Router 读两条记录，由同一位专家共同预测另外两条，再互换。采用联合整码似然和 0.1 倍子专家边际均衡项。四选一 ${pct(D.confirm_hist_rewire.resid.selected.tail)}，两题独立选择 ${pct(D.confirm_hist_rewire.ind.selected.tail)}。不给新仓库任何已知记录时，改答为 0%。两类任务的信息条件不同。</p>
 <p>去中心实验只在子门输入减去按训练题出错位数加权的平均前缀。独立世界里单次 ${pct(D.confirm_stable_rewire.strong.single.tail)}，对照 ${pct(D.confirm_stable_rewire.original.single.tail)}。差 0.19 点，95% 配对区间 [−5.76, 6.13]。未采用。旋转输入把全部 16 维做固定正交混合，信息仍然完整。</p>
 </details></section>
 <section><h2>同样用 192 步，是否值得先挑起点</h2>
 <div class="scroll"><table><tr><th>独立批次 822001–16</th><th>更新数</th><th>改答题</th><th>同位置改写</th></tr>${[['single96','单次训练',96],['single192','单次训练',192],['early32','四次各 32 步，胜者续到 96 步',192],['full','四次各 96 步，选一次',384]].map(([k,v,t])=>`<tr><th>${v}</th><td>${t}</td><td>${pct(budget.rewire[k].tail)}</td><td>${pct(budget.same[k].tail)}</td></tr>`).join('')}</table></div>
 <p>每步使用全部 4,096 个目标。单次行先平均四个起点，再平均世界。选择只用训练损失。192 步下相差 3.84 个百分点，按 16 个世界计算配对 t 区间为 [−0.98, 8.66]，证据不足以认定筛选有优势。为了同时复核不同预算，实际跑满四条轨迹至 192 步。表中按方案计更新次数，未计选模前向评分，也没有测稀疏加速。</p></section>
 <footer>2026 年 12 月 16 日　·　独立合成世界上的探索结果。公开的表格保留全部随机起点。结论受限于可观察的前缀线索、可靠的默认预测、预置的修正专家和运算形式。没有测真实语言模型的泛化或抗遗忘。</footer>`
 const css=`main{width:min(94%,970px);padding:28px 0 48px}p{max-width:51em}.eyebrow{font-size:14px;letter-spacing:.08em;font-weight:700;color:#067564}h1{font-size:clamp(1.65rem,4vw,2.1rem)} h2{color:#132f48}.box{background:#f3f7f9;padding:1em;border-radius:10px}.line{display:flex;gap:.45em;align-items:center;flex-wrap:wrap;margin:.55em 0}select,button{font-size:.92em;max-width:100%}select{padding:.25em .5em}#bits{display:grid;grid-template-columns:repeat(16,1fr);gap:3px;margin-bottom:1rem}#bits span{text-align:center;background:white;border:1px solid #c1d2de;border-radius:.24em;font:bold 1.15em/1.65 system-ui}#bits small{display:block;font:normal .69em/1.75 system-ui;border-bottom:1px solid #d4dfe9}#bits .change{background:#11558b;color:white}#bits .change small{color:white}.time{padding-top:1em;border-top:1px solid #c7d4df;margin-top:1em}.time input{width:min(45%,350px)}.gr,#paths button{display:grid;grid-template-columns:4.7em 1fr 5em 4em;align-items:center;gap:.45em;text-align:right;padding:.28rem .55rem;font-size:1rem;width:100%}.gr>*:nth-child(-n+2),#paths button span:first-child{text-align:left}#paths button{margin:.24em 0;border:1px solid #dae4eb}#paths .winner{border-color:#067564;background:#e4f3ef}#paths button[aria-pressed=true]{background:#224e76;color:white}.bar{height:12px;background:#e9eef2;border-radius:3px}.bar i{display:block;height:100%;background:#577fa7;border-radius:3px}.winner i{background:#067564}.yes{color:#056450}.no{color:#a34615}#verdict{font-weight:bold}table{width:100%;white-space:nowrap;font-size:.94em}#grid td,#grid th{text-align:center}#grid td small{display:block;color:inherit;font-size:.82em}th{font-weight:600}details{margin:1.2em 0}summary{font-weight:600}#overview{overflow-x:auto}#overview svg{min-width:725px}@media(max-width:640px){.box{padding:.55em}#bits{grid-template-columns:repeat(8,1fr)}.gr,#paths button{grid-template-columns:4em 1fr 4.5em 3.4em;font-size:.91rem;padding:.28rem;gap:.24em}#overview:before{content:'横向滑动查看整图';font-size:13px;color:#536575}}`
 const html=page({title,body,css,script:`const D=${json(data)};\n(${interactive.toString()})()`})
 fs.writeFileSync(path.join(dir,'index.html'),html)
}
build()
