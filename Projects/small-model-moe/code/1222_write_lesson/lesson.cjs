const fs=require('fs')
const {tex,page}=require(process.cwd()+'/.agents/skills/visual-research-explanation/scripts/report.cjs')
const out='daily_research_reports/1222/write_lesson/'
const eq=s=>tex(s,true)
const fig=(name,caption)=>'<figure><div class="scroll">'+fs.readFileSync(out+name+'.svg','utf8')+'</div><figcaption>'+caption+'</figcaption></figure>'
const table=fs.readFileSync(out+'values.csv','utf8').trim().split(/\r?\n/).slice(1).map(r=>r.split(',')).map(r=>'<tr><td>'+r[0].replace('skip_KV_','L')+'</td>'+r.slice(3).map(x=>'<td>'+Number(x).toFixed(6)+'</td>').join('')+'</tr>').join('')
const title='重写 KV 能让预测改善多少？'
const css=`
main{width:min(100% - 2rem,56rem);padding-top:2rem}p,li{max-width:49em}
h1{font-size:clamp(1.85rem,4vw,2.3rem)}h2{font-size:1.46rem;margin:0 0 1rem}
h3{font-size:1.13rem}strong{color:#164993}a{color:#164993}
nav{display:flex;gap:.5rem 1.3rem;flex-wrap:wrap;margin-top:1rem;font-size:.92rem}
.lead{font-size:1.08rem}.note{padding:.7rem 1rem;border-left:4px solid var(--change);background:#f2f9f7;margin:1rem 0}
.note p{margin:.24rem 0}small{font-weight:600}details{margin:1rem 0}
.scroll>svg{min-width:770px}fieldset{margin:.6rem 0;padding:.3rem .85rem .9rem;border:1px solid var(--line);border-radius:8px}
.controls{display:flex;gap:.5rem;flex-wrap:wrap;align-items:center}
.why{font-weight:600;color:#126658;margin:.65rem 0 0;min-height:1.8rem}summary{font-weight:600}
table{font-size:.93rem;white-space:nowrap}td,th{padding:.26em .61em}td:not(:first-child){text-align:right}
tbody tr:nth-child(3n+1){border-top:2px solid var(--focus)}.result{color:var(--change);font-weight:650}
footer{font-size:.87rem}li{margin:.45rem 0}.toystats{font-size:1.02rem}
@media(max-width:690px){.scroll{background:linear-gradient(90deg,transparent 93%,#f3f7fa)}.why{font-size:.93rem}h2{font-size:1.25rem}button{font-size:.95rem}}
`
const body=`
<header><small>课堂讲义　/　KV 写入与表征谱</small>
<h1>${title}</h1>
<p class="lead">在早期逐轮写入的模型里，同一个阶段越往后，临时沿用上轮 KV 的平均代价越小。换一组投影后，代价又升高。我们还需要区分两件事。新 KV 变化有多大？实际预测用到了多少变化？</p>
<nav><a href="#obs">实测曲线</a><a href="#writer">换投影</a><a href="#new">V7 干预</a><a href="#spec">Spectrum 算例</a><a href="#talk">课堂口述</a></nav></header>
<section id="obs"><h2>1　同一句话，读旧记忆会怎样？</h2>
<p>先让学生补全 <b>She’s an experienced ___</b>。如果上文出现过 <i>experienced horsemen</i>，那句旧话可能已经够用。后面一轮仍可改变查询，把注意力集中到 <i>horse</i> 上。只有再写一次才能做到吗？这是待检验的解释。</p>
<aside class="note"><p>这段文字来自 V7 的一个真实例子。它用于建立直觉。下面的 d160 曲线来自另一组模型和整批网页，不能用这个例子代替实验。</p></aside>
<p>冻结每轮都写的 d160 Full 模型。保留当前轮的查询 Q、原词元值 V0 直读和专家计算。仅让这一轮读取同一篇文章里上轮的 K 和主路 V，其余层按改动后的状态继续算。每次只改一轮，比较相同目标词的负对数似然损失 NLL。</p>
${eq(String.raw`G_t=\mathcal L(\text{old KV at }t)-\mathcal L(\text{new KV at }t)`)}
<p>假如某个正确词在旧 KV 下的概率是 0.20，在新 KV 下是 0.25，这一词的收益就是 ln(0.25/0.20) ≈ 0.223 nat。若两次都是 0.25，这一词的收益就是 0。下图按全部目标取平均，正负可以抵消。</p>
${fig('cost','实测。每个点是单独一次干预。先沿每段读三个点，再看 L3→L4、L6→L7。纵轴为对数刻度。蓝点跨投影组，绿点在组内。窄屏可横向滑动。')}
<p>从 L7 的 0.02653 到 L8 的 0.00066，说明 L8 直接读取上一轮 KV 的平均代价较小。L9 的点只让它读 L8，<strong>没有</strong>同时取消 L8 与 L9 的写入。各点不能直接相加。这里也没有删掉任何一轮。</p>
<details><summary>实测值、三个训练种子和区间</summary>
<p>模型 d160 Full，第 1,024 步。上图 128 篇，每个种子 32,640 个下一词目标。下节另 31 篇，每个种子 7,905 个目标。区间按文章配对重抽 10,000 次，固定三颗种子。单种子有例外，如 1213 的 L8。L1 涉及独立的 L0，不宜混入阶段内结论。</p>
<div class="scroll"><table><thead><tr><th>改动</th><th>平均增损</th><th>95% 下界</th><th>上界</th><th>1213</th><th>1214</th><th>1215</th></tr></thead><tbody>${table}</tbody></table></div>
<p>KV67 指 L6 输入配 L7 投影。最后三行为第二节的数据。两组都以原生预测为基准。</p></details></section>
<section id="writer"><h2>2　为什么跨阶段的损失会突然变大？</h2>
<p>把写入拆成两个选择。取哪一轮的输入 X？用哪一组变换 P 把它投影成 K、V？L7 换了一组投影。直接复用 L6 会同时改变输入和变换，因此需要拆开比较。</p>
${fig('projection','实测。三条均在 L7 读取。第二条保留 L6 的旧输入，换用 L7 的投影。第三条反过来。原生参照是 L7 输入配 L7 投影。')}
<p><strong>旧输入配当前投影，挽回了约 98% 的平均增损。</strong> 计算为 1 − 0.000548 / 0.027159。相对直接复用，改善 0.02661 nat/目标，文章配对 95% 区间 [0.02288, 0.03046]。</p>
<p>说明在这个边界，旧输入经过本组变换，已足以支持大部分原生表现。P 包括投影和键归一化，保留位置旋转。这个结果没有消除重算成本，也没有解释同组内收益为什么低。它给了我们一个更公平的比较办法，先在同一投影组内检查再写的价值。</p></section>
<section id="new"><h2>3　下一步，先分清“找哪儿”和“拿什么”</h2>
<small>拟议实验　·　V7 d384　·　未执行</small>
<p>三组训练各有一处相邻的真实写入。分别测 A 的 L2 读 L1 或 L2、B 的 L5 读 L4 或 L5、C 的 L8 读 L7 或 L8。L 表示展开后的层。只选各段第二轮能让记忆都恰好旧一轮。三模型的训练经历不同，仍有混杂。</p>
<p>以 C 为例。L8 的查询 Q8 不变。K 决定各位置分到多少权重。同一组权重读取两路值，V0 是直读值，F 是当前和历史原始值按词位融合的结果。切换下面四个条件，观察图里的 K 与 F。</p>
<form id="conditions" hidden><fieldset><legend>让 L8 读哪一版？</legend><div class="controls"><button type="button" data-mode="88">原生</button><button type="button" data-mode="87">只更新 K</button><button type="button" data-mode="78">只更新 F</button><button type="button" data-mode="77">全部沿用</button></div><p class="why" id="why" aria-live="polite"></p></fieldset></form>
${fig('switch','方案示意。绿色表示当前版本，浅黄色表示上一版。L8 的输出门固定，专家照常处理变化后的输入。L9 接收变化后的状态并重算自己的查询，读取原生缓存。')}
<div class="scroll"><table><thead><tr><th>干预</th><th>键</th><th>融合值</th><th>可以问什么</th></tr></thead><tbody><tr><td>原生</td><td>K8</td><td>F8</td><td>完整更新的参照</td></tr><tr><td>只更新 K</td><td>K8</td><td>F7</td><td>旧内容换一种寻址，是否足够？</td></tr><tr><td>只更新 F</td><td>K7</td><td>F8</td><td>保持旧寻址，更新内容是否足够？</td></tr><tr><td>全部沿用</td><td>K7</td><td>F7</td><td>新写入给本轮带来多少收益？</td></tr></tbody></table></div>
<p>若只更新 K 就接近原生，优先检查寻址。若只更新 F 就接近原生，优先检查内容。若两个单独更新都很差但联合改善，说明二者可能必须配合；也要检查混搭是否创造了模型未见过的输入。</p>
<p><b>困难在于</b>，即使都用旧的也接近原生，仍有几种可能。两版差异很小，差异在实际读取中抵消，或者读出变了却没有左右预测。后面用谱分析逐步拆开。若要判断写入能否真正省去，还要让所有后续读者都改用旧版，并移除新增的融合来源。</p>
<details><summary>为什么不会因为固定了 L9 而把 L8 的影响抹掉？</summary><p>只保留 L9 原本可用的缓存。L8 的残差仍传给 L9，L9 的查询、门控、专家会对它作出响应。这样测的是“L8 自己读新记忆”的贡献。它没有包含“L8 给 L9 留下新记忆”的额外价值。要区分调整历史比例与生成新 V，还可以固定当前融合系数，只替换最新的原始 V。</p></details></section>
`
const part2=`
<section id="spec"><h2>4　Spectrum 到底在测什么？</h2>
<p>取同一个 KV 头，把很多词位的旧融合值排成矩阵，每行是一个词位。奇异值分解（SVD）找到一组正交方向。按每个方向上所有投影的平方和排序，就能看到表征的能量有多集中。这一列由大到小的奇异值就是这里说的谱。</p>
<p>本例旧值为 (6, 2) 和 (6, −2)。两列内积为零，所以两个坐标轴就是旧值的两个主方向。第一轴 u1 能量 72，第二轴 u2 能量 8。现在分别把两个位置的值改动 (+3, +1) 和 (−3, +1)。猜一猜，如果平均读它们，两个方向谁会留下？</p>
${fig('spectrum','教学算例，图中画的是更新量。左边是两个词位各自的变化，中间把变化平方后求和，右边先保留正负号再按注意力权重相加。')}
<form id="toy" hidden><fieldset><legend>保持更新不变，改变读取和使用方式</legend>
<div class="controls"><label for="mass">位置 A 的权重</label><input type="range" min="0" max="100" step="5" id="mass" value="50"><output id="pc">50%</output></div>
<div class="controls"><label for="axis">下游判断只用</label><select id="axis"><option value="1">方向 u1</option><option value="2">方向 u2</option></select><button type="button" id="reset">复原</button></div>
<p class="toystats" id="toyanswer" aria-live="polite"></p></fieldset></form>
<p>两个位置各读 50% 时，第一方向的 +3 与 −3 抵消，第二方向的 +1 与 +1 保留。若改成 90% 和 10%，加权结果变成 (2.4, 1)。就算变化进入了读出，下游也可能只对其中一轴敏感。控件把这一步简化成二选一分数，假定原分差为 0，变化只沿所选轴传递。</p>
<details><summary>从算例到 V7，怎样把这三步写成公式？</summary>
<p>用独立拟合集的旧值矩阵 X 做未中心化 SVD。令 U 收集前 r 个右奇异向量，每个向量占一列。对于按行存储的两个融合值矩阵，定义更新及其分量。</p>
${eq(String.raw`\Delta F=F_8-F_7,\quad D_1=\Delta FUU^\top,\quad D_2=\Delta F-D_1.`)}
<p>第一步用平方和比较每一部分的能量。第二步固定当前 Q 和 K，用同一组真实注意力权重 a 读取。以下对单头、单个查询、门控和归一化之前成立。</p>
${eq(String.raw`\|\Delta F\|_F^2=\|D_1\|_F^2+\|D_2\|_F^2,\qquad \Delta R=aD_1+aD_2.`)}
<p>第三步固定 K，把 F7、F7+D1、F7+D2 和 F8 分别交给模型，保留后续非线性计算，比较真实目标的 NLL。两种分量的损失贡献不一定相加。若 K 也换了，令 a7、a8 是同一个查询匹配两版键的权重，融合路的变化为</p>
${eq(String.raw`a_8F_8-a_7F_7=(a_8-a_7)F_7+a_8(F_8-F_7).`)}
<p>左侧是完整读出之差。右侧先换寻址，再在新寻址下换内容。直读路同时变化 (a8−a7)V0。K 的谱要通过实际查询投影到可见位置的相对分数上检查，不能照搬值向量的平均算例。</p></details>
</section>
<section><h2>5　什么结果能改变设计判断？</h2>
<p><b>H1　可检验的预测。</b>在同一阶段里，后续读者用旧记忆造成的损失较小，因为新增变化中被当前查询读到并用于正确预测的部分减少。若较晚更新仍稳定改善正确预测，尤其在少见目标上，就削弱统一延长共享的理由。</p>
<ul><li><b>更新小。</b>新旧值差本来就小，先考虑沿用旧版。</li><li><b>更新大，读出差小。</b>检查实际查询是否较少读取变化位置，或不同位置的增量相互抵消。与同窗口、同权重分布但置换位置的对照比较。</li><li><b>读出差大，平均收益小。</b>检查输出门、后续计算和逐词正负抵消。若少数预测依赖这一步，平均值不能保证安全。</li></ul>
<p><b>H2　另一种解释。</b>训练会让查询适应被分配的记忆。若匹配训练进度后，各模型的偏好随写入安排分化，支持这种适应。若始终偏好同一阶段，才更支持位置本身的作用。跨模型不能只比较一条总损失曲线。</p>
<div class="note"><p><b>怎样接上 common 和 long tail？</b>先检验主方向是否跨样本稳定共享，再按训练词频分组，用等能量、同维随机方向作对照。若恢复主空间外的增量对少见词更有帮助，而且换文章和权重仍复现，才支持它对这些目标具有特殊价值。也可能主方向内的小差异更有用。</p><p>低频目标只近似代表长尾。高能量方向不自动代表公共知识。冻结预测依赖也不能证明公共知识压制了长尾学习，后者需要比较训练更新对另一批样本的因果影响。</p></div>
</section>
<section id="talk"><h2>6　给学生的一分钟讲法</h2>
<p>“我让模型读第二遍时，允许它换一个问题，但暂时不给它改前面记下的内容。它还能猜对下一个词吗？我们在一个逐轮都写的模型里看到，同一阶段越往后，读旧记忆平均越不吃亏。一换阶段，代价又升高。为什么？有一次我们把旧输入用新阶段的投影再写一遍，就恢复了约 98% 的损失，说明表达形式本身很重要。接下来我们要弄清，阶段里面是新旧内容差得很少，还是变化虽大，却被这次读取抵消了。把 +3 和 −3 平均一下，大家就知道为什么只看变化大小回答不了这个问题。”</p>
<details><summary>课后题　若 L8 的单次增损很小，可以删掉整个 L8 吗？</summary><p>还不能。干预保留了 L8 的查询、注意力、残差与专家；V7 的单读者方案还保留了 L9 可以读取的新缓存。要声称能少写，先改变所有读者；要声称能少算一轮，需要另做整轮对照。两项都要报告真实代价和受损样本。</p></details>
</section><footer>依据为 12 月 19 日 Full 的 write.md、policy.csv、project.csv 和 V7 的 v7_arch.py 第 120–159 行。图中实测值从 run/test.npz 与 project.npz 的逐目标记录复算，按篇等权。V7 四路和谱分解属于设计建议，本页没有执行新模型实验。</footer>`
const script=`
const el=id=>document.getElementById(id)
const why={'88':'原生参照。查询 Q8 用 K8 寻址，读取 V0 和 F8。','87':'只更新 K。相对全部沿用，两条值路径的权重都会改变。','78':'只更新 F。相对全部沿用，Q8 和 K7 决定的权重完全相同。','77':'Q8 仍然是新的，读的是 K7、V0 和 F7。与原生比较得到本轮的局部收益。'}
function mode(s){
 el('klabel').textContent='K'+s[0];el('flabel').textContent='Read F'+s[1]
 el('kfill').setAttribute('fill',s[0]==='8'?'#e3f5f0':'#fff0d4')
 el('ffill').setAttribute('fill',s[1]==='8'?'#e3f5f0':'#fff0d4')
 el('why').textContent=why[s]
 document.querySelectorAll('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mode===s)))
}
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>mode(b.dataset.mode))
el('conditions').hidden=false;mode('88')
function show(){
 const p=+el('mass').value,x=6*p/100-3,dx=835+40*x
 el('pc').textContent=p+'%';el('weights').textContent=p+'% A  +  '+(100-p)+'% B'
 el('readGuide').setAttribute('d','M835 216 L'+dx+' 216')
 el('readArrow').setAttribute('d','M835 256 L'+dx+' 216')
 el('readTip').setAttribute('cx',dx)
 el('readText').textContent='('+x.toFixed(1)+', 1.0)'
 el('outtip').textContent=p===50?'Only u2 remains':'Both components remain'
 const score=el('axis').value==='1'?x:1
 el('toyanswer').textContent='读出变化为 ('+x.toFixed(1)+', 1.0)。简化的答案分差改变 '+score.toFixed(1)+'，二选一概率从 50% 变为 '+(100/(1+Math.exp(-score))).toFixed(1)+'%。'
}
el('toy').hidden=false; el('mass').oninput=show;el('axis').onchange=show
el('reset').onclick=()=>{el('mass').value=50;el('axis').value='1';show()};show()
`
fs.writeFileSync(out+'index.html',page({title,body:body+part2,css,script}))
