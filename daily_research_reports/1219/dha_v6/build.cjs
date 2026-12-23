const fs = require('fs'),path=require('path');
const {page,tex}=require(path.resolve(__dirname,'../../../.agents/skills/visual-research-explanation/scripts/report.cjs'));
const fig=k=>'<div class="scroll">'+fs.readFileSync(path.join(__dirname,k+'.svg'),'utf8')+'</div>';
const title='DHA 和恒杰 V6 怎样保留、融合和读取 KV？';
const base='https://github.com/memxlife/small_model/blob/65131decb31d7978c53905b3a068a222ce805722/users/HengjieCao/code/loop/train_d3_v6_ceiling.py';
const body=`
<div class="tag">04　相近架构　 /　同一词位的历史</div>
<h1>下一轮拿到的是原值，还是上次的混合值？</h1>
<p class="lead"><strong>DHA 把混合值留给下一层。恒杰 V6 在写入时能重新取用每份原始 V。</strong> 到 L7，V6 停止写入，仍能重新决定看哪里，以及读到之后两路各用多少。</p>
<figure>${fig('readout')}<figcaption>先看最上面的色条。多色表示该槽已经混过，单色表示该次投影的原始 V。左图取 DHA 的 DWA 分支，示意两个合格旧锚点与当前值。右图是 V6 的真实 L6→L7。图中省略批、头、RoPE、缩放、掩码、输出投影和残差。</figcaption></figure>
<div class="two">
<div><h2>DHA　每层重混</h2>
<p><b>写什么</b>　对源词 i，当前层生成自己的 Q、K、V。深度库默认按全局和局部注意力分开。每个锚点保存本层 K 和已混的 F。第一层没有历史时 F 就是 V。</p>
<p><b>怎么混</b>　组内 6 个 Q 先平均，与同位置的历史 K 及当前 K 打分。对深度做 softmax，用所得权重混合历史 F 与当前原始 V。混好再把当前锚点写进深度库。</p>
<p><b>怎么读</b>　读者 j 的每个 Q 头分别与本层可见位置的 K 打分。对位置做 softmax 得 A，读出 AF。每层都会重新生成自己的序列读取内容。</p></div>
<div><h2>恒杰 V6　写时重混，读时再选</h2>
<p><b>写什么</b>　L0、1、2、4、6 生成新 K、V。最近的 K 接替上一份 K，原始 V 逐份保留，供后续写点选择。这里的原始指本次投影后尚未混合的值，隐藏状态本身已带语境。</p>
<p><b>怎么混</b>　L6 把源词 i 的状态送进线性层，每个 KV 头输出五个分数。沿来源做 softmax，再加权 V0、V1、V2、V4、V6 得 F6。没有把旧 K 加起来。</p>
<p><b>怎么读</b>　L7 的新 Q 与 K6 决定 A。一次注意力同时读 V0 和 F6。分开归一化后，读者状态再决定两路如何合成。L8、L9 仍能改变查询和门。</p></div>
</div>
<aside><b>一个例子</b>　“蓝盒里放了钥匙”在第 50 位，问题出现在第 350 位。位置差 300。L7、L9 的全局读能直接看到那条线索，L8 的 256 窗口看不到。三轮都沿用 K6、V0、F6。相同缓存可以给出不同答案。</aside>
<section><h2>把两边的权重设成相同，盯住橙色 V1</h2>
<p>先只取三次写入。假设上次 F1 中只有 25% 是 V1，本次都给中间槽 50% 权重。左边拿到一份混合值，右边可以直接取 V1。下图展示的是<b>显式加权和中的系数</b>，不表示相对于最终预测的因果贡献。两者的其他路径暂时固定。</p>
<div id="slider" hidden><label for="share">左边 F1 中 V1 的比例　<output id="pct">25%</output></label><input id="share" type="range" min="0" max="100" step="1" value="25"><button id="reset">复原</button></div>
<figure>${fig('mixtures')}<figcaption>三次写入的手算例子，DHA 选同一库内的三个深度，V6 取 L0、L1、L2。蓝、橙、绿分别是 V0、V1、V2。固定本次权重为 20%、50%、30%，拖动上面的滑块观察上一轮混合怎样影响本次。0% 和 100% 是极限情形。</figcaption></figure>
<p>如果把左边的橙色拖到 100%，两边的直接系数完全相同。若 V1 很有用但在上次混合中已被压低，保留原始槽就给了后续写点重新提高它权重的机会。实际模型可以改变其他权重，也能通过隐藏状态传递信息。这个算例没有证明 V6 一定占优。</p></section>
<section><h2>哪些想法已经实现，哪些值得验证？</h2>
<p><b>已经有直接先例。</b>同词位跨深度选 V、按输入与头组动态融合、保留当前 K 做序列寻址、循环中的同一物理层可产生不同历史，DHA 的 DWA 均已实现。论文还对比了全局和局部共用或分开深度库，八项下游均分分别为 37.64 和 39.68。跨类型共享本身也有先例。</p>
<p><b>容易误判的一点。</b>少存某个深度锚点，仍可计算当前层自己的时序 K、V。V6 的 L7–9 直接跳过 KV 投影。DHA 的稀疏锚点消融来自 KDA 分支。跳写与新 Q 复用早先 KV 则已有 <a href="https://arxiv.org/abs/2611.19446">KV Replay</a>。</p>
<p><b>值得验证的机制。</b>保持五写与 V0 旁路，若允许 L6 重新访问早期原始值，模型可能更能从同一前缀中回答不同关系问题。先只在 L6 把 V1、V2、V4 换成已形成的 F1、F2、F4，固定门分数与 Q、K，比较同一批换搭档题。若没有稳定损伤，就削弱“必须回到原始值”的解释。若有损伤，再比较两种来源分别从头训练后的差距。</p>
<p>已有 d160 三起点五写融合相对最新 V 平均少损失 0.02028 nat。该比较缺少递归混合臂，不能判断 V6 胜过 DHA。两者也都没有直接把多个相邻 token 合成一个语义槽。</p></section>
<details><summary>展开公式、维度和缓存口径</summary>
<p>DHA 的 DWA 为 GQA 与 SWA 混合，48 个 Q 头、8 个 KV 组、每头 128 维。对同一词位，令 S 为本层与同库旧锚点集合，组内查询均值记作 q̄。</p>
${tex(String.raw`\alpha_{\ell r}=\operatorname{softmax}_{r\in S}\left(\bar q_\ell^\top k_r/\sqrt{128}\right),\qquad F_\ell=\alpha_{\ell\ell}V_\ell+\sum_{r\in S\setminus\{\ell\}}\alpha_{\ell r}F_r`,true)}
<p>深度库只为当前前向的同词跨层计算服务。时序缓存才供后面的 token 读。两者有相同内容时，不必把它们算成两份长期缓存。DHA 的 MLA 与 KDA 分支另有投影和状态规则。</p>
<p>V6 d640 为 8 个 Q 头、4 个 KV 组、头宽 128。源门在 L6 的形状是 B×T×4×5。主体把 V0 和 F6 在末维拼成 256，做一次注意力后拆成两份 128。g 是读者按 Q 头给出的 sigmoid，ρ 是可学分支系数，o 是另一输出门。</p>
${tex(String.raw`\pi=\operatorname{softmax}(W_6 x_{6,i}+b_6),\quad F_{6,i}=\sum_{r\in\{0,1,2,4,6\}}\pi_{ir}V_{r,i}`,true)}
${tex(String.raw`y=\rho_7g\,N_0(A V_0)+(1-g)\,o(x_{7,j})\odot N_F(A F_6)`,true)}
<p>两路各自做 RMSNorm，再合成并投影。V0 也能通过 F6 进入输出，单看 g 无法得知浅层贡献。写入次数不等于部署时的驻留字节。V6 的原始槽在本次前向供写点重混，推理时能否提前释放还要看缓存实现。</p></details>
<footer>核验依据　<a href="https://arxiv.org/html/2612.09634v1#S2">DHA §2.1–2.2，式 1–4</a> · <a href="https://arxiv.org/html/2612.09634v1#S3">表 1、3、4</a> · <a href="${base}#L252-L290">V6 前向</a> · <a href="${base}#L371-L390">写点与窗口</a>。d160 数值取自 1219 的 loop/tables/train_eval.csv 末步，同起点逐对相减。颜色和三槽系数用于示意。</footer>`;
const css=`
main{width:min(1040px,100% - 30px);padding-top:32px}h1{font-size:clamp(1.7rem,4vw,2.2rem)}.tag{font-weight:700;color:#00796f}.lead{font-size:1.1rem}figure{margin:1.2rem auto}figure svg{min-width:840px;width:100%;height:auto;max-width:none}figcaption,footer{color:#4c6076;font-size:.91rem}.two{display:grid;gap:2rem;grid-template-columns:repeat(2,minmax(0,1fr))}.two h2{font-size:1.3rem;border-bottom:2px solid #d5dfeb;padding-bottom:.5rem}b{color:#00796f}aside,#slider{background:#e9f6f3;padding:18px;border-radius:9px}#slider:not([hidden]){display:flex;flex-wrap:wrap;align-items:center;gap:18px}details{margin-top:24px}summary{font-weight:700}p{max-width:53em}input{min-width:0}footer{padding-bottom:40px}@media(max-width:760px){.two{grid-template-columns:1fr;gap:.4rem}figure:before{content:'左右滑动看两侧 →';font-size:14px;color:#536981}figure svg{min-width:800px}}
`;
const script=`
const $=i=>document.getElementById(i);
const svg=$('title-mixtures').parentElement;
const labels=[...svg.querySelectorAll('text')], a=labels.find(t=>t.textContent==='12.5% from V1'), b=labels.find(t=>t.textContent==='50% × 25%');
const band=(id,v)=>{let el=svg.querySelector('g[clip-path="url(#mixtures-'+id+')"]'),rs=[...el.children],x=id==='res0'?66:212,w=id==='res0'?400:108;rs.forEach((r,k)=>{r.setAttribute('x',x);r.setAttribute('width',v[k]*w);x+=v[k]*w})};
const stem=svg.querySelector('path[d^="M321.0 459"],path[d^="M321 459"]');
function change(){
const q=+$('share').value;
$('pct').textContent=q+'%';a.textContent=(q/2)+'% from V1';b.textContent='50% × '+q+'%';
band('src01',[1-q/100,q/100]);band('res0',[.7-q/200,q/200,.3]);if(stem)stem.setAttribute('d','M'+(346-q)+' 459 V475 H266 V487');
}
$('slider').hidden=false;$('share').oninput=change;$('reset').onclick=()=>{$('share').value=25;change()};change();
`;
fs.writeFileSync(path.join(__dirname,'index.html'),page({title,body,css,script}));
