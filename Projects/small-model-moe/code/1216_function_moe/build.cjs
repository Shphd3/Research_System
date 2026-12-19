function resultsFigure(data){
  const frame=data['2_rewire_4'], sample=data.examples[0]
  const dark='#152f45',blue='#12587d',gray='#63788a',amber='#b45b10'
  const label=(x,y,string,size=17,color=dark,weight=450,anchor='start')=>`<text x="${x}" y="${y}" font-size="${size}" font-weight="${weight}" fill="${color}" text-anchor="${anchor}">${string}</text>`
  const panel=(x,y,w,h,fill,r=3)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}" rx="${r}"/>`
  const entries=[['group','按改法分组',blue],['ridge','同组岭回归',blue],['soft','Soft 路由',gray],['top2','普通 Top-2',gray],['shuffle','打乱初始分组',gray],['switch','训练后换路',amber],['local','各地点单独学',gray]]
  let s=panel(0,0,1030,492,'#fff',0)
  s+=label(30,45,'同一套专家，换一条路会答错什么？',29,dark,700)
  s+=label(30,79,'每个地点有 4 条训练记录 · 64 种物品在全部低频地点的训练题中留出 · 8 位仓位码全对才计分',17,gray)
  s+=panel(30,100,970,1,'#c9d8e0')+panel(549,124,1,303,'#c9d8e0')
  s+=label(30,141,'低频改答准确率',21,dark,650)+label(517,140,'12 个世界的均值',15,gray,400,'end')
  entries.forEach(([name,text,color],i)=>{
    const y=169+36*i, v=frame[name].tail
    s+=label(30,y+16,text,16,color,550)+panel(166,y,273,19,'#eef2f5')+panel(166,y,273*v,19,color)
    s+=label(517,y+16,(100*v).toFixed(2)+'%',16,color,650,'end')
  })
  s+=label(578,141,'强制各专家回答同一批题',21,dark,650)
  const m=sample.matrix
  for(let i=1;i<=4;i++){
    s+=label(693+(i-1)*86,179,'专家 '+i,15,gray,500,'middle')
    s+=label(578,220+(i-1)*53,'规则 '+i,16,dark,500)
    for(let j=1;j<=4;j++){
      const v=m[i-1][j],x=653+(j-1)*86,y=190+(i-1)*53
      s+=panel(x,y,80,47,v>.8?blue:v>0?'#dae9f0':'#f2f5f7',4)
      s+=label(x+40,y+30,v>0&&v<1?(v*100).toFixed(1)+'%':(v*100)+'%',17,v>.8?'white':dark,v>.8?700:450,'middle')
    }
  }
  s+=label(578,424,`世界 ${sample.seed}。每行只换专家，题目保持不变。`,15,gray)
  s+=panel(30,443,970,1,'#c9d8e0')+label(30,473,'在每个世界中，四种规则各有一个不同的最佳专家。橙色条表示固定全部参数，只打乱活跃地点的路由。',16,dark)
  return `<svg xmlns="http://www.w3.org/2000/svg" font-family="Noto Sans CJK SC, sans-serif" role="img" aria-label="未见改答整码准确率，以及一个世界中逐规则的强制专家对照" width="1030" height="492" viewBox="0 0 1030 492">${s}</svg>`
}
function wire(example,rule,item,chosen){
 const c=example.address[rule],bits=v=>[0,1,2,3,4,5,6,7].map(i=>(v>>i)&1)
 const a=bits(example.source[item]),y=bits(c.correct[item]),p=bits(example.pred[chosen][item]),w=example.ops[chosen]
 const change='#a9530b',main='#10577e',neutral='#63788a',good='#09745f'
 const label=(x,y,v,s=17,color=main,weight=550,anchor='middle')=>`<text x="${x}" y="${y}" font-size="${s}" font-weight="${weight}" fill="${color}" text-anchor="${anchor}">${v}</text>`
 const x=b=>170+83*b
 let s=label(12,29,'属性编号',15,neutral,450,'start')
 for (let k=0;k<8;k++) {
   const magnitudes=w.map(row=>Math.abs(row[k])), from=magnitudes.indexOf(Math.max(...magnitudes))
   const neg=w[from][k]<0, moved=from!==k||neg
   s+=label(x(k),29,k+1,15,neutral)
   s+=`<path d="M ${x(from)} 93 C ${x(from)} 133,${x(k)} 124,${x(k)} 164" fill="none" stroke="${moved?change:'#a8bac6'}" stroke-width="${moved?2.8:1.6}" ${neg?'stroke-dasharray="5 4"':''}/>`
   s+=`<path d="M${x(k)-5} 158 l5 8 l5 -8" fill="${moved?change:'#a8bac6'}"/>`
 }
 for (let [title,b,y0] of [['公共预测',a,64],['当前输出',p,192],['正确仓位',y,258]]) {
    s+=label(12,y0+6,title,17,main,650,'start')
    b.forEach((v,k)=>{
      const changed= y0!==64 && v!==a[k], wrong=y0===192&&v!==y[k]
      const color=wrong?'#aa3226':changed?change:main
      s+=`<rect x="${x(k)-28}" y="${y0-22}" width="56" height="44" rx="7" fill="${wrong?'#fbe6e3':changed?'#fff0d8':'#edf4f8'}" stroke="${wrong?'#bd3928':'none'}"/>`
      s+=label(x(k),y0+8,v,23,color,700)
    })
 }
 return `<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="公共属性换位和实际预测" viewBox="0 0 805 296">${s}</svg>`
}
function mainPage(data){
  const title='专家能学到怎样的预测改法？'
  const visual=resultsFigure(data), s=data.examples[0], pos=s.items.indexOf(178)
  const body=`
  <header><div class="kicker">小模型训练 11　/　MoE 拆分研究　·　合成数据</div>
  <h1>${title}</h1>
  <p class="leadin">把“通常会答什么”交给公共路径，把“这类情境怎样修改答案”交给专家。各地过去改对了哪些属性，可以用来决定它们是否共用一个专家。</p>
  <p>最有力的检验来自从未出现在低频地点的 64 种物品。每地给 4 条训练记录，按改法分组后，12 个世界的 <strong>46,592 道改答题全部答对</strong>。同一批题只调换路由，准确率降到 <strong>26.66%</strong>。普通地点的公共判断全部保留。</p>
  <p class="small">8 位全对才得分。这里只验证了可重复的属性变换。没有测试自然语言预训练、遗忘或推理加速。</p></header>
  <figure class="scroll">${visual}</figure>
  <figcaption>左图采用每个世界先算准确率、再等权平均的口径。右图选取第一个确认世界。专家编号在各世界间没有固定含义。</figcaption>
  <section><div class="kicker">01　/　看一个专家正在算什么</div>
  <h2>保持物品和地点不变，换一个专家</h2>
  <p>在世界 222001，地址 76 从未见过物品 178。公共路径从普通地点学出它的默认仓位。专家 3 将公共码第 6 位的值送到第 5 位，将第 3 位的值送到第 6 位。这两处变化足以答对本题。</p>
  <div id="settings" hidden><div class="toolbar">
    <label>世界 <select id="world"></select></label><label>规则 <select id="rule">${[1,2,3,4].map(i=>`<option value="${i-1}">${i}</option>`).join('')}</select></label>
    <label>考题 <select id="item"></select></label><button id="reset">恢复示例</button>
  </div>
  <div id="paths" class="toolbar">${['实际路由','只走公共路径','专家 1','专家 2','专家 3','专家 4'].map((v,k)=>`<button value="${k-1}">${v}</button>`).join('')}</div></div>
  <figure class="scroll" id="wires">${wire(s,0,pos,3)}</figure>
  <div role="status" class="ok" id="verdict">物品 178 的公共码是 00010100。路由选择专家 3，输出正确的 00011000。</div>
  <p class="small">读图时从左到右数第 1 到第 8 位。每条线只画该列绝对值最大的系数。橙线表示换位或翻转，虚线表示取反。输出使用全部权重。红框表示错误。</p>
  <details><summary>这个地点训练时见过哪四条记录？</summary>
  <p id="support">01100110 → 01001110　11100001 → 11100100　10010101 → 10111000　11000000 → 11000000</p>
  <p>左侧是模型学到的公共判断，右侧是实际训练答案。物品编号只是一个随机标识。每个世界取每套规则下编号最小的地点供切换，列出其全部 64 个留出物品。</p></details>
  </section>
  <section><div class="kicker">02　/　路由和计算各自学到了什么</div>
  <h2>同组查表能过第一关，还需要一张更难的试卷</h2>
  <p>第一轮问某镇某班次的木工领哪件工具。训练时没见过本地应领锤子的人，但同组别处可以见过。按改法分组后，神经专家答对 98.55%，同组直接计数也有 98.31%。两者差值的 95% 配对区间为 −0.12 到 0.61 个百分点。只证明可复用同一张表。</p>
  <p>第二轮改考仓位。256 种物品各有一个默认码。1,024 个地点中，960 个使用默认规则，另外四套规则各管 16 个地点。每套只有默认规则频率的 1/60。所有低频地点的训练记录和新地点示例都留出相同的 64 种物品。公共模型可以在普通地点认识它们。</p>
  <ol>
  <li><b>先学公共答案。</b> 对每件物品取所有训练答案中最常见的仓位。训练数据没有标记哪些地点特殊。实查这一轮的默认码全部恢复正确。</li>
  <li><b>再判断能否合学。</b> 对每地记录公共码和实际答案的差。试着用同一张小矩阵解释两地的误差。如果合并带来的证据增益足够大，就让两地共用专家。学出的组给路由初值，组数决定专家数。</li>
  <li><b>最后学习如何改。</b> 将每位写成 ±1，专家为各输出位给出 2x + xW。训练时先把每个专家预测正确答案各位的概率相乘，再按路由权重混合。用目标整码的负对数概率更新路由和专家。测试只选一条路。</li>
  </ol>
  <div class="scroll"><table><thead><tr><th>每地 4 条 · 改答整码</th><th>换位或翻转</th><th>三个属性投票</th><th>随机改四位</th></tr></thead><tbody>
  ${[['group','按改法分组后训练'],['ridge','按改法分组后岭回归'],['soft','Soft 训练后硬选'],['top2','Top-2 训练后硬选'],['shuffle','同负载打乱初始分组'],['switch','训练后只换路'],['local','每地各自岭回归']].map(([k,name])=>`<tr><td>${name}</td>${['rewire','majority','random'].map(v=>`<td>${(data['2_'+v+'_4'][k].tail*100).toFixed(2)}%</td>`).join('')}</tr>`).join('')}
  </tbody></table></div>
  <p>换位任务上，Soft 保留全部专家做混合预测达 70.78%。Top-2 保留两路为 46.86%。直接岭回归已达满分，说明本轮更关键的是找到能一起学的训练记录。简单换位还不能证明需要神经优化。</p>
  <p><b>新地点没有学好的路由表。</b> 额外取 64 个低频地点和 64 个普通地点，只用过去示例给每个专家算联合似然。若都符合公共预测则走旁路。新地点仅给 1、2、4 例，换位改答分别为 93.91%、98.77%、100%。这些地点沿用相同的四套规则。</p>
  <details><summary>留出题答对了，为什么仍然要简化专家？</summary><p>选出每条规则在已见地址中最常用的专家，取权重中每列绝对值最大的输入位和符号。192 个发生变化的位全部对应正确。再把各规则的 256 种输入码全枚举，答对 12,284/12,288。这项核对包含训练码。</p><p>4 个错例都在世界 222008 的专家 4。第 4 列应取反第 7 位，它的权重为 −4.391。其他位的系数绝对值加起来更大，刚好在码 5、122、133、250 上压过了它们应当服从的主要输入。于是第三轮让每列只保留足够预测的少数输入位。</p></details></section>
  <section><div class="kicker">03　/　什么时候值得增加专家</div>
  <h2>让专家在保留的训练例子上证明自己</h2>
  <p>后两轮使用统计拟合，单独评测。对每个输出位，按岭回归系数的绝对值排序，选训练出错最少且最短的带符号投票。允许一个专家也不留。每个地点的 4 条记录轮流留一条验收。剩余三条用于发现候选。</p>
  <p>要求每折至少正确修改 4 例、改答率达到 60%，且整码答对数超过公共路径。四折中至少两次产生完全相同的投票规则，才保留。选路时比较历史上的整码正确数，只有能多答对题才切换。四折共用同一批训练数据。</p>
  <div id="testChoices" hidden><div class="toolbar">
  <label>条件 <select id="condition"><option value="noisy">训练答案随机错 5%</option><option value="four">四套换位</option><option value="vote">三位多数</option><option value="unequal">规则频率不等</option><option value="unstable">无可推广改法</option></select></label>
  <label>衡量 <select id="quantity"><option value="tail">低频改答整码</option><option value="normal">普通题整码</option><option value="experts">保留专家数</option></select></label><button id="resetChart">复原</button></div>
  <div id="panel"></div><p id="range" class="small"></p><p id="detail" role="status" class="ok"></p></div>
  <p><strong>24 个新世界，训练答案以 5% 概率随机写错。</strong> 轮流验收和新路由平均保留 4 个专家，低频改答 99.34%，最差世界 94.24%，普通地点 100%。先排除仅错一次的地点再直接分组，平均保留 14.21 个，改答 94.05%，普通地点 98.71%。</p>
  <p>单次验收换成新路由同样有 99.34%。相对原始单次验收加旧路由，差 0.63 个百分点，95% 配对区间为 −0.08 到 1.34。不能把抗噪收益单独归到轮流验收。</p>
  <p>在规则分别覆盖 4、8、16、32 个地点时，最稀少一组从单次验收的 75.00% 提升至 91.67%。主方案仍有 2/24 个世界漏掉该组。每折改答门槛降为 2 的补充方案在这张试卷上达 100%，需要在新任务上复核。</p>
  <p>当每个物品都随机改答时，24 个世界都保留 0 个专家，改答率也为 0。此时总准确率仍有 94.12%，说明只看总分会掩盖完全没学会长尾的事实。</p>
  </section>`
  return {title,body,visual}
}
function interactive(data) {
  const get=id=>document.getElementById(id)
  const sample=data.examples
  get('settings').hidden=false
  get('testChoices').hidden=false
  const pct=v=>(100*v).toFixed(2)+'%'
  let picked=-1
  const chosen=()=>sample[+get('world').value]
  const current=()=>chosen().address[+get('rule').value]
  function resetItems(){
    const a=chosen()
    get('item').innerHTML=a.items.map((id,i)=>`<option value="${i}">物品 ${id}</option>`).join('')
    const first=a.source.findIndex((u,i)=>u!==current().correct[i])
    get('item').value=a.seed===222001&&+get('rule').value===0 ? a.items.indexOf(178):first
  }
  function draw(){
    const s=chosen(), c=current(),i=+get('item').value, rule=+get('rule').value
    const e=picked<0?c.e:picked
    get('wires').innerHTML=wire(s,rule,i,e)
    const code=n=>n.toString(2).padStart(8,'0').split('').reverse().join('')
    const isRight=c.correct[i]===s.pred[e][i]
    get('verdict').textContent=`地址 ${c.c} 的路由选择专家 ${c.e}。当前${e?'专家 '+e:'公共路径'}输出 ${code(s.pred[e][i])}，${isRight?'整码正确':'有属性错误'}。它在这套规则所有需要改答的题中答对 ${pct(s.matrix[rule][e])}。`
    get('verdict').className=isRight?'ok':'bad'
    get('support').innerHTML=c.support.map(([u,v])=>`<code>${code(u)} → ${code(v)}</code>`).join('　')
    for(const b of get('paths').querySelectorAll('button')) b.setAttribute('aria-pressed',String(+b.value===picked))
  }
  get('world').innerHTML=sample.map((a,i)=>`<option value="${i}">${a.seed}</option>`).join('')
  get('world').onchange=get('rule').onchange=()=>{resetItems();picked=-1;draw()}
  get('item').onchange=draw
  get('paths').onclick=event=>{if(event.target.tagName==='BUTTON'){picked=+event.target.value;draw()}}
  get('reset').onclick=()=>{get('world').value='0';get('rule').value='0';picked=-1;resetItems();draw()}
  resetItems();draw()
  function chart(){
    const setting=get('condition').value, metric=get('quantity').value
    const s=data[`4_${setting}_4`], list=[['full','直接分组'],['repeat','先排除仅一次错误'],['single','只验收一次'],['gate','单次验收＋新路由'],['both','轮流验收＋新路由'],['relaxed','每折改答门槛降至 2']]
    const max=metric==='experts'?Math.max(...list.map(([a])=>s[a][metric])):1
    get('panel').innerHTML=list.map(([a,name])=>`<div class="row ${a==='both'?'focal':''}"><span>${name}</span><div><i style="width:${s[a][metric]/max*100}%"></i></div><b>${metric==='experts'?s[a][metric].toFixed(2):pct(s[a][metric])}</b></div>`).join('')
    get('range').textContent=metric==='experts'?`横轴为 0 至 ${max.toFixed(2)} 个专家。小数来自 24 个世界的平均。`:'横轴为 0 至 100%。低频改答只计真码不同于默认码的题。普通题只计使用默认规则的地址。'
    get('detail').textContent=({noisy:'有污染时，单次验收配合新路由已经达到相同均值。轮流验收能否提高抗噪能力还有待检验。',unequal:'四套规则各出现在 4、8、16、32 个地点。最少的那套，单次验收改答为 75%，轮流验收为 91.67%。',unstable:'每件物品的特殊答案独立生成。退回公共路径会错过所有真正的改答，省去无效专家也有代价。',four:'标准换位任务较容易。直接分组也能拿到满分。',vote:'每个要改的输出位取决于三个输入位的多数。投票专家恰好能表达这种规则。'})[setting]
  }
  get('quantity').onchange=get('condition').onchange=chart
  get('resetChart').onclick=()=>{get('quantity').value='tail';get('condition').value='noisy';chart()}
  chart()
}
function build(){
 const fs=require('node:fs'), path=require('node:path')
 const repo=path.resolve(__dirname,'../../../..')
 const {page,json}=require(path.join(repo,'.agents/skills/visual-research-explanation/scripts/report.cjs'))
 const out=path.join(repo,'daily_research_reports/1216/function_moe')
 const root=process.env.FNMOE_ROOT||'/data/250010109/MoE_Router/experiments/1216_function_moe'
 const data=JSON.parse(fs.readFileSync(path.join(root,'ui.json'),'utf8'))
 const {title,body,visual}=mainPage(data)
 const footer=`<section><div class="kicker">04　/　和最近的研究对照</div>
 <h2>哪些想法值得保留</h2>
 <p><a href="https://arxiv.org/abs/2401.06066">DeepSeekMoE</a> 结合细分专家和共享专家。这里让公共路径先产出一个能独立检查的答案，再让子专家读取它。<a href="https://arxiv.org/abs/2601.07372">Engram</a> 将查表作为独立计算途径，促使我们把记住替换表列为竞争解释。</p>
 <p><a href="https://arxiv.org/abs/2604.09780">The Myth of Expert Specialization</a> 提醒我们，路由相近可以由隐状态几何解释。<a href="https://proceedings.mlr.press/v306/huang26i.html">SD-MoE</a> 研究参数和梯度的谱分解。这里固定输入、替换专家，直接检查答案是否改变。</p>
 <p><a href="https://arxiv.org/abs/2609.36724">Routing in Gradient Space</a> 用梯度一致性训练路由。我们只实现了聚类初始梯度的独立对照，给对照真实簇数。<a href="https://mlg.eng.cam.ac.uk/zoubin/papers/icml05heller.pdf">贝叶斯层次聚类</a> 和<a href="https://proceedings.mlr.press/v238/reisizadeh24a.html">分组数据的混合线性回归</a>提供了用多条训练记录比较共享函数的思路。本实验采用贪心合并和线性高斯近似。</p>
 <p><a href="https://arxiv.org/html/2612.03136v1">Specialization Before Routing</a> 用目标来比较候选专家，强调事后最优与实际可部署路由的差距。<a href="https://arxiv.org/abs/2605.07260">When Are Experts Misrouted?</a> 直接考查替代路由。第一轮每地独立随机规则时，知道答案后挑专家能答对 62.22%，实际路由仅 3.37%。</p>
 <p>上述工作决定了应当检验什么。这里的对照没有复现这些论文的完整模型，也不据此主张文献首创。</p>
 <details><summary>实验口径、复核方法和剩余问题</summary>
 <p>每轮分开发与确认。第一、二、三轮各有 12 个独立确认世界，第四轮有 24 个。每个世界的物品编码、规则和地址分配均重新生成。每个世界只取一次优化初始化。配对区间用世界间差值和 t 分布计算，未作多重校正，辅助分解只用于探索。</p>
 <p>第一轮每个世界 256 个地址，每处 4 条共 1,024 个训练目标。第二轮 1,024 个地址，每处 4 条共 4,096 个训练目标。重复 64 步全批 Adam，学习率 0.15，无额外负载损失。第二轮各臂在主场景均为 4 个子专家，4,352 个可训练标量。混合的 Soft 对照及 Top-2 由枚举所有 256 个输出码复算。分组另需读训练答案、计算边际似然。所有梯度试验均为 CPU 密集模拟。</p>
 <p>第三、四轮使用训练内验收和稀疏投票，不沿用前两轮神经权重。四折验收增加拟合次数。第四轮的直接分组与简单过滤对照均使用全部四条记录。数据量相同，计算量没有配平。没有计算量、墙钟效率或真实语言训练收益结论。</p>
 <p>关键限制是题目给出了地址、物品和 8 个属性的分界，公共规则易学，每个地点也有历史。下一步应先去掉显式属性，测只给普通文本时能否自己找出可共用的预测。仍应保留同组检索和简单回归作对照。</p>
 <p>原始复核文件位于 <code>${root}/confirm01</code> 至 <code>confirm04</code> 的 results.json、逐世界参数及 manifest.json。配套的 worlds.csv 逐行记录条件、方法、分母及准确率。表中 tail、common、normal 分别为改答题、未改题和普通地点题的准确率，取值在 0 至 1 之间。support 列为新地址上给出的例子数。空格表示该指标未测。</p>
 </details></section>
 <footer>探索性合成实验 · 方法与解释由 AI 提出，供研究者裁定。记录归属为 small-model-moe 的问题 12.11。样本、图和控件均内嵌，断网可读。</footer>`
 const css=`:root{--ink:#18344a;--focus:#135776;font:17px/1.78 "Noto Sans CJK SC","PingFang SC",sans-serif}main{width:min(100% - 36px,1020px);padding:36px 0 70px}h1{font-size:clamp(27px,4.5vw,41px);letter-spacing:-.025em;margin:.3em 0}p,ol{max-width:54em}.small{color:#526979;font-size:.92em}.kicker{color:#206369;font-size:.89em;letter-spacing:.09em;font-weight:650}header p{margin:.55em 0}.leadin{font-size:1.13em}.scroll>svg{min-width:790px}.scroll{margin-bottom:0}.toolbar{display:flex;gap:9px 13px;align-items:center;flex-wrap:wrap;margin:12px 0}.toolbar button,.toolbar select{font-size:15px;padding:.4em .8em;border-color:#9aafbb}.ok,.bad{color:#154e61;background:#eef6f7;border-left:4px solid #227484;border-radius:2px;padding:12px 18px;max-width:none}.bad{color:#733414;background:#fff4e7;border-color:#c66e20}#wires{max-width:838px;margin:0 auto}#wires svg{min-width:570px}section{margin-top:2.1em;padding-top:1.6em}li{margin:10px 0}table{font-size:16px;width:100%;min-width:620px}th{background:#edf3f7}td:not(:first-child),th:not(:first-child){text-align:right}tbody tr:first-of-type{color:#10577e;font-weight:bold}details{padding:.7em 1em;background:#f4f7fa;border-radius:5px}summary{font-weight:600}code{font-size:.95em}#panel{margin:1em 0;max-width:930px}.row{display:grid;grid-template-columns:12.5em 1fr 5em;align-items:center;font-size:16px;gap:10px;margin:10px 0}.row>div{height:16px;background:#f0f4f7;border-radius:2px}.row i{height:100%;display:block;background:#6a8191;border-radius:2px}.row b{text-align:right}.focal{color:#095680;font-weight:bold}.focal i{background:#0f587f}a{text-underline-offset:.15em}#support{line-height:2;overflow-wrap:anywhere}#support code{display:inline-block} @media(max-width:600px){:root{font-size:16px}main{padding-top:24px}.row{font-size:13px;gap:6px;grid-template-columns:9em 1fr 4.8em}.toolbar{gap:8px}header p{margin:1em 0}}`
 const script=wire.toString()+'\n;('+interactive.toString()+')('+json(data)+')'
 fs.writeFileSync(path.join(out,'index.html'),page({title,body:body+footer,css,script}))
 fs.writeFileSync(path.join(out,'evidence.svg'),visual)
}
build()
