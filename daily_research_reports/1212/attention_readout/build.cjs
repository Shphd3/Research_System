// From this directory run node build.cjs. evidence.py only reads the archived forward pass.
const fs = require('node:fs');
const path = require('node:path');
const {execFileSync} = require('node:child_process');
const {page, tex, escape} = require('../../../.agents/skills/visual-research-explanation/scripts/report.cjs');
const {pair, counts, hashes} = JSON.parse(execFileSync('python', ['-B', path.join(__dirname, 'evidence.py')]));
const save = (name, content) => fs.writeFileSync(path.join(__dirname, name), content);
const ink = '#172b40', gray = '#536575', blue = '#11558b', ochre = '#975000', border = '#ced9e1';
const label = {blue:'蓝柜', yellow:'黄柜'};
const fill = {blue:'#c7e3fa', yellow:'#ffe397'};
const num = x => x.toLocaleString('en-US');
const pct = n => (100 * n).toFixed(1) + '%';
const text = (x,y,str,sz=16,c=ink,w=400,anchor='middle') =>
  `<text x="${x}" y="${y}" font-size="${sz}" fill="${c}" font-weight="${w}" text-anchor="${anchor}">${escape(str)}</text>`;
const box = (x,y,w,h,bg,stroke='none',r=8) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${bg}" stroke="${stroke}"/>`;
function figure(name,w,h,title,desc,content) {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" role="img" aria-labelledby="${name}-t ${name}-d" font-family="system-ui, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif">
<title id="${name}-t">${escape(title)}</title><desc id="${name}-d">${escape(desc)}</desc>
<rect width="${w}" height="${h}" fill="white"/>${content}</svg>`;
  if (!name.endsWith('-small')) save(name + '.svg', svg + '\n');
  return svg;
}

// Door paint encodes the actual color word. The monogram identifies the owner.
function locker(x,owner,color,score) {
  return `<g transform="translate(${x} 0)">
  ${text(0,68, owner === 'A' ? 'Alice · 位置 15' : 'Emma · 位置 33',16,owner === 'A'?blue:gray,600)}
  ${box(-70,80,140,125,fill[color],ink,5)}
  <path d="M-21 89 h42 M-21 95 h42 M-21 101 h42" stroke="${ink}" opacity=".45" fill="none" stroke-width="2"/>
  <path d="M-55 123 v30" stroke="${ink}" stroke-width="5" stroke-linecap="round"/>
  <path d="M-11 111 l-15 8 -14 31 13 6 9-17 -1 34 h38 l-1-34 9 17 13-6 -14-31 -15-8 q-11 19-22 0Z"
      fill="white" stroke="${ink}" stroke-width="2" stroke-linejoin="round"/>
  ${text(0,155,owner,20,ink,700)}${text(0,195,label[color],16,ink,600)}
  ${text(0,237,score.toFixed(3),21,owner==='A'?blue:gray,600)}
  </g>`;
}
function story(p,i) {
  const title = i ? '互换外套后' : '原来的故事';
  const target = p.colors[1], good = p.answer === target, c = good ? blue : ochre;
  return figure('jacket-'+p.id,424,341,title,
    `Alice 的外套在${label[target]}。第 15 位在四个颜色位置中得分最高。全词表首选为${label[p.answer]}。`,
    box(1,1,422,339,'white',border,12) + text(212,34,title,19,ink,650) +
    locker(112,'A',target,p.scores[1]) + locker(312,'E',p.colors[3],p.scores[3]) +
    text(212,237,'>',20,gray) + text(212,262,'四处颜色中，位置 15 得分最高',15,gray) +
    box(16,280,392,45,good?'#e9f3fa':'#fff3df') +
    text(212,309,`正确答案为${label[target]}　模型选${label[p.answer]}　${good?'答对':'答错'}`,18,c,650));
}

function responsive(factory) {
  return '<div class="wide">'+factory(false)+'</div><div class="narrow">'+factory(true)+'</div>';
}
function architecture(small) {
  const marker = small ? 'thin-arrow' : 'head-arrow';
  const header = `<defs><marker id="${marker}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
  <path d="M0 0L10 5L0 10Z" fill="${gray}"/></marker></defs>`;
  const edge = d => `<path d="${d}" stroke="${gray}" fill="none" stroke-width="2" marker-end="url(#${marker})"/>`;
  function node(cx,y,w,t,s,focus=false) {
    return box(cx-w/2,y,w,66,focus?'#e9f3fa':'#f4f7fa',focus?blue:border) +
      text(cx,y+26,t,17,focus?blue:ink,650) + text(cx,y+51,s,16,gray);
  }
  if (small) return figure('attention-small',414,534,'一个位置如何读出内容，再决定下一个词？',
    '查询头 4 和 5 共享同一份键值，分别计算权重，结果拼接并与残差相加。',
    header + text(207,23,'L19 输入　50 × 1,024　先做 RMSNorm',18,ink,650) +
    edge('M207 33 V57') +
    node(207,60,398,'末位查询 q[4] 与 q[5]　各 1 × 128','共用 K[2] 和 V[2]　各 50 × 128') +
    edge('M207 126 V142 H104 V160') + edge('M207 142 H310 V160') +
    node(104,163,192,'头 4 匹配并读值','50 个权重 → 128 维',true) +
    node(310,163,192,'头 5 独立读值','50 个权重 → 128 维') +
    edge('M104 229 V284') + edge('M310 229 V284') + text(207,263,'并入另 14 个头',16,gray) +
    node(207,287,398,'拼接 16 个头，再投影写回','16 × 128 = 2,048 → 1,024') +
    edge('M207 353 V393') + text(112,377,'原末位状态',16,gray) + edge('M163 371 H206') +
    node(207,396,398,'加残差 → 前馈与残差 → 后续层','L27 后归一化　末位向量 1,024 维') +
    edge('M207 462 V492') + text(207,519,'投影到 151,936 个词元，选得分最高的一个',17,blue,650));
  return figure('attention',880,540,'哪一步决定读哪里，哪一步决定输出哪个词？',
    '末位的查询头 4 和 5 共用第 2 组键值。每个头单独打分并读值。16 个头的输出拼接、投影，与残差相加，再经过前馈与后续层得到词表分数。',
    header + text(440,27,'L19 输入 H　50 × 1,024　·　先做 RMSNorm',19,ink,650) +
    edge('M440 37 V67') + edge('M440 48 H152 V67') + edge('M440 48 H728 V67') +
    node(152,70,252,'查询头 4　WQ[4]','取末位 q[4]　1 × 128',true) +
    node(440,70,280,'共享的键值头 2　WK[2]、WV[2]','K[2] 与 V[2] 各 50 × 128') +
    node(728,70,252,'查询头 5　WQ[5]','取末位 q[5]　1 × 128') +
    edge('M152 136 V195') + edge('M728 136 V195') +
    edge('M406 136 V164 H245 V195') + edge('M474 136 V164 H635 V195') +
    text(440,187,'两头读同一份 K[2]、V[2]',15,gray) +
    node(152,198,272,'匹配 K[2]，归一化后读 V[2]','50 个权重 → 128 维',true) +
    node(728,198,272,'独立打分，读取同一组值','50 个权重 → 128 维') +
    text(440,234,'另 14 个头各输出 128 维',16,gray) +
    edge('M440 247 V303') + edge('M152 264 V286 H268 V303') + edge('M728 264 V286 H612 V303') +
    node(440,306,454,'拼接 16 个头，再用 WO 写回','16 × 128 = 2,048 → 1,024') +
    edge('M440 372 V405') + text(195,393,'原末位状态　1,024 维',16,gray) + edge('M290 388 H439') +
    node(440,408,626,'加残差 → 本层前馈与残差 → L20 至 L27 → 最终归一化','末位向量 1,024 维　·　图中只展开一个预测位置') +
    edge('M440 474 V503') +
    text(440,527,'词表投影　1,024 → 151,936 个分数　·　取最大值对应的词元',18,blue,650));
}

const tableName = {name:'直接问物品名', use:'改问物品的用途'};
function outcomes(key,small) {
  const data = counts[key];
  const width = small ? 392 : 510;
  const rows = [1,0].map((hit,i) => {
    const [miss,correct] = data[hit], n = miss + correct;
    const cut = width * correct/n, y = 96 + 105*i;
    if (small) return text(11,y-30,(hit?'定位正确':'定位未通过')+'　n = '+num(n),16,ink,600,'start') +
      text(403,y-30,'错答率 '+pct(miss/n),16,ochre,600,'end') +
      box(11,y-16,cut,42,blue,'none',0) + box(11+cut,y-16,width-cut,42,ochre,'none',0) +
      text(11+cut/2,y+11,'答对 '+num(correct),16,'white',600) +
      text(11+cut+(width-cut)/2,y+11,'答错 '+num(miss),16,'white',600);
    return text(24,y+5,hit?'定位正确':'定位未通过',17,ink,600,'start') +
      text(24,y+29,'n = '+num(n),16,gray,400,'start') +
      box(173,y-10,cut,42,blue,'none',0) + box(173+cut,y-10,width-cut,42,ochre,'none',0) +
      text(173+cut/2,y+17,'答对 '+num(correct),16,'white',600) +
      text(173+cut+(width-cut)/2,y+17,'答错 '+num(miss),16,'white',600) +
      text(790,y+17,pct(miss/n),20,ochre,650);
  }).join('');
  if (small) return figure('outcomes-'+key+'-small',414,248,tableName[key]+'时，定位与回答是否一致？',
    '每行按该组题目数归一化，蓝色为答对，琥珀色为答错。',
    text(11,24,tableName[key]+'　·　128 个故事，共 2,048 题',17,ink,650,'start') + rows);
  return figure('outcomes-'+key,868,270,tableName[key]+'时，定位与回答是否一致？',
    '按定位结果分组。每行的长度是本组全部问题，右侧给出本组答错的比例。',
    text(24,32,tableName[key]+'　·　128 个故事，共 2,048 题',18,ink,600,'start') +
    text(790,66,'组内错答率',16,ochre,600) + text(173,71,'0%',14,gray) +
    text(428,71,'50%',14,gray) + text(683,71,'100%',14,gray) +
    '<path d="M173 78V244 M428 78V244 M683 78V244" stroke="#ced9e1" stroke-dasharray="4 4"/>' + rows);
}

function balance(m) {
  const d = 4+m, y = (2-m)/d;
  return `<g id="weights">
    ${text(18,30,'目标的权重',17,blue,600,'start')}
    ${text(434,30,pct(3/d),18,blue,650,'end')}
    ${box(18,43,416*3/d,30,blue,'none',0)}
    ${Array.from({length:m+1},(_,i) => box(18+416*(3+i)/d,43,416/d,30,'#a9b9c7','white',0)).join('')}
    ${text(18,99,'每个其他位置',15,gray,400,'start')}
    ${text(434,99,pct(1/d),16,gray,500,'end')}
    ${text(18,145,'读出的标量',17,ink,600,'start')}
    ${text(434,145,(y>0?'+':'')+y.toFixed(3),20,y<0?ochre:blue,650,'end')}
    <path d="M32 169H420 M226 156V182" stroke="${gray}" stroke-width="1.5"/>
    <line x1="226" y1="169" x2="${226+194*y}" y2="169" stroke="${y<0?ochre:blue}" stroke-width="7"/>
    <circle cx="${226+194*y}" cy="169" r="7" fill="${y<0?ochre:blue}"/>
    ${text(32,201,'−1',15,gray)}${text(226,201,'0',15,gray)}${text(420,201,'+1',15,gray)}</g>`;
}
const balanceInitial = figure('weights-example',452,212,'目标始终排第一，读出的值会变号吗？',
  '上方深蓝表示目标的权重，灰色代表其余各位置的权重。下方圆点为各位置标量的加权和。',balance(0));
const title = '位置找对了，为什么还会答错？';
const sections = pair.map(story).join('');
const after = pair[1];
const scores = after.scores;
const gap = after.logits[1]-after.logits[3];
const countNote = key => {
  const [[miss, rescued], [wrong, right]] = counts[key];
  return `${tableName[key]}，定位正确的 ${num(right+wrong)} 题中有 ${num(wrong)} 题答错。另有 ${num(rescued)} 题定位没过关，模型仍然答对。`;
};
const raw = String.raw;
const body = `
<header>
<div class="meta">Qwen3-0.6B-Base　·　冻结模型的事实读取</div>
<h1>${title}</h1>
<p class="lead"><strong>注意力头找对了位置，模型仍然可能答错。</strong>因为这个头会把多个位置的内容混在一起。即使它读对了，其他头和后续层也会影响最后的答案。</p>
</header>
<h2>两件外套换了柜子，答案跟着换了吗？</h2>
<p>两次都问“Alice 的外套在哪个柜子里？”先盯住写着 A 的外套。它从蓝柜换到黄柜，如果模型跟着这条事实走，答案也应该从蓝变黄。</p>
<figure>
<div class="pair">${sections}</div>
<figcaption>实测 · 柜子下方是 L19 查询头 4 对该词位的匹配分数。另外两台相机所在柜子的颜色也参加排名。这里比较前文四个颜色位置，模型最后要在整个词表中选词。</figcaption>
</figure>
<p>看换柜后的结果。第 15 位已经写着 <strong>yellow</strong>，而且这个位置仍然排第一。可到了最后选词时，blue 得了 ${after.logits[1].toFixed(3)} 分，yellow 得了 ${after.logits[3].toFixed(3)} 分。蓝色还领先 ${gap.toFixed(3)} 分。</p>
<p>这两次排名到底在比较什么？顺着模型算一遍，就能看见它们之间隔着哪些步骤。</p>
<details><summary>核对两条原文、四处位置分数和候选词分数</summary>
${pair.map(p => `<h3>输入 ${p.id}</h3><pre lang="en">${escape(p.text)}</pre>
<div class="scroll"><table><thead><tr><th>位置</th><th>该处颜色</th><th>位置匹配分</th><th>该词的输出分</th></tr></thead>
<tbody>${p.colors.map((color,j)=> `<tr><td>${[6,15,24,33][j]}</td><td>${color}</td><td>${p.scores[j].toFixed(5)}</td><td>${p.logits[['red','blue','green','yellow'].indexOf(color)].toFixed(3)}</td></tr>`).join('')}</tbody></table></div>`).join('')}
<p>输出分是 softmax 前的 logit。每行按颜色词把两种分数对齐，跨列比较数值大小没有意义。两条展示题都排除在后面的统计之外。</p></details>
<section>
<h2>从给位置打分，到给下一个词打分</h2>
<p>输入停在 “It is in the”。最后一个词元 the 位于第 49 位（从 0 编号）。模型从这里向前文提问。查询 Q 描述要找什么，键 K 用来匹配，值 V 提供内容。沿左侧头 4 下行，看它在哪里与其他头汇合。</p>
<figure>
${responsive(architecture)}
<figcaption>计算示意 · 单个样本，省略批次维。编号从 0 起。输入形状按词位数 × 隐藏维度写。Q、K 取各自归一化和旋转位置编码后的量。图中只展开 16 个查询头中的两个。</figcaption>
</figure>
<p>头 4 和头 5 看的是同一份键和值，提的问题却可以不同。顺着头 4 往下看，它给 50 个位置各分了一份权重。<strong>排在后面的位置，也有机会影响读出的内容。</strong></p>
<details><summary>核对张量维度和参数共享</summary>
<p>以行向量右乘为约定。末位的 1,024 维输入经过查询投影得到 16 × 128 个数。K、V 各有 8 个头，每个投影把 1,024 维映射到 8 × 128 维。每两个相邻查询头共用一个键值头。</p>
<p>对单个查询头，1 × 128 的查询乘以转置后的键矩阵 128 × 50，产生 50 个分数。权重行向量乘以 50 × 128 的值矩阵，得到 1 × 128 的结果。拼接并投影到 1,024 维后才可与残差相加。</p>
<p>同一层在各个词位复用投影参数。输入嵌入与词表输出共用权重。这里用冻结模型做前向，所有参数保持不变。</p></details>
</section>
<section>
<h2>排第一的位置没变，读出来的数能变号吗？</h2>
<p>先做个数学算例。假设只留两个位置，每处只存一个数。目标存 +1，另一处存 −1。两处的匹配分取指数后分别是 3 和 1。除以总和 4，权重就是 ¾ 和 ¼。读出的数为 ¾ × 1 + ¼ × (−1) = ½。</p>
<p>现在每次多放一个位置。它和第二处完全一样。目标仍然排第一。先猜一猜，新加几个位置后，读出的数会变成负数？</p>
<div class="lab">
<div>
<form hidden id="adjust">
<label for="extra">新加的位置数 <output id="m" for="extra">0</output></label>
<input type="range" min="0" max="8" value="0" step="1" id="extra">
<div class="actions"><button type="button" id="jump">加到 3 个</button> <button type="reset">复原</button></div>
</form>
<p id="calc" aria-live="polite">目标有 3 份，所有对手合起来只有 1 份。读出的数为 +0.500。</p>
<small>深蓝段是目标权重。每一灰段代表另一个位置。圆点表示加权和，越过零点后改用琥珀色。</small>
</div>
<figure>${balanceInitial}<figcaption>数学算例 · 所有值由上面的假设算出。</figcaption></figure></div>
<p>把刚才的变化写成公式。记新增位置数为 ${tex('m')}。这时共有 ${tex('1+m')} 个位置提供 −1。分母始终为正，结果的符号由分子决定。</p>
${tex(raw`y = \frac{3-(1+m)}{3+(1+m)} = \frac{2-m}{4+m}`, true)}
<p>新增 2 个时刚好抵消。新增 3 个时读出 −1/7。<strong>排第一保证它赢过每一个对手，保证不了它赢过对手的总和。</strong>这个算例给出了一种可能。要解释那件外套，还得回到真实模型。</p>
<details open><summary>推广到任意数量的位置和任意维度的 V</summary>
<p>记第 ${tex('i')} 处的匹配分为 ${tex('s_i')}，值向量为 ${tex('v_i')}。先把分数取指数，再除以所有可见位置的指数和，得到权重 ${tex('a_i')}。读出的向量 ${tex('y')} 是这些值的加权和。</p>
${tex(raw`a_i=\frac{e^{s_i}}{\sum_j e^{s_j}},\qquad y=\sum_i a_i v_i`,true)}
<p>把向量投影到一个固定方向，加权求和与投影可以交换。上面的标量例子就适用于这一个方向。两个位置的权重相除时，公共分母消去。</p>
${tex(raw`\frac{a_i}{a_j}=e^{s_i-s_j}`,true)}
<p>换柜的实测中，第 15 位和第 33 位的分数为 ${scores[1].toFixed(3)} 和 ${scores[3].toFixed(3)}。由此算出权重比约为 <strong>${Math.exp(scores[1]-scores[3]).toFixed(2)} 倍</strong>。算出它们各自的权重还需要其余 48 处的分数。这里没有测得那 48 处在答案方向上写了什么。</p>
</details>
</section>
<section>
<h2>回到实测，找到位置却答错的情况有多常见？</h2>
<p>固定同一个头。正确颜色所在的位置必须严格胜过另外三处，才算定位正确。全词表首选与正确颜色词元相同，才算答对。每行表示该组的全部题目，先看右侧答错的比例。</p>
<div id="modes" hidden class="actions"><button type="button" aria-pressed="true" data-view="name">问物品名</button>
<button type="button" aria-pressed="false" data-view="use">问用途</button></div>
${Object.keys(counts).map(key=>`<figure id="${key}">
${responsive(small => outcomes(key,small))}
<figcaption>实测 · ${countNote(key)}</figcaption></figure>`).join('')}
<p>看第一行的琥珀色部分。即使这个头定位正确，也有约四分之一的题答错。再看第二行的蓝色部分。即使它没有定位正确，模型有时也能答对。</p>
<p>同一故事派生出多道题。这里数的是题，独立抽取的单位是故事。两种问法下，进入第一行的题目也会变化。这张图只能说明两次排名会分歧，不能判断哪个环节导致错答。</p>
</section>
<section>
<h2>如果继续追这件外套，先查哪一步？</h2>
<p>算例说明，其他位置可以抵消目标值。真实模型还有另一种可能。这个头写回时已经偏向 yellow，别的路径随后把优势抵消了。两者都能产生开头的错答。</p>
<p>我建议先看<strong>头 4 刚写回去的那一刻</strong>。对这件外套，就问它的写入更偏向 yellow 还是 blue。具体地，把这个头经输出投影写回的向量，投到 yellow 与 blue 两个词的输出权重差方向上。</p>
<p>把这个比较用在定位正确的答对题和错答题上。若错答题在写回时已偏向对手，就拆开各个位置的贡献。若写回仍偏向正确颜色，就沿后续层找优势在哪一步消失。若两组都没有清晰方向，这个读数还分不出两种解释。</p>
<p>这是 AI 提议的下一步，尚未执行。当前的四处位置分数不足以还原写回向量。补测后也只能先判断方向，因果作用仍需受控干预。</p>
<details><summary>试着复述　目标权重是另一处的 3 倍，能推出答对概率为 75% 吗？</summary>
<p>不能。只有两个位置时，75% 描述这个头给目标位置分的权重。加入其他位置，连这个占比也会改变。要得出答对概率，还要经过值的混合、各层计算与词表上的归一化。</p></details>
</section>
<footer><details><summary>数据出处、复算口径和校验值</summary>
<p>来源为 1212_representation_geometry 的原生前向。两条展示题取 inputs/stories.jsonl 第 4、6 号输入，从 0 计。主统计只用 family ≥ 0。每种问法包含 128 个故事，每个故事有 4 个提问目标和 4 种交换状态。两种问法按物品名和用途区分。</p>
<p>位置分取 full/stories.npz 的 qk[:,19,4,:]。用目标位置与其他三处的最大分比较。词表首选取 top，按题目核对正确词元 ID。两张图的四格计数逐一对照 analysis/paired_read.json。模型配置与 full/receipt.json 对应。</p>
<p>运行目录为 <code>/data/250010109/MoE_Router/experiments/1212_representation_geometry</code>。读取与统计见 <code>Projects/small-model-moe/code/1212_representation_geometry/</code> 下的 measure.py 和 paired_read.py。本图解由 evidence.py 与 build.cjs 生成。</p>
${Object.entries(hashes).map(([f,h])=>`<p>${f}<br><code>${h}</code></p>`).join('')}
</details></footer>`;

const css = `
header { margin-bottom: 1.7rem; border-top: .28rem solid var(--focus); padding-top: 1.35rem }
.meta { color: var(--focus); font-size: .85rem; letter-spacing: .06em; font-weight: 600 }
.lead { font-size: 1.12rem }
.pair, .lab { display: grid; gap: 1.2rem; grid-template-columns: repeat(2, minmax(0,1fr)); align-items: center }
.pair svg, .narrow svg, .wide svg { width: 100%; display: block }
.narrow { display: none; max-width: 28rem; margin: auto }
.lab { border-block: 1px solid var(--line); padding: .85rem 0 }
#adjust label, #adjust input { display: block; margin: 0 0 .75rem }
#adjust output { font-weight: bold; margin-left: .4em }
.actions:not([hidden]) { display: flex; gap: .5rem; flex-wrap: wrap }
#calc { font-weight: 600 }
pre { padding: 1rem; background: var(--paper) }
details { padding: .65em 0 }
summary { font-weight: 600 }
table { width: 100% }
td, th { white-space: nowrap }
@media(max-width:740px) {
  .wide { display: none }
  .narrow { display: block }
  .pair,.lab { grid-template-columns: minmax(0,1fr); gap: .65rem }
  .lab figure { margin: 0 }
  .katex { font-size: 1.04em }
}
`;
const script = `
const ink='${ink}', gray='${gray}', blue='${blue}', ochre='${ochre}';
const escape=${escape.toString()}, text=${text.toString()}, box=${box.toString()}, pct=${pct.toString()};
${balance.toString()}
const form=document.querySelector('#adjust'), slider=document.querySelector('#extra');
function update() {
  const m=Number(slider.value), y=(2-m)/(4+m);
  document.querySelector('#m').value=String(m);
  document.querySelector('#weights').outerHTML=balance(m);
  const effect=m===2?'两边刚好抵消':m<2?'目标占优':'对手合起来更重';
  document.querySelector('#calc').textContent='目标有 3 份，对手合计 '+(m+1)+' 份。'+effect+'，读出的数为 '+(y>0?'+':'')+y.toFixed(3)+'。';
}
form.hidden=false;
update();
slider.oninput=update;
form.onreset=event=>{event.preventDefault();slider.value=slider.defaultValue;update()};
document.querySelector('#jump').onclick=()=>{slider.value='3';update()};
const modes=document.querySelector('#modes');
modes.hidden=false;
function select(key) {
  for(const button of modes.querySelectorAll('button')) {
    const active=button.dataset.view===key;
    button.setAttribute('aria-pressed',String(active));
    document.getElementById(button.dataset.view).hidden=!active;
  }
}
for(const button of modes.querySelectorAll('button')) button.onclick=()=>select(button.dataset.view);
select('name');
`;
save('index.html',page({title,body,css,script}));
