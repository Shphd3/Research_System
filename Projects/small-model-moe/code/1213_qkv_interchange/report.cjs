// Render the combined reading copy from the actual project SVGs and measured values.
const fs = require('node:fs'), path = require('node:path');
const puppeteer = require('/data/250010109/tools/markdown-pdf/node_modules/puppeteer-core');
const [project,root] = process.argv.slice(2).map(p=>path.resolve(p));
const main=path.join(project,'research/small-model-moe/main');
const directory=path.join(root,'report');
const title='从表征相似性到事实读取';
const figure=(name,first=false)=>'<img alt="'+name+'" src="file://'+path.join(main,first?'explore/1212_representation_geometry':'experiments/07_frozen_context_kv/E02_qkv_interchange','figures',name+'.svg')+'">';
const pages=[];
function page(kind,head,body,src){
 const id=pages.length+1;
 pages.push('<section><header><span>小模型研究　/　事实读取与历史信息</span><b>'+kind+'</b></header><article><h1>'+head+'</h1>'+body+'</article><footer><div>'+src+'</div><span>0'+id+'　/　08</span></footer></section>');
}
page('问题与主要发现',title,`
<div class="lead">模型看对了位置，就一定会用那里的信息吗？我们把问外套时的读取方式移给问相机的模型，让它继续计算，直接观察它会不会改口。</div>
<h2>先读同一段话</h2>
<div class="quote">Alice put her camera in the <strong>red</strong> locker. Alice put her jacket in the <em>blue</em> locker.<br>Emma put her camera in the green locker. Emma put her jacket in the yellow locker.<br><br>Question: Where is Alice's camera?<br>Answer: It is in the ＿＿</div>
<p>Alice 的相机在红柜，外套在蓝柜。Emma 也有这两件物品。若只记得“相机”，就可能答成 Emma 的绿柜。若只记得“Alice”，又可能答成她的蓝柜。<b>模型需要同时保留哪些信息，才能把人物、物品和柜色连对？</b></p>
<h2>这个问题从哪里来</h2>
<p>之前的组会从“常见背景能不能帮助学习稀有细节”，谈到“能否先用粗略背景找到范围，再读取其中的具体事实”。这关系到共享历史记录的设计。若同一人的记录只留一份摘要，下次提问还能分出她的相机和外套吗？</p>
<h2>两次实验给了我们什么答案</h2>
<p><b>第一次找位置。</b> 在 28 层的语言模型里，问题所指的事实被改动时，答案前的最后一个词 <i>the</i> 在中后层反应明显。一个头常常把位置排对，模型依然会答错。</p>
<p><b>第二次动手换。</b> 在L19 交换查询，512 次都向另一种颜色移动。在 L22 却全部反向。保留模型怎样区分两条记录，比只看两条记录有多相似更有信息量。</p>
<div class="note">两次都使用本地冻结的 Qwen3-0.6B-Base，层号从 0 数到 27。这里研究下一词预测。没有训练、减少缓存或测量加速。</div>`,'问题 07　·　原文见固定例。独立故事的统计不含本页示例。');
page('E01　/　层间结构','相邻层很像，能说明它们可以共享吗？',`
<p>语言模型为每个词元保存一串数，叫隐藏状态 <b>H</b>。每层会在上一层留下的状态上加一些新内容。它还生成供其他位置匹配的键 <b>K</b> 和可被读回的值 <b>V</b>。</p>
<p>我们从 384 篇英文文本取出 3,072 个对齐词位。先看同一层怎么排列这些词位之间的远近，再看两层的排列有多像。这个相似度叫<b>中心化核对齐（CKA）</b>。横纵轴都是层号，每格比较两层。先看上排，再看下排换过计算方法后还剩什么。</p>
`+figure('cka',true)+`
<p><b>左列。</b> 相邻层 H 的平均 CKA 是 0.950。每层用输出减去输入，只看新增加的部分，降到 0.465。两层可能沿用许多旧信息，同时做出不同修改。</p>
<p><b>右列。</b> L14 和 L15 的 V 只有 0.157。将居中后的向量调到等长再算，升到 0.804。少数长向量就能制造明显的分界，凭热图很难认定这里从“词”转向了“句子”。</p>
<div class="note">再控制词距，同句 V 的相似度优势在中层比浅层高 0.00931，95% 区间为 [0.00590, 0.01273]。中层与深层仍分不清。下面改用已知答案的故事。</div>`,'E01　·　自然文本 384 篇，句界对照 8,853 组。按文章重抽。');
page('E01 → E02　/　语义对照','答案前的同一个词，对什么变化敏感？',`
<p>固定问 Alice 的相机。第一版把两台相机的柜色互换，正确答案改变。第二版把两件外套的柜色互换，正确答案不变。两版都只换两个词。我们看 <i>the</i> 的向量偏离原版多远，然后用第一版的变化减去第二版的变化。</p>
`+figure('semantic',true)+`
<p><b>横轴是层号，纵轴是两种变化之差乘 1,000。</b> 正值越大，越能分清当前问题所指的事实。图中三个纵轴刻度不同。比如原词题 L21 的 V，相关交换距离 0.05144，无关交换 0.01865，相差 0.03279。这个 V 在答前，和下一次实验要移植的历史颜色 V 位于不同词位。</p>
<h2>要把人名和物品名拆开看</h2>
<p>这次固定四句话，换问题里的一个条件。注意力头是模型内并行读取前文的一条路径。第一轮观察到，L19 第 4 号头把正确位置排在前面，和模型最终更偏好正确颜色是两回事。</p>
<table><thead><tr><th>同一人换物品，每种 1,024 对</th><th>位置两次都对</th><th>输出两次都排对</th></tr></thead>
<tr><td>直接问相机和外套</td><td>985</td><td>493</td></tr><tr><td>只说拍照和保暖等用途</td><td>504</td><td>254</td></tr></table>
<div class="note">这就给了第二次实验一个候选。这个头可能真的传递了选择结果，也可能只是跟着物品名指向了正确位置。需要只改这个头的一次读取，观察最终答案。</div>`,'E01　·　128 个故事，每个故事四种配色，每种配色两对问题。');
page('E02　/　基线与竞争解释','先检查模型能否跟着规则换答案',`
<p>第二轮另抽 128 个故事，使用相同的模型权重，以更高的计算精度重算原样和替换后的分数。先让模型照常作答。每对题都有两个不同的正确颜色。连续两次把正确颜色排在另一个颜色前面才算过关。这样，一直答红色不能得分。</p>
<table><tr><th>换什么</th><th>哪些词保持不变</th><th>两次都排对</th></tr>
<tr><td>人名</td><td>都问相机，换成问 Emma</td><td>200 / 256</td></tr>
<tr><td>物品名</td><td>都问 Alice，换成问外套</td><td>142 / 256</td></tr>
<tr><td>用途</td><td>同一个人，分别说拍照和保暖</td><td>52 / 128</td></tr>
<tr><td>临时规则</td><td>同一问法，只改前面的两条映射</td><td>50 / 256</td></tr></table>
`+figure('behavior')+`
<h2>为什么最后一行决定了结论的范围</h2>
<p>四句事实写完，才告诉模型游戏口令。一版“拍照”指相机，另一版指外套，同时交换“保暖”的对应物。两条规则合起来用词相同，最后的问题也一字不动。前面颜色位置的 K、V 在两个版本里逐项相同。</p>
<p>规则题单问有 306/512 次两色排对，但两版都对仅 19.5%，95% 区间为 14.8% 到 24.2%。没有达到事前要求。若进一步要求两次全词表首选都对，只剩 25/256 对。</p>
<div class="note">用途题仍有选择能力，削弱了完全靠重复物品名的解释。模型尚不能稳定服从与常识相反的口令。不能把随后观察到的查询变化直接解释成通用推理。</div>`,'E02　·　门槛要求分差下界为正且成对正确率下界高于 25%。后者是独立公平二选的参照。');
page('E02　/　定向替换','只换一次读取，答案会不会改口？',`
<p>最后一个 <i>the</i> 产生一个查询 <b>Q</b>，和前面的键 K 比较。匹配得分决定每个位置分到多少注意力。每个头把各处的 V 按权重加起来，交给后续网络。</p>
<p>问相机时，L19 第 4 号头给红蓝两处的注意力合计 <b>7.67%</b>。其中红色占 <b>80.35%</b>，问外套时红色只占 <b>12.37%</b>。保留 7.67% 和全部 V，只换其中红蓝的分配比例。之后让模型正常算到整个词表。</p>
<div class="note">用正确颜色的原始分数减竞争色的分数，得到分差。D 等于替换前分差减去替换后分差，单位为 logit。D 为正表示偏好向另一版移动。原先领先，后来落后，才叫两色翻转。</div>
`+figure('choice')+`
<p><b>看左图。</b> 目标改动 +0.0768，改另一人 +0.0005。把相同的改变量送给共用 KV 的第 5 号头也有 +0.0632。目标比它多 +0.0136，同时区间 [0.0119, 0.0157]。主头确有影响，但另一条路径也能传递这个变化。</p>
<p><b>看右图。</b> 第 4 号头更常排对位置，第 5 号头却给两处更多总权重，平均 60.9% 对 7.5%。各自替换自己的比例，原先答对两色的 398 问里分别翻转 12 和 82 问。换 16 个头的全部 Q 则翻转 106 问。</p>
<h2>看两道真实题</h2>
<p>只改第 4 号头，Alice 的红色从领先 0.940 降到领先 0.842，仍答红色。Kate 的手机在棕柜，剪刀在粉柜。问手机，棕色从领先 0.0806 变为落后 0.0036，全词表首选真的从棕色变成粉色。后一例从确实翻转的题中选出。</p>`,'E02　·　直接问物品的 512 个方向。主头预先指定，第 5 号头自身的效应来自事后扫描。');
page('E02　/　历史记录','怎样分清“找哪一条”和“读回什么”？',`
<p>仍问 Alice 的相机。原文是相机在红柜，外套在蓝柜。准备下列两个新版本，二者都让相机的正确答案变成蓝色。再回到原问题，移植每个版本的两个颜色位置在 L19 的 K、V 或两者。答案前的 Q 保持原样。</p>
<table><tr><th>另一个版本</th><th>第一条记录</th><th>第二条记录</th></tr>
<tr><td>原样</td><td>相机　→　红</td><td>外套　→　蓝</td></tr>
<tr><td>甲 · 只换物品名</td><td><strong>外套</strong>　→　红</td><td><strong>相机</strong>　→　蓝</td></tr>
<tr><td>乙 · 只换柜色</td><td>相机　→　<em>蓝</em></td><td>外套　→　<em>红</em></td></tr></table>
`+figure('kv')+`
<p><b>左图。</b> 物品名换了，颜色词没动。只移植 K 就能改变模型把哪一处当作相机的记录。扣去移植另一人记录的效果，K 比 V 多 +0.283，95% 区间 [0.266, 0.299]。</p>
<p><b>右图。</b> 物品名不动，颜色词互换。此时 V 比 K 多 +0.532，95% 区间 [0.504, 0.560]。全词表原先首选正确的 358 问中，单换乙版 V 有 89 问真的改答另一个颜色。</p>
<div class="note">在这一层的这两个位置，K 帮助选对物品，V 带回能影响预测的颜色信息。若只换人名，颜色位置 K 的净效应只有 +0.015。尚没有证据说模型用同一种办法先找人、再找物。</div>`,'E02　·　同一问题、同一层、相同位置。两图横轴都已减去另一人对照。');
page('E02　/　全层复核','同样替换查询，为什么还要逐层看？',`
`+figure('layers')+`
<p>上图每次只改一层的末词 Q，或者只换两处的比例。512 问中，换 L19 的全 Q 都向另一版移动，换 L22 却都让原正确颜色相对更占优。下图每格只换一个头。L22 第 7 号头为 −0.837，第 9 号头为 +0.222。按整层平均可能漏掉方向相反的路径。</p>
<p>我们从原文重新定位颜色，整段重算 L19 和 L22。7,168 个输出的首选都与第一次一致。相同题上的复核排查了程序错误，尚不能解释 L22 为什么反向。</p>
<h2>下一步只检验共享内容会丢掉什么</h2>
<p>Q 是问题发来的查询，缓存中存的是历史 K 和 V。把两条 V 都换成均值，即使 Q 和 K 仍能分清相机、外套，读回的内容也一样。先固定 Q、K、位置和权重，在 L19、L22 分开比较原样、同人均值和等距错组均值。交叉排列人名，拆开“同一个人”和“紧挨着写”。</p>
<div class="note">若同人回填让细节丢失，就要考虑保留能被查询选中的差异。若同人与错组相近，按人共享缺少额外依据。这是下一项建议。回填没有减少槽位，不能报告压缩率。</div>`,'E02　·　扫描为探索性结果。出处见问题 07、两份 Protocol、原始分数表和独立计算复核。');
page('推导与下一项实验　/　尚未执行','把两条记录合成一条，会少掉什么？',`
<p>还用红柜和蓝柜。只看一个头，先把它分给两处的总注意力固定住。两条记录各贡献一个向量，记作 V红 和 V蓝。设它在两处之间给红柜的比例是 r。</p>
<div class="lead">两处读回的加权平均 = 共同部分 + 随问题改变的部分<br>共同部分 = (V红 + V蓝) / 2<br>随问题改变的部分 = (r − 0.5) × (V红 − V蓝)</div>
<p>这条等式把两条记录加权平均后拆成两项。再乘两处的总注意力，才是这两处对整个头输出的贡献。第 5 页固定例中，问相机时 r 是 0.8035，问外套时 r 是 0.1237。第二项的系数从 <strong>+0.3035</strong> 变成 <em>−0.3763</em>。这就让同一份历史可以回答两个问题。</p>
<p><b>如果把两条 V 都换成均值，差值一项消失。</b> 即使查询能准确地找到相机，这个头也取不到红蓝区别。反过来，若把带位置信息的两个最终 K 改成完全一样，Q 对两处打分相同，r 恒为 0.5，这一项同样消失。其他头和层可能补救，所以最终损失仍要实测。</p>
<h2>把这个推导变成一次能做判断的实验</h2>
<table><tr><th>只在原位改 V</th><th>想知道什么</th></tr>
<tr><td>原样读取</td><td>变换人物顺序后，基座本来能否把两问都答对？</td></tr>
<tr><td>同一个人的两处回填均值</td><td>拿掉物品之间的差异，模型还分得清两件东西吗？</td></tr>
<tr><td>不同人的两处回填均值</td><td>同样改两处、碰到目标且匹配词距，是否伤得一样？</td></tr></table>
<p>让两个人的记录交错出现，再平衡物品、颜色和先后顺序。分别在 L19、L22 测量。横轴放上述三个条件，纵轴看两色分差和成对正确率，再核对全词表首选。若按人分组并没有更好地保留答案，就没有额外理由按人合并。</p>
<div class="note"><b>真正的存储问题还在后面。</b> 完整保留均值和差值依旧要存两份向量。合成一个位置还会改变这一组获得的总注意力。只有能用更少的存储保留有用差异，同时守住真实任务的表现，才有压缩收益。</div>`,'AI 提出的下一项比较。原位回填不减少历史位置。尚未训练、压缩缓存或测量推理速度。');

const html=`<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>`+title+`</title><style>
@page{size:210mm 297mm;margin:0}*{box-sizing:border-box}
body{margin:0;font:16px/1.65 "Noto Sans CJK SC",sans-serif;color:#15334a;background:white}
section{width:210mm;height:296.8mm;position:relative;break-after:page;padding:12mm 15mm 12mm}
section:last-child{break-after:auto}header,footer{display:flex;justify-content:space-between;align-items:center;color:#47647b;font-size:12.5px}
header{border-bottom:1.5px solid #0d7880;padding:0 0 9px;letter-spacing:1px}header b{color:#066b63}
footer{position:absolute;bottom:9mm;left:15mm;right:15mm;border-top:1px solid #c2d2db;padding-top:8px;font-size:11.6px}
footer span{font-weight:700;color:#0c7569}footer div{max-width:92%}
h1{font-size:28px;line-height:1.3;margin:21px 0 17px;letter-spacing:.2px}h2{font-size:19px;line-height:1.4;margin:20px 0 7px;color:#066b63}
p{margin:9px 0;text-align:justify}strong{color:#006c61}em{color:#b34a20;font-weight:bold;font-style:normal}
.note,.lead,.quote{background:#edf6f5;border-left:3px solid #067467;padding:11px 17px;margin:16px 0 5px;font-size:15px}
.lead{font-size:18px;line-height:1.65}.quote{font-family:"Noto Sans CJK SC",sans-serif;font-size:15.4px;background:#f3f6f8;border-color:#b2c1ca}
table{width:100%;border-collapse:collapse;margin:14px 0;font-size:15px;line-height:1.5}th,td{padding:7px 11px;text-align:left;border-bottom:1px solid #dce6ec}
th{color:#114757;background:#e7f1f3}img{margin:14px auto 10px;display:block;width:100%}
section:nth-child(7) img{width:95%;margin-top:4px}
</style><body>`+pages.join('')+'</body></html>';
async function render(){
 const file=path.join(directory,'read.html');
 fs.mkdirSync(directory,{recursive:true});fs.writeFileSync(file,html);
 const browser=await puppeteer.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',args:['--disable-gpu','--disable-extensions','--allow-file-access-from-files'],headless:true});
 try{
  const p=await browser.newPage();
  await p.setViewport({width:794,height:1123});
  await p.goto('file://'+file,{waitUntil:'load'});await p.evaluate(()=>document.fonts.ready);
  const gaps=await p.evaluate(()=>[...document.querySelectorAll('section')].map(el=>{
    for(let i of el.querySelectorAll('img'))if(!i.naturalWidth)throw Error(i.src);
    return Math.round(el.querySelector('footer').getBoundingClientRect().top-el.querySelector('article').getBoundingClientRect().bottom);
  }));
  console.log('content-footer gap (px)',gaps);
  if(Math.min(...gaps)<10)throw Error('content near footer');
  await p.pdf({path:path.join(directory,'reading.pdf'),preferCSSPageSize:true,printBackground:true,tagged:true});
  await p.setViewport({width:794,height:1123,deviceScaleFactor:.66});
  const els=await p.$$('section');
  for(let i=0;i<els.length;i++)await els[i].screenshot({path:path.join(directory,'p'+(i+1)+'.png')});
 }finally{await browser.close()}
}
render().catch(e=>{console.error(e);process.exitCode=1});
