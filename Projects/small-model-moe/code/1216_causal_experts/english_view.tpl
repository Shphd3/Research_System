<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>同一个末词，怎样读出不同的预测？</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#102d38;background:#f6f5ef;font:16px/1.6 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}main{margin:auto;max-width:1120px;padding:36px 4vw 60px}
header{border-top:4px solid #123b47}h1,h2{line-height:1.25;letter-spacing:-.03em}h1{font-size:clamp(25px,3.5vw,44px);margin:12px 0}h2{margin-top:32px}small,.eyebrow,footer{font-size:13px;color:#51656a}.eyebrow{letter-spacing:.12em;font-weight:700;padding-top:16px}.eyebrow b{color:#16705d}p{margin:9px 0 14px}strong{color:#00665b}.controls{padding:16px 0;display:grid;gap:12px;grid-template-columns:1.05fr 1fr;align-items:center}.controls label{display:block;font-size:14px;margin-top:5px}select,button{background:white;color:inherit;font:inherit;border:1px solid #abbcbc;border-radius:5px;padding:7px;max-width:100%}select{width:100%}button{cursor:pointer;padding:5px 9px;font-size:14px}button:hover{border-color:#117860}
.flex{display:flex;gap:8px;align-items:center;justify-content:space-between;flex-wrap:wrap}input{accent-color:#087564;cursor:pointer}input[type=range]{display:block;width:100%;margin:11px 0}input[type=checkbox]{margin:0 6px 0 0;vertical-align:middle;width:16px;height:16px}
#cards{display:grid;gap:14px;grid-template-columns:repeat(2,minmax(0,1fr))}article{background:white;border:1px solid #dcded9;border-radius:9px;padding:18px;color:#0b615c;--c:#0b7869}article+article{--c:#5951a1;color:#594e99}article p,article small,.num{color:#264350}blockquote{margin:10px 0 18px;min-height:5.4em;color:#183442;font:19px/1.38 Georgia,"Noto Serif",serif;overflow-wrap:anywhere}mark{border-bottom:2px solid #edbd58;background:#fff2cc}b.answer{color:var(--c)}.slots{display:grid;grid-template-columns:repeat(8,1fr);gap:6px;margin:4px 0;font-size:12px;text-align:center}.slot{background:#f2f4f2;height:57px;position:relative;border-radius:3px}.slot i{background:var(--c);position:absolute;left:0;bottom:0;width:100%;border-radius:2px}.slot em{position:absolute;left:0;right:0;border-bottom:2px dashed #df9838}.num{font-size:clamp(21px,2.25vw,31px);letter-spacing:-.035em;font-weight:600}.harm{color:#a44425}.improve{color:#006552}.bar{position:relative;background:#f2f4f2;height:15px;border-radius:4px;margin:8px 0}.bar span{position:absolute;inset:0 auto 0 0;border-radius:4px;background:var(--c)}.bar i{position:absolute;top:-3px;height:21px;border-right:2px dashed #df9838}.note{font-size:14px;background:#e6eee7;padding:12px 16px;margin-top:14px;border-radius:4px}.plot{display:block;width:100%;height:66px}.grid{overflow:auto}table{width:100%;border-collapse:collapse;min-width:640px;font-size:14px}th,td{padding:8px;border-bottom:1px solid #c6d2cf;text-align:right}th:first-child,td:first-child{text-align:left}a{color:#00695a}summary{cursor:pointer;color:#00695a}footer{margin-top:30px;border-top:1px solid #becac4;padding-top:14px;overflow-wrap:anywhere}
@media(max-width:730px){main{padding:18px 14px 40px}.controls,#cards{grid-template-columns:minmax(0,1fr)}.controls{gap:8px}article{padding:14px}blockquote{min-height:0}.slots{gap:4px}.num{font-size:24px}button{font-size:13px}}
</style>
<main><header><div class="eyebrow"><b>预测功能拆分</b>　/　英文开发集　·　冻结模型干预</div>
<h1>同一个末词，怎样读出不同的预测？</h1>
<p>模型从各自的上文写出八份记忆。现在两句话停在同一个词上。<strong>只交换读八份记忆的比例</strong>，观察真实下一个词的概率。每句话自己的记忆、公共预测和复制分支都保持原样。</p></header>
<section class="controls"><div><label for="case">看一对真实英文句子</label><select id="case"></select><label><input type="checkbox" id="scale">固定记忆对词表打分的标准差</label></div>
<div><div class="flex"><button id="native">原比例</button><b id="at"></b><button id="swap">全部互换</button></div>
<input type="range" min="0" max="20" step="1" value="20" aria-label="换用对方读取比例的程度" id="pct"><small>每档 5%，用原权重逐档算过 21 次。虚线标出原值。</small></div></section>
<div id="cards" aria-live="polite"></div><div id="verdict" class="note"></div>
<h2>所有配对位置的结果</h2>
<p>两枚开发模型里，换用对方的读取比例，首现低频词元的平均损失都上升了约 0.09 nat。固定打分幅度后仍上升约 0.075 nat。<strong>选择的方向有用。</strong>这项干预还无法证明每份记忆独自学会了某个语义功能。</p>
<div class="grid"><table><thead><tr><th>开发模型及范围</th><th>位置数</th><th>涉及位置对数¹</th><th>互换后损失变化</th><th>固定幅度后</th></tr></thead><tbody id="sum"></tbody></table></div>
<p><small>损失用自然对数，正值代表变差。括号是对 64 个文档块配对重采样 2,000 次的 95% 区间。每枚模型只有一枚种子，不能用它判断换种子是否稳定。¹ 配对单位是两处预测位置。任一侧入选，该对计一次。</small></p>
<details><summary>如何配对？为什么要看反例？</summary><p>使用 DCLM 开发集后 2,048 段，共 524,288 个预测位置。每 32 段一块。只在块内按相同输入词元和相同前缀长度档配对，长度档是前缀长度以 2 为底的对数向下取整。两侧来自不同段，原先读得最多的槽不同。每个位置最多用一次。前 2,048 段独立用于选择强制单槽的对照。</p>
<p>首现指目标词元此前未在该段出现。低频按训练词元频次从低到高累计约 20% 的总出现次数划分。案例另选两侧答案均为单个可读英文词元的句对，按干预方向挑选。网页只显示末尾至多 29 个词元，模型读到了整段前缀。选例用到了真实答案，路由时看不到答案。</p>
<p>每条概率都包含词表分支给出的质量。因实际答案在此前没有出现，复制它的概率为零。按原混合精度提取激活后，用单精度复算读出。这里的原比例用同样的单精度读出，消除比较时更换精度的影响。曲线按每句话自身的范围绘制。干预的概率很低也可能有明显的相对变化。</p>
<p>另一项更严格的测试同时匹配输入和答案，强制两侧只读自己的主槽或对方的主槽。F10 有 3,455 对，F5b 有 2,224 对。两侧都稳定偏好自己的主槽这一预期没有得到支持。把上下文映射到合适的混合比例，比给每个槽贴一个固定标签更符合当前结果。</p></details>
<footer>开发性分析 A16　·　<a href="english_cases.json">逐档概率所用损失和读取比例</a>　·　<a href="english_summary.csv">分组及区间</a>　·　无需联网</footer></main>
<script>
const data=@@DATA@@;
const $=id=>document.getElementById(id),sets=data.samples;
function prob(n){return (100*Math.exp(-n)).toFixed(4)+'%'}
function fmt(n){return(n>0?'+':'')+n.toFixed(4)}
function mod(s){return s.model.startsWith('s2803')?'F10 · 2803':'F5b · 2785'}
function esc(s){let t=document.createElement('span');t.textContent=s;return t.innerHTML}
const groups=['都变差','都改善','方向相反','都变差','都变差','都改善'];
sets.forEach((s,i)=>$('case').add(new Option(s.items.map(t=>t.answer.trim()).join(' / ')+'　·　'+groups[i],String(i))));
function draw(){
 const i=Number($('case').value),pair=sets[i],k=Number($('pct').value),fix=$('scale').checked,frac=k/20;
 $('at').textContent='换入 '+5*k+'%';
 let out=[],change=[];
 pair.items.forEach((a,j)=>{
  const b=pair.items[1-j],v=fix?a.aligned:a.nll,dp=v[k]-v[0];change.push(dp);
  const weights=a.q.map((q,l)=>q*(1-frac)+b.q[l]*frac);
  const qmax=Math.max(...a.q,...b.q),p=v.map(n=>Math.exp(-n)),mx=Math.max(...p),mn=Math.min(...p);
  const y=t=>58-48*(p[t]-mn)/Math.max(1e-10,mx-mn);
  const path=p.map((_,l)=>l*15+','+y(l)).join(' ');
  let slots=weights.map((w,l)=>'<div>'+(l+1)+'<div class="slot"><i style="height:'+w/qmax*100+'%"></i><em style="bottom:'+a.q[l]/qmax*100+'%"></em></div>'+(w*100).toFixed(1)+'</div>').join('');
  const ctx=a.context.slice(0,-a.last.length).trim().replace(/^\S+ /,'');
  const letter='甲乙'[j];
  out.push('<article><div class="flex"><b>'+letter+'　'+mod(pair)+'</b><small>段 '+a.doc+'　位置 '+a.position+'</small></div>'+
   '<blockquote lang="en">… '+esc(ctx)+' <mark>'+esc(a.last.trim())+'</mark> <b class="answer">'+esc(a.answer.trim())+'</b></blockquote>'+
   '<div class="flex"><b>八份记忆各读多少</b><small>占比 %　·　虚线为原值</small></div><div class="slots">'+slots+'</div>'+
   '<p>下一个词是 <b class="answer">'+esc(a.answer.trim())+'</b> 的概率</p><div class="flex"><span class="num">'+prob(v[0])+' → '+prob(v[k])+'</span><b class="delta '+(dp>0?'harm':'improve')+'">'+fmt(dp)+' nat</b></div>'+
   '<div class="bar"><span style="width:'+100*p[k]/mx+'%"></span><i style="left:'+100*p[0]/mx+'%"></i></div>'+
   '<svg class="plot" viewBox="0 0 300 66" preserveAspectRatio="none" aria-label="从原比例到全部互换的正确词概率"><polyline points="'+path+'" fill="none" stroke="currentColor" stroke-width="2"/><line x1="'+k*15+'" x2="'+k*15+'" y1="5" y2="64" stroke="#9c9c84" stroke-dasharray="3 2"/><circle cx="'+k*15+'" cy="'+y(k)+'" r="4" fill="currentColor"/></svg>'+
   '<div class="flex"><small>原比例</small><small>概率越高越好</small><small>全部互换</small></div>'+
   '<small>等量读取 '+prob(a.uniform)+'　·　关闭八槽修正 '+prob(a.parent)+'</small></article>');
 });
 $('cards').innerHTML=out.join('');
 $('verdict').textContent=(k===0?'目前两句都按自己原来的比例读取。':change.map((v,j)=>'甲乙'[j]+'的正确词概率'+(v>0?'下降':v<0?'上升':'不变')).join('，')+'。')+' 这些例子按互换的结果挑选。总体方向请看下表。';
}
let grid='';
for(let id of ['3','4'])for(let group of ['x_all','x_first_tail']){
 const rows=['swap','swap_scale'].map(m=>data.table.find(r=>r.id===id&&r.group===group&&r.metric===m));
 grid+='<tr><td>'+(id==='3'?'F10':'F5b')+' · '+(group==='x_all'?'全部匹配':'首现低频')+'</td><td>'+Number(rows[0].min_sites).toLocaleString('en-US')+'</td><td>'+Number(rows[0].min_pairs).toLocaleString('en-US')+'</td>'+rows.map(r=>'<td><b>'+fmt(+r.estimate)+'</b><br><small>('+fmt(+r.lo)+', '+fmt(+r.hi)+')</small></td>').join('')+'</tr>';
}
$('sum').innerHTML=grid;
$('native').onclick=()=>{$('pct').value=0;draw()};$('swap').onclick=()=>{$('pct').value=20;draw()};
['case','scale','pct'].forEach(id=>$(id).oninput=draw);draw();
</script></html>
