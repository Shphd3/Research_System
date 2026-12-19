function interactive() {
 const $=q=>document.getElementById(q)
 const ex=()=>D.examples[+$('ex').value]
 const pct=x=>(100*x).toFixed(2)+'%'
 let context=0,forced=-1
 function draw(){
  const s=ex(),i=+$('item').value, f=s.frames[+$('time').value], p=f.scores[context], chosen=p.indexOf(Math.max(...p)),target=s.truth[i][context===4?1:context+1]
  $('step').textContent=`第 ${f.step} 步`
  $('entity').innerText=`世界 ${s.seed} · 起点 ${s.init} · 末步改答准确率 ${pct(s.changed)}`
  $('question').innerText=`商品 ${s.items[i]}　默认码 ${s.truth[i][0]}`
  $('context').innerHTML=['原前缀',`翻转选择位 ${s.select}`,`翻转无关位 ${s.irrelevant}`,'另一个改法 ③','另一个改法 ④'].map((label,k)=>{
    const j=[0,1,4,2,3][k]
    return `<button data-c="${j}" aria-pressed="${context===j}">${label}</button>`}).join('')
  $('bits').innerHTML=s.h[context].map((v,j)=>`<span class="${v!==s.h[0][j]?'change':''}"><small>${j+1}</small>${v}</span>`).join('')
  $('paths').innerHTML=p.map((v,j)=>`<button data-f="${j}" aria-pressed="${forced===j}" class="${chosen===j?'winner':''}"><span>${j?'专家 '+j:'公共'}</span><span class="bar"><i style="width:${v*100}%"></i></span><span>${(v*100).toFixed(2)}%</span><b>${f.answers[i][j]}</b></button>`).join('')
  let route=forced===-1?chosen:forced, pred=f.answers[i][route]
  $('verdict').textContent=`${forced<0?'模型选择':'强制改用'}${route?'专家 '+route:'公共路径'}，预测 ${pred}。正确码为 ${target}，${target===pred?'整码正确':'答错了'}。`
  $('verdict').className=pred===target?'yes':'no'
  $('grid').innerHTML='<tr><th>真实改法</th><th>公共</th>'+[1,2,3,4].map(i=>`<th>专家 ${i}</th>`).join('')+'</tr>'+s.matrix.map((row,i)=>`<tr><th>${i+1}</th>`+row.map((x,k)=>`<td style="background:rgba(5,117,102,${x*.85});color:${x>.58?'white':'#18374a'}">${(100*x).toFixed(1)}<small>选 ${s.routes[i][k]} 次</small></td>`).join('')+'</tr>').join('')
 }
 function loadItems(){
  $('item').innerHTML=ex().items.map((v,i)=>`<option value="${i}">商品 ${v}</option>`).join('')
  $('time').value='7'
  context=0;forced=-1;draw()
 }
 $('context').onclick=e=>{const b=e.target.closest('[data-c]');if(b){context=+b.dataset.c;forced=-1;draw()}}
 $('paths').onclick=e=>{const b=e.target.closest('[data-f]');if(b){forced=+b.dataset.f;draw()}}
 $('auto').onclick=()=>{forced=-1;draw()}
 $('reset').onclick=()=>{$('ex').value='0';loadItems()}
 $('time').oninput=draw
 $('ex').onchange=loadItems
 $('item').onchange=draw
 loadItems()
 const names={strong:'默认路径优先',original:'不减中心',nobal:'去掉公共偏置',flat:'同公共概率的平门',soft:'普通五路 Softmax',top2:'平门 Top-2',sparse:'高公共概率平门 Top-2',frozen:'冻结随机门控',eight:'8 位子专家',mlp:'两层神经网络门控',prior:'单倍公共偏置',resid:'两题共用专家',ind:'两题独立选路',single:'给三条，考一条',raw:'直接读原码和实码',mean:'只看均值'}
 function compare(){
  const key=$('task').value, v=D.results[key], mode=$('mode').value
  let rows=Object.entries(v).map(([name,all])=>{
   let s=all[mode],label=names[name]||name
   if(key.startsWith('confirm_hist')||key.startsWith('confirm_other'))label=({nobal:'去均衡项',top2:'单题 Top-2',eight:'8 位子专家'})[name]||label
   if(key.startsWith('confirm_stable')&&name==='strong')label='减去错误加权中心'
   return `<tr><th>${label}</th><td>${pct(s.tail)}</td><td>${pct(s.normal)}</td><td>${s.split_worlds}/16</td><td>${pct(s.shuffle)}</td></tr>`
  }).join('')
  $('metrics').innerHTML='<tr><th>训练方法</th><th>改答题</th><th>普通题</th><th>四路分工</th><th>打乱路由后</th></tr>'+rows
  const first=Object.values(v)[0]
  $('note').innerText=`第一行方法在全部 64 次拟合中，有 ${first.over90} 次达到 90% 改答准确率，最低 ${pct(first.minimum)}。`+(mode==='single'?'单次口径下，世界内至少三次拟合达标才计作该世界实现四路分工。':'')
 }
 $('task').onchange=compare
 $('mode').onchange=compare
 compare()
}
module.exports=interactive
