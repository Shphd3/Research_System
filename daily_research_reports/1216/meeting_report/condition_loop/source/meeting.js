'use strict';
const $=s=>document.getElementById(s);
const payload=JSON.parse($('packet').textContent);
const pc=(x,d=1)=>(100*x).toFixed(d)+'%';
const kinds=[
 ['branch','只换分部'],['item','只换物品'],['alias','分部换个叫法'],
 ['code_branch','交换分部的口令'],['code_item','交换物品的口令']
];
const op={branch:8,item:1,alias:4,code_branch:8,code_item:1};
let edit='branch', combo=1;
const showChoice=(id,items,v)=>{
 const node=$(id);node.replaceChildren();
 for(const [k,s] of items){const o=document.createElement('option');o.textContent=s;o.value=k;node.append(o)}
 node.value=String(v);
 if(node.selectedIndex<0)node.selectedIndex=0;
};
const button=(s,on,fn,id)=>{
 const b=document.createElement('button'); b.type='button'; if(id)b.id=id;
 b.textContent=s;b.setAttribute('aria-pressed',String(on));b.onclick=fn;return b
};
const card=(letter,desc,table,q,edited,actual)=>{
 let st='<div class="kicker">'+letter+'　'+desc+'</div><table><thead><tr><th>行</th><th>分部</th><th>物品</th><th>口令</th></tr></thead><tbody>';
 for(const [j,x] of table.entries()){
   st+='<tr'+(j===q.target?' class="mark"':'')+'><td>'+(j+1)+'</td><td>'+x.branch+'</td><td>'+x.item+'</td><td>'+(edited&&edit.startsWith('code')?'<mark>'+x.answer+'</mark>':x.answer)+'</td></tr>';
 }
 let query=q.question;
 if(edited&&!edit.startsWith('code')){
   const word=edit==='item'?q.item:q.alias;
   query=query.replace(' '+word,' <mark>'+word+'</mark>');
 }
 return st+'</tbody></table><p class="small">'+query+'</p><p class="subt">'+q.alias+' 指 '+q.branch+'，所问物品为 '+q.item+'。</p><div class="code-answer">正确口令 <strong>'+q.answer+'</strong>　模型答 <strong class="'+(actual===q.answer?'good':'bad')+'">'+actual+'</strong></div>';
};
const cur=()=>payload.tables[$('task').value].worlds[+$('seed').value];
function switchWorld(){
 let q=payload.tables[$('task').value];let prev=$('seed').value;
 showChoice('seed',q.worlds.map((w,i)=>[i,String(w.world)+' · 低频正确 '+pc(w.rare)]),prev||8);
 paintWords()
}
const changePreset=(_,b)=>{combo=b;paintOutput()};
function paintCrossed(d,i){
 const box=$('crossed');
 const q=d.queries[i], a=q.crossed;
 box.hidden=!a;
 if(!a)return;
 const kinds=[['none',0,'不换'],['branch',8,'分部'],['item',1,'物品']];
 let t='<table><thead><tr><th>行换 K，列换 V</th><th>V 不换</th><th>换分部对应口令</th><th>换物品对应口令</th></tr></thead><tbody>';
 const donors=(b,c)=>b==='none'?(c==='none'?'native':'V_code_'+c):c==='none'?'K_addr_'+b:'double_'+b+'_'+c;
 for(const [b,bit,label] of kinds){
  t+='<tr><th>'+(bit?'改记录的'+label:'K 不换')+'</th>';
  for(const [c,other] of kinds){
    const actual=a[donors(b,c)],expected=d.queries[i^bit^other].answer;
    t+='<td><strong class="'+(actual===expected?'good':'bad')+'">'+actual+'</strong><br><span class="small">预期 '+expected+'</span></td>';
  }
  t+='</tr>';
 }
 $('crossed-choices').innerHTML=t+'</tbody></table>';
 const alt=d.queries[i^9];
 $('crossed-answer').textContent='以先换分部的 K、再换物品对应的 V 为例。单独改分部应答 '+d.queries[i^8].answer+'，单独换物品口令应答 '+d.queries[i^1].answer+'。能组合就应读出 '+alt.branch+' 的 '+alt.item+' 对应的 '+alt.answer+'。这次模型答 '+a.double_branch_item+'。';
}

function paintWords(){
 const d=cur(),i=+$('base-question').value,Q=d.queries[i],rhs=d.queries[i^op[edit]];
 paintCrossed(d,i);
 $('case-provenance').textContent='取世界 '+d.world+' 留出的第一张低频表，每个世界都可选。该模型全套常规题正确率 '+pc(d.regular)+'，低频题正确率 '+pc(d.rare)+'。';
 const moved=edit.startsWith('code');
 const t=d.records.map(a=>({...a}));
 if(moved)t.forEach((x,j)=>{
   let pair=d.records.find(y=>edit==='code_item'?(x.branch===y.branch&&x.item!==y.item):(x.branch!==y.branch&&x.item===y.item)); x.answer=pair.answer;
 });
 const r=moved?{...Q,answer:rhs.answer}:rhs;
 if(t[r.target].answer!==r.answer)throw Error('外部题表与目标不一致');
 $('before').innerHTML=card('A','原题',d.records,Q,false,Q.prediction);
 $('after').innerHTML=card('B',kinds.find(x=>x[0]===edit)[1],t,r,true,Q.switch[edit][15]);
 $('edits').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.id==='mode-'+edit)));
 let body='<table><thead><tr><th>原题</th><th>第 1 轮</th><th>第 2 轮</th><th>第 3 轮</th><th>第 4 轮</th><th>最终回答</th></tr></thead><tbody><tr><th>首位记录的口令</th>';
 for (let k=0;k<4;k++){
   const word=d.records[Q.row_choice[k]].answer;
   body+=k===0&&$('task').value==='e13'?'<td>不可见</td>':'<td class="'+(word===Q.answer?'good':'')+'">'+word+'</td>';
 }
 $('evidence-row').innerHTML=body+'<td>'+Q.prediction+'</td></tr></tbody></table>';
 $('where').textContent= $('task').value==='e11'?
 '普通四轮模型。每轮都能看所有较早的词。每次只换末词在这一轮读到的前文，不直接复制另一个答案。':
 $('task').value==='e13'?'两端受限。首轮每个口令看本句的分部与物品，末词只读问题中的这两个字段。后三轮恢复完整因果读取。':
 '只限记录。首轮每个口令只看本句的分部和物品。末词的可见范围从未缩小。各轮用同一套权重。';
 paintOutput()
}
function paintOutput(){
 const d=cur(),i=+$('base-question').value,q=d.queries[i],rhs=d.queries[i^op[edit]];
 const preds=q.switch[edit],v=preds[combo];
 let list=[];
 for(let j=0;j<4;j++){
  const sel=!!(combo&(1<<j));
  const b=$('loop-'+j);
  b.setAttribute('aria-pressed',String(sel));
  b.innerHTML='<span>第 '+(j+1)+' 轮</span><b>读 '+(sel?'B':'A')+'</b>';
  list.push(sel?'B':'A');
 }
 for(const b of $('presets').querySelectorAll('button'))b.setAttribute('aria-pressed',String(b.id==='set-'+combo));
 const msg=edit==='alias'?
 (v===q.answer?'保持了正确口令。':'别名变了，正确口令不变，这一次答错。'):
 (v===rhs.answer?'与 B 的正确口令相同。':v===q.answer?'与 A 的正确口令相同。':'与 A、B 的正确口令都不同。');
 const same=preds[0]===preds[15];
 $('answer').innerHTML='<p>'+list.join('　·　')+'　最后答 <strong>'+v+'</strong>　'+msg+'</p><p class="small">'+
  (same?'完整改动前后，模型给出的首选词相同。':'完整改动前后，模型的首选从 '+preds[0]+' 变为 '+preds[15]+'。')+'</p>';
 const picks=[0,1,2,4,8,15];
 $('answer-matrix').innerHTML='<table><thead><tr><th>在何时读 B</th>'+['从不','只在第 1 轮','只在第 2 轮','只在第 3 轮','只在第 4 轮','每一轮'].map(s=>'<th>'+s+'</th>').join('')+'</tr></thead><tbody><tr><th>最终首选</th>'+picks.map(m=>'<td class="'+(preds[m]===rhs.answer?'good':'')+'">'+preds[m]+(preds[m]===rhs.answer?' ✓':'')+'</td>').join('')+'</tr></tbody></table><p class="minor">✓ 表示与 B 的正确口令相同。换问题与换口令可以有相同的新目标，模型需要重新读入的内容却不同。</p>';
}
function startWords(){
 const options=Object.entries(payload.tables).map(([k,v])=>[k,({e11:'普通四轮模型',e13:'首轮限制两端读取',e15:'首轮只限制记录读取'})[k]]);
 showChoice('task',options,'e11');
 for(const [k,v] of kinds)$('edits').append(button(v,edit===k,()=>{edit=k;paintWords()},'mode-'+k));
 for(let i=0;i<4;i++)$('loops').append(button('',false,()=>{combo^=1<<i;paintOutput()},'loop-'+i));
 for(const [id,label] of [[0,'全读 A'],[1,'只换第一轮'],[2,'只换第二轮'],[4,'只换第三轮'],[8,'只换第四轮'],[15,'全读 B']]){
  $('presets').append(button(label,false,()=>changePreset(null,id),'set-'+id))
 }
 $('task').onchange=switchWorld;
 $('seed').onchange=$('base-question').onchange=paintWords;
 switchWorld();
}
const labels={RoleOracle:'从头知道例外 · 职业分配',RolePast:'首轮后识别 · 职业分配',Binary:'所有例外共用一组',Together:'同职业尽量放一起',Apart:'同职业分开',Random:'按相同组大小乱分',Town:'识别例外后按镇分',TownRand:'按镇 · 随机方向',TownBlind:'只看镇 · 不标例外',Upweight:'标记后加大步长',Bias:'按镇加偏置',BiasSmall:'按镇加较小偏置',Suppress:'共享 · 降低默认词分数'};
function isPrefix(c){return ['native','rotated'].includes(c.exp)}
function label(k){
 if(isPrefix(collection())){
 const pretty={Town:'所有样本按镇',TownRandom:'按镇 · 随机方向',Half:'按镇 · 一半共享',Stack:'集中同职业',C1:'学路由 · 上下文 1 倍',C01:'学路由 · 上下文 0.1 倍',F1:'学路由 · 两字段 1 倍',F01:'学路由 · 两字段 0.1 倍'};
 if(k in pretty)return pretty[k];
 if(k.startsWith('Col'))return '职业内打散镇号 · '+k.slice(3);
 if(k.startsWith('Rand'))return '等大小随机 · '+k.slice(4);
 }

 if(k.startsWith('Dense_'))return '共享 · '+k.slice(6);
 if(/^D\d\d/.test(k))return '共享 · 0.'+k.slice(1,3)+(k.endsWith('late')?' 后期衰减':'');
 if(k in labels)return labels[k];
 const [p,s]=k.split('_');
 return (p==='o'?'O':'K')+' · '+({Select:p==='o'?'拆 X':'拆 H',Half:'共享半步',RandomGate:'随机门',Shuffle:'打乱例外',RandomPart:'随机方向',Match:'强度最近',Full:'拆整块'})[s];
}
const collection=()=>payload.rules[$('collection').value];
const article=()=>collection().rules[+$('rule').value];
function fillRules(){
 const c=collection();const old=c.exp==='e05';
 const pairs=c.arms.map((v,i)=>[i,label(v)]);
 showChoice('rule',c.rules.map((r,i)=>[i,r.town+' · '+r.job+' · '+r.actual]),0);
 showChoice('arm-a',pairs,c.arms.indexOf(old?'Dense_'+Number(c.selected).toFixed(2):c.selected));
 showChoice('arm-b',pairs,c.arms.indexOf(old?'o_Select':'Town'));
 $('route-key').innerHTML=isPrefix(c)?
 '<p>不给例外标记。在物品前的一个已知位置分配 O 的一部分更新。所有固定分法都用镇和职业确定组别。按镇每个镇一组。职业内打散使各组都有每种职业，镇号没有共同含义。随机保持每组 16 个条件。三次分组在汇总时各自先取均值。</p><p>学习路由训练时用完整语言损失。上下文版本看本次注意力读到的内容，两字段版本直接拿到前缀的镇和职业。选两组，学习率选项只指路由矩阵。原规则在同镇有共同的物品变换。交换规则在同职业的例外之间挪动物品，保持每种物品的总数。</p>':old?
 '<p>O-X 和 K-H 预先知道哪些城镇与职业构成例外。O-X 调整第二层在回答前的输出写入，K-H 调整第二层的键。共享半步保留同一套参数，只缩小相同部分的更新。打乱例外保留组大小。</p>':
 '<p>除了从头知道例外的一组，历史标记只用预热和第一轮读到的词。按镇分配还知道镇名所在的位置。只看镇的一组没有标记。降低默认词分数直接使用指定共享模型的输出，没有额外训练。</p>';
 paintRules();
}
function curve(q,t,r,u,vocab){
 const width=1040,height=354,l=80,h=42,w=915,z=191;
 const x=a=>l+w*a/64,y=p=>h+z*(1-p),blue='#15599d',orange='#a63e10',ink='#172b40',grid='#d3dfe6';
 let bits=['<svg viewBox="0 0 '+width+' '+height+'" role="img" aria-label="随曝光次数变化的正确物品预测概率和联合答对记录">'];
 const path=(d,c,dash='',line=1.4)=>bits.push('<path d="'+d+'" fill="none" stroke="'+c+'" stroke-width="'+line+'" stroke-dasharray="'+dash+'"/>');
 const text=(a,b,s,c=ink,mid='middle',size=17)=>bits.push('<text x="'+a+'" y="'+b+'" fill="'+c+'" text-anchor="'+mid+'" font-size="'+size+'">'+s+'</text>');
 for(let perc of [0,25,50,75,100]){path('M'+l+' '+y(perc/100)+'h'+w,grid);text(l-14,y(perc/100)+6,perc,ink,'end')}
 path('M'+l+' '+h+'v'+z+'h'+w,'#8197a7');
 bits.push('<text font-size="17" fill="'+ink+'" text-anchor="middle" transform="translate(27 137) rotate(-90)">正确物品概率（%）</text>');
 for(let i=0;i<=64;i+=8){
  const p=x(i);
  path('M'+p+' '+y(0)+'v6',ink);
  text(p,y(0)+26,i);
 }
 path('M'+x(t)+' '+h+'V319',ink,'3 4');
 for(const [ridx,a] of [r,u].entries()){
  const c=[blue,orange][ridx], name=['A','B'][ridx],ls=ridx?'8 4':'';
  const title=name+'　'+label(a.arm);
  let k=l+460*ridx;
  path('M'+k+' 18h46',c,ls,3);text(k+56,24,title,c,'start',17);
  let d=a.pc.map((p,i)=>(i?'L':'M')+x(i)+' '+y(p)).join(' ');
  path(d,c,ls,2.6);
  const cy=y(a.pc[t]);
  if(ridx===0)bits.push('<circle cx="'+x(t)+'" cy="'+cy+'" r="5.5" fill="#fff" stroke="'+c+'" stroke-width="2.5"/>');
  else bits.push('<path d="M'+x(t)+' '+(cy-7)+' l7 7 -7 7 -7 -7 Z" fill="white" stroke="'+c+'" stroke-width="2.4"/>');
  let b=276+ridx*24;
  text(l-13,b+6,name,ink,'end');
  for(let i=1;i<=64;i++){
    const ok=vocab[a.pred[i]]===q.actual&&a.wrong[i]===0;
    bits.push('<rect x="'+(x(i)-5.7)+'" y="'+(b-8)+'" width="11.4" height="16" rx="1.5" fill="'+(ok?c:'#e2eaf0')+'"/>');
  }
 }
 text(540,341,'这条例外已直接练习的次数（次）');
 bits.push('</svg>');
 $('rule-figure').innerHTML=bits.join('')+'<p class="minor">横轴 0 是共同预热后。曲线给正确物品的概率。下方 A、B 色块表示当轮例外与同职业旧题全部答对，灰色表示有错。虚线和菱形代表 B。</p>';
}
function paintPeers(c,a,t){
 const other=c.rules.map((x,i)=>[x,i]).filter(([x])=>x.job===a.job&&x.actual!==a.actual);
 const section=$('peer-block');section.hidden=other.length===0;
 if(!other.length)return;
 const tag=c.exp+'-'+a.cell,choice=$('peer-select');
 if(choice.dataset.pair!==tag){
    showChoice('peer-select',other.map(([x,i])=>[i,x.town+' · '+x.job+' · '+x.actual]),other[0][1]);
    choice.dataset.pair=tag;
 }
 const b=c.rules[+choice.value];
 const weights=g=>g?g.map(([n,v])=>'组'+n+(g.length>1?' '+pc(v):'')).join('，'):'';
 const show=(r,v)=>{
    const word=c.vocab[v.pred[t]];
    const note=v.end&&[0,64].includes(t)?'<br><small>'+weights(t===0?v.start:v.end)+'</small>':'';
    return '<td class="'+(word===r.actual?'good':'bad')+'"><b>'+word+'</b>'+note+'</td>'
 };
 let html='<table><thead><tr><th>第 '+t+' 轮</th><th>'+a.town+' 应答 '+a.actual+'</th><th>'+b.town+' 应答 '+b.actual+'</th><th>两题检查</th></tr></thead><tbody>';
 for(const k of ['a','b']){
    const i=+$('arm-'+k).value;
    const u=a.runs[i],v=b.runs[i],w=c.vocab[u.pred[t]],q=c.vocab[v.pred[t]];
    const note=w===q?(w===a.default?'都答默认词':'都答同一非默认词'):(w===a.actual&&q===b.actual?'两题都对':'不同词，未全对');
    html+='<tr><th>'+k.toUpperCase()+' · '+label(u.arm)+'</th>'+show(a,u)+show(b,v)+'<td>'+note+'</td></tr>';
 }
 $('peer-matrix').innerHTML=html+'</tbody></table>';
 $('gate-info').textContent=isPrefix(c)?
    '第 0 和 64 轮可查看分配。两组时给出归一化权重。编号只在同一行的模型内可比。中间各轮仅保存了预测。':
    '这里看两条例外各自的首选。上方“本轮全对”还要求相同职业的所有常规题都对。';
}

function paintRules(){
 const c=collection(),a=article(),t=+$('epoch').value;
 $('rule-source').textContent='世界 '+c.world+' · 该独立确认批次中的第一个世界，包含全部 42 条例外。不同批次分别比较。无标记的原规则和交换规则共用同一预热，若答案改变，题目难度也会变化。';
 $('normal').innerHTML='<div class="kicker">同职业常规句</div><p>'+a.regular+'</p><p>默认物品为 <b>'+a.default+'</b>。</p>';
 $('exception').innerHTML='<div class="kicker">本轮要学的例外</div><p>'+a.template.replace(' '+a.actual+'.',' <mark>'+a.actual+'</mark>.')+'</p><p>在 '+a.town+'，正确答案变为 <b>'+a.actual+'</b>。</p>';
 $('epoch-label').textContent='已练 '+t+' 次';
 const ref=a.runs[+$('arm-a').value],alt=a.runs[+$('arm-b').value];
 for(const [i,item] of [ref,alt].entries()){
  const answer=c.vocab[item.pred[t]],ok=answer===a.actual&&item.wrong[t]===0;
  const m=item.wait<65?'第 '+item.wait+' 轮':'64 轮内未达标';
  $((i?'b':'a')+'-values').innerHTML='<div class="kicker">'+(i?'B':'A')+'　'+label(item.arm)+'</div><p>模型答 <strong class="'+(answer===a.actual?'good':'bad')+'">'+answer+'</strong>，正确物品概率 '+pc(item.pc[t])+'。</p><p>同职业旧题答错 '+item.wrong[t]+' / '+a.n_regular+'。<span class="'+(ok?'good':'bad')+'">'+(ok?'本轮全对':'本轮有错')+'</span></p><p class="small">首次连续达标　'+m+'<br>末三轮　'+(item.stable?'连续全对':'有错')+'</p>';
 }
 curve(a,t,ref,alt,c.vocab);paintPeers(c,a,t);
}
function startRules(){
 showChoice('collection',Object.entries(payload.rules).map(([k,v])=>[k,({e05:'理想分配 · K 与 O',e06:'历史标记 · O 的分组',native:'无标记 · 原规则',rotated:'无标记 · 交换规则'})[k]]),'e05');
 $('collection').onchange=fillRules;
 $('rule').onchange=$('arm-a').onchange=$('arm-b').onchange=paintRules;
 $('epoch').oninput=paintRules;
 $('peer-select').onchange=paintRules;
 $('mason-demo').onclick=()=>{
   $('collection').value='e06';fillRules();
   const c=collection();
   $('rule').value=c.rules.findIndex(x=>x.cell===9);
   $('arm-a').value=c.arms.indexOf('Together');$('arm-b').value=c.arms.indexOf('Apart');
   $('epoch').value='15';paintRules();
   $('epoch').scrollIntoView({block:'center'});
 };
 fillRules();
}

const choices=[['new','新位置'],['K','只改 K'],['V','只改 V'],['old','两路都改'],['mean','共用'],['none','去掉']];
let currentMove=9,boundary=0,route='V';
function currentTable(){return payload.changes[$('move-model').value][+$('move-world').value]}
function positionGuide(){
 if(!currentTable().queries[+$('move-source').value].read)return;
 const d=currentTable(),i=+$('move-source').value,q=d.queries[i],votes=q.read;
 $('move-reword').innerHTML='<div class="kicker">原问句</div><p>'+q.query.replace(' '+q.item+' ',' <mark>'+q.item+'</mark> ').replace(' '+q.alias+' ',' <mark>'+q.alias+'</mark> ')+'</p><div class="kicker">只改语序</div><p>'+q.revised.replace(' '+q.item+' ',' <mark>'+q.item+'</mark> ').replace(' '+q.alias+' ',' <mark>'+q.alias+'</mark> ')+'</p><p>旧词位现在是 <b>does</b> 和 <b>use</b>。仍按旧词位读取，模型答 <b class="'+(q.fixed===q.answer?'good':'bad')+'">'+q.fixed+'</b>。下面都先找回两个高亮词。</p>';
 const active=votes[route],title=choices.find(v=>v[0]===route)[1];
 $('pos-answer').innerHTML='<p>'+title+'。第一轮给 '+q.item+' 的权重 <strong>'+pc(active.weight)+'</strong>，给 '+q.alias+' 的权重 <strong>'+pc(1-active.weight)+'</strong>。</p><p>正确口令 <b>'+q.answer+'</b>，模型答 <strong class="'+(active.pred===q.answer?'good':'bad')+'">'+active.pred+'</strong>。</p>';
 $('move-pos').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.id==='route-'+route)));
 const row=(k,label)=>{
  const a=votes[k];const width=100*a.weight;
  return '<tr'+(k===route?' class="mark"':'')+'><th>'+label+'</th><td>'+pc(a.weight,2)+'</td><td><div class="dual" role="img" aria-label="物品 '+pc(a.weight,2)+'，分部 '+pc(1-a.weight,2)+'"><span style="width:'+width+'%"></span></div></td><td>'+pc(1-a.weight,2)+'</td><td class="'+(a.pred===q.answer?'good':'bad')+'">'+a.pred+'</td></tr>'
 };
 $('pos-measures').innerHTML='<table><thead><tr><th>位置处理</th><th>物品权重</th><th>蓝为物品，橙为分部</th><th>分部权重</th><th>最终口令</th></tr></thead><tbody>'+choices.map(v=>row(...v)).join('')+'</tbody></table>'
}
function updateMove(){
 const d=currentTable(),i=+$('move-source').value,q=d.queries[i],to=d.queries[i^currentMove],act=q.moves[currentMove][boundary];
 $('move-origin').textContent='世界 '+d.world+' · 分层抽取的第 1 张表，编号 '+d.table+'。按抽样顺序展示。这个面板和“换一道题”取表方式不同。';
 $('move-records').innerHTML='<div class="kicker">本题的四条记录</div><table><thead><tr><th>行</th><th>分部</th><th>物品</th><th>口令</th></tr></thead><tbody>'+d.records.map((item,j)=>'<tr'+(q.row===j?' class="mark"':to.row===j?' class="seek"':'')+'><td>'+(j+1)+'</td><td>'+item.branch+'</td><td>'+item.item+'</td><td>'+item.answer+'</td></tr>').join('')+'</tbody></table><p class="small">绿色为原题目标。橙色为改动后目标。</p>';
 $('move-question').innerHTML='<div class="kicker">模型实际看到的原题</div><p>'+q.query+'</p><p>'+q.alias+' 指 '+q.branch+'。答案是 <b>'+q.answer+'</b>，模型原来答 '+q.original+'。</p><p class="minor">期待改成第 '+(to.row+1)+' 行。'+to.alias+' 指 '+to.branch+'，物品是 '+to.item+'。</p>';
 $('move-answer').innerHTML='<p>第 '+(boundary?3:1)+' 轮之后，只改最后一个词的状态。</p><p>预期 <strong>'+to.answer+'</strong>，模型实际答 <strong class="'+(act.actual===to.answer?'good':'bad')+'">'+act.actual+'</strong>。</p><p>下一轮中，四个口令位置里排第一的是第 '+(act.row+1)+' 行的 '+d.records[act.row].answer+'。</p>';
 $('move-ref').textContent='同表直接移植时答 '+act.direct+'，把变化反过来加时答 '+act.reverse+'。16 次等长随机改动中，有 '+act.hits+' 次答出目标词。';
 for(const [id,key] of [['move-actions','move-'+currentMove],['move-time','cut-'+boundary]])$(id).querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.id===key)))
 const arms=[['J','普通读取'],['Rec','只限记录'],['Both','两端都限'],['Novel','两端都限 · 未练组合']];
 const cell=(value,target,active=false)=>'<td class="'+(active?'mark':'')+'"><b class="'+(value===target?'good':'bad')+'">'+value+'</b></td>';
 $('move-target').textContent='原题答 '+q.answer+'，改动后应答 '+to.answer+'。表中每行都在同一张表、同一道问题上评估。';
 $('move-side').innerHTML='<table><thead><tr><th>首轮读取</th><th>原题</th><th>第一轮后移入</th><th>第三轮后移入</th><th>同表直接移入</th></tr></thead><tbody>'+arms.map(([key,lab])=>{
    const x=payload.changes[key][+$('move-world').value].queries[i],m=x.moves[currentMove];
    const active=$('move-model').value===key;
    return '<tr><th>'+(active?'● ':'')+lab+'</th>'+cell(x.original,q.answer)+cell(m[0].actual,to.answer,active&&boundary===0)+cell(m[1].actual,to.answer,active&&boundary===1)+cell(m[boundary].direct,to.answer)+'</tr>'
 }).join('')+'</tbody></table>';
 $('move-limited').hidden=!q.read;
 $('move-guard').hidden=!!q.read;
 if(q.read)positionGuide()
}
function buildQuestions(){
 const d=currentTable();
 showChoice('move-source',d.queries.map((x,j)=>[j,(j+1)+'　'+x.alias+' · '+x.item+' · '+x.query.split(' ')[0]]),$('move-source').value||0);
 updateMove()
}
function startMoves(){
 const init=()=>{
   showChoice('move-world',payload.changes[$('move-model').value].map((w,j)=>[j,w.world]),$('move-world').value||0);
   buildQuestions()
 };
 $('move-world').onchange=buildQuestions;$('move-source').onchange=updateMove;$('move-model').onchange=init;
 for(const [n,l] of [[8,'换分部'],[1,'换物品'],[9,'两个都换']])$('move-actions').append(button(l,n===currentMove,()=>{currentMove=n;updateMove()},'move-'+n));
 for(const [n,l] of [[0,'第一轮后'],[1,'第三轮后']])$('move-time').append(button(l,n===boundary,()=>{boundary=n;updateMove()},'cut-'+n));
 for(const [n,l] of choices)$('move-pos').append(button(l,n===route,()=>{route=n;positionGuide()},'route-'+n));
 init()
}

function save(c,name,type){
 const b=new Blob([c],{type});let link=document.createElement('a');
 link.href=URL.createObjectURL(b);link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1200)
}
function activeTab(){
 const where=location.hash.slice(1)||'talk';
 const target=$(where),key=target?.closest('section[data-view]')?.id||'talk';
 document.querySelectorAll('section[data-view]').forEach(v=>v.hidden=v.id!==key);
 document.querySelectorAll('nav a').forEach(v=>v.setAttribute('aria-current',v.hash==='#'+key?'page':'false'));
 if(!location.hash)return;
 const content=target||$(key);
 const y=content.getBoundingClientRect().top+scrollY-document.querySelector('nav').offsetHeight-3;
 window.scrollTo(0,Math.max(0,y))
}
for(const b of document.querySelectorAll('button[data-art]')){
 b.onclick=()=>{
  const stem=b.dataset.art;
  if(b.dataset.kind==='SVG')save(payload.svg[stem],stem+'.svg','image/svg+xml;charset=utf-8');
  else save('\ufeff'+payload.csv[stem],stem+'.csv','text/csv;charset=utf-8')
 };
}

for(const name of ['report','audit']){
 const root=$(name).querySelector('article');
 const chapters=[...root.querySelectorAll('h2,h3')];
 const options=chapters.map((h,i)=>{
  h.id=name+'-section-'+i;
  return [h.id,(h.tagName==='H3'?'　':'')+h.textContent]
 });
 const label=document.createElement('label'),select=document.createElement('select');
 select.id=name+'-jump'; label.className='jump';
 label.append(document.createTextNode('跳到本页内容'),select);root.prepend(label);
 showChoice(select.id,[['','选择问题或实验图'],...options],'');
 select.addEventListener('change',()=>{if(select.value){location.hash=select.value;activeTab();select.value=''}})
}
function pocket(el){
 const key=el.querySelector('[data-art]').dataset.art;
 if(!['20_scope','40_tradeoff','37_step'].includes(key))return;
 const data=payload.csv[key].trim().split(/\r?\n/).slice(1).map(line=>{
    const [p,c,s,w,v]=line.split(',');return {p,c,s,w,v:+v}
 });
 const colors=['#42617a','#b34a18','#00756a','#1a5b9f','#734885','#405c8c'];
 const bars=[];
 const text=(x,y,str,sz=14,a='start',color='#162e47',weight=500)=>bars.push('<text x="'+x+'" y="'+y+'" font-size="'+sz+'" fill="'+color+'" font-weight="'+weight+'" text-anchor="'+a+'">'+str+'</text>');
 const line=(x,y,a,b,c='#d2e0e5',width=1,dash='')=>bars.push('<line x1="'+x+'" y1="'+y+'" x2="'+a+'" y2="'+b+'" stroke="'+c+'" stroke-width="'+width+'" stroke-dasharray="'+dash+'"/>');
 let top=0;
 const panel=(name,heading,rows,scale,ticks,fmt,limit)=>{
    text(14,top+26,heading,16,'start','#14354e',700);
    text(346,top+51,'均值',14,'end','#405f75');
    const span=38,base=top+66,h=span*rows.length;
    const to=x=>112+(x-scale[0])/(scale[1]-scale[0])*159;
    for(const v of ticks){
       line(to(v),base-5,to(v),base+h-5,v===0?'#8295a4':'#d6e0e8');
       text(to(v),top+51,v,14,'middle','#3f5667')
    }
    for(const [i,[label,id,c]] of rows.entries()){
       const r=data.filter(t=>t.c===id&&t.p===name).map(t=>t.v);
       if(r.length!==12)throw Error('expected 12 trials');
       const y=base+14+i*span;
       text(12,y+5,label,14);
       const mean=r.reduce((x,n)=>x+n,0)/r.length;
       text(346,y+5,fmt(mean),14.5,'end',c,700);
       for(const [j,val] of r.entries())bars.push('<circle cx="'+to(val)+'" cy="'+(y+((j%4)*6-9))+'" r="2.8" fill="white" stroke="'+c+'" stroke-width="1.2"/>');
       line(to(mean),y-12,to(mean),y+12,c,3.2)
    }
    if(limit!==undefined)line(to(limit),base-5,to(limit),base+h-5,'#b34a18',1.7,'4 4');
    top=base+h+2
 };
 if(key==='20_scope'){
    const labs=['全部前文','两个固定词','分部与物品','本行七词','未练 · 两词','未练 · 一行'];
    const ids=[...new Set(data.map(t=>t.c))];
    panel('rate','首轮可见词与低频双对率（%）',labs.map((x,i)=>[x,ids[i],colors[i]]),[0,100],[0,25,50,75,100],v=>v.toFixed(2));
    text(13,top+15,'每点一个世界。竖线为 12 个世界的均值。');
    text(13,top+38,'末两行未练目标组合，其余每组练 256 次。');
 }else if(key==='40_tradeoff'){
    const ids=[...new Set(data.map(t=>t.c))];
    const rows=ids.map((v,j)=>[v,v,colors[j%2===0?1:2]]);
    panel('A','比随机等分少练几次（次）',rows,[-12,24],[-12,0,12,24],v=>v.toFixed(2));
    panel('B','旧题物品损失增加（nat / 词）',rows,[-.025,.25],[0,.1,.2],v=>v.toFixed(4),.01);
    text(13,top+15,'12 个世界。下图虚线是均值上限 +0.01。');
    text(13,top+38,'原和换指原规则和交换答案，每世界 42 题。');
 }else{
    text(14,25,'当步常规物品损失增加（nat / 词）',16,'start','#14354e',700);
    const groups=[...new Set(data.map(t=>t.c))];
    const labels=['仅条件分支','仅共享参数','全部参数'];
    const offset=x=>115+x*16;
    for(const t of [0,2,4,6,8,10]){
       line(offset(t),60,offset(t),479,t===0?'#738ea4':'#d7e3ea');text(offset(t),52,t,14,'middle','#395468');
    }
    for(const [i,c] of groups.entries()){
       const base=63+i*106;text(11,base+14,c,14,'start','#17344d',700);
       for(const [j,z] of data.filter(a=>a.c===c).entries()){
          const color=['#00756a','#b34a18','#1a5b9f'][j],y=base+34+25*j;
          text(11,y+4,labels[j]);line(offset(0),y,offset(z.v),y,color,8);
          text(346,y+4,Math.abs(z.v)<.005?'≈0':z.v.toFixed(2),14,'end',color,700)
       }
    }
    top=495;
    text(13,top+15,'四例均来自已知异常，每例 150 道常规题。');
    text(13,top+38,'只改变这一步，≈0 表示绝对值小于 0.005。');
 }
 const fig=el.querySelector('.fig');
 fig.insertAdjacentHTML('beforeend','<svg class="pocket" xmlns="http://www.w3.org/2000/svg" aria-label="'+fig.getAttribute("aria-label")+'" role="img" viewBox="0 0 360 '+(top+55)+'">'+bars.join('')+'</svg>');
 el.classList.add('portable');
}

for(const el of document.querySelectorAll('figure')){
 if(el.closest('#talk'))pocket(el);
 const btn=button('看全图',false,()=>{
  const on=el.classList.toggle('whole');
  btn.setAttribute('aria-pressed',String(on));btn.textContent=on?'横向细读':(el.classList.contains('portable')?'适配小屏':'看全图')
 });
 btn.className='fit-btn';el.querySelector('.art-buttons').prepend(btn);
 const box=el.querySelector('.fig');
 if(matchMedia('(max-width:924px)').matches)btn.click();
 box.onclick=()=>{if(matchMedia('(max-width:924px)').matches)btn.click()};
 box.onkeydown=(ev)=>{if(ev.key==='Enter'&&matchMedia('(max-width:924px)').matches){ev.preventDefault();btn.click()}};

}
for(const b of document.querySelectorAll('button[data-sheet]')){
 b.onclick=async()=>{
  const file=b.dataset.sheet,record=payload.filedata[file];
  if(record.direct){
    const [source,k]=record.direct;
    save(JSON.stringify(payload[source][k]),file,'application/json');return
  }
  const data=Uint8Array.from(atob(record.content),a=>a.charCodeAt(0));
  if(!('DecompressionStream' in window)){save(data,file+'.gz','application/gzip');return}
  const decoded=new Blob([data]).stream().pipeThrough(new DecompressionStream('gzip'));
  const content=await new Response(decoded).text();
  const isCSV=file.endsWith('.csv');
  save((isCSV?'\ufeff':'')+content,file,isCSV?'text/csv;charset=utf-8':'application/json')
 }
}
const topButton=document.createElement('button');
topButton.textContent='回到本页开头 ↑';topButton.className='to-top';
topButton.onclick=()=>{const s=document.querySelector('section[data-view]:not([hidden])');if(s){location.hash=s.id;activeTab()}};
document.body.append(topButton);
function topDisplay(){topButton.hidden=scrollY<1400}
window.addEventListener('scroll',topDisplay,{passive:true});topDisplay()

function startPhase(){
 let pair=[8,1];
 const label=k=>k===8?'分部':'物品', key=k=>k===8?'branch':'item';
 const view=() => {
   const models=payload.phase[$('clock-set').value], d=models[+$('clock-model').value], i=+$('clock-question').value;
   const q=d.answers[i], a=pair[0], b=pair[1], kb=key(a), vb=key(b);
   const target=d.answers[i^a^b],one=d.answers[i^a],two=d.answers[i^b];
   const meter=ix=>'<div style="display:flex;align-items:center;gap:8px;margin:17px 0"><span>第 '+ix+' 轮</span><div style="flex:1;background:#edf1f5;height:18px"><div style="height:100%;background:'+(ix===d.choice?'#097568':'#8997ab')+';width:'+pc(d['c'+ix],3)+'"></div></div><b>'+pc(d['c'+ix])+'</b></div>';
   $('clock-fit').innerHTML='<div class="kicker">1　常规表 · 3,072 问</div><p>交换表里口令。只在一轮让末词收到改过的前文，比较答出新口令的比例。</p>'+meter(2)+meter(3)+'<p class="minor">命中率（0% 至 100%）</p><p class="what">锁定第 '+d.choice+' 轮</p><p class="subt">只根据左边这批题选择。切换右边的新题时，轮次不变。</p>';
   $('clock-card').innerHTML=card('2','新低频表 · 取第一张',d.records,q,false,q.prediction);
   $('clock-prompt').textContent='先沿'+label(a)+'改条件，只换 K 应答 '+one.answer+'。沿'+label(b)+'改口令，只换 V 应答 '+two.answer+'。两次一起换，预期是 '+target.branch+' 的 '+target.item+' 对应的 '+target.answer+'。';
   for(const btn of $('clock-direction').querySelectorAll('button'))btn.setAttribute('aria-pressed',String(btn.id==='dir-'+a+'-'+b));
   const cell=(actual,wanted)=>'<td class="'+(actual===wanted?'good':'bad')+'"><b>'+actual+'</b>'+(actual===wanted?' ✓':' ×')+'</td>';
   let h='<table><thead><tr><th>改在哪一轮</th><th>只换 K</th><th>只换 V</th><th>一起换</th></tr></thead><tbody>';
   h+='<tr><th>预期口令</th><td>'+one.answer+'</td><td>'+two.answer+'</td><td>'+target.answer+'</td></tr>';
   for(const t of [2,3]){
      const r='r'+t+'_';
      h+='<tr'+(d.choice===t?' style="background:#e8f4ef"':'')+'><th>第 '+t+' 轮'+(t===d.choice?' · 选中':'')+'</th>'+cell(q.result[r+'K_addr_'+kb],one.answer)+cell(q.result[r+'V_code_'+vb],two.answer)+cell(q.result[r+'double_'+kb+'_'+vb],target.answer)+'</tr>';
   }
   $('clock-result').innerHTML=h+'</tbody></table>';
   $('clock-status').textContent='当前模型 '+d.world+'。上表展示 1 题。全部 4,096 道新低频题中，选定轮次后，两种交叉方式平均答到第四个口令的比例为 '+pc(d.both,2)+'。这是旧模型的新题复核。';
 };
 function select(){
    const list=payload.phase[$('clock-set').value];
    showChoice('clock-model',list.map((w,j)=>[j,String(w.world)]),$('clock-model').value||0);view()
 }
 for(const [a,b] of [[8,1],[1,8],[1,1],[8,8]]){
    const c=button('K 换'+label(a)+'，V 沿'+label(b),false,()=>{pair=[a,b];view()},'dir-'+a+'-'+b);
    $('clock-direction').append(c)
 }
 $('clock-set').onchange=select;$('clock-model').onchange=view;$('clock-question').onchange=view;
 select()
}
function startBreak(){
 const raw=payload.failure;
 const targets={2027010109:8,2027010101:5,2027010111:12,2027010112:12};
 const cases=[[2027010109,'09 · 同职分开 · 第 46 轮'],[2027010101,'01 · 停同职业 · 第 26 轮'],[2027010111,'11 · 九成停 · 第 1 轮'],[2027010112,'12 · 同职分开 · 第 1 轮']];
 let k=8,active;
 const boxes=[...$('break-flags').querySelectorAll('input')];
 const view=(pairs)=>'<table><thead><tr><th>这一步</th><th>常规答对 / 150</th><th>常规损失（nat）</th><th>例外答对 / 42</th></tr></thead><tbody>'+pairs.map(([name,x,mark])=>'<tr'+(mark?' class="at-step"':'')+'><td>'+name+'</td><td><span class="step-ok">'+x.old+'</span><span class="barline"><i style="width:'+pc(x.old/150)+'"></i></span></td><td>'+x.old_ce.toFixed(4)+'</td><td>'+x.rare+'</td></tr>').join('')+'</tbody></table>';
 function onWord(){
   const words=active.batches[+$('break-sentence').value].words.split(' ').slice(1);
   const box=$('break-words');box.replaceChildren();
   for(const [i,w] of words.entries()){
     const b=button('',k===i+1,()=>{k=i+1;onWord()});
     b.innerHTML='<span>'+(i+1)+'</span>'+(w==='<eos>'?'EOS':w);
     box.appendChild(b);
   }
   const find=(label,pos=0)=>active.tokens.find(x=>x.position===pos&&x.source===label);
   const pre=find('fixed'),solo=find('only',k),skip=find('omit',k);
   const word=words[k-1]==='<eos>'?'句末符':words[k-1];
   $('break-action').innerHTML='只用第 <b>'+k+'</b> 个位置的梯度（本句为 <b>'+word+'</b>），旧题答对数从 <b>'+pre.old+'</b> 变为 <b>'+solo.old+'</b> 道。如果只去掉它，能答对 <b>'+skip.old+'</b> 道。';
   $('break-show').innerHTML=view([['更新前',pre],['只用第 '+k+' 个词',solo,true],['去掉第 '+k+' 个词',skip],['只用物品词',find('object')],['其余 13 个词',find('other')],['全部 14 个词',find('all')]]);
 }
 function mix(){
   const index=boxes.reduce((p,x)=>x.checked?p+Number(x.value):p,0);
   $('break-mix').innerHTML=view([['更新前',active.mix[0]],['勾选的更新',active.mix[index],true],['全部更新',active.mix[15]],['全体半步',active.mix[16]],['全体四分之一步',active.mix[17]]]);
 }
 function at(v){
   const row=active.timeline[v];$('break-time').value=String(v);
   $('break-snap').innerHTML='轮内第 <b>'+v+'</b> 步　累计第 '+row.step+' 步。常规答对 <b>'+row.old+'/150</b>，例外答对 <b>'+row.rare+'/42</b>。常规物品损失 <b>'+row.old_ce.toFixed(4)+'</b> nat。常规题最常报出的词为 <b></b>，有 '+row.n_top+' 道。';
   $('break-snap').lastElementChild.textContent=row.top;
   for(const b of $('break-jumps').children)b.setAttribute('aria-pressed',String(Number(b.dataset.value)===v))
 }
 function choose(){
   const w=Number($('break-case').value);
   active=Object.fromEntries(Object.entries(raw).map(([kind,rows])=>[kind,rows.filter(x=>x.world===w)]));
   k=targets[w];
   const ex=active.mix[0];const u=ex.cursor;
   $('break-caption').textContent='世界 '+w+'。累计第 '+ex.step+' 步，'+(ex.batch_n===13?'13 句常规':'1 句例外')+'。数字是从第一项预测开始数的位置。EOS 表示句末。';
   showChoice('break-sentence',active.batches.map((r,i)=>[i,'第 '+(i+1)+' 句 · '+r.words.split(' ')[5]]),0);
   $('break-jumps').replaceChildren();
   for(const [j,lab] of [[0,'轮初'],[u-1,'突升前'],[u,'损失突升'],[u+1,'再走一步'],[168,'轮末']]){
     const b=button(lab,u===j,()=>at(j));b.dataset.value=String(j);$('break-jumps').appendChild(b);
   }
   boxes.forEach(b=>b.checked=true);onWord();mix();at(u);
 }
 showChoice('break-case',cases,cases[0][0]);
 $('break-case').onchange=choose;
 $('break-sentence').onchange=onWord;
 $('break-time').oninput=()=>at(Number($('break-time').value));
 boxes.forEach(b=>b.onchange=mix);choose();
}
if(payload.failure?.mix)startBreak();else{$('failure').remove();document.querySelector('a[href="#failure"]').remove()}

if(payload.phase)startPhase();else{$('phase').remove();$('phase-note').remove();document.querySelector('a[href="#phase"]').remove()}

if(Object.keys(payload.tables).length)startWords();
if(Object.keys(payload.rules).length)startRules();
if(payload.changes)startMoves();else{$('change').remove();document.querySelector('a[href="#change"]').remove()}
window.addEventListener('hashchange',activeTab);
document.documentElement.classList.add('active');
activeTab();
