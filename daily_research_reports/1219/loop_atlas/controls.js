'use strict';
const $=id=>document.getElementById(id), all=q=>[...document.querySelectorAll(q)];
all('.js').forEach(x=>x.hidden=false);
function round(t){
 all('[data-round]').forEach(x=>x.setAttribute('aria-pressed',String(+x.dataset.round===t)));
 const sources=[0,1,2,4,6].filter(x=>x<=t),s=sources.at(-1),where=[4,7,9].includes(t)?'全因果':'局部 256';
 $('roundinfo').textContent='L'+t+'　'+(t?'ABC'[Math.floor((t-1)/3)]+' 段':'独立注意力')+' · '+where+' · 新算 Q'+t+'。'+(t===0?'初始写 K0、V0，只有一路读出。':(t===s?'新写 K'+s+'，把 V'+s+' 加入来源。':'跳过 KV 投影，复用 K'+s+' 和 F'+s+'。')+'F'+s+' 来源为 '+sources.map(x=>'V'+x).join('、')+'。本轮用同一张位置分布分别读取 V0 与 F'+s+'。');
}
all('[data-round]').forEach(b=>b.onclick=()=>round(+b.dataset.round));round(7);
function toy(){
 const m=$('mass').value/100,p=$('part').value/100;
 $('estimate').textContent='m = '+m.toFixed(2)+'，p = '+p.toFixed(2)+'。原贡献 '+(m*(2*p-1)).toFixed(3)+'，均值读出 0，绝对误差 '+Math.abs(m*(2*p-1)).toFixed(3)+'。';
}
$('mass').oninput=$('part').oninput=toy;$('equal').onclick=()=>{$('part').value=50;toy()};$('reset').onclick=()=>{$('part').value=90;$('mass').value=60;toy()};toy();
const items=all('.entry');let hot=false;
function filter(){
 let n=0;const q=$('search').value.trim().toLowerCase();
 items.forEach(x=>{x.hidden=!!((hot&&x.dataset.hot==='0')||($('field').value&&$('field').value!==x.parentNode.dataset.group)||($('risk').value&&x.dataset.tag!==$('risk').value)||(q&&!(x.textContent+' '+x.dataset.auth).toLowerCase().includes(q)));n+=Number(!x.hidden)});
 all('.family').forEach(f=>f.hidden=!f.querySelector('.entry:not([hidden])'));
 $('count').textContent=n+' / '+items.length+' 项';$('hot').setAttribute('aria-pressed',String(hot));
}
function clearFilters(){hot=false;$('field').value=$('risk').value=$('search').value='';filter()}
$('hot').onclick=()=>{hot=!hot;filter()};$('search').oninput=$('field').onchange=$('risk').onchange=filter;
$('clear').onclick=clearFilters;
$('expand').onclick=()=>items.forEach(x=>{if(!x.hidden)x.open=true});$('fold').onclick=()=>items.forEach(x=>x.open=false);filter();
function jump(){
 let x=$(location.hash.slice(1));if(x&&x.classList.contains('entry')){clearFilters();x.open=true;requestAnimationFrame(()=>x.scrollIntoView({block:'start'}))}
}
window.addEventListener('hashchange',jump);jump();
all('[data-svg]').forEach(b=>b.onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([$(b.dataset.svg).querySelector('svg').outerHTML],{type:'image/svg+xml'}));a.download=b.dataset.svg+'.svg';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)});
let prev=[];window.onbeforeprint=()=>{clearFilters();prev=all('details').map(x=>x.open);all('details').forEach(x=>x.open=true)};window.onafterprint=()=>all('details').forEach((x,i)=>x.open=!!prev[i]);
