const pp=require('puppeteer-core'), assert=require('assert'), path=require('path'), {pathToFileURL}=require('url');
(async()=>{
const b=await pp.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',args:['--no-sandbox']});
try{
const p=await b.newPage();
const req=[];p.on('pageerror',e=>req.push(e.message));
p.on('request',q=>{if(!q.url().startsWith('data:')&&!q.url().startsWith('file:'))req.push(q.url())});
await p.setViewport({width:1160,height:864});
await p.goto(pathToFileURL(path.join(__dirname,'index.html')).href);
await p.evaluate(()=>document.fonts.ready);
const ev=async f=>p.evaluate(f);
assert((await ev(()=>document.querySelector('#roundinfo').innerText)).includes('K6'));
for(let t of [0,1,3,4,6,7,8,9]){let s=await p.evaluate(t=>{document.querySelector('[data-round="'+t+'"]').click();return document.getElementById('roundinfo').textContent},t);assert(s.includes('K'+[0,1,2,2,4,4,6,6,6,6][t]))}
assert((await ev(()=>{document.querySelector('#equal').click();return document.querySelector('#estimate').textContent})).includes('绝对误差 0.000'));
assert((await ev(()=>{document.querySelector('#reset').click();return document.querySelector('#estimate').textContent})).includes('0.480'));
assert((await ev(()=>{document.querySelector('#hot').click();return document.querySelector('#count').textContent}))==='16 / 90 项');
assert((await ev(()=>{document.querySelector('#clear').click();let x=document.querySelector('#search');x.value='2612.09634';x.oninput();return document.querySelector('#count').textContent}))==='1 / 90 项');
await ev(()=>{document.querySelector('#clear').click();document.querySelectorAll('details').forEach(x=>x.open=true)});
const problems=await ev(()=>{
 const issues=[];let ids=[...document.querySelectorAll('[id]')].map(x=>x.id);if(new Set(ids).size<ids.length)issues.push(ids.filter((id,i)=>ids.indexOf(id)!==i));
 for(let s of document.querySelectorAll('figure svg')){
 let labels=[...s.querySelectorAll('text')],boxes=[...s.querySelectorAll('rect')].slice(1);
 for(let [j,x] of labels.entries()){
 let a=x.getBBox();
 let box=boxes.map(r=>r.getBBox()).find(r=>r.height>=35&&r.width>=50&&a.x+a.width/2>r.x&&a.x+a.width/2<r.x+r.width&&a.y+a.height/2>r.y&&a.y+a.height/2<r.y+r.height);
 if(box&&(a.x<box.x+1||a.x+a.width>box.x+box.width-1))issues.push(['box',s.querySelector('title').id,x.textContent,Math.ceil(a.width),box.width]);
 if(a.x<0||a.y<0||a.x+a.width>s.viewBox.baseVal.width||a.y+a.height>s.viewBox.baseVal.height)issues.push(['canvas',x.textContent]);
 for(let y of labels.slice(j+1)){
 let r=y.getBBox();
 if(Math.min(a.x+a.width,r.x+r.width)-Math.max(a.x,r.x)>1&&Math.min(a.y+a.height,r.y+r.height)-Math.max(a.y,r.y)>1)issues.push(['overlap',s.querySelector('title').id,x.textContent,y.textContent]);
 }}}
 return issues;
});console.log('Issues',JSON.stringify(problems.slice(0,15)),problems.length);console.log('requests',req);
if(process.argv.includes('--preview')){
 await p.evaluate(()=>window.scrollTo(0,0));await p.screenshot({path:path.join(__dirname,'preview.png')});
 for(let n of ['banks','semantic','training','flip']){let h=await p.$('figure svg:has(#title-'+n+')');await h.evaluate(x=>x.scrollIntoView({block:'center'}));await h.screenshot({path:path.join(__dirname,'preview-'+n+'.png')})}
}
await p.setViewport({width:390,height:844});console.log('mobile all open',await ev(()=>document.body.scrollWidth));assert((await ev(()=>document.body.scrollWidth))<=390);
if(problems.length||req.length)process.exitCode=1;
}finally{await b.close()}
})();
