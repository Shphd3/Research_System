const path=require('path'),fs=require('fs');
const tools='/data/250010109/tools/markdown-pdf';
const puppeteer=require(tools+'/node_modules/puppeteer-core');
(async()=>{
const browser=await puppeteer.launch({executablePath:tools+'/chrome',headless:true});
try{
const p=await browser.newPage(); await p.setOfflineMode(true);
await p.setViewport({width:1200,height:820})
const dir=path.resolve('daily_research_reports/1221/topic_position');
await p.goto('file://'+dir+'/index.html',{waitUntil:'load'});
const stats=await p.evaluate(()=>{
const bad=[];
document.querySelectorAll('svg').forEach(s=>{
let v=s.getBoundingClientRect();
for(let t of s.querySelectorAll('text')){let r=t.getBoundingClientRect();if (r.left<v.left-1||r.right>v.right+1||r.bottom>v.bottom+1)bad.push(t.textContent)}
});
return {figures:document.querySelectorAll('svg').length,tables:document.querySelectorAll('table').length,anchors:[...document.querySelectorAll('nav a')].every(x=>document.querySelector(x.hash)),downloads:[...document.querySelectorAll('a[download]')].map(e=>e.download),bad}});
console.log(stats);
if(!stats.anchors||stats.figures!=3||stats.downloads.length!=6||stats.bad.length)throw Error('layout')
await p.click('nav a[href="#c3"]');
await p.screenshot({path:process.env.OUT+'/preview.png'});
for (const w of [1200,390]){
 await p.setViewport({width:w,height:840});
 console.log(w,await p.evaluate(()=>[document.documentElement.scrollWidth,document.body.innerText.slice(0,85)]))
 if (await p.evaluate(()=>document.documentElement.scrollWidth>innerWidth))throw Error('horizontal overflow')
}
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
