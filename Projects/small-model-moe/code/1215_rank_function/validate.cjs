const pp=require('/data/250010109/tools/markdown-pdf/node_modules/puppeteer-core'),assert=require('node:assert/strict'),path=require('node:path'),dir=path.resolve(__dirname,'../../../../daily_research_reports/1215/rank_results');
(async()=>{const b=await pp.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',headless:true});try{
 for(const width of [1100,390]){
 const p=await b.newPage(),errs=[];p.on('pageerror',e=>errs.push(String(e)));await p.setViewport({width,height:970});
 await p.goto('file://'+dir+'/index.html');await p.evaluate(()=>document.fonts.ready);
 if(width>500)for(const n of ['rfig','cfig'])await (await p.$('#'+n)).screenshot({path:process.env.RANKTMP+'/'+n+'.png'});
 const n=await p.evaluate(()=>{
  const node=id=>document.getElementById(id),opts=id=>Array.from(node(id).options,o=>o.value),set=(id,v)=>{node(id).value=v;node(id).dispatchEvent(new Event('change'))};
  let n=0;
  function check(){
    const all=document.body.innerText;
    if(/undefined|NaN|PHASE_TEXT|AMPLITUDE_TEXT/.test(all))throw Error('missing value');
    if(document.documentElement.scrollWidth>innerWidth+1)throw Error('overflow');
    for(const s of document.querySelectorAll('svg'))for(const el of s.querySelectorAll('text')){
      const r=el.getBBox();if(r.x<0||r.x+r.width>700)throw Error(el.textContent);
    }
    n+=1;
  }
  for(const i of opts('panel'))for(const g of opts('grp'))for(const t of opts('tol')){set('panel',i);set('grp',g);set('tol',t);check()}
  for(const i of opts('start')){set('start',i);check()}
  for(const b of opts('qblock'))for(const s of opts('split')){set('townblock',b);set('qblock',b);set('split',s);check()}
  return n;
 });
 assert.deepEqual(errs,[]);console.log(width,n,'changes passed');await p.close();
 }
}finally{await b.close()}})().catch(e=>{console.error(e);process.exitCode=1})
