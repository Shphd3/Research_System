const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const runtime='/data/250010109/tools/markdown-pdf';
const pup=require(runtime+'/node_modules/puppeteer-core');
const {pathToFileURL}=require('node:url');
const dir=path.resolve(process.argv[2]);
function csv(name){
 const [keys,...rows]=fs.readFileSync(path.join(dir,name+'.csv'),'utf8').trim().split(/\r?\n/);
 return rows.map(row=>Object.fromEntries(row.split(',').map((v,i)=>[keys.split(',')[i],v])));
}
(async()=>{
 const items=csv('repeat_items'), rates=csv('paths');
 const br=await pup.launch({headless:true,executablePath:runtime+'/chrome'});
 try{
  const p=await br.newPage(),errs=[];
  p.on('pageerror',e=>errs.push(e.message));
  p.on('request',r=>{if(!r.url().startsWith('file:'))errs.push(r.url())});
  await p.goto(pathToFileURL(path.join(dir,'index.html')).href);
  let n=0;
  for(const width of [390,1120]){
   await p.setViewport({width,height:920});
   for(const j of [0,1,28]){
    await p.select('#sample',String(j));
    for(const arm of ['OMM','NMM','NOO','NNN','OON','NNM','NNO']){
     const v=items.find(x=>x.row==j && x.path===arm);
     const target=rates.find(x=>x.panel==='repeat' && x.path===arm && x.exit==='4');
     const r=await p.evaluate(a=>{
       document.querySelector('[data-arm="'+a+'"]').click();
       return [Array.from(document.querySelectorAll('#result tr'),t=>[t.cells[2].textContent,Number(t.cells[3].textContent)]),
       document.getElementById('outcome').textContent,document.documentElement.scrollWidth<=innerWidth+1];
     },arm);
     assert.deepEqual(r[0].map(z=>z[0]),[v.exit2,v.exit3,v.exit4]);
     assert(r[0].every((x,i)=>Math.abs(x[1]-Number(v['gap'+(i+2)]))<.0051));
     assert(r[1].includes(v.exit4) && r[1].endsWith('　'+target.new+' / 128') && r[2]);n++;
    }
   }
   await p.click('#reset');
   assert.equal(await p.$eval('#sample',e=>e.value),'28');
   assert.equal(await p.$eval('button[aria-pressed=true]',e=>e.dataset.arm),'NMM');
  }
  assert.deepEqual(errs,[]); console.log(n,'cases and resets verified against item and path data');
 }finally{await br.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
