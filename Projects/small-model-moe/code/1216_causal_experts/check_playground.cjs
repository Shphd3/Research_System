'use strict'
const fs=require("node:fs"),assert=require("node:assert/strict"),path=require("node:path"),url=require("node:url")
const data=path.resolve(process.argv[2]), engine=path.resolve(process.argv[3]), read=x=>JSON.parse(fs.readFileSync(path.join(data,x+".json"),"utf-8"))
const tests=read("pytorch"),meta=read("meta")
function highest(xs){return xs.indexOf(Math.max(...xs))}
function compare(hist,z,y,j){
  const cmp=(a,b,k)=>{
    assert(Array.isArray(a)&&a.length===b.length,k+" dimension "+j)
    let d=0
    for(let i=0;i<a.length;i++){assert(Number.isFinite(a[i]));d=Math.max(d,Math.abs(a[i]-b[i]))}
    if(!hist[k]||hist[k][0]<d)hist[k]=[d,j]
  }
  for(let k of ["probability","base","q","gate","write"])cmp(z[k],y[k],k)
  cmp([z.c],[y.c],"c")
  assert(Math.abs(z.probability.reduce((x,y)=>x+y,0)-1)<1e-5)
  let [a,b]=y.probability.slice().sort((x,y)=>y-x)
  if(a-b>1e-5 && highest(z.probability)!==highest(y.probability))hist.disagree=(hist.disagree||0)+1
}
function check(hist){
 console.log('max absolute',hist)
 assert(!hist.disagree)
 for(let k of ["probability","base","q","gate","c"])assert(hist[k][0]<=2e-4,k)
 assert(hist.write[0]<0.002)
}
function run(){
 require(engine)
 const w=read("weights")
 for(const t of Object.values(w)){
    const b=Buffer.from(t.data,"base64"); t.data=new Float32Array(b.buffer,b.byteOffset,b.length/4)
 }
 const net=globalThis.NestedEngine.create(w),times=[],hi={}
 for(const [j,y] of tests.entries()){
   let t=performance.now()
   const z=net.predict(y.ids,y.override)
   times.push(performance.now()-t)
   compare(hi,z,y,j)
 }
 console.log(tests.length, "tests, ms median and max",times.sort((a,b)=>a-b)[Math.floor(times.length/2)],Math.max(...times))
 check(hi)
 for(const ids of [[],[-1],[116],[1.25],Array(36).fill(4)])assert.throws(()=>net.predict(ids))
}
async function browser(){
 const pp=require('/data/250010109/tools/markdown-pdf/node_modules/puppeteer-core')
 const b=await pp.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',headless:true})
 try{
   const p=await b.newPage(),errors=[]
   p.on('pageerror',e=>errors.push(String(e)));p.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url())})
   await p.setOfflineMode(true)
   await p.goto(url.pathToFileURL(engine).href);await p.evaluate(()=>document.fonts.ready)
   const rec=await p.evaluate(t=>t.map(y=>window.demoModel.predict(y.ids,y.override)),tests)
   let hi={}
   assert.equal(rec.length,tests.length);rec.forEach((y,i)=>compare(hi,y,tests[i],i));check(hi)
   for(let width of [1260,390,320]){
    await p.setViewport({width,height:1050,deviceScaleFactor:1})
    let get=id=>p.$eval('#'+id,e=>e.textContent)
    await p.click('#reset')
    assert.equal(await get('answer'),'salmon')
    await p.click('#swap')
    assert.equal(await get('answer'),'rabbit')
    await p.select('#donor','19')
    assert.equal(await get('answer'),'rabbit')
    assert.equal(await get('changed'),'salmon')
    await p.select('#donor','108')
    assert.equal(await get('changed'),'rabbit')
    await p.click('#swap')
    await p.select('#word31','19')
    assert.equal(await get('answer'),'rabbit')
    await p.select('#word6','28');await p.select('#word9','54')
    await p.select('#donor','flat')
    await p.select('#donor','base')
    await p.click('#reset')
    assert.equal(await get('answer'),'salmon')
    assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1))
    console.log('Browser',width,'checked.')
   }
   assert.deepEqual(errors,[])
 } finally{await b.close()}
}
if(engine.endsWith('.html'))browser().catch(e=>{console.error(e);process.exitCode=1})
else run()

