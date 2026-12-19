const pp=require('/data/250010109/tools/markdown-pdf/node_modules/puppeteer-core')
const assert=require('node:assert/strict'),{pathToFileURL}=require('node:url'),path=require('node:path')
;(async()=>{
 const dir=path.resolve(process.argv[2])
 const b=await pp.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',headless:true})
 try {
 const p=await b.newPage(),errors=[]
 p.on('pageerror',e=>errors.push(String(e)))
 p.on('request',r=>{if(/^http/.test(r.url()))errors.push(r.url())})
 await p.setOfflineMode(true)
 for(const width of [1100,390]){
  await p.setViewport({width,height:960,deviceScaleFactor:1})
  await p.goto(pathToFileURL(path.join(dir,'nested.html')).href)
  await p.evaluate(()=>document.fonts.ready)
  const answers=()=>p.$$eval('.pred',s=>s.map(e=>e.innerText))
  assert.deepEqual(await answers(),['salmon','rabbit'])
  await p.click('#move button[data-v="2"]')
  assert.deepEqual(await answers(),['rabbit','salmon'])
  if(width===1100)await p.screenshot({path:path.join(dir,'nested_view.png'),fullPage:true})
  await p.click('#next')
  assert.equal(await p.$eval('#case',s=>s.value),'2')
  await p.select('#world','102')
  await p.click('#epoch button[data-v="0"]')
  console.log(width,await p.evaluate(()=>{
    let checked=0
    for(w of [101,102])for(epoch of [0,1])for(k=0;k<5;k++)for(j of [0,12,149,383]){
      draw()
      if(document.documentElement.scrollWidth>innerWidth+1)throw Error('overflow')
      for(const [n,el] of [...document.querySelectorAll('.pred')].entries()){
        const v=data[w],r=v.records[2*j+n]
        if(el.textContent!==v.vocab[r.models[epoch].pred[k]])throw Error('wrong answer')
        if(Math.abs(coeff(r.models[epoch],k).reduce((a,b)=>a+b)-1)>0.00005)throw Error('bad total')
        checked++
      }
    }
    return checked
  }))
 }
 assert.deepEqual(errors,[])
 } finally {await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})

