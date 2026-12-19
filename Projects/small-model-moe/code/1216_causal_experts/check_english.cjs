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
 for(const width of [1110,390]){
  await p.setViewport({width,height:1040,deviceScaleFactor:1})
  await p.goto(pathToFileURL(path.join(dir,'english.html')).href)
  await p.evaluate(()=>document.fonts.ready)
  if(width>900)await p.screenshot({path:path.join(dir,'english_view.png'),fullPage:true})
  await p.click('#native')
  assert.equal(await p.$eval('#at',e=>e.textContent),'换入 0%')
  await p.click('#swap')
  await p.click('#scale')
  await p.select('#case','2')
  assert.equal(await p.$eval('.answer',e=>e.textContent),'surprising')
  console.log(width,await p.evaluate(()=>{
   let checked=0
   if(document.querySelectorAll('#sum tr').length!==4)throw Error('denominator')
   for(let j=0;j<sets.length;j++)for(let k=0;k<=20;k++)for(let fixed of [true,false]){
     $('case').value=j;$('scale').checked=fixed;$('pct').value=k;draw()
     if(document.documentElement.scrollWidth>innerWidth+1)throw Error('overflow')
     for(const [n,el] of [...document.querySelectorAll('article')].entries()){
      const a=sets[j].items[n],v=fixed?a.aligned:a.nll
      if(el.querySelector('mark').textContent!==a.last.trim())throw Error('word')
      if(!el.querySelector('.num').textContent.endsWith(prob(v[k])))throw Error('probability')
      if(!el.querySelector('.delta').textContent.startsWith(fmt(v[k]-v[0])))throw Error('nll')
      if(el.querySelectorAll('.slot').length!==8)throw Error('slots')
      checked++
     }
   }
   return checked
  }))
 }
 assert.deepEqual(errors,[])
 } finally {await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})

