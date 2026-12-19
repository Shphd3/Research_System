const pp = require('/data/250010109/tools/markdown-pdf/node_modules/puppeteer-core')
const assert = require('node:assert/strict'), { pathToFileURL }=require('node:url')
const fs = require('node:fs'), path=require('node:path')
;(async () => {
 const root=path.resolve(process.argv[2]), src=JSON.parse(fs.readFileSync(path.join(root,'case_predictions.json')))
 const b=await pp.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',headless:true})
 try{
  const p=await b.newPage(), errors=[]
  p.on('pageerror',e=>errors.push(String(e)))
  p.on('request',r=>{if(r.url().startsWith('http'))errors.push('external dependency')})
  await p.setOfflineMode(true)
  for (const width of [1120,390]){
    await p.setViewport({width,height:840,deviceScaleFactor:1})
    await p.goto(pathToFileURL(path.join(root,'case.html')).href)
    await p.evaluate(()=>document.fonts.ready)
    const cases=await p.evaluate(()=>{
       const el=q=>document.querySelector(q), all=[]
       const flat=()=>{if(document.documentElement.scrollWidth>window.innerWidth)throw Error('overflow')}
       for(const q of [0,1])for(const s of [0,1,2]){
         el('#tool button[data-v="'+s+'"]').click()
         el('#query button[data-v="'+q+'"]').click()
         for (const b of document.querySelectorAll('#modes button')){
            b.click();flat()
            all.push([q*3+s,b.dataset.v,el('#word').innerText])
         }
         for(const v of ['only1','only2','only3','only4']){
            el('#force').value=v
            el('#force').dispatchEvent(new Event('change'));flat()
            all.push([q*3+s,v,el('#word').innerText])
         }
       }
       for(const s of el('#range').options){
           el('#range').value=s.value
           el('#range').dispatchEvent(new Event('change'));flat()
           if(document.querySelectorAll('.line').length!==14||/NaN|undefined/.test(document.body.innerText))throw Error('summary')
       }
       return all
    })
    assert.equal(cases.length,54)
    for(const [i,k,t]of cases)assert.equal(t,src.stories[i].modes[k].top)
    await p.reload();await p.waitForSelector('#gates .fill')
    await p.click('#modes [data-v="read"]')
    if(width===1120&&process.argv[3])await p.screenshot({path:process.argv[3]})
    console.log(width,cases.length,'predictions + 9 summaries offline OK')
  }
  assert.deepEqual(errors,[])
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
