const pp = require('/data/250010109/tools/markdown-pdf/node_modules/puppeteer-core')
const assert = require('node:assert/strict'), {pathToFileURL}=require('node:url')
const fs = require('node:fs'),path=require('node:path')
;(async()=>{
 const root=path.resolve(process.argv[2]),src=JSON.parse(fs.readFileSync(path.join(root,'sae_repair.json')))
 const b=await pp.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',headless:true})
 try{
  const p=await b.newPage(),err=[]
  p.on('pageerror',e=>err.push(String(e)))
  p.on('request',r=>{if(r.url().startsWith('http'))err.push('external dependency')})
  await p.setOfflineMode(true)
  for(const width of [1120,390]){
   await p.setViewport({width,height:850,deviceScaleFactor:1})
   await p.goto(pathToFileURL(path.join(root,'sae_repair.html')).href)
   await p.evaluate(()=>document.fonts.ready)
   const results=await p.evaluate(()=>{
    const el=q=>document.querySelector(q),all=q=>[...document.querySelectorAll(q)]
    const check=()=>{if(document.documentElement.scrollWidth>window.innerWidth||/NaN|undefined/.test(document.body.innerText))throw Error('layout')}
    const charts=[],examples=[]
    for(const det of all('details'))det.open=true
    for(const g of all('#subset button'))for(const k of all('#count button')){
     g.click();k.click();check()
     charts.push([g.dataset.g,k.dataset.k,all('.barrow b').map(a=>a.innerText),all('#table tr').map(tr=>tr.children[1].innerText)])
    }
    for(const ex of all('#example button'))for(const opt of el('#method').options){
     ex.click()
     el('#method').value=opt.value
     el('#method').dispatchEvent(new Event('change'))
     check()
     const cells=all('.cell')
     if(cells.length!==384||cells.filter(r=>r.style.background).length!==192)throw Error('gate count')
     examples.push([+ex.dataset.e,opt.value,all('#effects .number').map(n=>n.innerText),all('#matrices small').map(n=>n.innerText),
                cells.map(a=>+!!a.style.background),cells.map(a=>+!!a.style.borderColor)])
    }
    return {charts,examples}
   })
   assert.equal(results.charts.length,4)
   for(const [g,k,vals,loss]of results.charts){
    let lookup=stem=>src.summary.find(r=>r.group===g&&r.method===stem+k)
    const stems=['svd','sae61','sae62','pca','axis','rot61','rot62']
    assert.deepEqual(vals,stems.map(s=>(100*lookup(s).recovered).toFixed(1)+'%'))
    assert.deepEqual(loss,stems.map(s=>lookup(s).nll.toFixed(5)))
   }
   assert.equal(results.examples.length,16)
   for(const [i,v,q,o,cm,changed]of results.examples){
    let u=src.examples[i],lookup=k=>u.scores.find(r=>r.key===k)
    let keys=['recipient','donor',v],ids=k=>Array.from({length:4},(_,j)=>u.gates[k].map(row=>+(row[j]>0))).flat()
    assert.deepEqual(q,keys.map(k=>(100*lookup(k).p_true).toFixed(2)+'%'))
    assert.deepEqual(o,keys.map(k=>lookup(k).overlap+'/64'))
    assert.deepEqual(cm,keys.flatMap(ids))
    assert.deepEqual(changed,cm.map((hit,j)=>+(hit!==cm[j%128])))
   }
   if(width===1120&&process.argv[3]){
    await p.reload()
    await p.waitForSelector('#bars .bar')
    const h=await p.evaluate(()=>Math.round(document.querySelector('#overview').getBoundingClientRect().bottom))
    await p.screenshot({path:process.argv[3],clip:{x:0,y:0,width,height:h}})
   }
   console.log(width,'4 charts, 16 gate matrices, weights, decisions, NLL and probability OK offline')
  }
  assert.deepEqual(err,[])
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
