const pp=require('/data/250010109/tools/markdown-pdf/node_modules/puppeteer-core')
const assert=require('node:assert/strict'),{pathToFileURL}=require('node:url'),path=require('node:path')
;(async()=>{
 const dir=path.resolve(process.argv[2])
 const b=await pp.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',headless:true})
 try{
  for(const width of [1344,375,320]){
   const page=await b.newPage(),err=[]
   await page.setViewport({width,height:990,deviceScaleFactor:1})
   await page.setOfflineMode(true)
   page.on('pageerror',e=>err.push(e.message))
   await page.goto(pathToFileURL(path.join(dir,'read_evidence.html')).href)
   await page.waitForFunction(()=>document.querySelectorAll('#slots button').length===9,{timeout:4000})
   if(width===1344)await page.screenshot({path:path.join(dir,'read_evidence.png')})
   const r=await page.evaluate(()=>{
    let n=0,z=0,max=0,count=0
    function check(){
     let t=document.documentElement.scrollWidth-innerWidth
     max=Math.max(max,t)
     if(/undefined|NaN|Infinity/.test(document.body.innerText))throw Error('invalid')
    }
    for(let i=0;i<12;i++){
     $('case').value=String(i)
     for(let rep of $('rep').options){
      $('rep').value=rep.value;sample()
      if($('slots').querySelector('.selected button').dataset.i!=cases[i].policy[rep.value].selected)throw Error('bad action')
      for(let j=0;j<9;j++){
       if(j<1||i==0||i==11)check()
       $('slots').querySelector('[data-i="'+j+'"]').click()
       const d=cases[i],pr=pct(Math.exp(-d.nll+(j?d.gain[j-1]:0)))
       if($('current').querySelector('.prob').textContent!==pr)throw Error(pr)
       n++
      }
     }
    }
    for(let m of $('model').options)for(let g of $('population').options)for(let key of Object.keys(menus)){
     $('model').value=m.value;$('population').value=g.value
     $('tabs').querySelector('[data-mode="'+key+'"]').click()
     if($('estimates').children.length!=Object.keys(menus[key][2]).length)throw Error('tab '+key)
     for(let b of [1,2,4,7]){
      $('budget').value=String(b);$('budget').onchange()
      if($('repairs').querySelectorAll('.row').length!=(b===4?8:7))throw Error('repairs')
      check();z++
     }
    }
    return {n,z,max}
   })
   console.log(width,r,err);assert.equal(err.length,0);assert.equal(r.max,0);await page.close()
  }
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
