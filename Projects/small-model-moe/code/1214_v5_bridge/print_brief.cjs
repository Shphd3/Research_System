const fs = require('fs'), path = require('path')
const {pathToFileURL}=require('url')
const puppeteer=require('/data/250010109/tools/markdown-pdf/node_modules/puppeteer-core')
const assert=require('node:assert/strict'),crypto=require('node:crypto')
const home=path.resolve(__dirname,'../../../../daily_research_reports/1214/meeting_report/v5')
const scratch=path.join(process.env.WORK,'preview')
fs.mkdirSync(scratch,{recursive:true})
const url=pathToFileURL(path.join(home,'brief.html')).href
async function run(){
 const browser=await puppeteer.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',headless:true,args:['--no-sandbox','--disable-gpu','--disable-dev-shm-usage','--allow-file-access-from-files']})
 try {
 const page=await browser.newPage()
 const errors=[],outside=[]
 page.on('pageerror',e=>errors.push(String(e)))
 page.on('request',r=>{if(r.url().startsWith('http'))outside.push(r.url())})
 async function shot(name){await page.screenshot({path:path.join(scratch,'deck-'+name+'.png')})}
 async function size(width,height){await page.setViewport({width,height,deviceScaleFactor:1})}
 async function show(p){await page.evaluate(i=>render(i),p)}
 async function stats(){return await page.evaluate(()=>({curr:current,n:pages.length,route,stage:$('#stage').getBoundingClientRect().toJSON(),main:$('.selected').id,outer:document.body.scrollWidth,avail:innerWidth,muted:$$('dialog[open]').length}))}
 await size(1360,850)
 await page.goto(url,{waitUntil:'load'})
 await page.evaluate(()=>document.fonts.ready)
 console.log('opened',await stats())
 await shot('cover')
 assert.deepEqual(errors,[])
 assert.equal((await stats()).n,33)
 const checkView=async()=>page.evaluate(()=>{
    let problems=[]
    for(let i=1;i<=pages.length;i++){
      render(i)
      const cur=$('.selected')
      for(let e of cur.querySelectorAll('header,header span,footer,.picture,.paperRow,.memo,.remark,footer span')){
        if(e.scrollWidth-e.clientWidth>3||e.scrollHeight-e.clientHeight>3)problems.push([i,e.className||e.tagName,e.scrollWidth-e.clientWidth,e.scrollHeight-e.clientHeight])
      }
      const h=cur.getBoundingClientRect()
      if(h.bottom>innerHeight+2||h.left<-1||h.right>innerWidth+1)problems.push(['screen',i,h.top,h.bottom,h.width,innerHeight,innerWidth])
    }
    return problems
 })
 for(const [w,h] of [[1360,850],[1920,1080],[1280,720],[1024,768],[390,844],[360,800],[844,390]]){
   await size(w,h)
   const view=await checkView()
   console.log('view',w,h,view.length,view.slice(0,5))
   if(view.length)errors.push(['overflow',w,h,view])
 }
 await size(390,844)
 await show(1);await shot('phone')
 await page.click('#focus')
 assert.equal(await page.evaluate(()=>$('#zoom').open),true)
 await page.keyboard.press('Escape')
 await page.click('#openRead')
 await page.evaluate(()=>document.fonts.ready)
 console.log('phone chapter',await page.evaluate(()=>[$('#jump').value,$('#sec2').getBoundingClientRect().top,$('#article').scrollWidth,$('#article').clientWidth]))
 await shot('phonechapter')
 await page.keyboard.press('Escape')
 await size(1360,850);await show(1)
 await page.keyboard.press('ArrowRight')
 assert.equal((await stats()).curr,2)
 await page.click('[data-route=short]')
 const ids=[1]
 for(let k=0;k<2;k++){await page.click('#next');ids.push((await stats()).curr)}
 assert.deepEqual(ids,[1,13,22])
 await shot('decision')
 await page.click('[data-route=normal]')
 assert.equal(await page.evaluate(()=>routes[route].length),19)
 await page.click('#list');await page.click('[data-page="32"]')
 assert.equal((await stats()).curr,32)
 await page.evaluate(()=>document.fonts.ready)
 await shot('rules')
 await page.keyboard.press('n')
 await page.click('#goRead')
 const inspection=await page.evaluate(async()=>{
  await document.fonts.ready
  const fonts=Array.from(document.fonts).filter(f=>f.family.includes('KaTeX'))
  const a=$('#read')
  const chunks=JSON.parse($('#archive').textContent)
  const t=[...a.querySelectorAll('a[data-dl]')].map(e=>e.dataset.dl)
  const md=new Set([...a.querySelectorAll('h2')].map(e=>e.id))
  return {fontCount:fonts.length,active:fonts.filter(f=>f.status==='loaded').length,badFont:fonts.filter(f=>f.status==='error').length,anchors:t.length,absent:t.filter(k=>!(k in chunks)),chapters:md.size,math:a.querySelectorAll('.katex').length,
      bad:a.querySelectorAll('.katex-error').length,head:$('#jump').value,display:a.querySelectorAll('.katex-display').length,
      width:$('#article').scrollWidth-$('#article').clientWidth,miss:a.innerText.includes('FMLAtoken'),raw:a.innerText.includes('\\('),
      duplicate:[...document.querySelectorAll('[id]')].map(e=>e.id).filter((v,i,all)=>all.indexOf(v)!==i).slice(0,10)}
 })
 console.log('article',inspection)
 assert.equal(inspection.fontCount,20);assert(inspection.active>=3);assert.equal(inspection.badFont,0);assert.equal(inspection.chapters,13);assert.deepEqual(inspection.absent,[])
 assert.equal(inspection.bad,0);assert.equal(inspection.miss,false)
 await page.select('#jump','12');await shot('chapter')
 await page.keyboard.press('Escape')
 await show(17)
 await page.click('#openLab')
 await shot('lab')
 const verify=await page.evaluate(()=>{
   const failures=[]
   for(let k=0;k<data.v5.length;k++){
     cfg.v5=k;buildTab('v5')
     const r=data.v5[k],z=$('#output').innerText
     for(let p of ['first','all','Vhalf']){
       const good=Number(r[p+'_pass_n'])===32
       let expected=good?Number(r[p+'_ratio']).toFixed(2)+'×':r[p+'_pass_n']+'/32 通过'
       if(!z.includes(expected))failures.push([p,k,z,expected])
     }
     if(/NaN|undefined|Infinity/.test(z))failures.push([k,z])
   }
   for(let k=0;k<data.v5.length;k++){
      cfg.v5=k;buildTab('mix')
      const rows=$$('#output tbody tr')
      if(rows.length!==9||/NaN|undefined/.test($('#output').innerText))failures.push(['mix',k])
   }
   for(let k=0;k<=66;k++){
      cfg.guard=k;buildTab('guard')
      let y=$('#output tbody').innerText, r=data.protected.find(u=>u.tag==='tail_only'&&+u.allowed===k)
      if(!y.includes(r.passed+'/8'))failures.push([k,y])
   }
   for(let k=0;k<=3;k++){cfg.v1=k;buildTab('v1')}
   for(let a of [0,.7,.8,.9])for(let f of [.5,.75,1])for(let w of [1,3]){
     cfg.accuracy=a;cfg.w=w;cfg.step=f;buildTab('qa')
     const rows=$$('#output tbody tr')
     if(rows.length!==6||$('#output').innerText.includes('NaN'))failures.push([a,f,w])
   }
   cfg=initial();buildTab('qa')
   return {failures,initial:$$('#output tbody tr').map(e=>e.children[1].innerText)}
 })
 console.log(verify)
 assert.deepEqual(verify.failures,[]);assert.deepEqual(verify.initial,['0/8','1/8','5/8','7/8','1/8','0/8'])
 await shot('qa')
 await page.click('[data-tab="v5"]')
 const idx=await page.evaluate(()=>data.v5.findIndex(t=>+t.eps===.005))
 await page.select('#pickv5',String(idx))
 assert((await page.evaluate(()=>$('#output').innerText)).includes('4/32 通过'))
 await page.click('[data-tab="guard"]')
 await page.evaluate(()=>{$('#harm').value='8';$('#harm').dispatchEvent(new Event('input'))})
 assert.equal(await page.evaluate(()=>$('#output tbody tr:last-child td:last-child').textContent),'7/8')
 await page.click('#resetTab')
 assert.equal(await page.evaluate(()=>$('#output tbody tr:last-child td:last-child').textContent),'0/8')
 const readback=await page.evaluate(async()=>{const prev=deliver;let done=[]
  deliver=(n,b)=>done.push(b.arrayBuffer().then(async z=>[n,Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',z))).map(x=>x.toString(16).padStart(2,'0')).join('')]))
  for(const key of Object.keys(JSON.parse($('#archive').textContent)))await getFile(key)
  deliver=prev
  return Promise.all(done)
 })
 for(const [id,sum] of readback)assert.equal(sum,crypto.createHash('sha256').update(fs.readFileSync(path.join(home,'data',id))).digest('hex'))
 console.log('downloadable datasets, verified',readback.length)
 await page.keyboard.press('Escape')
 await show(11)
 await shot('keep')
 await page.emulateMediaType('print')
 await page.evaluate(()=>document.fonts.ready)
 const printing=await page.evaluate(()=>{
   const out=[]
   for(let ss of $$('.sheet')){
    if(ss.offsetHeight!==780 || ss.offsetWidth!==1280 ||ss.scrollHeight>781 ||ss.scrollWidth>1281)out.push([ss.id,ss.offsetWidth,ss.offsetHeight,ss.scrollHeight])
    const p=ss.querySelector('.picture')
    if(Math.abs(p.offsetHeight-640)>1 ||p.scrollHeight>641)out.push([ss.id,'figure',p.offsetHeight,p.scrollHeight])
   }
   return out
 })
 console.log('print problems',printing,'error count',errors.length,'external requests',outside)
 await page.pdf({path:path.join(home,'brief.pdf'),printBackground:true,preferCSSPageSize:true,tagged:true,timeout:180000})
 assert.deepEqual(printing,[]);assert.deepEqual(outside,[]);assert.deepEqual(errors,[])
 console.log('done')
 } finally{await browser.close()}
}
run().catch(e=>{console.error(e);process.exit(1)})
