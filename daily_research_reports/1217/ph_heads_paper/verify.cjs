#!/usr/bin/env node
// Read the delivered files with network access disabled and verify every slider position.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {pathToFileURL}=require('node:url')
const dir=__dirname,runtime='/data/250010109/tools/markdown-pdf'
const puppeteer=require(require.resolve('puppeteer-core',{paths:[dir,process.cwd(),runtime]}))
const read=(k)=>fs.readFileSync(path.join(dir,k))
const url=k=>pathToFileURL(path.join(dir,k)).href
const report={proof:[],render:[],web:[]}

async function load(browser,file,width,js=true){
 const p=await browser.newPage(), faults=[]
 await p.setJavaScriptEnabled(js)
 await p.setViewport({width,height:920})
 await p.setRequestInterception(true)
 p.on('request',r=>{
    if(r.url()===url(file)||r.url().startsWith('data:'))return r.continue()
    faults.push(r.url().slice(0,100));return r.abort()
 })
 p.on('pageerror',e=>faults.push(e.message))
 await p.goto(url(file),{waitUntil:'load'})
 await p.evaluate(()=>document.fonts.ready)
 return {p,faults}
}
async function vector(browser,lang){
 const {p,faults}=await load(browser,lang+'.svg',1600)
 const s=await p.evaluate(()=>{
   const labels=[...document.querySelectorAll('text')]
   const box=document.documentElement.viewBox.baseVal
   return {
     objects:labels.length,
     fonts:[...document.fonts].map(v=>v.status),
     bad:labels.filter(v=>{
       const b=v.getBBox()
       return b.x<0||b.x+b.width>box.width+0.5||b.y<0||b.y+b.height>box.height+0.5||b.height<1
     }).map(v=>v.textContent),
     raster:document.querySelectorAll('image').length,
     uniqueIDs:document.querySelectorAll('[id]').length===new Set([...document.querySelectorAll('[id]')].map(e=>e.id)).size
   }
 })
 assert.deepEqual(faults,[]);assert.ok(s.objects>60);assert.ok(s.fonts.every(v=>v==='loaded'))
 assert.deepEqual(s.bad,[]);assert.equal(s.raster,0);assert.ok(s.uniqueIDs)
 const meta=JSON.parse(read('print-audit.json'))[lang]
 assert.equal(s.objects,meta.labels)
 assert.equal(meta.outside.length+meta.overlaps.length+meta.errors.length,0)
 assert.ok(meta.minPt>=7)
 const pp=meta.pdf
 assert.equal(pp.pages,1)
 assert.equal(pp.images+pp.type3,0)
 assert.ok(pp.embedded>=2)
 const w=pp.mediaBox.split(' ').map(Number)[2]/72*25.4
 assert.ok(Math.abs(w-178)<.3)
 const raw=read(lang+'.png')
 assert.ok(Math.abs(raw.readUInt32BE(16)-178/25.4*300)<1)
 let offset=raw.indexOf(Buffer.from('pHYs'))
 assert.ok(offset>=0)
 const xDpi=raw.readUInt32BE(offset+4)*.0254, yDpi=raw.readUInt32BE(offset+8)*.0254
 assert.ok(Math.abs(xDpi-300)<.02&&xDpi===yDpi)
 report.render.push({lang,...s,mm:+w.toFixed(3),xDpi,yDpi})
 await p.close()
}
async function interactive(browser,width,js){
 const {p,faults}=await load(browser,'index.html',width,js)
 const check=await p.evaluate((js)=>{
   const el=k=>document.getElementById(k)
   const errs=[]
   function test(flag,msg){if(!flag)errs.push(msg)}
   test(document.documentElement.scrollWidth<=innerWidth+1,'width')
   test(document.querySelectorAll('[id]').length===new Set([...document.querySelectorAll('[id]')].map(x=>x.id)).size,'duplicate SVG IDs')
   test(el('english').hidden && !el('chinese').hidden,'initial language')
   test(el('mode').hidden===!js,'controls without JS')
   test(el('v-joint-2').textContent==='99.93%'&&el('v-vote-2').textContent==='1.80%','default comparison')
   if(!js)return {errs}
   el('en').click()
   test(!el('english').hidden && el('chinese').hidden,'language switch')
   el('zoom').click()
   test(el('model').scrollWidth===1600,'zoom')
   el('ff').click()
   test(el('model').classList.contains('ff')&&el('model').scrollLeft>0,'focus expert panel')
   el('q').click()
   test(el('model').classList.contains('q')&&el('model').scrollLeft===0,'focus query panel')
   el('home').click()
   test(!el('model').classList.contains('q')&&!el('model').classList.contains('zoom')&&el('english').hidden,'reset diagram')
   const maskWidth=el('mask').scrollWidth
   test(maskWidth<=el('mask').clientWidth+1,'mask overflow')
   for(let t=1;t<=32;t++){
     el('t').value=t;el('t').dispatchEvent(new Event('input'))
     for(const prefix of ['sm-',''])for(let j=1;j<=32;j++){
       const local=el(prefix+'local-'+j).getAttribute('fill')!=='#e5ebf0'
       const global=el(prefix+'global-'+j).getAttribute('fill')!=='#e5ebf0'
       test(local===(t-j>=0&&t-j<16),'local '+j+' '+t)
       test(global===(j<=t),'prefix '+j+' '+t)
     }
   }
   el('edge').click()
   test(+el('t').value===19 && el('local-4').getAttribute('fill')==='#b5510e','t19')
   el('treset').click()
   test(+el('t').value===20 && el('local-4').getAttribute('fill')==='#e5ebf0','t20')
   // Independent closed form at all 101 settings.
   for(let k=0;k<=100;k++){
     const l=k/100
     el('beta').value=l;el('beta').dispatchEvent(new Event('input'))
     const f=[Math.exp(8),Math.exp(-8),Math.exp(4)]
     const g=[Math.exp(-8*l),Math.exp(8*l),Math.exp(4*l)]
     const norm=a=>a.map(z=>z/a.reduce((x,y)=>x+y,0))
     const joint=norm(f.map((x,i)=>x*g[i]))
     const vote=norm(f).map((x,i)=>(x+norm(g)[i])/2)
     for(const [t,a] of [['joint',joint],['vote',vote]])for(let i=0;i<3;i++){
       const val=parseFloat(el('v-'+t+'-'+i).textContent)
       const bar=parseFloat(el('bar-'+t+'-'+i).style.width)
       test(Math.abs(a[i]*100-val)<.00501 && Math.abs(a[i]*100-bar)<.001,'probability '+t+' '+l+' '+i)
     }
   }
   el('zero').click();test(el('beta').value==='0','zero')
   el('breset').click();test(el('beta').value==='1','reset score')
   document.querySelector('details').open=true
   test(document.documentElement.scrollWidth<=innerWidth+1,'expanded width')
   return {errs,queryPositions:32,scaleSettings:101,svgLabelVariants:2,maskWidth}
 },js)
 assert.deepEqual(faults,[])
 assert.deepEqual(check.errs,[])
 report.web.push({width,js,...check})
 await p.close()
}
;(async()=>{
 const browser=await puppeteer.launch({executablePath:process.env.CHROME_BIN||path.join(runtime,'chrome'),headless:true})
 try{
   for(const lang of ['en','zh'])await vector(browser,lang)
   for(const width of [1120,800,390,360])await interactive(browser,width,true)
   await interactive(browser,1120,false)
   const proof=JSON.parse(read('forward-audit.json'))
   assert.ok(proof.max_abs<=1e-10)
   report.proof.push({maxAbs:proof.max_abs})
   fs.writeFileSync(path.join(dir,'verification.json'),JSON.stringify(report,null,2)+'\n')
   console.log(JSON.stringify(report))
 } finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})

