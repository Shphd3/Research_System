#!/usr/bin/env node
// SVG remains editable. Print at 178 mm; derive the 300 dpi raster from the same markup.
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib')
const {pathToFileURL}=require('node:url')
const dir=__dirname,runtime='/data/250010109/tools/markdown-pdf'
const puppeteer=require(require.resolve('puppeteer-core',{paths:[dir,process.cwd(),runtime]}))
const W=1600,H=1090,mm=178,dpi=300
function pngResolution(raw) {
  const b=Buffer.from(raw)
  const chunk=Buffer.alloc(21)
  chunk.writeUInt32BE(9,0);chunk.write('pHYs',4)
  for(const i of [8,12])chunk.writeUInt32BE(Math.round(dpi/.0254),i)
  chunk[16]=1
  chunk.writeUInt32BE(zlib.crc32(chunk.subarray(4,17)),17)
  if(b.indexOf(Buffer.from('pHYs'))>=0)throw Error('existing resolution')
  return Buffer.concat([b.subarray(0,33),chunk,b.subarray(33)])
}
async function render(browser,lang){
 const file=k=>path.join(dir,lang+k)
 const page=await browser.newPage()
 const errors=[]
 page.on('pageerror',e=>errors.push(e.message))
 const source=fs.readFileSync(file('.svg'),'utf8')
 const sw=mm+'mm',sh=(mm*H/W)+'mm'
 const html='<!doctype html><html><head><meta charset="utf-8"><style>html,body{margin:0;padding:0;background:white}svg{display:block;width:100%;height:auto}@page{size:'+sw+' '+sh+';margin:0}@media print{html,body{width:'+sw+';height:'+sh+';overflow:hidden}svg{position:absolute;left:0;top:0;width:100%;height:100%}}</style></head><body>'+source+'</body></html>'
 await page.setViewport({width:W,height:H,deviceScaleFactor:1})
 await page.setContent(html)
 await page.evaluate(()=>document.fonts.ready)
 const check=await page.evaluate(()=>{
   const text=[...document.querySelectorAll('svg text')],box=x=>x.getBBox()
   const dims=text.map(x=>({label:x.textContent,id:x.dataset.n,measured:+box(x).width.toFixed(2),size:+x.getAttribute('font-size'),max:x.dataset.max?+x.dataset.max:null}))
   const overlaps=[]
   for (let i=0;i<text.length;i++)for(let j=i+1;j<text.length;j++) {
     let a=box(text[i]),b=box(text[j])
     let dx=Math.min(a.x+a.width,b.x+b.width)-Math.max(a.x,b.x)
     let dy=Math.min(a.y+a.height,b.y+b.height)-Math.max(a.y,b.y)
     if(dx>1&&dy>2)overlaps.push([text[i].textContent,text[j].textContent,+dx.toFixed(1),+dy.toFixed(1)])
   }
   return {fonts:[...document.fonts].map(x=>[x.family,x.weight,x.status]),labels:dims.length,
           minPx:Math.min(...dims.map(d=>d.size)),outside:dims.filter(d=>d.max&&d.measured>d.max+0.1),overlaps}
 })
 check.errors=errors
 check.minPt=+(mm/25.4*72*check.minPx/W).toFixed(2)
 await page.screenshot({path:file('_view.png')})
 await page.pdf({path:file('.pdf'),printBackground:true,tagged:false,preferCSSPageSize:true,margin:{left:0,top:0,right:0,bottom:0}})
 await page.setViewport({width:W,height:H,deviceScaleFactor:mm/25.4*dpi/W})
 const data=pngResolution(await page.screenshot())
 check.printPixels=[data.readUInt32BE(16),data.readUInt32BE(20)]
 fs.writeFileSync(file('.png'),data)
 const pdf=fs.readFileSync(file('.pdf')).toString('latin1')
 check.pdf={mediaBox:(pdf.match(/\/MediaBox\s*\[([^\]]+)\]/)||[])[1],
    pages:(pdf.match(/\/Type\s*\/Page[^s]/g)||[]).length,images:(pdf.match(/\/Subtype\s*\/Image/g)||[]).length,
    type3:(pdf.match(/\/Type3\b/g)||[]).length,embedded:(pdf.match(/\/FontFile[23]?\b/g)||[]).length,
    fonts:[...new Set([...pdf.matchAll(/\/BaseFont\s*\/([^\s/]+)/g)].map(a=>a[1]))]}
 console.log(lang,JSON.stringify(check))
 await page.close()
 return check
}
(async()=>{
 const browser=await puppeteer.launch({executablePath:process.env.CHROME_BIN||path.join(runtime,'chrome'),headless:true})
 try{
   const meta={}
   for(let lang of ['en','zh'])meta[lang]=await render(browser,lang)
   fs.writeFileSync(path.join(dir,'print-audit.json'),JSON.stringify(meta,null,2)+'\n')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})

