const fs=require('fs'), path=require('path'), {pathToFileURL}=require('url')
const puppeteer=require('/data/250010109/tools/markdown-pdf/node_modules/puppeteer-core')
const out=path.resolve(__dirname,"../../../../daily_research_reports/1214/meeting_report/sgd/figures")
const names=process.argv.length>2?process.argv.slice(2):fs.readdirSync(out).filter(f=>f.endsWith('.svg')).map(f=>f.slice(0,-4))
async function main(){
 const browser=await puppeteer.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',headless:true,args:['--no-sandbox','--disable-gpu','--disable-dev-shm-usage']})
 try{
  let p=await browser.newPage()
  for(const name of names){
   const root=path.join(out,name)
   const svg=fs.readFileSync(root+'.svg','utf8')
   await p.setViewport({width:1440,height:810,deviceScaleFactor:1})
   await p.setContent('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><style>@page{size:1440px 810px;margin:0}body{margin:0}svg{display:block}</style><body>'+svg+'</body></html>')
   await p.evaluate(()=>document.fonts.ready)
   const errors=await p.evaluate(()=>{
     let boxes=Array.from(document.querySelectorAll('svg text')).map(el=>({txt:el.textContent,...el.getBoundingClientRect().toJSON()}))
     let errs=[]
     boxes.forEach((v,i)=>{
       if(v.top<0||v.left<0||v.bottom>810||v.right>1440)errs.push(['outside',v.txt,v.left,v.right,v.top,v.bottom])
       for(let j=0;j<i;j++){
         let w=boxes[j],dx=Math.min(w.right,v.right)-Math.max(w.left,v.left),dy=Math.min(w.bottom,v.bottom)-Math.max(w.top,v.top)
         if(dx>1.5 && dy>5)errs.push(['overlap',v.txt,w.txt,Math.round(dx),Math.round(dy)])
       }
     })
     return errs
   })
   console.log(name,'bbox',JSON.stringify(errors))
   const scratch=path.join(process.env.WORK,"sgd_readout","preview")
   fs.mkdirSync(scratch,{recursive:true})
   await p.setViewport({width:1440,height:810,deviceScaleFactor:.63});await p.screenshot({path:path.join(scratch,name+".png")});await p.setViewport({width:1440,height:810,deviceScaleFactor:1})
   await p.pdf({path:root+'.pdf',printBackground:true,preferCSSPageSize:true,tagged:true})
   await p.setViewport({width:1440,height:810,deviceScaleFactor:2.5})
   const bytes=await p.screenshot()
   // 3200 by 1600 px, advertise 300 pixels per inch without flattening the vector master.
   const buf=Buffer.from(bytes)
   let crc=0xffffffff
   const phys=Buffer.alloc(21)
   phys.writeUInt32BE(9,0);phys.write('pHYs',4);phys.writeUInt32BE(11811,8);phys.writeUInt32BE(11811,12);phys.writeUInt8(1,16)
   for (let v of phys.subarray(4,17)){
     crc^=v; for(let i=0;i<8;i++)crc=(crc>>>1)^((crc&1)?0xedb88320:0)
   }
   phys.writeUInt32BE((crc^0xffffffff)>>>0,17)
   let parts=[buf.subarray(0,33),phys],i=33
   while(i<buf.length){let n=buf.readUInt32BE(i)+12;if(buf.toString('ascii',i+4,i+8)!=='pHYs')parts.push(buf.subarray(i,i+n));i+=n}
   fs.writeFileSync(root+'.png',Buffer.concat(parts))
  }
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exit(1)})
