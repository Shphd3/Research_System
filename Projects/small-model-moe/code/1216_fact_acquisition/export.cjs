const fs=require('fs'), path=require('path'),assert=require('node:assert/strict');
const puppeteer=require('/data/250010109/tools/markdown-pdf/node_modules/puppeteer-core');
const {pathToFileURL}=require('url');
(async()=>{
const root=process.env.O10, get=name=>path.join(root,name);
const browser=await puppeteer.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',headless:true});
try{
 const p=await browser.newPage();
 for(const name of ['position','eligibility','routes','gradients']){
  const svg=fs.readFileSync(get(name+'.svg'),'utf8');
  const h=Number(svg.match(/height="(\d+)"/)[1]);
  await p.setViewport({width:600,height:h,deviceScaleFactor:300/96});
  await p.setContent('<style>@page{size:600px '+h+'px;margin:0}body,svg{margin:0;padding:0;display:block}</style>'+svg);
  await p.evaluate(()=>document.fonts.ready);
  const png=Buffer.from(await p.screenshot());
  const phys=Buffer.alloc(21);
  phys.writeUInt32BE(9,0);phys.write('pHYs',4);phys.writeUInt32BE(11811,8);phys.writeUInt32BE(11811,12);phys[16]=1;
  phys.writeUInt32BE(require('node:zlib').crc32(phys.subarray(4,17)),17);
  fs.writeFileSync(get(name+'.png'),Buffer.concat([png.subarray(0,33),phys,png.subarray(33)]));
  await p.pdf({path:get(name+'.pdf'),width:'600px',height:h+'px',preferCSSPageSize:true,printBackground:true});
 }
 for(const width of [320,390,1120]){
  await p.setViewport({width,height:860,deviceScaleFactor:1});
  await p.goto(pathToFileURL(get('index.html')).href);
  for(let k=0;k<24;k++){
   await p.select('#film',String(k));
   assert(await p.evaluate((k)=>{
    const m=movies[k], current=id=>document.getElementById(id);
    return current("gold").textContent===m[1]&&current('second').textContent.endsWith(m[5])&&current('first').textContent.endsWith(m[3])&&current('second').querySelector("mark").textContent===" The"&&document.documentElement.scrollWidth<=innerWidth;
   },k));
  }
  await p.click('#reset');assert.equal(await p.$eval('#gold',el=>el.textContent),'Joseph Anthony');
  console.log(width,'24 pairs OK');
 }
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
