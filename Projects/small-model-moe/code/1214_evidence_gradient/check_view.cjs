const fs=require('fs'),p=require('path'),url=require('url'),assert=require('assert'),pp=require('/data/250010109/tools/markdown-pdf/node_modules/puppeteer-core');
(async()=>{
const pageRoot=p.resolve(process.argv[2]),browser=await pp.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',headless:true,args:['--no-sandbox','--disable-gpu']})
try{
const page=await browser.newPage(),err=[];page.on('pageerror',e=>err.push(e.message))
await page.setViewport({width:1100,height:920});await page.goto(url.pathToFileURL(p.join(pageRoot,'overlap.html')).href);await page.evaluate(()=>document.fonts.ready)
const peek=id=>page.$eval(id,x=>x.textContent)
const svgPaths=[]
for (const key of ['books','bars']){
  const file=p.join(pageRoot,key+'.svg');const s=await page.$eval('#'+key+' svg',n=>new XMLSerializer().serializeToString(n))
  fs.writeFileSync(file,s);svgPaths.push(file)
}
console.log(await peek('#behavior'),await peek('#math'),await peek('#notes'))
assert((await peek('#bars')).includes('52.23%'))
assert((await peek('#example')).includes('11.10%'))
for(const v of ['0','1','2']){
await page.select('#model',v)
for(const b of ['Q','K','V','QKV']){
await page.select('#block',b)
for(const r of ['2','4','8','16','32']){
await page.select('#rank',r)
const all=await peek('body');assert(!/undefined|NaN|Infinity/.test(all.split('const all=')[0]))
const issues=await page.$$eval('svg text',ts=>ts.filter(x=>{const b=x.getBBox();return b.x<0||b.x+b.width>1000||b.y<0||b.y+b.height>x.closest("svg").viewBox.baseVal.height}).map(x=>x.textContent))
assert(!issues.length,JSON.stringify(issues))
}}}
assert.equal(err.length,0,err.join(' '))
for(const file of svgPaths){const h=+fs.readFileSync(file,'utf-8').match(/height="(\d+)"/)[1]
await page.setViewport({width:1000,height:h,deviceScaleFactor:1.1});await page.goto(url.pathToFileURL(file).href);await page.evaluate(()=>document.fonts.ready);await page.screenshot({path:file.replace('.svg','.png')})}
console.log('Verified 60 combinations and two SVGs')
}finally{await browser.close()}})().catch(e=>{console.error(e);process.exit(1)})
