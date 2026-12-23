const path=require('path'),fs=require('fs'),puppeteer=require(require.resolve('puppeteer-core',{paths:['/data/250010109/tools/markdown-pdf']}));
const {pathToFileURL}=require('url');
const r=process.env.XR,w=process.env.XW;
(async()=>{const browser=await puppeteer.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',headless:true});try{
const page=await browser.newPage();await page.setViewport({width:790,height:1500});
await page.setContent('<body style="margin:0"><style>svg{width:790px;height:auto;display:block}</style>'+fs.readdirSync(r).filter(x=>x.endsWith('.svg')).sort().slice(-3).map(f=>fs.readFileSync(path.join(r,f),'utf8')).join('')+'</body>');
await page.screenshot({path:path.join(w,'plots.png')});
if(fs.existsSync(path.join(r,'index.html')))for(const doc of ["index","original"])for(const wid of [1150,390]){
await page.setViewport({width:wid,height:900});await page.goto(pathToFileURL(path.join(r,doc+'.html')).href);
const p=await page.evaluate(()=>({w:document.body.scrollWidth,fig:document.querySelectorAll('svg').length,details:document.querySelectorAll('details').length}));
console.log(doc,wid,p);if(p.w>wid ||p.fig!==3)throw new Error('layout');await page.screenshot({path:path.join(w,doc+'report'+wid+'.png')});
await page.evaluate(()=>document.querySelectorAll('details').forEach(d=>d.open=true));if(await page.evaluate(()=>document.body.scrollWidth)>wid)throw new Error('details');
if(doc=='index')await page.evaluate(()=>{
const mod=document.querySelector('#model'),metric=document.querySelector('#metric');
for(const opt of mod.options)for(const c of metric.options){
  mod.value=opt.value;metric.value=c.value;metric.onchange();
  const expected=c.value=='dir'?(['6000','3000'].includes(mod.value)?3:0):c.value=='cost'?(mod.value=='61036'?16:6):mod.value=='61036'?5:10;
  const rows=document.querySelectorAll('#table tbody tr');
  if(rows.length!==expected||document.getElementById('table').textContent.includes('NaN'))throw Error('bad selector '+mod.value+' '+c.value+' '+rows.length);
}
});
}
} finally{await browser.close()}})()
