const path=require('path'),fs=require('fs'),puppeteer=require(require.resolve('puppeteer-core',{paths:['/data/250010109/tools/markdown-pdf']}));
const {pathToFileURL}=require('url');
const r=process.env.ZR,w=process.env.ZW;
(async()=>{const browser=await puppeteer.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',headless:true});try{
const page=await browser.newPage();await page.setViewport({width:860,height:1430});
await page.setContent('<body style="margin:0"><style>svg{width:860px;height:auto;display:block}</style>'+fs.readdirSync(r).filter(x=>x.endsWith('.svg')).sort().map(f=>fs.readFileSync(path.join(r,f),'utf8')).join('')+'</body>');
await page.screenshot({path:path.join(w,'proof.png'),fullPage:true});
for(const width of [1140,390]){
 await page.setViewport({width,height:830});await page.goto(pathToFileURL(path.join(r,'index.html')).href);
 const audit=await page.evaluate(async()=>{
 const pics=[...document.images];await Promise.all(pics.map(p=>p.decode()));
 const data={wide:document.body.scrollWidth,figs:pics.length,tables:document.querySelectorAll('table').length,links:[...document.links].every(a=>!!document.getElementById(a.hash.slice(1)))};
 for(const si of st.options)for(const hi of hh.options){st.value=si.value;hh.value=hi.value;st.onchange();await pics[0].decode()}
 return data;});
 console.log(width,audit);if(audit.wide>width||audit.figs!=4||!audit.links||audit.tables<5)throw Error('layout');
}
}finally{await browser.close()}})()
