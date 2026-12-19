const path=require('node:path'),assert=require('node:assert/strict'),fs=require('node:fs');
const {pathToFileURL}=require('node:url');
const tools='/data/250010109/tools/markdown-pdf';
const puppeteer=require(tools+'/node_modules/puppeteer-core');
function fixture(){
  // In-memory UI fixture only. Never export simulated rows.
  const d={rows:[],kv:[],weights:[],curves:[]};
  for(let layer=0;layer<=24;layer++)for(const block of 'QKVO'){
    d.weights.push({layer,block,erank:90});
    for(let loop=1;loop<=4;loop++){
      if(layer&&'KV'.includes(block))d.kv.push({loop,layer,block,erank:37,k90:80,cosine:loop===1?null:.1});
      for(const panel of layer?'A':'AB'){
        const job={layer,loop,block,panel};
        for(const tolerance of [.005,.010,.020])d.rows.push({...job,tolerance,stable:128,smallest:128,lo:16,hi:1920,delta:0,lower_tested:16,lower_delta:.12});
        for(const rank of [16,64,128,256,512,768,1024,1280,1536,1792,1920,2048])d.curves.push({...job,rank,delta:rank===16?.18:0,se:0});
      }
    }
  }
  return fs.readFileSync(path.join(__dirname,'report.html.in'),'utf8').replace('@DATA@',JSON.stringify(d));
}
(async()=>{
 const browser=await puppeteer.launch({executablePath:tools+'/chrome',headless:true});
 try{
  for(const width of [1120,390]){
   const page=await browser.newPage();
   const errors=[];
   page.on('pageerror',e=>errors.push(e.message));
   page.on('request',r=>{if(r.url().startsWith('http'))errors.push('external '+r.url())});
   await page.setViewport({width,height:940,deviceScaleFactor:1});
   if(process.argv[2])await page.goto(pathToFileURL(path.resolve(process.argv[2])).href);
   else await page.setContent(fixture());
   await page.evaluate(()=>document.fonts.ready);
   for(const kind of ['rank','erank','cosine']){
    await page.select('#kind',kind);
    await page.select('#block','V');
    await page.select('#loop','3');
    await page.select('#layer','12');
    for(const tol of ['0.005','0.010','0.020']){
     await page.select('#tol',tol);
     const state=await page.evaluate(()=>[document.querySelectorAll('#heat button').length,document.querySelectorAll('#more tr').length,document.querySelectorAll('tbody#A button,tbody#B button').length,document.body.scrollWidth<=innerWidth,document.querySelector('#selection').textContent]);
     assert.deepEqual(state,[kind==='cosine'?72:96,13,32,true,'A 组 · 第 3 轮 · 第 12 层 · V']);
    }
    await page.click('#B button');
    assert.match(await page.$eval('#selection',el=>el.textContent),/B 组 · 第 1 轮 · 整轮 24 层 · Q/);
    await page.click('#heat button');
    assert.match(await page.$eval('#selection',el=>el.textContent),/第 1 层/);
    await page.click('#reset');
   }
   assert.deepEqual(errors,[]);
   console.log('chart interactions OK',width);
   await page.close();
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
