const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const runtime='/data/250010109/tools/markdown-pdf';
const puppeteer=require(runtime+'/node_modules/puppeteer-core');
const {pathToFileURL}=require('node:url');
const dir=path.resolve(process.argv[2]);
(async()=>{
 const br=await puppeteer.launch({headless:true,executablePath:runtime+'/chrome'});
 try{
  const p=await br.newPage(),errs=[];
  p.on('pageerror',e=>errs.push(e.message));p.on('request',r=>{if(r.url().startsWith('http'))errs.push(r.url())});
  for(const f of ['01-transfer','02-timing','03-values']){
    await p.setViewport({width:1040,height:632,deviceScaleFactor:2});
    await p.goto(pathToFileURL(path.join(dir,f+'.svg')).href);
    await p.evaluate(()=>document.fonts.ready);
    const boxes=await p.evaluate(()=>[...document.querySelectorAll('text')].map(e=>e.getBoundingClientRect().toJSON()));
    assert(boxes.every(b=>b.top>0&&b.left>=0&&b.right<=1040&&b.bottom<=632));
    await p.screenshot({path:path.join(dir,f+'.png')});
    await p.setViewport({width:1040,height:632,deviceScaleFactor:.66});
    const thumbnail=await p.screenshot({type:'jpeg',quality:86,encoding:'base64'});
    console.log(thumbnail);
  }
  for(const w of [1120,390]){
    await p.setViewport({width:w,height:860,deviceScaleFactor:1});
    await p.goto(pathToFileURL(path.join(dir,'index.html')).href);
    assert.equal(await p.$$eval('svg',els=>els.length),3);
    for(let i=0;i<5;i++){
      await p.click('button:nth-of-type('+(i+1)+')');
      const [label,code]=await p.evaluate(()=>[document.querySelector('#response').textContent,document.querySelector('td.active').textContent]);
      assert(label.includes(['yellow','green','gold','brown','yellow'][i]));
      assert.equal(code,['yellow','green','gold','brown','brown'][i]);
    }
  }
  assert.deepEqual(errs,[]);
 }finally{await br.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
