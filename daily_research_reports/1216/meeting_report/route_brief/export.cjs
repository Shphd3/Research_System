const fs=require('fs'),path=require('path'),{pathToFileURL}=require('url'),assert=require('assert/strict');
const pup=require('/data/250010109/tools/markdown-pdf/node_modules/puppeteer-core');
(async()=>{
 const browser=await pup.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',headless:true});
 try{
 const p=await browser.newPage(),errors=[];
 p.on('pageerror',e=>errors.push(e.message));p.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())});
 const url=pathToFileURL(path.join(__dirname,'index.html')).href;
 for(const width of [1280,390]){
  await p.setViewport({width,height:900});
  await p.goto(url);await p.evaluate(()=>document.fonts.ready);
  for(const i of [0,1,2,3]){
   await p.click('nav button:nth-child('+(i+1)+')');
   const r=await p.evaluate(()=>[...document.querySelectorAll('article:not([hidden])')].map(a=>{
     const g=a.querySelector('.fig').getBoundingClientRect(),b=a.querySelector('.bottom').getBoundingClientRect();
     return [a.id,b.top-g.bottom,document.documentElement.scrollWidth<=innerWidth+1];
   }));
   console.log(width,r);
   assert.equal(r.length,i===3?3:1);assert(r.every(z=>z[1]>=0 && z[2]));
   if(width===1280&&i<3) await (await p.$('article:not([hidden])')).screenshot({path:'preview'+i+'.png'});
  }
  await p.click('nav button:nth-child(5)'); assert(await p.$eval('aside',e=>!e.hidden));
  await p.keyboard.press('Escape');await p.keyboard.press('ArrowRight');assert(await p.$eval('#p02',e=>!e.hidden));
 }
 await p.setViewport({width:1280,height:900});await p.goto(url);await p.evaluate(()=>document.fonts.ready);
 await p.pdf({path:'group.pdf',preferCSSPageSize:true,printBackground:true});
 const pdf=fs.readFileSync('group.pdf').toString('latin1');
 assert.equal(pdf.match(/\/Type\s*\/Page\b/g).length,3);assert.deepEqual(errors,[]);
 console.log('3 projected pages, offline and navigation verified');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
