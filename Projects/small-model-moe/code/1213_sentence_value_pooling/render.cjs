const fs=require('fs'),path=require('path'),puppeteer=require('/data/250010109/tools/markdown-pdf/node_modules/puppeteer-core');
const [fig,pub,review]=process.argv.slice(2).map(x=>path.resolve(x));
const url=file=>require('url').pathToFileURL(file).href;
(async()=>{
 const b=await puppeteer.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',args:['--disable-gpu','--disable-extensions','--allow-file-access-from-files'],headless:true});
 try{
 const p=await b.newPage();
 p.on('pageerror',e=>console.log('PAGE ERROR',e));
 for (const fn of fs.readdirSync(fig).filter(f=>f.endsWith('.svg'))){
   const f=path.join(fig,fn),target=fn.replace('.svg','.png');
   await p.goto(url(f));await p.evaluate(()=>document.fonts.ready);
   const dims=await p.evaluate(()=>{
    const root=document.querySelector('svg'),vb=root.viewBox.baseVal;
    const over=Array.from(root.querySelectorAll('text')).filter(t=>{const r=t.getBBox();return r.x<0||r.y<0||r.x+r.width>vb.width||r.y+r.height>vb.height}).map(t=>t.textContent);
    return {width:vb.width,height:vb.height,over};
   });
   if(dims.over.length)throw Error(fn+JSON.stringify(dims.over));
   await p.setViewport({width:dims.width,height:dims.height,deviceScaleFactor:1.55});
   await p.screenshot({path:path.join(pub,target)});
   await p.setViewport({width:dims.width,height:dims.height,deviceScaleFactor:.68});
   await p.screenshot({path:path.join(review,target)});
 }
 if(!fs.existsSync(path.join(pub,'report.html')))return;
 await p.setViewport({width:1100,height:900,deviceScaleFactor:1});
 await p.goto(url(path.join(pub,'report.html')));await p.evaluate(()=>document.fonts.ready);
 for(const l of [3,13,23]){
   await p.click('button[data-layer="'+l+'"]');
   console.log('switch',l,await p.evaluate(()=>[document.querySelector('#picture title').textContent,document.querySelector('#flow title').textContent,document.querySelector('#caseRead').textContent]));
 }
 await p.setViewport({width:390,height:845,deviceScaleFactor:1});
 console.log('mobile width',await p.evaluate(()=>document.documentElement.scrollWidth));
 await p.emulateMediaType('print');
 await p.setViewport({width:794,height:1123,deviceScaleFactor:.72});
 const space=await p.evaluate(()=>[...document.querySelectorAll('section')].map(t=>t.querySelector('footer').getBoundingClientRect().top-t.querySelector('article').getBoundingClientRect().bottom));
 console.log('print gaps',space);
 if(space.some(v=>v<8))throw Error('layout');
 await p.pdf({path:path.join(pub,'report.pdf'),printBackground:true,preferCSSPageSize:true,tagged:true});
 const pages=await p.$$('section');
 for(let i=0;i<pages.length;i++) await pages[i].screenshot({path:path.join(review,'page'+(i+1)+'.png')});
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exit(1)});
