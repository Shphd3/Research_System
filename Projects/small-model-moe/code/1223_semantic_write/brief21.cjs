const path=require('node:path'),fs=require('node:fs');
const puppeteer=require(require.resolve('puppeteer-core',{paths:['/data/250010109/tools/markdown-pdf']}));
const {pathToFileURL}=require('node:url');
async function run(){
 const tmp=process.env.SZ,out=process.env.SR;
 const chrome=await puppeteer.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',headless:true});
 try{
  const page=await chrome.newPage();
  await page.setViewport({width:1520,height:855,deviceScaleFactor:1});
  for(let tag of ['A','B']){
   await page.goto(pathToFileURL(path.join(tmp,'brief'+tag+'.html')).href);
   await page.evaluate(()=>document.fonts.ready);
   const proof=await page.evaluate(()=>Array.from(document.querySelectorAll('article')).map(el=>{
       const r=v=>el.querySelector(v).getBoundingClientRect();
       return [r('h1').height, r('.note').height, r('.note').top-Math.max(r('aside').bottom,r('svg').bottom),el.scrollWidth,el.scrollHeight];
    }));
   console.log(tag,proof.map(a=>a.map(x=>Math.round(x))));
   for(let i=0;i<proof.length;++i)await page.screenshot({path:path.join(tmp,'brief'+tag+(i+1)+'.png'),clip:{x:0,y:855*i,width:1520,height:855},captureBeyondViewport:true});
   if(proof.some(([h,n,d,w,x])=>h>60||n>64||d<5||w>1520||x>855))throw Error('text overflow '+tag);
   const bin=await page.pdf({width:'1520px',height:'855px',preferCSSPageSize:true,printBackground:true,tagged:true});
   const b=Buffer.from(bin);
   const pages=(b.toString('latin1').match(/\/Type\s*\/Page\b/g)||[]).length;
   if(pages!==proof.length||!b.subarray(-20).toString().includes('%%EOF'))throw Error('page count or EOF: '+pages);
   const fname=tag==='A'?'A_语义与写入.pdf':'B_重合与读取.pdf';
   console.log('pdf',fname,pages,b.length);
   fs.writeFileSync(path.join(process.argv.includes('deliver')?out:tmp,fname),b);
  }
 }finally{await chrome.close()}
}
run().catch(err=>{console.error(err);process.exitCode=1});
