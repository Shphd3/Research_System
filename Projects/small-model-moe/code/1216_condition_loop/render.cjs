// Offline SVG rendering and text geometry checks. Chromium and Noto CJK are local.
const fs=require('fs'), path=require('path');
const {pathToFileURL}=require('url');
const runtime=process.env.CHROME_ROOT||'/data/250010109/tools/markdown-pdf';
const puppeteer=require(require.resolve('puppeteer-core',{paths:[runtime,process.cwd()]}));
const base=path.resolve(process.argv[2]),output=path.resolve(process.argv[3]);
fs.mkdirSync(output,{recursive:true});
(async()=>{
 const b=await puppeteer.launch({executablePath:path.join(runtime,'chrome'),headless:true});
 const stats=[];
 try{
 for(const file of fs.readdirSync(base).filter(f=>f.endsWith('.svg')).sort()){
  const page=await b.newPage();
  const content=fs.readFileSync(path.join(base,file),'utf8').trim();
  await page.setViewport({width:1120,height:1200,deviceScaleFactor:1});
  await page.setContent('<!doctype html><meta charset="utf-8"><style>body{margin:0}svg{display:block}*{print-color-adjust:exact}@page{margin:0}</style>'+content);
  await page.evaluate(()=>document.fonts.ready);
  const info=await page.evaluate(()=>{
    const q=document.querySelector('svg'), {width:w,height:h}=q.viewBox.baseVal;
    const nodes=[...document.querySelectorAll('text')].map(n=>({s:n.textContent,...n.getBoundingClientRect().toJSON()}));
    const outside=nodes.filter(n=>n.left<-1||n.top<-1||n.bottom>h+1||n.right>w+1);
    const clashes=[];
    for(let i=0;i<nodes.length;++i)for(let j=i+1;j<nodes.length;++j){
      const x=nodes[i],y=nodes[j];
      const dw=Math.min(x.right,y.right)-Math.max(x.left,y.left);
      const dh=Math.min(x.bottom,y.bottom)-Math.max(x.top,y.top);
      if(dw>3&&dh>Math.min(x.height,y.height)*0.30)clashes.push([x.s,y.s,Math.round(dw),Math.round(dh)]);
    }
    return {w,h,n:nodes.length,outside:outside.map(x=>x.s),clashes};
  });
  const stem=path.basename(file,'.svg');
  console.log(stem,JSON.stringify(info));stats.push({stem,...info});
  await page.pdf({path:path.join(output,stem+'.pdf'),width:info.w+'px',height:info.h+'px',printBackground:true,preferCSSPageSize:false,margin:{left:0,right:0,top:0,bottom:0}});
  await page.close();
 }
 fs.writeFileSync(path.join(output,'svg-checks.json'),JSON.stringify(stats,null,2));
 if(stats.some(s=>s.outside.length||s.clashes.length))process.exitCode=1;
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
