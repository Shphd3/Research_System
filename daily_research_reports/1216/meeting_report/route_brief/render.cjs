// Export the saved measurement plots in a raster format for clients lacking SVG preview.
const fs=require('fs'),path=require('path');
const {pathToFileURL}=require("url");
const puppeteer=require('/data/250010109/tools/markdown-pdf/node_modules/puppeteer-core');
(async()=>{
 const browser=await puppeteer.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',headless:true});
 try{
  const p=await browser.newPage();
  for(const f of fs.readdirSync(process.cwd()).filter(f=>/^\d\d-.*\.svg$/.test(f)).sort()){
    const src=fs.readFileSync(path.join(process.cwd(),f),'utf8');
    const [_,width,height]=src.match(/viewBox="0 0 (\d+) (\d+)"/).map(Number);
    await p.setViewport({width,height,deviceScaleFactor:1.25});
    await p.goto(pathToFileURL(path.join(process.cwd(),f)).href);
    await p.evaluate(()=>document.fonts.ready);
    await p.screenshot({path:path.join(process.cwd(),f.replace(/svg$/,'png'))});
    console.log(f,Math.round(width*1.25),Math.round(height*1.25))
  }
 } finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
