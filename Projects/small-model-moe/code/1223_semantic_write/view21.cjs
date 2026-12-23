const path=require('node:path'),fs=require('node:fs');
const puppeteer=require(require.resolve('puppeteer-core',{paths:['/data/250010109/tools/markdown-pdf']}));
const {pathToFileURL}=require('node:url');
const dir=process.env.SR,tmp=process.env.SZ;
async function main(){
 const browser=await puppeteer.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',headless:true});
 try {
 const page=await browser.newPage();
 const problems=[];
 page.on('pageerror',x=>problems.push(x.message));
 const report=async(mobile)=>{
     let W=mobile?390:1180;
     await page.setViewport({width:W,height:860,deviceScaleFactor:1});
     await page.goto(pathToFileURL(path.join(dir,'index.html')).href,{waitUntil:'load'});
     await page.evaluate(()=>document.fonts.ready);
     await page.screenshot({path:path.join(tmp,'start'+W+'.png')});
     const click=async (id)=>{await page.evaluate(x=>document.querySelector(x).click(),id)};
     for(const view of ['ours','bags','sample','methods']){
        await click('a[href="#'+view+'"]');
        await new Promise(ok=>setTimeout(ok,85));
        const on=await page.evaluate(i=>{let t=document.getElementById(i);return !!(t&&t.checkVisibility()&&t.getBoundingClientRect().width<=innerWidth+1)},view);
        if(!on)problems.push('hidden view '+view);
        if(view==='sample'){
            await page.select('#item','153');await page.select('#style','1');
            let ans=await page.evaluate(()=>document.getElementById('outcase').innerText);
            if(!ans.includes('0.261')||!ans.includes('0.256'))problems.push('case failure: '+ans);
            await page.select('#item','8');await page.select('#style','0');
            await page.select('#itemStep','6000');await page.select('#itemStep','3000');
            await page.click('#reset');
            ans=await page.evaluate(()=>document.getElementById('outcase').innerText);
            if(!ans.includes('0.252')||!ans.includes('0.206')||!ans.includes('名称位置')||ans.includes('NaN'))problems.push('case reset failure');
            await page.select('#itemStep','6000');await page.select('#prompt','fill');
            const fill=await page.$eval('#outcase',e=>e.innerText);
            if(fill.includes('名称位置')||fill.includes('NaN')||!fill.includes('等长指令'))problems.push('fill comparison');
            await page.select('#prompt','plain');await page.click('#reset');
        }
        if(view==='methods'){
            await page.select('#selectModel','full');
            await page.select('#selectModel','base');
            const N=await page.$$eval('#tablep0 tr',arr=>arr.length);
            if(N!==10)problems.push('p0 table length '+N);
            for(const mode of ['rank','shuffle']){
              await page.select('#metric',mode);
              let trial=await page.$eval('#tablep0 tr:nth-child(5) td:nth-child(5)',e=>e.innerText);
              if(!trial.includes('173/256'))problems.push('ranking '+trial);
            }
            await page.select('#selectModel','l5');
            if(!await page.$eval('#tablep0',e=>e.innerText.includes('未测')))problems.push('missing controls');
            await page.select('#selectModel','base');await page.select('#metric','sym');
        }
        await page.evaluate(()=>window.scrollTo({top:0,behavior:'instant'}));
        await page.screenshot({path:path.join(tmp,view+W+'.png')});
     }
     if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+1))problems.push('overflow '+W);
 };
 if(process.argv.includes('web')){
    await report(false);await report(true)
 } else {
    const figures=fs.readdirSync(dir).filter(a=>a.endsWith('svg')).sort();
    for(let name of figures){
        await page.setViewport({width:1080,height:700,deviceScaleFactor:1});
        const svg=fs.readFileSync(path.join(dir,name),'utf8');
        await page.setContent('<style>body{margin:0}svg{display:block;width:1080px}</style>'+svg);
        await page.evaluate(()=>document.fonts.ready);
        const audit=await page.evaluate(()=>{
            const box=document.querySelector('svg').getBoundingClientRect(),all=Array.from(document.querySelectorAll('text'));
            const faults=[];
            const bounds=all.map(t=>t.getBoundingClientRect());
            for(let a=0;a<all.length;++a){
                let k=bounds[a];
                if(k.left<0||k.right>box.right+1||k.top<0||k.bottom>box.bottom+1)faults.push('outside '+all[a].textContent);
                for(let j=a+1;j<all.length;++j){
                    let b=bounds[j];
                    const dx=Math.min(k.right,b.right)-Math.max(k.left,b.left),dy=Math.min(k.bottom,b.bottom)-Math.max(k.top,b.top);
                    if(dx>1&&dy>3.0)faults.push([all[a].textContent,all[j].textContent,dx.toFixed(1),dy.toFixed(1)]);
                }
            }
            return {faults,height:box.height};
        })
        if(audit.faults.length)problems.push([name,audit.faults]);
        await page.screenshot({path:path.join(tmp,name+'.png'),clip:{x:0,y:0,width:1080,height:audit.height}});
    }
 }
 console.log(JSON.stringify(problems));if(problems.length)process.exitCode=1;
 } finally {await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})
