// Standalone chart and offline page verification. Nothing is fetched from the network.
const fs=require('fs');
const path=require('path');
const puppeteer=require('/data/250010109/tools/markdown-pdf/node_modules/puppeteer-core');
const SRC=path.resolve('daily_research_reports/1215/attention');
const DST='/data/250010109/MoE_Router/experiments/1215_attention_update_allocation/reviews/preview';
fs.mkdirSync(DST,{recursive:true});
const mode=process.argv[2]||'svg';
(async()=>{
 const browser=await puppeteer.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',headless:true,
   args:['--no-sandbox','--disable-gpu','--disable-background-networking','--no-first-run','--disable-dev-shm-usage']});
 try{
 let page=await browser.newPage();
 let errors=[];
 page.on('pageerror',e=>errors.push(String(e)));
 await page.setRequestInterception(true);
 page.on('request',x=>x.url().match(/^(file:|data:|about:)/)?x.continue():x.abort());
 if(mode=='svg'){
 for(let file of fs.readdirSync(path.join(SRC,'figures')).filter(p=>p.endsWith('.svg'))){
   await page.goto('file://'+encodeURI(path.join(SRC,'figures',file)),{waitUntil:'load'});
   await page.evaluate(()=>document.fonts.ready);
   const size=await page.evaluate(()=>({width:document.querySelector('svg').viewBox.baseVal.width,height:document.querySelector('svg').viewBox.baseVal.height}));
   await page.setViewport({...size,deviceScaleFactor:1});
   let labels=await page.evaluate(()=>Array.from(document.querySelectorAll('text')).map(v=>{let b=v.getBBox();return [b.x,b.y,b.width,b.height,v.textContent];}));
   let issues=[],inner=[];
   for(let [i,[x,y,w,h,t]] of labels.entries()){
      if(x<0||y<0||x+w>size.width||y+h>size.height)issues.push([i,t]);
      for(let [j,[l,r,a,b,u]] of labels.entries()){
        if(j>i&&Math.min(l+a,x+w)-Math.max(l,x)>3&&Math.min(r+b,y+h)-Math.max(r,y)>4)inner.push([t,u]);
      }
   }
   await page.screenshot({path:path.join(DST,file+'.png'),type:'png'});
   console.log(file,labels.length,issues,inner); if(issues.length||inner.length)throw new Error('label collisions');
 }
 }else{
   const f=fs.readdirSync(SRC).find(v=>v.endsWith('.html')&&v.startsWith('1215'));
   for(const width of [1220,390]){
     await page.setViewport({width,height:874,deviceScaleFactor:1});
     await page.goto('file://'+encodeURI(path.join(SRC,f)),{waitUntil:'load'});
     await page.evaluate(()=>document.fonts.ready);
     let status=await page.evaluate(()=>({title:document.title,sections:document.querySelectorAll('section').length,
       fig:document.querySelectorAll('svg').length,width:document.documentElement.scrollWidth,inner:innerWidth,
       height:document.documentElement.scrollHeight,badAnchors:Array.from(document.querySelectorAll('a[href^="#"]')).filter(x=>!document.getElementById(x.getAttribute('href').slice(1))).map(x=>x.href)}));
     console.log(status);
     if(status.width>width+1||status.badAnchors.length)throw new Error('overflow or link');
     await page.screenshot({path:path.join(DST,'page'+width+'.png')});
     let ui=await page.evaluate(()=>{let a=[];for(let s of document.querySelectorAll('select')){
       let prev=s.value;for(let option of s.options){s.value=option.value;s.dispatchEvent(new Event('change',{bubbles:true}));}
       s.value=prev;s.dispatchEvent(new Event('change',{bubbles:true}));a.push([s.id,s.options.length]);}
       for(let b of document.querySelectorAll('[data-view]'))b.click();
       return [a,document.body.innerText.match(/NaN|undefined|[Nn]ull/g)]});
     console.log('controls',ui);
     if(ui[1]||status.sections!==10||status.fig!==12)throw new Error('bad panel');
     const checks=await page.evaluate(()=>{
       const fail=code=>{throw new Error(code)};
       const change=(id,v)=>{const e=document.getElementById(id);e.value=v;e.dispatchEvent(new Event('change',{bubbles:true}));};
       let t=0,m=0,s=0,n=0,net=0,ex=0;
       const valid=x=>{if(/NaN|undefined|[Nn]ull|Infinity/.test(x))fail(x.slice(0,60))};
       for(const row of rows){
         change('block',row.block);change('def',row.common);change('rule',row.rule);
         let here=at('readout').textContent;
         valid(here);
         if(!here.includes(nll(row.q_end))||!here.includes(delta(row.q_end_minus_a0,5)))fail('Q');
         if(row.q_net_gain!==null)net++;
         if(row.synthetic==='measured'){if(!here.includes(nll(row.s_tail_end)))fail('S');s++}
         if(row.natural==='measured'){if(!here.includes(nll(row.n_ll,6)))fail('N');n++}
         t++;
       }
       for(const q of D){
          at('town').value=Math.floor(q.cell/16);at('job').value=q.cell%16;change('word',q.form);
          let here=at('example').textContent;
          valid(here);
          if(!here.includes(q.prefix+' '+q.answer)||!here.includes((100*q.by.local1[0]).toFixed(2)+'%'))fail('sentence');
          if(at('example').querySelectorAll('i').length!==6||Math.abs(q.by.local1[0]-q.by.packed[0])>0.0001)fail('modes');
          if(q.mixed_hit!==null)ex++;
          m++;
       }
       if(t!==120||net!==12||s!==68||n!==30||m!==768||ex!==168)fail('coverage');
       for(const d of document.querySelectorAll('details'))d.open=true;
       if(document.documentElement.scrollWidth>innerWidth+1)fail('expanded overflow');
       return {t,net,s,n,m,ex};
     });
     console.log('all controls validated',checks);
   }
 }
 if(errors.length)throw new Error(JSON.stringify(errors));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
