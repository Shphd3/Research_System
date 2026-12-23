const pup=require('/data/250010109/tools/markdown-pdf/node_modules/puppeteer-core'),{pathToFileURL}=require('url');
const v=process.env.KVIEW, o=process.env.KOUT;
(async()=>{
const browser=await pup.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',args:['--no-sandbox','--disable-dev-shm-usage'],headless:true});
try{
const page=await browser.newPage();await page.setViewport({width:1260,height:900});
await page.goto(pathToFileURL(v+'/index.html').href,{waitUntil:'load'});
await page.evaluate(()=>document.fonts.ready);
const q=await page.evaluate(()=>[...document.querySelectorAll('section')].map(s=>{
let f=s.querySelector('footer').getBoundingClientRect(),b=s.querySelector('.body').getBoundingClientRect();
return [s.id,Math.round(f.top-b.bottom),[...s.querySelectorAll('svg text')].filter(t=>{let r=t.getBoundingClientRect(),a=t.closest('svg').getBoundingClientRect();return r.left<a.left-1||r.right>a.right+1||r.bottom>a.bottom+6||r.top<a.top-3}).map(t=>t.textContent)]
}));
console.log(q);
await page.pdf({path:v+'/K_overlap.pdf',preferCSSPageSize:true,printBackground:true});
let i=0;for(const s of await page.$$('section')){await s.screenshot({path:o+'/slide'+(++i)+'.png'})}
await page.setViewport({width:412,height:850});await page.evaluate(()=>fit());
console.log('phone',await page.evaluate(()=>[innerWidth,document.documentElement.scrollWidth,document.querySelectorAll('img[src^="http"],link,script[src]').length]));
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
