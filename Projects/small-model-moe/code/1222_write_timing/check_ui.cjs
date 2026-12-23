const puppeteer=require(require.resolve('puppeteer-core',{paths:['/data/250010109/tools/markdown-pdf']}));
const assert=require('node:assert/strict');
(async()=>{
const b=await puppeteer.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',args:['--no-sandbox']});
try{
const p=await b.newPage();
await p.goto('file://'+process.env.TW_FIG+'/index.html');
for(let n=0;n<4;n++){
await p.select('#pick',await p.evaluate(n=>document.querySelector('#pick').options[n].value,n));
const shown=await p.evaluate(()=>[...document.querySelectorAll('.panel:not([hidden])')].map(x=>x.id));
assert.deepEqual(shown,['set'+n]);console.log('panel',n,'ok')}
await p.click('#first');
assert.equal(await p.$eval('#pick',x=>x.selectedIndex),0);
for(const val of ['0','0.001','0.002','0.02']){
const label=await p.evaluate(val=>{const d=document.querySelector('#delta');d.value=val;d.dispatchEvent(new Event('input'));return document.querySelector('#answer').textContent},val);
assert(label.includes((100*(1-val/.02)).toFixed(1)+'%'));console.log(label)}
await p.click('#demo button');await p.waitForFunction(()=>document.querySelector('#answer').textContent.includes('90.0%'));console.log('reset ok')
}finally{await b.close()}
})()
