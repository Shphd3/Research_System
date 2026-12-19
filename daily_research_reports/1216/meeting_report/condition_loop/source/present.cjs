// Standalone group meeting projection from the signed-off plot exports.
const fs=require('fs'),path=require('path');
const runtime=process.env.CHROME_ROOT||'/data/250010109/tools/markdown-pdf';
const puppeteer=require(require.resolve('puppeteer-core',{paths:[runtime,process.cwd()]}));
const folder=path.resolve(process.argv[2]),check=path.resolve(process.argv[3]);
const meta=JSON.parse(fs.readFileSync(path.join(folder,'deck.json'),'utf8'));
const svg=id=>fs.readFileSync(path.join(folder,'figures',id+'.svg'),'utf8');
const evidence=JSON.parse(fs.readFileSync(path.join(folder,'data','table_e11.json'),'utf8')).worlds.find(e=>e.world===81809);
const item=evidence.queries[0],alt=evidence.queries[8];
const pages=[];
fs.mkdirSync(check,{recursive:true});
const e=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
function slide(heading,title,text,small,id=''){
  const l=pages.length+1;
  pages.push('<section><header><span>'+e(heading)+'</span><span>长尾学习与循环注意力　 /　组会</span></header><h1>'+e(title)+'</h1>'+text+
  '<footer><div>'+e(small)+'</div><span>'+String(l).padStart(2,'0')+' / '+String(meta.findings.length+3).padStart(2,'0')+'</span></footer></section>')
}
const copy=entries=>entries.map(([q,a])=>'<div class="note"><h3>'+e(q)+'</h3><p>'+e(a)+'</p></div>').join('');
const lead='<article class="goal"><div><p class="intro">'+e(meta.intro)+'</p>'+copy(meta.purpose)+'</div><div class="case"><h3>从同一张表里的四个口令开始</h3><p class="english">'+e(item.question)+' ___</p>'+
 '<table><thead><tr><th>分部</th><th>物品</th><th>口令</th></tr></thead><tbody>'+
 evidence.records.map((v,j)=>'<tr class="'+(j===item.target?'old':j===alt.target?'new':'')+'"><td>'+e(v.branch)+'</td><td>'+e(v.item)+'</td><td>'+e(v.answer)+'</td></tr>').join('')+
 '</tbody></table><p class="oldtext">'+e(item.alias)+' 指 '+e(item.branch)+'，应答 '+e(item.answer)+'。</p><p class="newtext">把 '+e(item.alias)+' 换成 '+e(alt.alias)+'，应答 '+e(alt.answer)+'。</p></div></article>';
slide('目 的',meta.title,lead,'表取自确认世界 81809 第一张低频表。保留模型看到的四条记录顺序。');
for(const f of meta.findings){
 let art='<article class="experiment"><div class="chart">'+svg(f.chart)+'</div><aside>'+copy(f.notes)+'</aside></article>';
 slide('结 论　 /　'+f.phase,f.title,art,'逐世界数据　figures/'+f.chart+'.csv　　　　'+f.source)
}
function rows(rows,analysis=false){
 return '<article class="list '+(analysis?'next':'hyp')+'">'+rows.map(([n,a,b])=>'<div class="row"><span>'+e(n)+'</span><div><h2>'+e(a)+'</h2><p>'+e(b)+'</p></div></div>').join('')+'</article>'
}
slide('假 设',meta.predict,rows(meta.hypotheses),'沿用实验编号。各条反例与独立确认判据见备答。');
slide('分 析',meta.analysisTitle,rows(meta.steps,true),'这些是本轮结果引出的判断和下一步建议。受控单头实验没有测量真实预训练收益或部署加速。');
const html='<!DOCTYPE html><html lang="zh-Hans"><meta charset="utf-8"><title>'+e(meta.title)+'</title><style>'+fs.readFileSync(path.join(__dirname,'present.css'),'utf8')+'</style><body>'+pages.join('\n')+'</body></html>';
(async()=>{
 const browser=await puppeteer.launch({executablePath:process.env.CHROME_BIN||path.join(runtime,'chrome'),headless:true});
 try{
 const p=await browser.newPage();
 await p.setViewport({width:1600,height:900});await p.setOfflineMode(true);
 await p.setContent(html);await p.evaluate(()=>document.fonts.ready);
 await p.emulateMediaType('print');
 const checkup=await p.evaluate(()=>{
   const data=[];
   for(const [i,s] of [...document.querySelectorAll('section')].entries()){
     const issues=[];
     const ar=s.querySelector('article').getBoundingClientRect(),ft=s.querySelector('footer').getBoundingClientRect(),head=s.querySelector('h1').getBoundingClientRect();
     if(head.height>70||head.bottom>ar.top+0.1)issues.push('headline wraps');
     if(ar.bottom>ft.top+.1)issues.push('article touches footer');
     if(s.scrollWidth>s.clientWidth||s.scrollHeight>s.clientHeight)issues.push('section overflow');
     for(const z of s.querySelectorAll('p,h2,h3,table,svg,.row')){
       const b=z.getBoundingClientRect();
       if(b.bottom>ar.bottom+1||b.top<ar.top-1||b.right>1548||b.left<52)
        issues.push('content outside safe area '+z.textContent.slice(0,35));
     }
     const labels=[...s.querySelectorAll('svg text')];
     const min=labels.length?Math.min(...labels.map(t=>{let {a,b}=t.getScreenCTM();return parseFloat(getComputedStyle(t).fontSize)*Math.hypot(a,b)})):null;
     if(min!==null&&min<13)issues.push('label too small');
     data.push({page:i+1,title:s.querySelector('h1').innerText,labels:labels.length,min,issues});
   }
   return data
 });
 fs.writeFileSync(path.join(check,'deck.json'),JSON.stringify(checkup,null,2));
 let issues=checkup.filter(t=>t.issues.length);
 if(issues.length){console.error(JSON.stringify(issues));process.exitCode=1}
 else console.log('layout verified',checkup.length,'pages');
 await p.pdf({path:path.join(folder,'meeting.pdf'),preferCSSPageSize:true,printBackground:true,tagged:true,outline:true,timeout:100000});
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
