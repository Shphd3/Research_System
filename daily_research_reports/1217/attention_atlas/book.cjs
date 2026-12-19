const ppt=require('/data/250010109/tools/markdown-pdf/node_modules/puppeteer-core'),fs=require('fs')
;(async()=>{
 const b=await ppt.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',args:['--disable-gpu']})
 try {
 const p=await b.newPage()
 await p.setViewport({width:1050,height:795})
 await p.goto('file://'+process.cwd()+'/index.html')
 await p.evaluate(()=>document.fonts.ready)
 await p.screenshot({path:'page_view.png'})
 await p.evaluate(()=>{document.querySelector('button[data-b="N2/qk_add"]').click();document.querySelector('#compare').scrollIntoView()})
 await p.screenshot({path:'compare_view.png'})
 const lengths=await p.evaluate(()=>{let v=[];document.querySelectorAll('section figure').forEach(z=>v.push(z.querySelector('svg').viewBox.baseVal.height));return v})
 let articles=await p.evaluate(()=>[...document.querySelectorAll('section figure')].map(x=>x.id||x.parentElement.id))
 const f=fs.readdirSync('.').filter(n=>/^\d\d_.*svg$/.test(n)).sort()
 console.log(articles,lengths)
 let pages=articles.map((v,i)=>'<section>'+fs.readFileSync(f[parseInt(v.slice(1))-1],'utf8')+'</section>').join('')
 await p.setContent('<html><meta charset="utf-8"><style>@page{size:770px 630px;margin:0}body{margin:0}section{display:flex;align-items:center;justify-content:center;width:770px;height:630px;page-break-after:always}svg{width:750px;height:auto}</style>'+pages+'</html>')
 await p.evaluate(()=>document.fonts.ready)
 await p.pdf({path:'paper_figures.pdf',printBackground:true,preferCSSPageSize:true})
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})

