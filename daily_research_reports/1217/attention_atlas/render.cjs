const fs=require('fs'),ppt=require('/data/250010109/tools/markdown-pdf/node_modules/puppeteer-core'),cp=require('child_process')
const base='/data/250010109/tools/markdown-pdf/chrome'
;(async()=>{
const b=await ppt.launch({executablePath:base,args:['--allow-file-access-from-files','--disable-gpu']})
try {
 const p=await b.newPage(),files=fs.readdirSync('.').filter(x=>/^\d+.*svg$/.test(x))
 const pdf=async(f,w,h)=>{await p.addStyleTag({content:'@page{margin:0;size:'+w+'px '+h+'px}'});await p.pdf({path:f+'.pdf',preferCSSPageSize:true,printBackground:true,margin:{top:0,bottom:0,left:0,right:0}})}
 for(const file of files){
 const n=file.slice(0,-4),src=fs.readFileSync(file,'utf8'),h=+src.match(/viewBox="0 0 1200 (\d+)"/)[1]
 let w=696,ph=Math.round(w*h/1200)
 await p.setViewport({width:w,height:ph,deviceScaleFactor:300/96})
 await p.setContent('<style>body{margin:0}svg{display:block;width:100vw;height:100vh}</style>'+src)
 await p.evaluate(async()=>{await document.fonts.ready})
 let mistakes=await p.evaluate(()=>{let txt=[...document.querySelectorAll('text')],a=txt.map(z=>z.getBBox()),bad=[];a.forEach((v,i)=>{if(v.x<-1||v.y<0||v.x+v.width>1201||v.y+v.height>document.querySelector('svg').viewBox.baseVal.height)bad.push(txt[i].textContent);a.slice(i+1).forEach((u,j)=>{if(Math.min(u.x+u.width,v.x+v.width)>Math.max(u.x,v.x)+2&&Math.min(u.y+u.height,v.y+v.height)>Math.max(u.y,v.y)+3)bad.push([txt[i].textContent,txt[i+j+1].textContent])})});return bad})
 console.log(n,mistakes)
 if(!process.argv.includes('--preview')){
 await pdf(n,w,ph)
 await p.screenshot({path:n+'.png'})
 cp.execFileSync('python',['-B','-c','from PIL import Image;import sys;p=sys.argv[1];a=Image.open(p);a.load();a.save(p,dpi=(300,300))',n+'.png'])}
 await p.setViewport({width:980,height:Math.round(980*h/1200),deviceScaleFactor:1})
 await p.screenshot({path:n+'_view.png'})
 }
 if(fs.existsSync('index.html')&&!process.argv.includes('--preview')){
 await p.setViewport({width:1000,height:800,deviceScaleFactor:1})
 await p.goto('file://'+process.cwd()+'/index.html')
 await p.evaluate(()=>document.fonts.ready)
 const check=await p.evaluate(()=>{let el=document.querySelector('#right'); if(!el)return -1;for(let x of el.options){el.value=x.value;el.onchange();if(!document.querySelector('#R svg')||!document.querySelector('#R').textContent.includes(x.value.split('/')[1]))throw Error(x.value)}document.querySelector('#reset').click();return el.length})
 console.log('selectable',check)
 for(const w of [1250,390]){await p.setViewport({width:w,height:810});console.log('width',w,await p.evaluate(()=>document.body.scrollWidth))}
 }
}finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})

