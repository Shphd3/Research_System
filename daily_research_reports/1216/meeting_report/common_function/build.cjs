const fs=require('fs'),path=require('path'),cp=require('child_process')
const {pathToFileURL}=require('url')
const {page,tex}=require('../../../../.agents/skills/visual-research-explanation/scripts/report.cjs')
const puppeteer=require('/data/250010109/tools/markdown-pdf/node_modules/puppeteer-core')
process.chdir(__dirname)
const title='低频组合怎样用上公共判断'
const guide=fs.readFileSync('guide.md','utf8')
let expr=[],tokens=guide.replace(/\$\$(.*?)\$\$/g,(_,e)=>'EQN'+(expr.push(e)-1)+'HERE')
const body=JSON.parse(cp.execFileSync('python',['-c','import sys,json,markdown;print(json.dumps([markdown.markdown(s,extensions=["tables"]) for s in sys.stdin.read().split("\\n---\\n")]))'],{input:tokens,encoding:'utf8'}))
.map((t,i)=>'<section><div class="num">长尾学习　/　'+['组会表述','建模口径','跨题干预','训练对照','功能检验','分组与保持','下一项检验','实验索引'][i]+'　·　'+(i+1)+' / 8</div>'+t+'</section>').join('\n')
.replace(/<p>EQN(\d+)HERE<\/p>/g,(_,i)=>tex(expr[+i],true))
.replace(/<p><img [^>]*?src="(.*?)"[^>]*?\/><\/p>/g,(_,file)=>'<figure class="scroll">'+fs.readFileSync(file.replace('.png','.svg'),'utf8')+'</figure>')
.replace(/<table>/g,'<div class="scroll"><table>').replace(/<\/table>/g,'</table></div>')
const css=String.raw`
:root{font-family:"Noto Sans CJK SC",sans-serif;color:#192f42}main{width:min(100% - 32px, 910px);padding-top:25px}p{max-width:none}
h1{font-size:clamp(25px,4vw,32px);margin:10px 0 18px}h2{font-size:1.18em;color:#124567;margin-top:1.15em}
section:first-child{border:none;padding:0;margin:0}.num{color:#136460;font-size:.89em;font-weight:600;letter-spacing:.065em}
blockquote{margin:12px 0;background:#edf5f7;border-left:3px solid #146861;padding:4px 18px}figure.scroll{margin:.8rem 0;overflow:auto}figure.scroll>svg{min-width:805px;width:100%;height:auto}table{width:100%;font-size:.94em}th{background:#e9f2f6}td,th{line-height:1.55;padding:.43em .6em}th:first-child,td:first-child{white-space:nowrap}
section:last-child table{min-width:650px}section:not(:last-child) table{min-width:540px}section:last-child td:first-child{width:8.5em}
.katex-display>.katex{font-size:1.09em}.katex-display{background:#f4f7fa;margin:.5rem auto;padding:.6rem}
@page{size:A4;margin:14mm 15mm 13mm}
@media print{
 :root{font:10.6pt/1.66 "Noto Sans CJK SC",sans-serif;print-color-adjust:exact;-webkit-print-color-adjust:exact}
 main{width:100%;padding:0;max-width:none}section{break-before:page;margin:0;border:0;padding:0}section:first-child{break-before:auto}
 h1{font-size:19pt;margin:7pt 0 10pt}h2{font-size:12.6pt;margin:11pt 0 6pt}
 p{margin:7pt 0}ul{padding-left:17pt}li{margin:5pt 0}blockquote{margin:7pt 0}
 figure.scroll,.scroll,.katex-display{overflow:visible}figure.scroll{margin:6pt 0}
 figure.scroll>svg{min-width:0}th,td{padding:4pt 6pt}section:last-child td:first-child{width:8.5em}
 .katex-display{margin:5pt 0;padding:5pt}.scroll{padding:2pt 0}.katex-display>.katex{font-size:1.04em}
}
`
if(body.includes('EQN')||body.split('<section>').length!==9)throw Error('markup')
fs.writeFileSync('guide.html',page({title,body,css}))
;(async()=>{const b=await puppeteer.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',headless:true});try{
 const p=await b.newPage();await p.goto(pathToFileURL(path.resolve('guide.html')).href)
 await p.emulateMediaType('print');await p.setViewport({width:680,height:1020});await p.evaluate(()=>document.fonts.ready)
 console.log(await p.evaluate(()=>[...document.querySelectorAll('section')].map(t=>[t.offsetHeight,t.scrollWidth])))
 await p.pdf({path:'guide.pdf',printBackground:true,preferCSSPageSize:true})
}finally{await b.close()}})().catch(e=>{console.error(e);process.exitCode=1})
