const puppeteer=require(require.resolve('puppeteer-core',{paths:['/data/250010109/tools/markdown-pdf']})), {pathToFileURL}=require('url'), fs=require('fs'),path=require('path')
;(async()=>{
 const b=await puppeteer.launch({executablePath:'/data/250010109/tools/markdown-pdf/chrome',headless:true})
 try{
 const p=await b.newPage()
 await p.setViewport({width:1160,height:900,deviceScaleFactor:1.5})
 await p.goto(pathToFileURL(path.join(__dirname,'index.html')).href)
 const figs=await p.$$('svg')
 for (let i=0;i<2;i++)await figs[i].screenshot({path:path.join(__dirname,['kv_schedule','v9_reader'][i]+'.png')})
 const trace=JSON.parse(fs.readFileSync(path.join(__dirname,'sources.json'))).layers
 for(let i=0;i<10;i++){
  await p.select('#sel',String(i))
  const vals=await p.$$eval('#out div',ds=>ds.map(d=>d.innerText))
  for(let j=0;j<2;j++){
   const k=trace[['V7-Base','V9-1280'][j]][i].src
   if(!vals[j].includes('K'+k+'、'+(k?'F'+k:'V0'))) throw Error('layer mapping')
  }
 }
 await p.click('button')
 if(await p.$eval('#sel',d=>d.value)!=='7')throw Error('reset')
 console.log('10 selections checked across both models')
 }finally{await b.close()}
})()
