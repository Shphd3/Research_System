// A single A3 vector page with four measured results, intended for in-person discussion.
const fs=require('fs'),path=require('path');
const R=process.env.CHROME_ROOT||'/data/250010109/tools/markdown-pdf';
const chrome=process.env.CHROME_BIN||path.join(R,'chrome');
const puppeteer=require(require.resolve('puppeteer-core',{paths:[R,process.cwd()]}));
const root=path.resolve(process.argv[2]),tmp=path.resolve(process.argv[3]);
fs.mkdirSync(tmp,{recursive:true});
const svg=(name)=>fs.readFileSync(path.join(root,'figures',name+'.svg'),'utf8');
const entries=[
 ['20_scope','首轮只让口令读本行的分部和物品，低频双对率从 12.20% 提高到 85.39%。','看第一行和第三行。只换分部或只换物品，改前改后都要对。每个模型都练 524,288 问。模型事先知道两处词位。'],
 ['33_read_time','原题全对的两个模型，一个在第二轮取口令，另一个在第三轮。','看第 01、03 列。只在某一轮让回答位置收到换过口令的表。两列命中率正好对调。先定位读取时间，再讨论 K、V 的分工。'],
 ['40_tradeoff','同职业分开比随机分组早约八至十次过关，交换版旧题损失超限。','每世界 42 条例外。用 12 个分支，让同一职业的各镇分开改动注意力输出。两版各 12 个世界都提前。把旧句全部停写却慢约 4.6 次。'],
 ['37_step','四次已知失准中，仅改当步共享参数就重现了几乎全部损失上升。','对四例重放 7,056 步。每例只看首次轮末失准那一轮损失升幅最大的一步。条件分支单独改动时，旧题答对数都没变。']
];
const style=`
 @page {size:1600px 2263px;margin:0}
 *{box-sizing:border-box;margin:0;print-color-adjust:exact}
 body{font:25px/1.55 'Noto Sans CJK SC',sans-serif;color:#172b40;width:1600px;padding:50px 58px 40px}
 header{font-size:22px;display:flex;justify-content:space-between;color:#00726c;letter-spacing:1px;font-weight:600;padding-bottom:13px;border-bottom:2px solid #147e77}
 h1{font-size:53px;letter-spacing:1px;line-height:1.43;margin-top:17px}
 p{margin-top:9px} b,em{color:#00736b;font-weight:700;font-style:normal}
 h2{display:flex;align-items:baseline;gap:18px;color:#006962;font-weight:700;font-size:27px;line-height:1.48;margin:25px 0 12px}
 h2::after{content:"";display:block;border-bottom:2px solid #c7d6db;flex:1}
 .cells{display:grid;grid-template-columns:1fr 1fr;gap:31px 52px}
 .cells>div{border-bottom:1.5px solid #cedbe2;padding-bottom:18px}
 h3{font-size:28px;line-height:1.47;min-height:86px;margin-bottom:6px;letter-spacing:0}
 .figure{height:482px;display:flex;align-items:start;justify-content:center}
 svg{width:100%;height:auto}
 .cells p{font-size:22.5px;line-height:1.6;color:#334d63;margin-top:5px}
 .box{background:#f2f7f8;padding:18px 26px;display:grid;grid-template-columns:1fr 1fr;gap:11px 43px;font-size:22.5px;line-height:1.55}
 .box p{margin:0}
 .row{display:grid;grid-template-columns:45px 1fr;margin:10px 0;line-height:1.5;font-size:23.5px}
 footer{border-top:2px solid #c7d6db;display:flex;justify-content:space-between;color:#48647a;font-size:18px;padding-top:16px;position:absolute;top:2175px;left:58px;right:58px}
`;
const html=`<!doctype html><html lang="zh-Hans"><meta charset="utf-8"><title>公共计算与少见组合 · 组会讲义</title><style>${style}</style><body>
<header><span>小模型组会　 /　长尾学习</span><span>合成英文　·　单头模型　 /　12 月 16 日</span></header>
<h1>哪些计算可以复用，哪些注意力更新值得分开？</h1>
<p><b>目的　</b>用查表题找出模型在哪一轮组合已知条件。再用城镇例外题检验分开写入能否减少学习次数，同时保住旧答案。</p>
<h2>结论</h2>
<div class="cells">${entries.map(([id,title,p],i)=>'<div><h3><b>0'+(i+1)+'</b>　'+title+'</h3><div class="figure">'+svg(id)+'</div><p>'+p+'</p></div>').join('')}</div>
<h2>假设</h2>
<div class="box">
<p><b>H44　</b>先读本行条件能改善低频题。若普通模型追平，就没有证据推荐这项限制。</p>
<p><b>H48　</b>固定在第二轮就能把两处新信息拼对。若第四格命中不足七成，就不能固定轮次解释。</p>
<p><b>H57　</b>同职业分开能保质提前。若常规物品损失多出 0.01 nat 以上，就暂停推广。</p>
<p><b>H61　</b>分支当步更新足以触发失准。若只有共享更新能重现损害，就应查主干。这是事后诊断。</p>
</div>
<h2>分析</h2>
<div class="row"><b>1</b><div>先把 Common 定义为能换到别的问题上复用的操作。一个常见条件可以参与少见组合。下次改语序，查模型还能否找到它。</div></div>
<div class="row"><b>2</b><div>把读取和学习分开检验。查表的答案就在上下文中。城镇题要从训练中记住例外。前者的正确率不能折算成后者的学习速度。</div></div>
<div class="row"><b>3</b><div>优先核对主干步长和整句稳定性，再比较共享、随机与同职分开。若分散旧例的共享模型追平，就优先用更简单的训练安排。</div></div>
<footer><span>口令题用同一组 12 个世界。例外题另用 12 个世界。异常复查的四例不估计发生率。</span><span>原图和数据　20 · 33 · 40 · 37</span></footer>
</body></html>`;
(async()=>{
 const browser=await puppeteer.launch({executablePath:chrome,headless:true});
 try{
 const page=await browser.newPage();
 await page.setViewport({width:1600,height:2263});await page.setOfflineMode(true);await page.setContent(html);await page.evaluate(()=>document.fonts.ready);await page.emulateMediaType('print');
 const test=await page.evaluate(()=>{
    const get=q=>document.querySelector(q).getBoundingClientRect();
    const issues=[];
    const end=[...document.querySelectorAll('.row')].pop().getBoundingClientRect().bottom;
    for(const h of document.querySelectorAll('h3'))if(h.getBoundingClientRect().height>92)issues.push('wrapped '+h.innerText);
    for(const s of document.querySelectorAll('svg'))if(s.getBoundingClientRect().bottom>s.parentElement.getBoundingClientRect().bottom+.1)issues.push('svg');
    if(get('footer').top<end+15)issues.push('footer');
    return {end,issues,svgs:document.querySelectorAll('svg').length};
 });
 console.log(JSON.stringify(test));
 if(test.issues.length||test.svgs!==4)process.exitCode=1;
 await page.pdf({path:path.join(tmp,'raw.pdf'),preferCSSPageSize:true,printBackground:true,tagged:true});
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
