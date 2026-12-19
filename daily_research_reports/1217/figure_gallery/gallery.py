"""Assemble the local figures and pointers to public gallery examples. No network I/O."""
from pathlib import Path
from base64 import b64encode
from html import escape
import csv
import json
here=Path(__file__).resolve().parent
examples=[
 ('cvpr-figure','分支、门控和注意力','ChizkiyahuOhayon/CVPR-Figure','assets/gallery/gated-module.png','看虚线标出的冻结通路，再沿实线追踪门控计算。适合需要在 PowerPoint 里继续改模块、箭头和标签的架构图。','模型结构模板 · MIT'),
 ('sci-figure','均值和区间','xiao-yuling/sci-figure','examples/gallery/interval-example.png','先找零线，再看每个区间是否跨过它。适合比较多个消融条件下的效应量，也可生成 Python 或 R 图形。','模拟数据 · MIT'),
 ('scientific-visualization','联合分布与边缘分布','Panda-dda/Scientific-Visualization','docs/images/marginal_panels.png','中间读两个量之间的关系，顶部和右侧分别看单个变量的分布。适合检查频率和激活强度的关系。','合成示例 · CC BY-NC-SA 4.0')]
body="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer"><title>科研图例 · 架构、比较与分布</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f8;color:#152e42;font:16px/1.7 "Noto Sans CJK SC","PingFang SC","Microsoft YaHei",sans-serif}main{max-width:1190px;padding:0 30px 56px;margin:auto}header{border-bottom:1px solid #ccd7df;padding:35px 0 22px}header small{font-size:13px;font-weight:700;letter-spacing:.11em;color:#10588e}h1{font-size:clamp(26px,3.4vw,42px);line-height:1.35;margin:9px 0 10px;letter-spacing:-.025em}h2{margin:32px 0 8px;font-size:22px}p,figure{margin:0}a{color:#155890;text-decoration-thickness:1px;text-underline-offset:.22em}p,summary{color:#455d6f}a,button,summary{cursor:pointer}button{background:transparent;color:#29485e;border:1px solid #c4d2db;border-radius:6px;padding:7px 13px;font:inherit;font-size:15px}button:hover{background:#e6eef6}button[aria-pressed=true]{background:#153e62;color:white;border-color:#153e62}nav,.tools{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:18px 0 12px}.tools{margin:0;font-size:14px;gap:14px}.paper{border-radius:8px;background:white;border:1px solid #d7e1e8;overflow:hidden}.view{overflow:auto}.view img{display:block;width:100%;height:auto}.view.full img{min-width:1260px}figcaption{display:flex;justify-content:space-between;align-items:baseline;gap:14px;flex-wrap:wrap;border-top:1px solid #e4ebf0;padding:15px 22px;color:#344e62}.label{font-size:13px;font-weight:600;color:#245e92;letter-spacing:.04em}.sources{display:grid;grid-template-columns:repeat(3,1fr);gap:13px;margin:16px 0}article{display:flex;flex-direction:column;gap:10px;padding:20px;background:#fff;border-top:3px solid #305e83}h3{font-size:19px;margin:0;line-height:1.38}article p{font-size:15px}article small{display:block;color:#536a7b;margin-top:auto}article button{align-self:flex-start}details{margin:15px 0}summary{font-weight:600}details p{margin-top:10px}.table{overflow:auto}table{border-collapse:collapse;font-size:15px;font-variant-numeric:tabular-nums}td,th{text-align:right;white-space:nowrap;padding:5px 24px 5px 0;border-bottom:1px solid #d1dfe7}td:first-child,th:first-child{text-align:left}footer{line-height:1.8;border-top:1px solid #cbd7e1;margin-top:28px;font-size:14px}footer h2{font-size:20px;margin:20px 0 4px}#outside img{max-width:100%;max-height:650px;display:block;margin:auto}#outside{padding:22px}#outside p{margin-bottom:10px}[hidden]{display:none!important}
@media(max-width:800px){main{padding:0 15px 32px}.sources{grid-template-columns:1fr}header{padding:21px 0 17px}.view img{min-width:960px}figcaption{padding:12px}nav{gap:6px}button{font-size:14px;padding:6px 9px}}
@media print{body{background:white}nav,.sources button{display:none}figure{break-inside:avoid}}
</style>
<main><header><small>RESEARCH SYSTEM　 /　科研图例</small>
<h1>选一张能回答问题的图</h1>
<p>看模块怎样连接，沿架构图的箭头走。看收益是否稳定，先看差值区间，再拆到每个主题。</p></header>
<nav hidden id="views" aria-label="本地样图"></nav>
<section id="figures" aria-label="本地绘图">"""
for i,(name,tag,caption) in enumerate([
 ('n9w','总体与区间','先看虚线。只有低曝光损失差的整个区间都在零左侧。'),
 ('topics','逐主题对照','沿同一行比较。主题 5 的候选模型损失较低，换入资料后却是基线改善更多。'),
 ('../moe_head_flow/zh','MoE 架构','独立示例 · N10p。沿橙、蓝两条路径看局部和全局信息如何各占一半查询维度。')]):
    svg=(here/(name+'.svg')).read_bytes()
    url='data:image/svg+xml;base64,'+b64encode(svg).decode()
    body+=f'<figure class="paper" data-name="{tag}"><div class="view" tabindex="0"><img alt="{tag}" src="{url}"></div><figcaption><span>{caption}</span><div class="tools"><a href="{url}" download="{Path(name).stem}.svg">保存 SVG</a></div></figcaption></figure>'
body+='''</section><details><summary>N9w 的数值、比较口径和边界</summary><p>比较 h_stack_fg 与 hl_gg，单位为每个低频首见词元的负对数似然（nat）。各主题按 256 条训练样本固定低曝光，开发集按主题等权。第一行在低曝光条件上取平均。第二行先求同一模型换入资料后的损失减去换入前的损失，再算候选减基线。区间来自 2,000 次配对重采样，重抽种子和各固定主题内的文档。</p><div class="table"><table><tr><th>量</th><th>均值差</th><th>95% 区间</th><th>负值主题</th><th>负值种子</th></tr>'''
with (here/'n9w.csv').open() as f:
    for n,r in zip(['低曝光损失','换入后的损失变化'],csv.DictReader(f)):
        body+=f"""<tr><td>{n}</td><td>{float(r['delta']):+.5f}</td><td>[{float(r['lo']):+.5f}, {float(r['hi']):+.5f}]</td><td>{r['domains_lower']} / 9</td><td>{r['seeds_lower']} / 3</td></tr>"""
body+='''</table></div><p>来源为 N9w 的 wiki_n9/paired.csv 和 scores.csv，筛选 tail_first、nll、rare 与 transfer。区间跨零，现有结果无法确定哪种架构从相关资料中获益更多，也不能证明两者等效。主题相关性本身不能证明共享了同一种技能。</p></details>
<h2>对照公开 Skill 的原始样图</h2><p>以下是作者仓库里的示例。点“查看原图”才会访问 GitHub。图像请求不包含本地研究数据。三个候选均未安装。</p><div class="sources">'''
for skill,label,repo,path,guide,license_name in examples:
    url='https://github.com/'+repo
    raw='https://raw.githubusercontent.com/'+repo+'/main/'+path
    body+=f'<article><a class="label" href="{url}">{skill}</a><h3>{label}</h3><p>{guide}</p><small>{repo.split("/")[0]} · {license_name}</small><div class="tools"><button type="button" hidden data-src="{raw}" data-label="{skill} · {label}">查看原图</button><a href="{url}/blob/main/{path}">仓库图页</a></div></article>'
body+='''</div><div id="outside" class="paper" hidden><p role="status"></p><div></div></div>
<p>还可对照 <a href="https://github.com/plbbl/academic-diagram-skill#gallery">Academic Diagram 的 Janus 架构重绘</a>，看两条输入分支怎样进入同一自回归模型。原图与重绘图的归属见作者说明。</p>
<footer><h2>什么时候需要 Figma？</h2>
<p>只要精确的线条、排版和导出，用上面的 SVG 就可以。需要两个人一起移动模块、改标签或批注时，把 SVG 导入 Figma Design。重新核对中文字体、箭头和分组。数据变化时从脚本重新出图，避免手动拖动数据点。</p>
<p><a href="https://help.figma.com/hc/en-us/articles/15297425105303-Explore-design-files">设计画布</a>　<a href="https://help.figma.com/hc/en-us/articles/360040028034-Add-images-and-videos-to-designs">SVG 导入</a>　<a href="https://help.figma.com/hc/en-us/articles/360040028114-Export-static-designs-from-Figma">静态导出</a>　<a href="https://help.figma.com/hc/en-us/articles/1500004362321-Guide-to-FigJam">FigJam 白板</a></p></footer></main>
<script>
const views=document.querySelector('#views'),figs=Array.from(document.querySelectorAll('figure'));
for (const f of figs){
 const choice=document.createElement('button');choice.textContent=f.dataset.name;views.append(choice);
 choice.onclick=()=>{figs.forEach((g,k)=>{g.hidden=(g!==f);views.children[k].setAttribute('aria-pressed',String(g===f))})};
 const zoom=document.createElement('button');zoom.textContent='按原宽看';f.querySelector('.tools').prepend(zoom);
 zoom.onclick=()=>{const full=f.querySelector('.view').classList.toggle('full');zoom.textContent=full?'适合页面':'按原宽看'};
}
views.hidden=false;views.firstChild.click();
const out=document.querySelector('#outside');
for(const btn of document.querySelectorAll('[data-src]')){
 btn.hidden=false;
 btn.onclick=()=>{
  const img=new Image();img.referrerPolicy='no-referrer';img.alt=btn.dataset.label;
  const status=out.querySelector('p');status.textContent='正在载入 '+btn.dataset.label;
  out.lastElementChild.replaceChildren(img);out.hidden=false;
  img.onload=()=>{if(img.isConnected)status.textContent=img.alt};
  img.onerror=()=>{if(img.isConnected){status.textContent='未能载入公开样图，可点击对应的仓库图页。';img.remove()}};
  img.src=btn.dataset.src;out.scrollIntoView({block:'nearest'});
 };
}
</script></html>'''
(here/'index.html').write_text(body)
