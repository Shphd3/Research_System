"""Build a self-contained talk and a printable view. Run plots.py first."""
from pathlib import Path
from html import escape
import re
base=Path(__file__).resolve().parent
md=(base/'brief.md').read_text()
timing=[t.replace('**','') for t in md.split('## 一分钟口述')[1].split('## 导师')[0].strip().split('\n\n')]
talk=''.join('<p><b>'+s.split('　')[0]+'</b>　'+s.split('　')[1]+'</p>' for s in timing)
slides=[
('01','从理想分发到模型自己找证据','常规题里的两个判断，可以组合用于低频题',
 '每家店、每件商品都常被问到。少见的组合只问了 256 次，常规组合各问 5,376 次。',
 '01-combine','保持取货表和题面不变。只在内部把“甲店的戒指”改为“乙店的灯”。',
 '同一目标下，双改有 11,763 / 12,288 问命中。这个比例衡量干预效果。'),
('02','这些判断在哪一轮影响答案？','早期读到的店名有用，后续再读仍能改选',
 '只控制提问中店名这个词给出的 K 和 V。遮住时，其他位置已有的信息仍在。',
 '02-retain','第二轮改为新店，后两轮都遮住，有 32 题从旧码改成新码，反向 0 题。',
 '后两轮给回旧店名，这 32 题全部改回旧码。模型仍能根据后来读到的条件修正答案。'),
('03','备查　·　回应 Q、K 与 V 的容量问题','同样保留 1,024 个方向，压缩 V 更伤预测',
 '固定第四轮，分别截断 Q、K、V。虚线是允许的平均增损。越靠右，下一词预测受损越大。',
 '03-rank','容许增损 0.010 nat / 词元时，第四轮 K 的最低过线秩为 1,024，V 为 1,536。',
 '这个比较支持单独评估内容传递的容量。梯度噪声和学习率仍需训练实验检验。')]
pages=[]
for n,top,title,cap,key,main,foot in slides:
    svg=(base/(key+'.svg')).read_text()
    pages.append(f'<article id="p{n}"><div class="top"><span>{top}</span><b>{n} / 03</b></div><h1>{title}</h1><p class="cap">{cap}</p><div class="fig">{svg}</div><div class="bottom"><strong>{main}</strong><p>{foot}</p></div></article>')
def numbered_rows(section):
    return ''.join('<p>'+re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',s)+'</p>' for s in section.strip().split('\n') if s.strip() and not s.startswith('['))
rest=numbered_rows(md.split('## 假设\n')[1].split('## 一分钟口述')[0].replace('## 分析','**分析**'))
doc="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>从理想分发到模型自己找证据</title><style>
*{box-sizing:border-box}body{background:#edf2f5;color:#142d42;margin:0;font:17px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums}
nav{display:flex;gap:8px;align-items:center;justify-content:center;flex-wrap:wrap;margin:12px auto;padding:0 10px}
button{color:#174364;background:white;border:1px solid #b0c0ca;border-radius:5px;font:inherit;font-size:15px;padding:6px 14px;cursor:pointer}
button[aria-pressed=true],button:hover{background:#105789;color:white}
main{width:min(1184px,100%,calc((100vh - 74px)*1.77777778));margin:auto;container-type:inline-size}
article{background:white;margin:0 auto 24px;width:100%;aspect-ratio:16/9;position:relative;padding:2.25cqw 4.4cqw;break-after:page}
article:last-child{break-after:auto} .top{display:flex;justify-content:space-between;font-size:1.53cqw;color:#105789;font-weight:600;border-bottom:1px solid #c4d6df;padding-bottom:.65cqw}
h1{font-size:3cqw;margin:.8cqw 0 .15cqw;line-height:1.3;letter-spacing:.02em}
.cap{font-size:1.77cqw;margin:0;color:#435f72}.fig{margin:1cqw auto 0}.fig svg{width:100%;height:auto;display:block}
.bottom{position:absolute;bottom:2.12cqw;left:4.4cqw;right:4.4cqw;line-height:1.5;padding-left:1.25cqw;border-left:.36cqw solid #105789}
.bottom strong{color:#105789;font-size:1.84cqw}.bottom p{margin:0;color:#324d62;font-size:1.6cqw}
aside{margin:16px auto 36px;background:white;max-width:840px;padding:22px 28px}h2{font-size:24px;margin:6px 0 12px}h3{font-size:19px}summary{cursor:pointer;color:#105789}aside b{color:#105789}aside p{margin:10px 0}
@media(max-width:760px){main{width:100%}main article{aspect-ratio:auto;padding:18px 14px}article .top{font-size:14px}article h1{font-size:23px;margin:10px 0}article .cap,article .bottom p{font-size:15px}article .bottom strong{font-size:16px}article .bottom{position:static;margin-top:12px;border-left:3px solid #105789;padding-left:10px}article .fig{overflow:auto;margin-top:16px;padding-bottom:8px}article .fig svg{min-width:800px}aside{padding:16px}button{font-size:13px;padding:6px 8px}nav{gap:6px}}
@page{size:1280px 720px;margin:0}
@media print{nav,aside{display:none!important}main{width:1280px!important;margin:0}article,article[hidden]{display:block!important;width:1280px;height:720px;margin:0;break-inside:avoid}html,body{width:1280px;background:white;print-color-adjust:exact;-webkit-print-color-adjust:exact}}
</style></head><body><nav hidden id="controls"><button>1　组合</button><button>2　跨轮</button><button>3　容量备查</button><button>全部</button><button>讲者提示</button></nav>
<main>@@PAGES@@</main><aside id="notes"><h2>一分钟讲稿</h2>@@TALK@@
<h3>只有两页的时间</h3><p>第一页只指蓝格，第二页只指前三行。最后一句留给导师讨论。若老师追问为什么看 V，再打开第三页。</p>
<details><summary>上次的要求、会前对接与本次实验</summary>
<p><b>12 月 14 日 17:49–19:11</b>　星宇提出理想分发的局限。尚老师举例说明少见关系可以由基础判断组成。23:34 又谈到用粗条件找细信息。页 1 问能否组合，页 2 问能否影响下轮选择。</p>
<p><b>12 月 15 日 13:02–16:53</b>　睿钧学长提出，先改公共条件看模型是否改变，再看 Loop 各阶段。两人确认沿这两条线做性质分析。专家路由仍待检验。</p>
<p><b>12 月 14 日 15:39–17:21</b>　尚老师猜测 V 需要保留细小的信息。学长次日 10:34 问为什么看 V。页 3 先检验去掉小奇异方向时损失增加多少。</p></details>
<details><summary>假设、分析和下一步</summary>@@METHOD@@</details>
<details><summary>导师可能追问</summary><p><b>有证据说明模型真的改选了吗？</b> 在另一批 256 问中，第一轮后只改提问的店名，208 问在第二轮把新店同物品的码排在四码首位，最终也答出新码。等幅随机 0/1,024 次。排序依据是末词对四个码位置的平均注意力，不能证明唯一通路。</p>
<p><b>会不会晚改就无效？</b> 冻结的 Ouro 跑满四轮，第一轮后和第三轮后同时改店名及商品，分别有 252/256、235/256 问命中。只改末词两次都是 0。编辑位置影响结论。</p>
<p><b>模型已经能分发专家了吗？</b> 尚未验证。手动改变条件能让答案改变，只说明模型能利用这条信息。先检验它自己能否在同样的预算下选对记录，再看能否转为训练时的路由信号。</p>
<p><b>为什么不直接给 V 更小的步长？</b> 沿奇异方向删减权重只测了删减代价。步长还取决于梯度均值、批间波动与曲率。</p></details>
<p><small>测量来自 E13 Rec、Ouro 条件干预 r2、r5b、r6 和 Ouro 秩扫描。主图是合成任务与自然文本的分开检验。题面、模型和统计口径见配套讲义。</small></p></aside>
<script>
const pane=document.getElementById('controls'),notes=document.getElementById('notes'),btn=[...pane.querySelectorAll('button')],slides=[...document.querySelectorAll('article')];let focus=0;
function show(i){focus=i;slides.forEach((a,k)=>a.hidden=i!==3&&i!==k);btn.slice(0,4).forEach((b,k)=>b.setAttribute('aria-pressed',String(k===i)));scrollTo(0,0)}
function note(open){notes.hidden=!open;btn[4].setAttribute('aria-pressed',String(open));if(open)notes.scrollIntoView({block:'start'})}
btn.slice(0,4).forEach((b,k)=>b.onclick=()=>{note(false);show(k)});btn[4].onclick=()=>note(notes.hidden);
document.addEventListener('keydown',e=>{if(['ArrowRight','ArrowLeft'].includes(e.key)){e.preventDefault();note(false);show(Math.max(0,Math.min(2,focus+(e.key==='ArrowRight'?1:-1))))}if(e.key==='Escape'){note(false);show(0)}});
pane.hidden=false;show(0);note(location.hash==='#notes');
</script></body></html>"""
(base/'index.html').write_text(doc.replace('@@PAGES@@',''.join(pages)).replace('@@TALK@@',talk).replace('@@METHOD@@',rest))
