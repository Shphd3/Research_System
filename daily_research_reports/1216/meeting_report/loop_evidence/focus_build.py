"""Produce a self-contained reading page and a one-page print layout."""
import markdown,html,json,re
from pathlib import Path
root=Path(__file__).resolve().parent
content=(root/'focus.md').read_text()
short,other=content.split('\n---\n')
speech,extras=other.split('## 导师追问时看这里')
speech=speech.split('## 一分钟口述')[-1]
extra=extras.split('[一页主稿]')[0]
case=json.loads((root/'focus_case.json').read_text())
assert case['1'][4]['loc']==0 and case['1'][4]['word']=='white' and case['3'][4]['loc']==3 and case['3'][4]['word']=='pink'
def htmltext(t):return markdown.markdown(t)
body=htmltext(short)
body=re.sub(r'<p><img [^>]*?src="(.*?)"[^>]*?/></p>',lambda m:'<figure>'+(root/m[1]).with_suffix('.svg').read_text()+'</figure>',body)
assert body.count('<svg ')==2
body=body.replace('<p><strong>1．','<p class="claim"><strong>1．').replace('<p><strong>2．','<p class="claim"><strong>2．').replace('</figure>\n<p>','</figure>\n<p class="read">')
body=body.replace('<p><strong>范围','<p class="end"><strong>范围')
body=body.replace('<h2>结论</h2>','<h2>结论</h2><span class="aside">看图时先确定每行要找哪个取货码。蓝色表示定向改动，灰色表示同样幅度的随机改动。窄屏可左右滑图。</span>')
body=body.replace('<p><strong>H1','<p class="hyp"><strong>H1').replace('<p><strong>H2','<p class="hyp"><strong>H2')
body=body.replace('<p>若两项','<p class="reject">若两项').replace('<p>若定向','<p class="reject">若定向')
style="""
*{box-sizing:border-box}html{scroll-padding:16px}body{margin:0;color:#152f46;background:white;font:17px/1.77 "Noto Sans CJK SC","PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:954px;padding:27px 24px 76px;margin:auto}header,nav,.controls{display:flex;align-items:center;gap:8px 16px;flex-wrap:wrap}
header{justify-content:space-between;color:#155788;letter-spacing:.6px;font-size:14px}nav{font-size:15px;border-bottom:1px solid #d7e2eb;padding-bottom:12px}a{color:#18598b;text-underline-offset:3px}h1,h2,figure,p,ol,ul{margin:0}h1{font-size:clamp(24px,3.4vw,32px);line-height:1.42;margin:14px 0}h2{font-size:22px;color:#175785;line-height:1.5;margin:24px 0 6px}b,strong{color:#143f63}p+p,li+li{margin-top:.6em}
.claim{border-top:1px solid #dce5ee;padding-top:14px;margin:16px 0 6px;font-size:18px}.read,.aside,.hint,.reject{font-size:15px;line-height:1.68;color:#475f71}.hyp{margin-top:12px}.reject{margin-top:2px}figure{overflow-x:auto}svg{width:100%;height:auto;display:block;min-width:760px}.end{font-size:15px;line-height:1.65;margin-top:16px;background:#edf4f9;padding:10px 15px;border-left:3px solid #16578d}ol,ul{padding-left:1.5em}
details{padding:10px 0;border-top:1px solid #d7e2eb;margin-top:12px}summary{font-weight:bold;cursor:pointer;color:#135887;padding:4px 0 10px}
button{font:inherit;font-size:15px;cursor:pointer;color:#145890;border:1px solid #b1c8d9;background:white;padding:7px 12px;border-radius:6px}button[aria-pressed=true]{background:#15578b;color:white}button:focus-visible{outline:3px solid #b6581e}
table{width:100%;border-collapse:collapse;text-align:left;margin:12px 0}th,td{padding:7px;border-bottom:1px solid #cadce7}th{font-size:15px}td.active{background:#dbeefc;color:#124970;font-weight:700}td.goal{outline:2px solid #ad511b;outline-offset:-2px}#res{padding:12px 14px;background:#e8f4fb;color:#154b75;margin:10px 0}aside{border-top:1px solid #b9cfdf;margin-top:27px}.controls{margin:8px 0}.controls[hidden]{display:none}
@media(max-width:600px){main{padding:15px}body{font-size:16px}.claim{font-size:17px}h2{font-size:20px}button,th,td{font-size:14px}.controls{gap:5px}}
@page{size:A4;margin:10mm 12mm}
@media print{
 *{-webkit-print-color-adjust:exact;print-color-adjust:exact}
 main{max-width:none;padding:0}nav,aside,.aside,button,.onlyscreen{display:none!important}body{font-size:12.4px;line-height:1.43}header{font-size:10.4px;line-height:1.4}h1{font-size:20px;line-height:1.32;margin:5px 0}h2{font-size:15px;margin:7px 0 3px;line-height:1.25}.claim{font-size:13.2px;line-height:1.48;padding:3px 0 0;margin:5px 0 1px}figure{overflow:visible}svg{min-width:0;width:95%;margin:0 auto}
 .read,.reject,.end{font-size:11.3px;line-height:1.43}.read{margin-bottom:6px}.hyp{margin-top:4px}.reject{margin-top:0}li+li{margin-top:2px}.end{padding:5px 8px;margin-top:7px}
}
"""
example="""
<section id="case" class="onlyscreen">
<h2>同一道题，试着只改一项判断</h2>
<p>问题一直是“甲店的戒指用哪个取货码？”下表是一次测试里实际给出的四条记录。橙框是干预希望模型找到的记录，蓝底是下一轮四条记录中匹配分最高的一条。</p>
<div class="controls" hidden><button data-k="base" aria-pressed="true">原题 / 重置</button><button data-k="early">只换店</button><button data-k="item">只换商品</button><button data-k="both">两项都换</button><button data-k="late">第三轮后才换店</button><button data-k="whole">第三轮后换完整状态</button></div>
<table><tr><th>门店</th><th>戒指</th><th>灯</th></tr><tr><td>甲店（Elm）</td><td id="cell3" class="active goal">pink</td><td id="cell1">red</td></tr><tr><td>乙店（Birch）</td><td id="cell0">white</td><td id="cell2">blue</td></tr></table>
<p id="res" aria-live="polite">原题答 pink。首轮末只换店答 white，只换商品答 red，两项都换答 blue。第三轮末才换店仍答 pink。</p>
<p class="hint">合成世界 82201，留出表 22。South 是甲店的别名。除标明第三轮的对照外，改动都在首轮末进行。记录和提问原文始终不变。</p>
<details><summary>看英文原题和直接提问次数</summary><p>__ORIGINAL__</p><p>这家店被问过 65,536 次，戒指被问过 32,768 次，两者一起只问了 256 次。每张表重新分配四个取货码。单记住“戒指对应 pink”无法答对下一张表。</p></details>
</section>
"""
example=example.replace('__ORIGINAL__',html.escape(case['input'].split(' ',1)[1]))
body=body.replace('<h2>结论</h2>',example+'<h2>结论</h2>')
casehtml="""
<aside>
<details id="speech"><summary>一分钟口述</summary>__SPEECH__</details>
<details id="answer"><summary>关于定义、V5 与长尾收益的答疑</summary>__EXTRA__</details>
<details><summary>数据和复算方法</summary><p>问题 08.03、08.05。E13 单头四轮，Rec 模型第 8192 步。82201 到 82212 各 64 张表，每张 16 问。每项定向干预 12,288 问。每问 16 次等幅随机，共 196,608 次。按世界等权。同一道题的不同干预共用原题。</p>
<p>图 1 按各自配对题的新码计分。图 2 只看换门店。四个码中匹配分最高的记录与最终 71 词首选分开计数。交集逐题核对。E13 的 pred1、winner1、pred3、winner3、indices、gold 和原预测 rare_8192 的 target 来自 e13_shared_confirm_r01 及对应模型。原题索引 352。各世界的曝光次数来自训练文件 train.npz。E15 的常规与低频双对率另见 scope_read.csv 的第 8192 步。</p></details>
</aside>
<script>
const ops=__DATA__;
const mode={base:'1_branch_original',early:'1_branch_delta',item:'1_item_delta',both:'1_joint_delta',late:'3_branch_delta',whole:'3_branch_direct'};
const controls=document.querySelector('.controls');controls.hidden=false;
const info=['乙店的戒指','甲店的灯','乙店的灯','甲店的戒指'];
function set(key){
  let name=mode[key],v=ops[name],goal=key==='base'?3:v.goal;
  document.querySelectorAll('td[id]').forEach(x=>x.classList.remove('active','goal'));
  document.querySelector('#cell'+goal).classList.add('goal');
  document.querySelector('#cell'+v.loc).classList.add('active');
  controls.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',String(x.dataset.k===key)));
  document.getElementById('res').textContent='目标是'+info[goal]+'。'+(name[0]==='1'?'第二轮':'第四轮')+'排第一的是'+info[v.loc]+'，最终答 '+v.word+'。'+({base:'可以先试试只换店。',early:'仍然查戒指。',item:'仍然查甲店。',both:'两项判断一同改变，答案移到对角格。',late:'同样的做法放到第三轮末，这一题没有换答。',whole:'替换完整提问状态后，模型又能换答。'})[key];
}
controls.querySelectorAll('button').forEach(x=>x.onclick=()=>set(x.dataset.k));
function openLink(){let h=document.getElementById(location.hash.slice(1));if(h?.tagName==='DETAILS'){h.open=true;h.scrollIntoView()}}
set('base');openLink();addEventListener('hashchange',openLink);
</script>"""
casehtml=casehtml.replace('__SPEECH__',htmltext(speech)).replace('__EXTRA__',htmltext(extra)).replace('__DATA__',json.dumps(case['ops']))
head='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>公共判断如何用于少见组合</title><style>'''+style+'''</style><body><main><header><span>长尾表征研究　/　公共判断、低频组合与循环计算</span><span>四轮合成查表任务　·　E13 补充分析</span></header><nav><a href="#case">切换例题</a><a href="#speech">一分钟口述</a><a href="#answer">定义与答疑</a><button onclick="window.print()">打印一页主稿</button></nav>'''
(root/'focus.html').write_text(head+body+casehtml+'</main></body></html>')
