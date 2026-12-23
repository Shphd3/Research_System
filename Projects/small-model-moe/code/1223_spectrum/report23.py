from fig23 import *
import markdown,json,re
F=L.parents[1]/'experiments/10_loop_mechanisms/E23_spectrum'
def convert(s):
    return markdown.markdown(s,extensions=['tables']).replace('<table>','<div class="table"><table>').replace('</table>','</table></div>')
s=(F/'summary.md').read_text().split('[详细结果]')[0]
d=(F/'detailed.md').read_text().split('## ')[1:]
panels={}
for step in (6000,3000):
    for h in (None,0,1,2,3):
        panels[str(step)+'_'+str(h)]=matrix(step,h,False)
def figure(i,alt):
    png=sorted(R.glob('0*.png'))[i]
    data='data:image/png;base64,'+base64.b64encode(png.read_bytes()).decode()
    return f'<figure><img id="plot{i}" width="1220" alt="{alt}" src="{data}"><figcaption>{alt}</figcaption></figure>'
body="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>E23 · 同一组 K 方向，后续 Loop 用来做什么？</title>
<style>body{margin:auto;background:#f1f5f7;color:#162f44;font:17px/1.8 system-ui,sans-serif}main{max-width:1070px;margin:0 auto;padding:24px}section{background:white;border:1px solid #dfebef;border-radius:14px;padding:22px 32px;margin:20px 0}h1,h2{line-height:1.4;letter-spacing:-.02em}h1{font-size:clamp(26px,4vw,37px);margin-top:.25em}h2{font-size:23px}header,figcaption{color:#346678;font-size:15px}header{font-weight:700}figure{margin:22px 0}figure img{height:auto;max-width:100%}summary{cursor:pointer}strong{color:#006861}section:first-of-type>p:first-of-type{background:#eef9f6;border-left:4px solid #167c71;padding:15px 19px;font-size:18px}li{margin-bottom:12px}.table{overflow:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;font-size:15px}th,td{padding:8px 10px;border-bottom:1px solid #dae5e7;font-variant-numeric:tabular-nums}th{background:#eff6fa;text-align:left}select{padding:4px 8px;color:inherit;border:1px solid #abc1cb;border-radius:6px;font-size:16px}a{color:#165c72}nav{display:flex;gap:16px;flex-wrap:wrap;font-size:15px}details{font-size:15px}footer{color:#4f6875;font-size:14px}@media(max-width:660px){body{font-size:16px}main{padding:9px}section{padding:12px}ol,ul{padding-left:21px}}@media print{body{background:#fff;font-size:12pt}main{padding:0}section{border:none;padding:0}figure,table{break-inside:avoid}nav{display:none}}</style></head><body><main><header>2026.12.23　/　E23　·　V7-FULL　·　冻结模型</header>
<nav><a href="#a1">完整谱</a><a href="#a2">逐词系数</a><a href="#a3">预测干预</a><a href="#a4">词元重现</a><a href="#a5">语料与核验</a></nav><section>"""+convert(s)+'</section>'
alt=['横轴是后一次写入的方向排名，纵轴是前一次。颜色越亮，表示两个方向越接近。虚线划出前 32 名。可切换检查点和各个头。','横轴大于 1 表示方差增大。纵轴大于 1 才符合“旧信号沿同一方向放大”的预测。两个面板使用相同的拟合分组。','点落在零右侧才支持新进入前列的方向相对更重要。左图受到任务能力限制。右图末段在两个时点均为负。','同一批目标和相同注意力移动量。左边是上文出现过的词元，右边是首次出现。注意观察持续靠前和持续靠后两组。']
for i,block in enumerate(d):
    body+=f'<section id="a{i+1}">'+convert('## '+block)
    if i==0:body+='<label>训练步数 <select id="step"><option>6000</option><option>3000</option></select></label>　<label>KV 头 <select id="head"><option value="None">四头均值</option><option>0</option><option>1</option><option>2</option><option>3</option></select></label>'
    if i<4:body+=figure(i,alt[i])
    body+='</section>'
body+='<footer>复核入口　Research_System / research / small-model-moe / main / explore / 1223_spectrum / log.md<br>本页图表与数据已内嵌。三组主要检验及单列的事后分析均基于同一训练。</footer></main><script>const panels='+json.dumps(panels)+';const st=document.getElementById("step"),hh=document.getElementById("head");st.onchange=hh.onchange=()=>{document.getElementById("plot0").src="data:image/png;base64,"+panels[st.value+"_"+hh.value]};</script></body></html>'
(R/'index.html').write_text(body)
