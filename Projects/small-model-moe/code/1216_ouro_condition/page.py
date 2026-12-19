"""Self-contained presentation. Trace the example directly to a measured row."""
from pathlib import Path
import sys,os,markdown,json,csv
from tables import ROOT,TOK,np
D=Path(sys.argv[1])
raw=(D/'brief.md').read_text()
source=ROOT/'r2/main'
a=np.load(source/'input.npz')
q=1
batch=np.load(source/'b000.npz')
arms=json.loads((source/'done.json').read_text())['arms']
actions=['base','shop','item','both','end']
ans=[TOK.decode([int(batch['24_top'][q,arms.index(b)])]).strip() for b in actions]
assert ans==['yellow','green','gold','brown','yellow']
assert 'At Lake, the code for the cup is' in TOK.decode(a['x'][q].tolist())
assert [TOK.decode([int(x)]).strip() for x in a['code'][q]]==['gold','yellow','brown','green']
def svg(name):
    return '<div class="scroll">'+(D/name).read_text().replace('width="1040" height="632"','width="1040"')+'</div>'
text=markdown.markdown(raw.split('[第一图数据]')[0])
import re
text=re.sub(r'<p><img [^>]*src="([^"]+)"[^>]*></p>',lambda m:svg(m[1]),text)
content='''<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>公共条件的组合与跨轮读取</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f7fa;font:17px/1.72 system-ui,"Noto Sans CJK SC",sans-serif;color:#162f47}main{max-width:1120px;padding:34px;margin:auto;background:white}h1{font-size:30px;line-height:1.35}h2{margin:26px 0 8px;font-size:23px}p{margin:8px 0 14px}strong{color:#103e65}ol{padding-left:1.45em}li{margin:9px 0}.scroll{overflow-x:auto;border:1px solid #dbe3ea;border-radius:9px;margin:14px 0}svg{display:block;width:100%;min-width:800px;height:auto}small,.k{color:#49677c;font-size:14px}section{margin:25px 0;padding:20px;background:#eff5f9;border-radius:10px}section h2{margin-top:0}.box{display:flex;flex-wrap:wrap;gap:12px}button{font:inherit;color:#17486a;border:1px solid #94b4cd;padding:5px 13px;background:white;border-radius:6px;cursor:pointer}button[aria-pressed=true]{background:#163d61;color:white}table{background:white;margin:14px 0;width:100%;border-collapse:collapse}th,td{border:1px solid #d1dde8;padding:8px;text-align:center}.active{background:#fde4bc;color:#623507;font-weight:700}#response{font-weight:700;color:#005e58}details{margin:14px 0}summary{cursor:pointer;font-weight:bold}header{letter-spacing:1px;color:#10665f;font-size:14px}a{color:#125080}
@media(max-width:780px){main{padding:13px}section{padding:14px}h1{font-size:25px}body{font-size:16px}.scroll{border-radius:4px}}@media print{main{max-width:none;padding:0}.scroll,section,li{break-inside:avoid}h2,strong{break-after:avoid}svg{min-width:0}button{display:none}}
</style><main><header>OURO-1.4B　 /　四轮共享参数　 /　冻结模型实验</header>'''+text
content+='''<section><h2>看一道实际测过的题</h2>
<p>无历史请求的独立位置测试表 01，第 2 问。原文始终是 <b>At Lake, the code for the cup is</b>。只改变第一轮结束后的状态。</p>
<div class="box">''' + ''.join(f'<button aria-pressed="{str(j==0).lower()}" onclick="show({j})">{lab}</button>' for j,lab in enumerate(['原题','换店','换商品','两项都换','两项只加在末词'])) +'''
</div><table><tr><th>门店</th><th>杯子 cup</th><th>书 book</th></tr><tr><th>Lake</th><td class="active">yellow</td><td>gold</td></tr><tr><th>Hill</th><td>green</td><td>brown</td></tr></table>
<p id="response" aria-live="polite">原问题指向 Lake 的杯子。模型回答 yellow。</p>
<small>高亮格是干预希望查到的目标。每个答案都来自保存的全词表首选。此例只说明操作。它是无历史面板中的一道成功题。</small>
</section><h2>备答　店名怎样影响最后一轮？</h2>'''+svg('03-values.svg')+'''
<p>恢复旧 V 时，补全问法下新码命中从 126/128 降到 3/128。只恢复旧 K 时仍有 126/128。换成直接提问，只给第四轮新 V 时从 120/128 降到 101/128。这个干预只涉及提问中的一个词，不能推出整套注意力可以去掉 K。</p>
<details open><summary>口径与敏感性</summary><ul>
<li>不加请求史的 64 张表上，第一轮后改两词位答对 252/256，只改末词 0/256。第三轮后分别为 235/256 和 0/256。单独移动末词失败，不能推出条件消失。</li>
<li>第一轮后把 32 张表的四个码轮换，128 问中 124 问在原表和新表都能报出两次各自的目标码。</li>
<li>在 1 次与 21 次的请求史中，第一轮末双改相差 −0.8 个百分点，配对区间 [−3.9, 1.6]。第三轮末双改分别 96/128 和 107/128，相差 −8.6 个百分点，区间 [−12.5, −4.7]。这是一组模板内的补充比较。</li>
<li>与 E13 同类的换店联合指标，在无历史 256 问中，第一轮后改店名词位有 208 问既在第二轮选中新码又在最后答对。等幅随机为 0。把路径限制为只在第二轮传递，是另一个实验，分母为 128。</li>
<li>一份模型、一组词表、控制生成的英语查询。区间按表重抽，未计入模型、来源表和模板变异。干预词位已知，不能排除模型利用重复词形完成匹配。后续可用别名和不同语序分离词形匹配与语义复用。</li>
</ul></details>
<small>数据源　1216_ouro_condition / r1、r2、r3、r4x。Ouro-1.4B 574fa66。脚本关闭时仍可读两条主结论和静态图。窄屏可横向滑动图表。</small>
</main><script>
const words='''+json.dumps(ans)+''';
const target=['Lake 的杯子','Hill 的杯子','Lake 的书','Hill 的书','Hill 的书'];
function show(i){
document.querySelectorAll('td').forEach((e,k)=>e.classList.toggle('active',k===[0,2,1,3,3][i]));
document.querySelectorAll('button').forEach((e,k)=>e.setAttribute('aria-pressed',String(i===k)));
document.getElementById('response').textContent='目标为 '+target[i]+'。模型回答 '+words[i]+(i===4?'，仍是原来的码。':'。');
}
</script></html>'''
(D/'index.html').write_text(content)
