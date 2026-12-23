import csv,sys
from pathlib import Path
l,d=map(Path,sys.argv[1:])
rows={r['comparison']:r for r in csv.DictReader(open(l/'recount.csv')) if r['case']=='base-6000'}
rows["centered"]=next(csv.DictReader(open(l/"centered_gaps.csv")))
s='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 910 469" font-family="Arial,sans-serif"><rect width="910" height="469" fill="white"/>'
def txt(x,y,v,size=18,w=500,c='#142c43',a='start'):
    return f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{w}" text-anchor="{a}">{v}</text>'
s+=txt(17,34,'What changes when L8 runs?',26,700)+txt(17,64,'V7 Base   /   Step 6,000   /   512 prompts   /   Same eight candidate labels',19)
x=lambda v: 553+v*17
for a in range(-12,13,4):
    c='#75859a' if not a else '#dfe7ed'
    s+=f'<path d="M{x(a)} 85v277" stroke="{c}" stroke-width="1.5"/>'+txt(x(a),385,a,17,500,'#43576b','middle')
for j,(k,n) in enumerate([('probe7->8','Linear probe, L7 to L8'),('E->A','Model, skip to full L8'),('E->D','Add attention to skip'),('D->A','Add MoE after attention'),('B->A','Refresh read with MoE'),('centered','Skip to full, centered scores')]):
    r=rows[k];m,lo,hi=map(float,[r['pp'],r['lo'],r['hi']]);y=108+45*j
    c='#00776a' if j==0 else '#3556a1'
    s+=txt(17,y+6,n,19,600)+f'<path d="M{x(lo)} {y}H{x(hi)} M{x(lo)} {y-6}v12 M{x(hi)} {y-6}v12" fill="none" stroke="{c}" stroke-width="3"/><circle cx="{x(m)}" cy="{y}" r="6" fill="{c}"/>'+txt(888,y+6,f'{m:+.2f}',20,700,c,'end')
s+=txt(458,417,'Change in accuracy (percentage points)',19,700,'#142c43','middle')+txt(17,450,'Post hoc comparison. Paired 95% bootstrap intervals over 16 cue groups. L9 retained.',17)+'</svg>'
(d/'paths.svg').write_text(s)
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>多算一轮，读得出就能答对吗？</title><style>body{max-width:910px;padding:15px;margin:auto;color:#142c43;font:17px/1.7 system-ui,sans-serif}h1{font-size:29px}div{overflow:auto}svg{width:100%;min-width:720px}b{color:#00675f}aside{background:#edf6f4;padding:15px}</style><h1>多算一轮，读得出就能答对吗？</h1>
<p><b>目的　</b>固定 KV，判断能否用隐藏状态的分类准确率，决定要不要保留 L8。</p>
<p><b>结论　</b>同样八个子类，外部分类器多读对 31 题，原模型多算 L8 却少答对 22 题。</p><div>FIG</div>
<p>第一行比较两层各自的外部分类器。第二行起只改模型内部计算，均保留 L9。第三、四行合起来对应第二行，第五行单独比较复用读出与重新读取。最后一行对每条路径分别用其他题估计答案词平均分并扣除，随后重算第二行。区间固定校正值。</p>
<p><b>待检验假设　</b>部分损失来自模型对答案词的偏好。在全新题目上把答案词换成同义标签。若偏差跟着概念走，单靠词偏好解释不通。</p>
<aside>1　从跳过 L8 到只执行其 Attention，346 → 367 题。恢复专家加工后降到 324 题。若保留专家但沿用 L7 的读出，只有 313 题。均为 512 题中的答对数。<br>2　恢复专家改对 2 题、改错 45 题，36 个新错误选了 space。它只应答对 64 次，却被选了 203 次。<br>3　同样的 6000 步，另外四个模型完整层相对跳层净变化为 0、+28、+37、+18。不能推广为删除专家或循环。<br>4　把每个候选词在其他 288 题上的平均分扣掉，跳层 411、只用注意力 435、完整 424、复用旧读出再加工 424。该诊断沿用读出器的分折，依赖类别均衡，不能将结果当作原生准确率。</aside>
<p>事后复算，五模型共用一批题。外部分类器受过有标签训练，原模型直接给候选词打分。固定提示只问主题，并未要求细类。原测二选一限制在同一大类内，420 → 424。此处改为在八个子类间竞争。数据见 1221_semantic 目录的 recount.csv、word_counts.csv、paired_scores.csv、centering.csv。</p></html>"""
(d/'paths.html').write_text(html.replace('FIG',s))
