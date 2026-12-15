"""Make one common-scale signed comparison from the verified paired tables."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

base=Path(sys.argv[1])
parts=pd.read_csv(base/'decomposition.csv')
whole=pd.read_csv(base/'one_step.csv').set_index('block')
starts=pd.read_csv(base/'start.csv')
count=len(starts)
qualified=int(starts.qualifies.sum())
defs=['F','E','S','T','RND']
labels=['F  频率','E  能量','S  奇异值','T  迁移','随机']
keys='qkvo'
def select(k,d,p):
    return parts[(parts.block==k)&(parts.definition==d)&(parts.part==p)].iloc[0]


def fmt(v,n=3):
    if abs(v)<.5*10**(-n):
        return '0'
    return ('+' if v>0 else '−')+('%.*f'%(n,abs(v)))


def chart():
    out=[]
    def rect(x,y,w,h,c):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="2"/>')
    def text(x,y,t,size=17,weight=400,color='#183248',anchor='start'):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{t}</text>')
    top=125
    height=top+4*166+53
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 {height}" width="820" height="{height}" role="img" aria-labelledby="title desc" font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif"><title id="title">同职业的常规更新，哪部分更伤害例外？</title><desc id="desc">每行按同一候选公共定义分解。条向右表示额外伤害为正，向左表示相对帮助。值为同职业减匹配其他职业，整块归一化后的损失一阶估计。</desc>')
    rect(0,0,820,height,'white')
    text(15,31,'强化其他镇的同一职业时，哪部分更新会干扰例外？',23,700)
    text(16,61,f'混训 {steps} 步  ·  {count} 个世界各 42 项例外  ·  同职业减换职业  ·  一阶差（单位 0.001 nat）',16)
    text(16,91,'负值向左，相对帮助',16,500,'#145f8a')
    text(226,91,'正值向右，额外伤害',16,500,'#99430b')
    text(805,91,'每行 H + X + Z 等于整块',16,400,'#4a6073','end')
    text(18,118,'投影',16,600)
    text(96,118,'定义',16,600)
    for x,t in zip([278,480,680],['H  公共输出','X  公共输入到其余输出','Z  其余到其余']):
        text(x,118,t,16,600,anchor='middle')
    bound=max([float(np.max(np.abs(parts.extra))),1e-18]+[float(pd.read_csv(p).extra.abs().max()) for p in (base.parent/'early/decomposition.csv',base.parent/'long/decomposition.csv') if p.exists()])
    for j,k in enumerate(keys):
        y=top+j*166
        rect(12,y,796,159,('#f2f6f9' if j%2==0 else '#fbfaf6'))
        text(48,y+60,k.upper(),26,700,anchor='middle')
        text(48,y+89,fmt(whole.loc[k,'extra']*1000),15,500,anchor='middle')
        for i,d in enumerate(defs):
            yy=y+i*31+22
            text(91,yy,labels[i],16,500 if i!=4 else 400)
            for h,p in enumerate('HXZ'):
                row=select(k,d,p)
                val=row.extra
                xx=185+h*202
                center=xx+54
                dx=49*val/bound
                rect(center-0.6,yy-17,1.2,23,'#97a7b5')
                rect(center+min(0,dx),yy-13,abs(dx),14,'#af5518' if val>=0 else '#1d6897')
                text(xx+174,yy,fmt(val*1000),16,600 if row.nominated else 400,anchor='end')
    text(15,height-29,'每次把整块更新长度固定为 0.001。H、X、Z 沿用同一除数。左栏为整块估计。',15)
    text(15,height-7,'每个世界先对规则等权，再对世界等权。数字四舍五入。局部梯度不能代替分块训练结果。',15)
    out.append('</svg>')
    return ''.join(out)


def table(header,rows):
    return ('<div class="scroll"><table><thead><tr>'+''.join('<th>'+c+'</th>' for c in header)+
            '</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+c+'</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div>')


steps=2560 if base.name=='long' else 640
svg=chart()
(base/'hxz.svg').write_text(svg)
status='确认' if count==8 else '开发'
description=f'{steps*64:,} 句，其中 {steps*64//40:,} 句是例外'

body=f'''<header><small>单头 Attention  ·  E02  ·  2026.12.15</small>
<h1>学了木工领锤子，会忘记 Ivy 镇的木工领指南针吗？</h1>
<p>模型先读 16,384 句常规文本，再混训 {description}。每个世界都从同一个混训终点开始分叉。{count} 个{status}世界中 {qualified} 个达到常规 95%、例外 70% 的起点要求。</p>
<p>先看同一题的变化。固定常规来源镇和句数。一次学习其他镇的木工，一次把职业换掉。两次都只改一块矩阵，改动长度为 0.001。正差表示同职业更新更伤害原例外。</p></header>'''
body+=table(['投影','实测同职业','实测换职业','实测差','一阶差','同职业更伤的规则'],[
    [k.upper(),*[fmt(whole.loc[k,c]*1000) for c in ['measured_same','measured_other','measured_extra','extra']],
     f"{int(whole.loc[k,'n_more_harm'])}/{int(whole.loc[k,'n_rules'])}"] for k in keys])
body+='<p><small>损失变化以千分之一 nat 计。每条规则先平均三种措辞，换职业取八次匹配平均。独立单位是规则世界。</small></p>'
body+='''<section><h2>把同一笔梯度分成三部分</h2>
<p>F 按响应频率选，E 按能量选，S 按奇异值选，T 按三批常规梯度的一致性选。每种选八对方向。每行只换定义。对照为随机八对。看一行中哪部分最强，再和该投影最后一行比较。</p>
<figure><div class="scroll">'''+svg+'''</div><figcaption>橙色越长，额外伤害越大。蓝色抵消其他部分。粗体数字达到单定义的提名条件，仍需真正改变更新归属来验证。没有把不同方向定义当成独立模型。</figcaption></figure></section>'''
body+='<section><h2>检查梯度大小、冲突和波动</h2><p>点击投影名称，比较同一块在五种定义中的表现。来源和目标占比分别用各自的梯度平方和作分母。波动是 128 个普通批次的未归一化损伤系数标准差，先算每题，再平均。标准差不能直接相加。</p>'
body+='<div id="nav" hidden>'+''.join(f'<button data-key="{k}">{k.upper()}</button> ' for k in keys)+'</div>'
for k in keys:
    rows=[]
    for d,label in zip(defs,labels):
        for p in 'HXZ':
            r=select(k,d,p)
            rows.append([label,p,f'{100*r.source_share:.1f}%',f'{100*r.target_share:.1f}%',fmt(r.extra*1000),
                         str(r.n_positive)+'/'+str(count),f'{r.batch_sd:.3g}',f'{r.variance_fraction*100:.1f}%'])
    body+=f'<div id="{k}" class="switch"><h3>{k.upper()} 的分解</h3>'+table(['定义','分块','来源占比','目标占比','额外损伤 ×10³','正差世界','跨批波动','方差贡献'],rows)+'</div>'
body+='<small>方差贡献按该块与整块的批次损伤协方差，除以整块方差计算。先在世界内跨题平均分子和分母。协方差可为负。</small></section>'
if (base/'retention.csv').exists():
    end=pd.read_csv(base/'retention.csv').set_index('block')
    body+=f'''<section><h2>整块隔离后，还记得多少？</h2>
    <p>以下是实际续训。保持原模型冻结，单独更新一块。各组再读相同的 8,192 句常规文本。共同起点的例外损失为 {starts['tail'].mean():.4f} nat。损失越低越好。</p>'''
    body+=table(['投影','共享','共享半步','理想拆分','随机拆分','理想减共享','改善世界'],[
        [k.upper(),*[f"{end.loc[k,c]:.5f}" for c in ('shared','half','split','random')],fmt(end.loc[k,'delta'],5),str(int(end.loc[k,'wins']))+'/'+str(count)] for k in keys])
    body+='<p>比较时还要看共享组有没有遗忘。若共同起点不合格或共享平均损伤不到 0.01 nat，保护证据不足。理想门利用例外身份。整块有差距也不能归因到某一分块。</p></section>'
if (base/'start_groups.csv').exists():
    groups=pd.read_csv(base/'start_groups.csv')
    rules=pd.read_csv(base/'start_rules.csv')
    example=rules[(rules.seed==2026121502)&(rules.cell==128)&(rules.block=='k')].iloc[0]
    assert (example.town,example.role,example.answer)==('Ivy','carpenter','compass')
    body+=f'''<section><h2>原来答对的题，有多少变成答错？</h2>
    <p>事后复核。只按更新前的三种表达分组。举例看第二个世界。Ivy 镇的木工应领指南针。混训见过这条规则 {int(example.exposures)} 次，起点答对 {round(3*example.accuracy)} / 3。单步更新 K 时，同职业比换职业多造成 {fmt(example.measured_extra,6)} nat 的损失变化。这个差值本身不说明答对变成答错。</p>
    <p>单步一列是同职业减换职业。后两列是各自续训 128 步后相对起点的损失变化。均用 0.001 nat 作单位。末列比较起点与终点。</p>'''
    rows=[]
    for k in keys:
        for value,field in [('all','全对'),('some','部分答对'),('none','全错')]:
            panel=groups[(groups.block==k)&(groups.before==value)]
            if panel.empty:
                continue
            r=panel.iloc[0]
            rows.append([k.upper(),field,str(int(r.n)),*[fmt(r[c]*1000,4) for c in ('one_step','shared','split')],
                         f'{int(r.shared_n_changed)} / {int(r.split_n_changed)}'])
    body+=table(['投影','起点','题数','单步差','共享变化','理想变化','正误变化题数（共享 / 理想）'],rows)
    body+='<p>组内各题等权。有的世界贡献更多错题。起点全错的题可能本来就更难，梯度也可能更大。不能把组间差异解释为答错造成了干扰。</p></section>'
body+='<footer>数据源为 E02 的 one_step.csv、decomposition.csv、start.csv、retention.csv、start_rules.csv 和 start_groups.csv。阶段一至三没有训练分块路由。各投影可干预的词位不同。</footer>'
js="""const buttons=Array.from(document.querySelectorAll('#nav button'));
function show(k){
  for(const b of buttons)b.setAttribute('aria-pressed',String(b.dataset.key===k));
  document.querySelectorAll('.switch').forEach(el=>el.hidden=el.id!==k)
}
buttons.forEach(b=>b.onclick=()=>show(b.dataset.key));
show('q');document.querySelector('#nav').hidden=false;"""
style="""body{font:17px/1.76 system-ui,'Noto Sans CJK SC',sans-serif;color:#183248;margin:0}
main{max-width:850px;margin:auto;padding:30px 16px 60px}h1,h2{line-height:1.3}h1{font-size:1.85rem}
small,figcaption,footer{color:#475e72;font-size:.9em}table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;font-size:16px}
th,td{border-bottom:1px solid #d4dfe6;text-align:right;padding:7px 6px;white-space:nowrap}td:first-child,th:first-child{text-align:left}
.switch tr:nth-child(3n+1){background:#f3f7f9}button{padding:6px 22px;border:1px solid #1b5876;background:#fff;color:#1b5876;font:inherit;border-radius:5px}
button[aria-pressed=true]{background:#155581;color:white}section,footer{border-top:1px solid #d1dee6;margin-top:24px;padding-top:16px}
.scroll{overflow-x:auto}figure{margin:12px 0}svg{width:100%;min-width:785px;height:auto}"""
(base/'index.html').write_text('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>同职业更新与长尾例外</title><style>'+style+'</style></head><body><main>'+body+'</main><script>'+js+'</script></body></html>')
