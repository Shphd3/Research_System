"""H15 offline meeting card. All estimates and confidence intervals come from the paired tables."""
from pathlib import Path
import csv,sys,html
j,g=map(Path,sys.argv[1:])
def pick(name,**kw):
    with (j/(name+'.csv')).open() as f:
        row,=[r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in kw.items())]
    return [float(row[k]) for k in ('est','lo','hi')]
def chart(step):
    case='base-'+str(step)
    def query(m):return pick('qswap',case=case,lex=0,n=2048,wording='all',metric='I',measure=m)
    def article(m):return pick('ffn',case=case,domain='mixed',measure=m)
    def depth(m):return pick('depth',case=case,lex=0,wording='all',path='no_mid-no_early',objects='people-vehicles',measure=m)
    ink='#14283F';slate='#4C6076';blue='#3657B5';teal='#00796F'
    lines=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="1000" viewBox="0 0 1080 1000" role="img" aria-label="Frozen L8 intervention results"><rect width="1080" height="921" fill="white"/>']
    def text(x,y,t,size=18,color=ink,bold=400,align='start'):
        lines.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{bold}" font-family="Lexend, Arial, sans-serif" text-anchor="{align}">{html.escape(t)}</text>')
    def line(x,y,xx,yy,c,w=1):
        lines.append(f'<path d="M{x} {y} L{xx} {yy}" fill="none" stroke="{c}" stroke-width="{w}"/>')
    def panel(y,title,desc,rows,ticks,scale,digits,axis):
        text(30,y,title,25,ink,600)
        text(30,y+31,desc,17,slate)
        hi=y+61+len(rows)*37
        conv=lambda v: 367+(v-ticks[0])/(ticks[-1]-ticks[0])*533
        for t in ticks:
            x=conv(t)
            line(x,y+48,x,hi,'#99acbe' if t==0 else '#dce5ed',2 if t==0 else 1)
            text(x,hi+23,str(t),16,slate,400,'middle')
        for k,(label,(v,a,b),color) in enumerate(rows):
            Y=y+68+k*37
            text(32,Y+6,label,18)
            x=conv(v*scale);u=conv(a*scale);w=conv(b*scale)
            assert 366<=u<=w<=901
            line(u,Y,w,Y,color,4)
            for end in [u,w]:line(end,Y-6,end,Y+6,color,2)
            lines.append(f'<circle cx="{x}" cy="{Y}" r="6" fill="{color}"/>')
            text(1046,Y+6,f'{v*scale:+.{digits}f}',18,color,600,'end')
        text(634,hi+48,axis,17,ink,500,'middle')
    text(30,42,'How does L8 use earlier states?',32,ink,600)
    text(30,76,f'V7 Base  ·  Step {step:,}  ·  Frozen model  ·  Paired 95% bootstrap intervals',19,slate)
    line(30,95,1050,95,'#b9c8d6')
    panel(133,'A   Which input carries the question into Q8?',
          '2,048 prompts in 32 clue groups. Swap the marked input across questions or phrasings.',
          [('Current state only',query('other_x'),blue),('TokMix output only',query('other_mix'),teal),
           ('Both inputs',query('other_joint'),slate),('Current state, paraphrase',query('phrase_x'),slate)],
          [-.05,0,.05,.1,.15,.2],1,4,'Loss of question selectivity (logit)')
    panel(446,'B   Where does the history matter for next-token prediction?',
          '16,384 targets in 1,024 articles. Replace the history by the current state at the indicated site.',
          [('Attention input',article('att'),slate),('MoE input',article('ffn'),teal),
           ('Expert computation only',article('inputs'),teal),('Router only',article('route'),blue)],
          [-2,0,2,4,6,8],1000,2,'Increase in NLL (nat per 1,000 targets)')
    panel(761,'C   Does the depth effect depend on the question?',
          '1,024 prompts in 16 paired clue groups. Compare removing L0–3 with removing L4–6 from the Q8 path.',
          [('Person',depth('first'),blue),('Vehicle',depth('second'),teal)],
          [-.01,0,.01,.02,.03],1,4,'Extra selectivity loss for early removal (logit)')
    text(30,978,'Positive values indicate greater loss. A and C use the first answer vocabulary. Intervals are pointwise.',16,slate)
    return ''.join(lines+['</svg>'])
charts={s:chart(s) for s in (15259,6000)}
for s,svg in charts.items():(g/f'mechanism_{s}.svg').write_text(svg)
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>L8 如何使用早层状态</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:#14283f;font:17px/1.75 system-ui,sans-serif}main{max-width:1120px;margin:24px auto;padding:clamp(16px,4vw,44px);background:white;border-radius:14px}h1,h2{line-height:1.35;letter-spacing:-.03em}h1{font-size:clamp(25px,4vw,36px);margin:10px 0}h2{font-size:23px;margin:30px 0 9px}b,summary{color:#00796f}.tag{color:#3657b5;font-weight:700;font-size:15px}blockquote{margin:14px 0;padding:14px 20px;border-left:4px solid #00796f;background:#eff8f6}p{margin:10px 0}.mute{font-size:15px;color:#4c6076}summary{cursor:pointer;font-weight:650}details{border-top:1px solid #dce5ed;margin:16px 0;padding:12px 0}.chart{overflow-x:auto;margin:14px 0}svg{display:block;width:100%;height:auto;min-width:840px}.hyp{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.hyp p{border-top:2px solid #b6c6d8;padding:10px 0;font-size:16px}label{display:inline-block;padding:5px 12px;margin:0 7px 4px 0;border:1px solid #bac8da;border-radius:8px;cursor:pointer}input{position:absolute;opacity:0}input:focus-visible+label{outline:2px solid #00796f}input:checked+label{background:#254986;color:white}#late:checked~.early,#early:checked~.late{display:none}.story{font-size:16px;padding:15px 19px;border:1px solid #cbd9e5;border-radius:9px}.story strong{color:#3657b5}a{color:#3657b5}@media(max-width:700px){main{margin:0}.hyp{grid-template-columns:1fr;gap:0}.hyp p{margin:4px 0}body{font-size:16px}}@media print{body,main{background:white;margin:0;padding:0}svg{min-width:0}.chart{break-inside:avoid}label{display:none}}
</style>
<main><div class="tag">H15　｜　V7 Base d384　·　冻结干预　·　12 月 21 日组会</div>
<h1>问题线索从哪里来？早层状态又帮了谁？</h1>
<blockquote>第 15,259 步，问人还是问车，模型更依赖进入 Q8 的当前状态。真实续写中，改变历史旁路对专家输入的影响更大。两个结论来自不同任务。</blockquote>
<div class="hyp"><p><b>H1　历史互补</b><br>保留当前状态后，较晚检查点仍受益于直接读取早层状态。</p><p><b>H2　查询形成</b><br>只用当前状态时分差小幅下降。但换错历史混合向量并未带走问题方向。</p><p><b>H3　语义差异</b><br>削弱早层通路对职业和车辆题的影响不同。尚未归因到抽象语义。</p></div>
<h2>先用一道题理解实验</h2>
<div class="story">一个人开了一疗程抗生素。一辆车有方向盘和四扇门。<br>甲问 <strong>这个人是……</strong>　乙问 <strong>这辆车是……</strong><br>在甲题上，保持甲题的 KV、残差和门控。只在生成 Q8 时，借用乙题的当前状态 x₇ 或历史混合向量。再让模型正常算到输出。</div>
<p>用 doctor 相对 lawyer 的分差举例。第 15,259 步原模型在这道题问人时得到 3.229，问车时仍用这两个词打分得到 2.755。相减为 0.474 logit。这是单题的选择性，整批题按正确方向取平均。分差变化不一定改变首选答案。</p>
<h2>切换检查点，先看 A 的前两行，再看 B 的后两行</h2>
<input id="late" name="step" type="radio" checked><label for="late">第 15,259 步</label><input id="early" name="step" type="radio"><label for="early">第 6,000 步</label>
<div class="late"><div class="chart">LATEFIG</div><p><b>读图</b>　A 的蓝点表示只换当前状态。四选一少答对 64/2,048 题。只换完整混合向量反而多答对 1 题。B 的专家加工与路由增损差为 0.00299 nat/词。C 的人车差为 0.02765 logit。</p></div>
<div class="early"><div class="chart">EARLYFIG</div><p><b>读图</b>　Q8 的两路交换仍然不同。提前到第 6,000 步，MoE 与 Attention 增损差的区间跨过零。人车差为 0.01338 logit。</p></div>
<p class="mute">图 A、C 用第一组候选词，纵向列出干预。图 B 以每千目标的总增损显示。三图横轴量纲不同。误差线按线索组或文章分层配对重抽 5,000 次。两个时点来自同一次训练。</p>
<h2>U-Net 的直觉，哪一部分得到了支持？</h2>
<p>早层跳接让深层可以直接取回之前算过的细节。V7 Base 在同一词位混合各层完整状态。这里检验的是这种直接访问的价值。没有把网络改成先做注意力再反向做 FFN，也没有池化序列。</p>
<p>第 15,259 步，在 MoE 的 TokMix 中去掉 L0–3 比去掉 L4–6 多损失 0.00179 nat/词。把浅层来源换成别篇文章的同词元或异词元时，异词元更伤。但控制向量变化幅度后，差值区间跨零。我们可以说这条路径值得保留，还不能说它专门传词形。</p>
<details><summary>组会上可以怎样讲</summary><p>我们把“早层信息对后几轮有用”拆成了两件事。它究竟帮助模型知道该问什么，还是帮助后面的专家加工？在这批配对题里，问题响应主要跟着当前状态走。真实续写中，较晚的模型更依赖通往专家的历史旁路。即使固定选谁以及每位专家的权重，只改变专家加工的输入也会增损。下一步我会优先研究怎样保留这条旁路，再考虑简化查询侧。</p></details>
<details><summary>实验范围与复核入口</summary><p>第 1 轮用 512 篇文章，第 2 轮用另外 1,024 篇。网页和新闻各半，每篇 16 个目标。第 3 轮匹配了 5,214/12,288 个位置。所有条件在 L8 本地干预，正常重算 L9。当前状态和 TokMix 向量都可能含旧信息。更换一路不能说明信息最早形成在哪一层。</p>
<p>本页图文离线可读。仓库内可回查 <a href="../../../research/small-model-moe/main/problem_anchors/10_loop_mechanisms/H15_tokmix/anchor_cn.md">Anchor</a>、<a href="../../../research/small-model-moe/main/explore/1221_tokmix/log.md">实验记录与数据</a> 和 <a href="../../../Projects/small-model-moe/code/1221_tokmix/report.py">制图代码</a>。</p></details>
</main></html>"""
(g/'index.html').write_text(page.replace('LATEFIG',charts[15259]).replace('EARLYFIG',charts[6000]))
