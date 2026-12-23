"""Post-hoc meeting figure. Re-tabulate the frozen H19 alignment output; no model run."""
from pathlib import Path
import numpy as np
import csv
root=Path(__file__).resolve().parents[4]
out=root/'daily_research_reports/1222/meeting_report'
raw=Path('/data/250010109/MoE_Router/experiments/1222_stage_write')
record=root/'research/small-model-moe/main/explore/1222_stage_write'
src=list(csv.DictReader((record/'align.csv').open()))
rows=[]
for panel,n in [('main',384),('hold',256)]:
    with np.load(raw/f'{panel}_align.npz') as z:
        # Permuting K and V0 together is equivalent to permuting F by the inverse.
        # All 64 permuted positions are visible to every evaluated query.
        def gap(tag):
            diff=z[f'K9star_{tag}'].astype(float)-z[f'K7_{tag}'].astype(float)
            assert diff.shape==(n,32)
            return diff.mean(1)
        base=gap('base')
        assert np.allclose(base,gap('fixBoth'),atol=0.00001)
        rng=np.random.default_rng(122219)
        idx=rng.integers(n,size=(5000,n))
        f=gap('fixV0')
        v=gap('fixF')
        def estimate(k,term):
            return float(next(s['estimate'] for s in src if (s['panel'],s['group'],s['key'],s['metric'],s['comparison'])==(panel,'all',k,'nll',term)))
        for tag,vec in [('aligned',base),('V0_misaligned',v),('F7_misaligned',f),('gap_change_F7',base-f),('gap_change_V0',base-v),('paired_difference',v-f)]:
            lower,upper=np.quantile(vec[idx].mean(1),[.025,.975])
            rows.append(dict(panel=panel,articles=n,targets=n*32,comparison=tag,mean=vec.mean(),lo=lower,hi=upper))
        for t,vec in [('fixV0',f),('fixF',v)]:
            def val(k):return estimate(k,'base')+estimate(k,t+'-base')
            assert abs(val('K9star')-val('K7')-vec.mean())<1e-7
with (record/'meeting_pairs.csv').open('w') as fp:
    w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
fig=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 422" role="img" aria-labelledby="heading desc"><title id="heading">Key advantage at L9</title><desc id="desc">Loss difference between the counterfactual and native keys under three alignment conditions. Error bars are paired article bootstrap intervals.</desc><rect width="1020" height="422" fill="white"/>']
ink='#14283f';gray='#4c6076';blue='#3657b5';teal='#00796f'
def label(x,y,t,size=19,color=ink,wt=400,align='start'):
    fig.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{wt}" fill="{color}">{t}</text>')
def line(x,y,r,b,c,w=1.5):
    fig.append(f'<path d="M{x} {y} L{r} {b}" stroke="{c}" stroke-width="{w}"/>')
label(22,37,'How much does L9 gain from the original key?',31,ink,700)
label(22,69,'Web NLL with K9* minus NLL with K7 (nats per target). Positive values favor K7.',21,gray)
label(23,117,'Alignment',20,gray,600)
for j,name in enumerate(['Main · 384 articles','Replication · 256 articles']):
    left=227+390*j
    x=lambda val:left+3000*val
    label(left+146,117,name,21,ink,700,'middle')
    for i in range(6):
        p=x(i*.02)
        line(p,137,p,323,gray if i==0 else '#dbe3ee')
        label(p,348,f'{i*.02:.2f}',17,gray,400,'middle')
    for i,(name,c) in enumerate([('Aligned',blue),('V0 shifted',gray),('F7 shifted',teal)]):
        y=166+i*65
        if j==0:label(23,y+7,name,22,c,600)
        row=rows[6*j+i]
        lo,hi,p=[x(row[k]) for k in ['lo','hi','mean']]
        line(lo,y,hi,y,c,3.2)
        for a in (lo,hi):line(a,y-7,a,y+7,c,2.5)
        fig.append(f'<circle cx="{p}" cy="{y}" r="7" fill="{c}"/>')
        label(hi+11,y+6,f"{row['mean']:.4f}",18,c,700)
line(22,364,995,364,'#dbe3ee')
label(23,387,'V7 Base · Step 61,036 · Web continuation · Last 32 targets per article · Paired 95% intervals',18,gray)
label(23,411,'Only the first 64 positions are shifted. K9* is computed for this comparison only.',17,gray)
svg=''.join(fig)+'</svg>'
(out/'key_alignment.svg').write_text(svg)
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>共享的 KV 要保住什么？</title>
<style>
body{max-width:960px;margin:32px auto 72px;padding:0 20px;color:#14283f;background:white;font:17px/1.7 system-ui,sans-serif}
h1{font-size:clamp(26px,4vw,37px);line-height:1.35}h2{font-size:22px;margin-top:27px} small,figcaption{color:#4c6076}p{margin:10px 0}figure{margin:12px 0}svg{display:block;width:100%;height:auto}
figure>div{overflow:auto}figcaption{font-size:15px}aside{border-left:4px solid #00796f;padding:8px 18px;background:#f1f8f6}summary{cursor:pointer;font-weight:650;color:#3657b5}details{margin-top:18px}code{overflow-wrap:anywhere}li{margin:10px 0}
@media(max-width:690px){svg{min-width:805px}body{font-size:16px}}@media print{svg{min-width:0}figure{break-inside:avoid}}
</style><main><small>小模型组会　/　V7 Base d384　/　H19 既有结果的事后配对分析</small>
<h1>共享的 KV 要保住什么？</h1>
<h2>目的</h2>
<p>恒杰观察到深层独立生成的 KV 高度重合。我们问，在他的设计中，L9 为什么仍能用 L7 写的键找到预测所需的内容？</p>
<h2>结论</h2>
<p><b>冻结原版 V7 时，L7 原键相对临时新键的预测优势，有一部分取决于键与融合值 F7 之间的词位对应。</b></p>
<figure><div>FIG</div><figcaption>同一行比较两种键的损失，点越往右，原键优势越大。看第三行相对第一行向左移了多少。两批文章都出现这一变化。窄屏可横向滑动。</figcaption></figure>
<p>主测 384 篇，复核 256 篇，每篇末 32 个预测目标。前 64 个词位的融合内容错开后，原键优势分别缩小 0.04441 和 0.02673 nat/目标词元。按篇配对的 95% 区间为 [0.03553, 0.05383] 和 [0.01975, 0.03409]。只错开 V0 直读路径，优势分别缩小 0.00079 和 0.00034。</p>
<aside>前文出现 experienced horsemen，后面续写 She’s an experienced …。固定 L9 的注意力权重，互换前文 horse 与 men 的 F7，模型给 horse 的概率从 69.11% 降到 35.18%。只互换 V0 降到 68.87%。三次首选都为 horse。这个事后挑选的例子只帮助理解操作。</aside>
<h2>假设</h2>
<p><b>H1　设计需求。</b>即使换了训练时的写入安排，L9 仍偏好同一深度生成的键。若偏好随原生写入点翻转，就削弱这种解释。</p>
<p><b>H2　训练适应。</b>训练会让 L9 学会使用分配给它的那一版键。若不同训练安排下始终偏好同一版，且随训练未分化，就削弱这种解释。两者可以共存。</p>
<h2>分析</h2>
<ol><li>V7 Base 在 L7 写键 K7 和融合值 F7。L8、L9 重算查询，读取同一套键和两路值。将 L9 的当前输入送入同阶段写入器，额外计算候选键 K9*。固定查询与两路值，只换键。逐篇比较两种键的前八个主方向重合度与换键增损，秩相关为 −0.002 和 +0.053。</li>
<li>两种键分别做同一组词位错配，测两者的损失差还剩多少。即使几何重合度不变，哪条路径错位仍会改变原键优势。这个对照保留了两路值的集合。F7 自身含有 V0 的贡献，路径尺度也不同，不能推断原词元信息无用。</li>
<li>下一步建议。原版 A 和中段加写 B 的 L9 都使用 K7，末段加写 C 使用 K8。在同一训练步、同一文本，每个模型内固定 L9 的查询和两路值，只换 K7 与 K8。检查偏好有没有随训练分化。进一步交叉对照融合值，才能排除键与原配值的适配。三组均写五次，尚未验证更少缓存的收益。</li></ol>
<details><summary>复算方法和解释边界</summary>
<p>V7 Base 种子 42，61,036 步，DCLM 的 128 词元输入。L9 的最后 32 个查询均完整可见前 64 个位置。令 G = NLL(K9*) − NLL(K7)。每篇先求均值，再跨篇等权。报告 G(正常) − G(F7 错位)。两批均用 5000 次文章重抽，种子 122219，同一步权重的样本区间不能代表多种子。</p>
<p>原始 fixV0 操作一起轮移 K 与 V0。因受测位置全部可见，将三路同时反向轮移不改变读出，故等价于只反向轮移 F7。fixF 反之。对置换矩阵 P，(PK)ᵀ(PK)=KᵀK，主子空间重合分数不变。预测依赖的是带权内容之和，光有 K 的谱不能确定这个和。</p>
<p>错位后仍有正优势。候选键并未经过该位置的正常写入训练。这项诊断无法决定最优写入频率、证明不同语义分工或估算完整模型重训的收益。</p>
<p>出处为 12 月 21 日 KV 专项第一段 03:49、04:20，第二段 11:39、12:13、13:20，预训练 recipe 13:10 至 14:17。原始实验目录 <code>1222_stage_write</code>，比较 <code>main_align.npz</code> 和 <code>hold_align.npz</code> 的 K7、K9star 分支，见 <code>meeting_pairs.py</code> 与 <code>meeting_pairs.csv</code>。</p></details></main></html>"""
(out/'key_alignment.html').write_text(page.replace('FIG',svg))
