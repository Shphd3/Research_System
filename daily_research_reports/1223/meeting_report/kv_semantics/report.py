"""Generate a self-contained offline preview and a short spoken version."""
import csv,base64,markdown,re,html
from pathlib import Path
from datetime import datetime
p=Path(__file__).resolve().parent
s=(p/'组会预计稿.md').read_text()
raw,refs=s.rsplit('\n---\n',1)
for link in re.findall(r'\]\(([^)]+)\)',s):
    f=(p/link.split('#')[0]).resolve()
    assert f.is_file(),str(f)
def md(x):return markdown.markdown(x,extensions=['tables'])
def b64(f):return base64.b64encode(f.read_bytes()).decode()
def figure(f,alt):return '<div class="plot"><img alt="'+alt+'" src="data:image/png;base64,'+b64(f)+'"></div>'
stage=figure(p/'../../write_mechanism/stage.png','各阶段轮次换读的验证损伤')
raw=raw.replace('![V7-Full 同阶段换读的既有测量](../../write_mechanism/stage.png)',stage)
short="""# 同一阶段复用 KV，模型还能分清一道题考什么吗？

## 一、目的

我们想解释恒杰的模型连续几轮共用一份 KV 时，少写一次到底会漏掉哪种信息。

## 二、假设

同一道题，旧 KV 可能足以认出“数学”，新写入的内容才帮助区分“矩阵分析”和“多项式理论”。我们还猜测，Q 依赖两轮 K 重合度高的方向判断学科，依赖重合度低的方向判断考点。

## 三、实验分析

1. 先看中段。每轮都写的模型在第 1,000 步，固定 L6，读 L5 比读 L4 少损失 0.03932 nat／目标。新取 256 篇网页，按篇配对 95% 区间为 [0.03310, 0.04570]。
2. 再用同一道题分别问学科、分支和考点。先看各层 KV 能读出哪一级，再削弱两组方向，看模型实际答错哪一级。
3. 让 L6 换读旧 KV，再把较新 KV 的差异分组补回来，看补哪一部分能恢复考点判断。最后比较同进度多写一次和每段只在开头写一次的训练。

## 四、预计结论

如果旧 KV 保住学科却丢了考点，补回关键差异又能恢复，就有理由为这类区分保留写入。若各级损伤同步，或差异主要来自融合值，就不能用 K 的重合度决定写入间隔。

学科题仍是计划。网页换读是已测背景。
"""
(p/'一分钟口述.md').write_text(short)
status=list(csv.DictReader((p/'status.csv').open()))
val={(r['arm'],int(r['step'])):float(r['nll']) for r in csv.DictReader((p/'validation.csv').open())}
stamp=datetime.fromisoformat(status[0]['snapshot_cst']).strftime('%m 月 %d 日 %H:%M')
names={'base':'A · Base / L2','l5':'B · L5','l8':'C · L8','full':'D · Full','reuse':'V0 读出复用','nomix':'NoMix','unet2':'U-Net2','stage':'StageFirst','fixed':'E · FixedHistory'}
order=['l5','l8','full','reuse','base','nomix','unet2','stage','fixed']
labels={'RUNNING':'训练中','SUSPENDED':'已暂停','PENDING':'排队中'}
h=['<div class="scroll"><table><thead><tr><th>模型</th><th>状态</th><th>训练步</th><th>验证步</th><th>验证 NLL</th><th>同一步减 Base</th></tr></thead><tbody>']
for r in sorted(status,key=lambda r:order.index(r['arm'])):
    k=r['arm'];n=int(r['eval_step'] or 0);base=val.get(('base',n))
    cells=[names[k],labels[r['platform']],format(int(r['train_step']),',') if n else '—',f'{n:,}' if n else '—',f'{val[k,n]:.5f}' if n else '—',f'{val[k,n]-base:+.5f}' if base else '—']
    h.append('<tr>'+''.join(f'<td>{c}</td>' for c in cells)+'</tr>')
h.append('</tbody></table></div>')
t=''.join(h)
full=max(n for k,n in val if k=='full')
ab=min(max(n for k,n in val if k==q) for q in ('l5','l8'))
reuse=max(n for k,n in val if k=='reuse')
def diff(k,n):return f"{val[k,n]-val['base',n]:+.5f}"
body=f"""<!doctype html><html lang="zh-Hans"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>同一阶段复用 KV，模型还能分清一道题考什么吗？</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f4f6f8;color:#192f43;font:17px/1.8 system-ui,'Noto Sans CJK SC','Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}}
main{{max-width:1130px;background:white;margin:auto;padding:32px 46px 60px}}header{{display:flex;align-items:center;gap:18px;flex-wrap:wrap;font-size:15px;border-bottom:1px solid #d0dbe3;padding-bottom:19px}}header span{{margin-right:auto;font-weight:700;letter-spacing:.04em}}a,summary{{color:#006762;font-weight:600;text-underline-offset:4px}}
h1{{font-size:clamp(26px,3.2vw,37px);line-height:1.4;letter-spacing:-.02em;margin:24px auto 8px}}h1+p,small,footer{{color:#4c6378;font-size:15px}}h2{{font-size:24px;line-height:1.45;margin:30px 0 10px;padding-top:8px;border-top:2px solid #c2dbd6;color:#00655d}}li,p{{margin:12px auto}}ol{{padding-left:1.5em}}li::marker{{color:#00736b;font-weight:700}}strong{{color:#11304d}}summary{{cursor:pointer}}details{{margin:20px 0 12px;background:#f3f8f7;padding:13px 18px;border-left:4px solid #08786c}}.plot,.scroll{{max-width:100%;overflow:auto}}img{{display:block;width:100%;min-width:860px}}
table{{border-collapse:collapse;width:100%;font-size:16px}}td,th{{padding:8px 12px;border-bottom:1px solid #dee7ef;text-align:left}}th{{background:#edf4f7}}.scroll table{{min-width:762px}}.scroll tr>*:nth-child(n+3){{text-align:right}}#score{{margin-top:40px;padding-top:14px;border-top:3px solid #183a54}}#score h2{{border:0;margin:0}}footer{{margin-top:28px}}.tag{{font-size:14px;color:#006762;font-weight:700;letter-spacing:.08em}}@media(max-width:760px){{main{{padding:18px 17px}}td,th{{padding:7px 5px;font-size:14px}}header{{gap:12px}}header span{{width:100%}}.plot{{border:1px solid #edf2f6}}}}@media print{{body{{font-size:11pt}}main{{padding:0}}header,summary{{display:none}}details:not([open]){{display:none}}.plot img,.scroll table{{min-width:0}}#score{{break-before:page}}h2{{break-after:avoid}}tr,.plot{{break-inside:avoid}}}}
</style></head><body><main><header><span>Loop Transformer　/　KV 写入与复用</span><a href="#brief">一分钟口述</a><a href="#draft">预计稿</a><a href="#score">实测曲线</a></header>
<details id="brief"><summary>展开一分钟组会口述稿</summary>{md(short[short.index('## 一、'):])}</details>
<article id="draft">{md(raw)}</article>
<section id="score"><div class="tag">单独附图　/　已有训练记录</div><h2>训练到相同步数，哪组验证损失更低？</h2>
<p>北京时间 {stamp}。上图看完整进度，下图从第 1,000 步放大各组与 Base 的差距。负数表示该组验证损失更低。窄屏可左右滑动。</p>
{figure(p/'v7_loss.png','七组 V7 模型验证损失及同一步相对基线差')}
<p><strong>写入位置。</strong> 三组都在 L0、L1、L4、L7 写入，额外一次分别放在 L2、L5、L8。第 {ab:,} 步，L5 比 Base 差 {diff('l5',ab)}，L8 比 Base 差 {diff('l8',ab)} nat／目标。每段仅首写的模型尚未出分，无法估计多写一次的净收益。</p>
<p><strong>写入次数。</strong> 第 {full:,} 步，Full 与 Base 的差为 {diff('full',full)}。Full 每轮都写，也扩大了历史融合门，初始化摘要不同。FixedHistory 将在逐轮写入时限制可用的历史来源。</p>
<p><strong>读出复用。</strong> 第 {reuse:,} 步，复用版与 Base 的差为 {diff('reuse',reuse)}。它复用部分 V0 的注意力读出，写入位置不变。NoMix 和 U-Net2 是其他架构对照。</p>
{t}
<small>每次验证使用相同的前 1,024 行，每行 1,023 个预测目标。横轴为对数刻度，每步 130,944 个有效训练目标。均为单种子 42。表中按各组最新验证步报告，U-Net2 在 66,500 步没有 Base 对照。平台状态与训练日志相隔约一分钟。</small>
<details><summary>查看训练集损失，七组同图</summary><p>每 100 步取一次不重叠均值。每个点有 13,094,400 个训练目标。验证集图使用原始评估点，无平滑。</p>{figure(p/'v7_train.png','七组 V7 模型训练集损失及差值')}</details></section>
<footer>讨论依据为 12 月 21 日 KV 专项尚老师 03:49、第二部分 13:20，以及 12 月 23 日睿钧会前对接 04:54 至 05:43。分层学科题为本次拟议设计。组会稿中的换读数据来自 H19 的逐篇配对统计。训练日志、各评估点和可编辑稿随本页保存在同一目录。</footer></main>
<script>function openBrief(){{if(location.hash==='#brief')document.getElementById('brief').open=true}}window.addEventListener('hashchange',openBrief);openBrief()</script></body></html>"""
(p/'index.html').write_text(body)
