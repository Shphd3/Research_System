"""Rebuild the offline reading page using completed E02 tables. No model loading."""
import csv
from pathlib import Path
from statistics import mean
here = Path(__file__).resolve().parent
src = here.parent / 'single_head_results' / 'long'


def read(name):
    with (src / (name + '.csv')).open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


rules = read('start_rules')
groups = read('start_groups')
stats = {}
for group in ('all', 'none'):
    for k in 'qkvo':
        subset = [r for r in rules if r['before'] == group and r['block'] == k]
        row, = [r for r in groups if r['before'] == group and r['block'] == k]
        assert len(subset) == int(row['n'])
        for metric in ('shared', 'half', 'random', 'split'):
            assert all(float(r[metric + '_acc_change']) == 0 for r in subset)
            assert abs(mean(float(r[metric]) for r in subset) - float(row[metric])) < 1e-10
        stats[group, k] = row
assert int(stats['all', 'o']['n']) == 149 and int(stats['none','o']['n']) == 19
assert sum(int(r['worlds']) for key,r in stats.items() if key[1]=='o') == 7


def figure():
    ink='#132f49'
    sub='#485f72'
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 344" width="720" height="344" role="img" aria-labelledby="title desc" font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif"><title id="title">整块 O 的平均差异来自哪组例外？</title><desc id="desc">在 149 道原本全对的例外上两种策略都接近零。另 19 道题的共享损失涨幅高于理想分组。</desc><rect width="720" height="344" fill="white"/>']
    def txt(x,y,t,n=16,c=ink,w=400,align='start'):
        out.append(f'<text x="{x}" y="{y}" font-size="{n}" fill="{c}" font-weight="{w}" text-anchor="{align}">{t}</text>')
    txt(12,28,'再学 8,192 句常规文本，哪组例外的损失变了？',21,ink,700)
    txt(12,57,'单头模型 · 整块 O · 终点减起点（单位 0.001 nat）',16,sub)
    for i in range(0,11,2):
        x=220+i*37
        out.append(f'<path d="M{x} 94 V268" stroke="#d5dfe4" stroke-width="1"/>')
        txt(x,85,str(i),15,sub,400,'middle')
    for idx,(g,title) in enumerate((('all','起点全对'),('none','起点全错'))):
        r=stats[g,'o']
        y=115+96*idx
        txt(12,y+6,title,17,ink,700)
        txt(12,y+35,f"{r['n']} 题 · {r['worlds']} 世界",15,sub)
        for i,(mode,label,color) in enumerate((('shared','共享','#546c7f'),('split','理想分组','#1a5685'))):
            v=1000*float(r[mode])
            yy=y+35*i
            txt(204,yy+6,label,16,color,500,'end')
            out.append(f'<path d="M220 {yy} h{37*v:.5f}" fill="none" stroke="{color}" stroke-width="13"/>')
            txt(703,yy+6,f'{v:+.4f}',17,color,700,'end')
    txt(12,300,'每题先平均三种措辞，再在组内按题等权。正值表示正确物品的损失增加。',16,sub)
    txt(12,328,'两组在终点均无题目改变正误。分组为事后复核，四个世界没有独立确认。',16,sub)
    return ''.join(out)+'</svg>'


pic = figure()
(here/'o_loss.svg').write_text(pic+'\n')
html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>学会一个例外，究竟要见几次？</title>
<style>
:root{--fg:#173651;--sub:#496276;--hi:#165783;--amber:#93420a;--rule:#d4dfe5}
*{box-sizing:border-box}body{margin:0;background:#fff;color:var(--fg);font:17px/1.78 system-ui,"Noto Sans CJK SC","Microsoft YaHei",sans-serif}main{max-width:800px;margin:0 auto;padding:36px 20px 70px}h1,h2,h3{line-height:1.37;letter-spacing:-.025em}h1{font-size:clamp(1.8em,5vw,2.3em);margin:10px 0 14px}h2{font-size:1.45em;border-top:1px solid var(--rule);padding-top:25px;margin:36px 0 16px}h3{font-size:1.11em;margin:26px 0 10px}p{margin:12px 0}.kicker,small,figcaption,footer{font-size:.9em;color:var(--sub)}.kicker{font-weight:700;letter-spacing:.07em}.lead{font-size:1.1em;font-weight:600}strong,b{color:var(--hi)}.planned{color:var(--amber)}.scroll{max-width:100%;overflow:auto}figure{margin:18px 0 8px}svg{display:block;width:100%;min-width:670px;height:auto}table{width:100%;font-size:16px;line-height:1.65;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:left;vertical-align:top;border-bottom:1px solid #d9e2e8;padding:9px 10px}th{background:#eef4f7}td:first-child,th:first-child{white-space:nowrap}nav a{color:var(--hi);text-decoration:underline;text-underline-offset:4px}nav{display:flex;gap:20px;flex-wrap:wrap;font-size:15px}footer{border-top:1px solid var(--rule);margin-top:30px;padding-top:10px;overflow-wrap:anywhere}summary{color:var(--hi);font-weight:600;cursor:pointer;padding:7px 0}code{font-size:.94em;word-break:break-word}blockquote{margin:16px 0;padding:4px 16px;border-left:3px solid var(--hi);background:#f4f8fb}.widget{padding:16px 0;border-block:1px solid var(--rule);margin:20px 0}.toolbar{display:flex;gap:10px;flex-wrap:wrap}button{border:1px solid var(--hi);border-radius:5px;font:inherit;font-size:16px;padding:6px 13px;cursor:pointer;color:var(--hi);background:#fff}button[aria-pressed=true]{background:var(--hi);color:#fff}.batch{display:grid;grid-template-columns:repeat(13,1fr);gap:3px;max-width:425px;flex:1}.batch i{background:#c9d6df;aspect-ratio:1;border-radius:3px}.batch i:first-child{background:var(--amber)}.batch.alt i:first-child{background:#fff;border:2px solid var(--amber)}.batch.blank i{background:#fff;border:1px dashed #9eafb9}.row{display:flex;align-items:center;gap:15px;margin:9px 0;font-size:15px}.row span{min-width:56px}output{display:block;font-weight:600;color:var(--amber);margin-block:10px}ul,ol{padding-left:24px}li{margin:8px 0}input[type=checkbox]{width:18px;height:18px;vertical-align:middle;margin-right:8px}label{display:block;margin:12px 0}button:focus-visible,a:focus-visible{outline:3px solid #ce6b13;outline-offset:3px}
@media(max-width:560px){main{padding:18px 15px 48px}body{font-size:16px}nav{gap:12px}td,th{padding:6px}table{font-size:15px}.wide{min-width:585px}.toolbar{gap:6px}button{padding:5px 8px}}@media print{.toolbar,nav,button{display:none}.scroll{overflow:visible}svg{min-width:0}table,figure,h2{break-inside:avoid}}
</style><main>
<div class=kicker>小模型研究　/　问题 12　/　2026.12.15</div>
<h1>学会一个例外，究竟要见几次？</h1>
<p class=lead>我们看到常规更新会使部分例外更难预测。它究竟让模型多学了几次，已有实验没有测量。</p>
<nav><a href="#seen">已有证据</a><a href="#a">第一阶段</a><a href="#b">第二阶段</a><a href="#review">审核取舍</a></nav>
<h2 id=seen>先看被平均值遮住的差别</h2>
<p>多数镇的木工领锤子，Ivy 镇的木工却领指南针。在第二个合成世界，模型见过这条例外 35 次，三种训练措辞仍都答错。强化其他镇木工的默认答案时，只改 K 的一步比换职业多增加 0.05214 nat 损失。这是挑出的极端例子。它不能说明这道题起初为什么没学会。</p>
<p>再看全部例外。我们把四个世界各 42 道题按起点正误分组。下面只比较第二层输出投影 O。模型已混训 2,560 步，随后只学习常规句 128 步。图右侧是损失变化，越接近零表示变化越小。</p>
<figure><div class=scroll>FIGURE</div><figcaption>实测 · 事后分组。上面两条很短，直接看右侧数字。下面的两条相差较大，说明理想分组主要减轻了原本答错题目的损失上升。理想门知道例外身份。</figcaption></figure>
<p><strong>149 道起点全对的题，终点仍全对。19 道起点全错的题，也没有翻对。</strong>每个世界按 42 题等权，整块 O 理想分组相对共享平均少涨 0.001061 nat，但只在 2/4 个世界改善。共享损伤只有 0.001095 nat，低于原定 0.01 的门槛。</p>
<details><summary>核对这个均值和原始起点</summary><p>按每组题数加权，在图示单位下，149 × (0.004349 − 0.007093) 加 19 × (9.651805 − 0.249969)，再除以 168，约为 1.061。换成 nat 后是 0.001061。19 题来自三个世界。最初混训 640 步，四个世界都没有达到 70% 例外正确率。延长到 2,560 步只用于开发诊断，原八个确认世界保持封存。</p></details>
<h3>哪些证据改变了研究判断？</h3>
<div class=scroll><table class=wide><thead><tr><th>比较</th><th>实际观察</th><th>对下一步的约束</th></tr></thead><tbody>
<tr><td>受控理论模型</td><td>90 簇、理想路由、门槛 0.010 下，32 对试验持续达标步数比中位数为 30.29 倍。固定字段的另一项实验中，共享步长调好后，拆 QK 的优势从 1.76 倍缩至 1.11 倍。</td><td>任务不同。理论倍率不能直接套到语言模型。保留缩步对照。</td></tr>
<tr><td>真实模型问答</td><td>Qwen3-0.6B 第 19 层，8 条配对训练流。拆 QKV 后答案首词元损失从 0.731 降到 0.516 nat，严格整答率从 81.41% 到 81.09%。</td><td>正确词的概率改善，仍要另查完整作答和学习速度。</td></tr>
<tr><td>四头合成语言</td><td>只改变 O 的 X 归属。条件专家在 4 个世界中只赢 1 个。其余常规训练结束后，例外平均损失反而高 0.2065 nat。</td><td>共享也可能传递有益更新。保留全共享模型。</td></tr>
<tr><td>单头梯度诊断</td><td>延长起点，K 的平均单步额外损伤最大。O 的受影响题数最多，105/168。Z 的总量大，同时也占约 84% 的坐标。</td><td>不能凭梯度总量选专家。要测实际节省的曝光。</td></tr>
</tbody></table></div>
<p>用预热时的响应能量 E 选八对方向，O 的 X 与 K 的 H 的额外损伤都高于同维随机方向。不过这些方向也捕获了更多梯度能量。它们是下一轮的候选。迄今没有验证哪一块必须拆。</p>
<h2 id=a>第一阶段　相似更新让模型多学几次？</h2>
<div class="kicker planned">E03　拟议设计　/　尚未运行</div>
<p>只见过常规答案的模型，从同一起点复制三份。每道例外单独做一次实验。下面固定一句目标，试着把间隔训练从 A 换成 B，再换成 C。只要盯住每一批的第一个位置。</p>
<blockquote><p>In Ivy, the carpenter visits the depot and receives the <b>compass</b>.</p></blockquote>
<div id=experiment class=widget hidden><div class=toolbar><button data-group=a aria-pressed=true>A　同职业</button><button data-group=b aria-pressed=false>B　换职业</button><button data-group=c aria-pressed=false>C　间隔停更</button></div><output id=sentence aria-live=polite></output><div id=batches></div><small id=legend></small></div>
<table><thead><tr><th>组别</th><th>两次例外曝光之间发生什么</th></tr></thead><tbody>
<tr><td>A</td><td>每批 1 句其他镇的木工领锤子，另 12 句固定。共三批。</td></tr>
<tr><td>B</td><td>每批只换首句的职业和默认物品。来源镇、句式和其他 36 句不变。</td></tr>
<tr><td>C</td><td>跳过全部常规更新。只帮助区分伤害和帮助，不参与等词元比较。</td></tr>
</tbody></table>
<p>每轮都用训练没出现过的说法考一次。若出现“错、对、错、对、对、对”，首次答对是第 2 次，连续三次答对的结束点是第 6 次。到第 64 次还没达标就记 65，同时报告未达标率。这是算例。65 是记分上限。</p>
<p><b>进入下一阶段的建议条件</b>　A 比 B 平均至少多用 2 次曝光，至少 10/12 个新世界同向。还要确认 A 比 C 慢。前八轮在同一刚学完的状态分别走两种间隔，A 要出现净损失回升，且平均回升大于 B。</p>
<h2 id=b>第二阶段　隔开哪一笔更新？</h2>
<div class="kicker planned">E04　拟议设计　/　尚未运行</div>
<p>从原有单头模型开始，只在第二层改变一种更新的归属。O-X 保留对公共线索的读取，隔开从它写向其余输出的更新。K-H 隔开写到常用键方向的更新。其他参数继续共享训练。</p>
<p>举例说，常规木工读第 0、1 位专家，例外木工读第 2、3 位。指定的那部分更新互不传递。其他共享更新仍可能帮助或伤害对方。门使用人工规则表，尚不能直接用于真实文本。</p>
<h3>先查原因，再看共同学习</h3>
<p>E04a 先检查单题。如果拆分让 A 和 B 的差距缩小，须单独确认 A 是否变快。E04b 回到常规预热起点。42 道例外共同训练，每大轮各出现一次，最多 64 轮。42 题等频，合计占 2.5%。</p>
<div class=widget id=practice hidden><div class="kicker planned">计分算例　/　没有使用新实验数据</div>
<p>假设共享模型在 A 用 30 次、B 用 20 次。拆分后差距都缩小了 8 次，哪一种才支持节省曝光？</p>
<div class=toolbar><button data-case=0 aria-pressed=true>情形一</button><button data-case=1 aria-pressed=false>情形二</button></div>
<output id=interpret aria-live=polite></output></div>
<p>两候选分别与共享、局部半步、随机分组、保留门负载的错配、随机方向、能量匹配方向和整块拆分比较。确认组按世界配对。若对照能追平，优先考虑更简单的解释。</p>
<h2 id=review>审核时先定下这四件事</h2>
<p>勾选只作个人阅读标记。页面不提交、不保存，也不授权实验。</p>
<form><label><input type=checkbox>是否接受连续三次答对、最多 64 次的定义，未达标一并计入？</label>
<label><input type=checkbox>是否接受每轮只换 3/39 句，职业和默认物品一起变？</label>
<label><input type=checkbox>是否先单独检验 O-X 与 K-H，按能量选八对方向，暂用人工分组？</label>
<label><input type=checkbox>是否接受共同训练平均省 2 次、至少 10/12 个世界更快，且常规和整体损失增加不超过 0.01 nat，常规及例外准确率下降不超过 1 个百分点？</label>
<button type=reset>复原本页</button></form>
<p>若要把收益归给定向拆分，还需分别通过机制和对照检查。详细阈值与停止条件以两份 Protocol 第 15 节为准。尚未获得新结果。</p>
<footer><b>资料与复核</b><p>问题 08 的 E08、E07、E06 依次对应 v5-thresholds.csv、roster-ramp-paired.csv、qa3-endpoints.csv。问题 12 的 E01 取 paired.csv 的 o、ALL、equal、a0 行。E02 用 single_head_results/long 下的 start_groups、start_rules、retention、one_step 和 decomposition 表。图使用 O 的 shared、split 两列乘 1,000。图中单位是 0.001 nat。数据版本 b32f60b8。研究方案 E03、E04 版本 0.2，均待审核。</p></footer>
</main><script>
const $=id=>document.getElementById(id);
function pick(key){
 const items={a:['其他镇的木工领取锤子。','每格一句。实心棕色是重复的常规关系。灰色是两组共用的句子。'],b:['同一来源镇，改成另一职业领取其常规物品。','空心棕色是换过的三句。实际替代职业按规则预先固定。'],c:['不做任何间隔更新。','虚线格表示跳过的位置。此时只做目标学习。']};
 $('sentence').textContent=items[key][0];$('legend').textContent=items[key][1];
 $('batches').innerHTML=[1,2,3].map(n=>'<div class=row><span>第 '+n+' 批</span><div class="batch '+({a:'',b:'alt',c:'blank'}[key])+'">'+'<i></i>'.repeat(13)+'</div></div>').join('');
 document.querySelectorAll('[data-group]').forEach(el=>el.setAttribute('aria-pressed',el.dataset.group===key));
}
function mode(i){
 $('interpret').textContent=['拆分后 A 用 22 次，B 用 20 次。A 自己省了 8 次，值得核对损失回升是否也缩小。','拆分后 A 用 30 次，B 用 28 次。A 一次也没省。两组靠近只是因为 B 更慢。'][i];
 document.querySelectorAll('[data-case]').forEach(el=>el.setAttribute('aria-pressed',+el.dataset.case===i));
}
document.querySelectorAll('[data-group]').forEach(el=>el.onclick=()=>pick(el.dataset.group));
document.querySelectorAll('[data-case]').forEach(el=>el.onclick=()=>mode(+el.dataset.case));
document.querySelector('form').onreset=()=>{pick('a');mode(0)};
pick('a');mode(0);$('practice').hidden=false;$('experiment').hidden=false;
</script></html>'''
(here/'index.html').write_text(html.replace('FIGURE',pic)+'\n')
