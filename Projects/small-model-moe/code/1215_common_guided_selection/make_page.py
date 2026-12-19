"""Offline replay of actual paired questions. The probabilities are never rescaled."""
import json
from pathlib import Path
import sys

def build(run,output):
    info={}
    for world in [81001,81002]:
        results=json.loads((run/'diagnosis01'/f'{world}.json').read_text())
        for kind in ['rare','regular']:
            panel=results[kind]
            info[f'{world}-{kind}']={k:panel[k] for k in ['original','example','branch','item','same_branch_mask']}
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(HTML.replace('@@DATA@@',json.dumps(info,ensure_ascii=False).replace('<',r'\u003c')))

HTML="""<!doctype html><html lang="zh-Hans"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>换一个分部，模型会跟着换答案吗？</title>
<style>
:root{--blue:#144876;--ink:#192f43;--muted:#53697c;--gold:#994804;--pale:#edf5fa;--line:#d6e2ea}
*{box-sizing:border-box}body{margin:0;font:16px/1.7 system-ui,sans-serif;color:var(--ink);font-variant-numeric:tabular-nums}
main{max-width:790px;margin:auto;padding:36px 26px 56px}h1{font-size:clamp(24px,4.5vw,33px);line-height:1.34;margin:8px 0 14px}
h2{font-size:21px;margin:23px 0 9px}p{margin:9px 0}.note,small,details{font-size:14px;color:var(--muted)}
header{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between}
label,select,button{font:inherit;font-size:14px}button,select{border:1px solid #b9ccdb;border-radius:6px;background:white;color:var(--blue);padding:8px 11px;cursor:pointer}
button[aria-pressed=true]{background:var(--blue);border-color:var(--blue);color:white}nav{display:flex;gap:6px;margin-bottom:12px;flex-wrap:wrap}
button:focus-visible,select:focus-visible{outline:3px solid #eab170;outline-offset:2px}
#q{border-left:3px solid var(--blue);background:var(--pale);padding:11px 14px;line-height:1.5}
strong{color:var(--blue)}mark{background:#fff0d9;color:var(--gold);padding:0 4px}
.row{display:grid;grid-template-columns:1fr 1fr 1fr 2.1fr;gap:6px;padding:9px 6px;border-bottom:1px solid var(--line);align-items:center}
.row.head{font-size:14px;color:var(--muted)}.right{color:var(--blue);background:var(--pale);font-weight:650}
.bars{display:flex;align-items:center;gap:7px}.bars span{min-width:65px;text-align:right}
svg{min-width:22px;width:100%;height:12px} .peak{color:var(--gold);font-weight:700}
#verdict{padding:7px 0 0;font-size:18px}#stats{margin:10px 0 15px;border-left:3px solid var(--gold);padding-left:13px}
summary{cursor:pointer;color:var(--blue);font-weight:bold}details{padding:12px 0;border-top:1px solid var(--line)}
@media(max-width:520px){main{padding:18px 13px 32px}.row{font-size:14px;grid-template-columns:.97fr .87fr .94fr 1.76fr;padding:8px 3px;gap:3px}.row.head{font-size:13px}.bars{gap:2px}.bars span{min-width:56px}#verdict{font-size:16px}button{padding:7px 9px}.note{font-size:13px}}
</style><main><header><small>小模型研究　/　E10　·　开发集实测</small>
<label id="chooser" hidden>切换样本　<select id="panel" aria-label="模型与任务">
<option value="81001-rare">81001 · 低频题</option><option value="81001-regular">81001 · 常规题</option>
<option value="81002-rare">81002 · 低频题</option><option value="81002-regular">81002 · 常规题</option></select></label></header>
<h1>换一个分部，模型会跟着换答案吗？</h1>
<p>在两个开发模型的 20,480 次留出预测里，排前四的词每次都恰好是表内四个口令。但只改分部时，第三轮按分部筛选的结果在 10,240 对题中一次也没变。</p>
<noscript><p>例题里，Dale 的瓶子用 olive，Haven 的瓶子用 amber。问任一分部，模型都答 amber。两次常规题准确率为 25.28% 和 26.76%。</p></noscript>
<section id="demo" hidden>
<h2>盯住正确记录和概率最高的词</h2>
<nav aria-label="相对原题的改动"><button data-i="0">原题</button><button data-i="1">只换分部</button><button data-i="2">只换物品</button><button id="reset">重置</button></nav>
<div aria-live="polite"><p id="q"></p>
<div class="row head"><span>分部</span><span>物品</span><span>口令</span><span>全词表概率</span></div>
<div id="records"></div><div id="verdict"></div></div>
<p class="note">浅蓝行是正确证据。棕色条标出模型首选。每条从 0 到 100%，四条合计可能不足 100%，其余概率分给词表里的其他词。</p>
<h2>同一批题上，模型有多常跟着改？</h2><div id="stats"></div>
<details><summary>查看模型看到的英文原文和样本编号</summary><p id="prompt"></p></details>
</section>
<h2>为什么损失下降了，答题却仍接近四选一？</h2>
<p>模型能把概率集中到四个口令上。它还要在四者之间选对一个。只看常规题，把这四个词的概率重新归一化，正确答案的平均损失分别为 1.411 和 1.402。四者均分时是 1.386。数值越小越好。</p>
<p>常规题原生答案准确率只有 25.28% 和 26.76%。两次均未达到 70% 的准入线，尚不能判断先选分部能否改善长尾学习。</p>
<details><summary>测量条件与来源</summary>
<p>单头共享四轮，模型宽度 96，只监督最后一个口令。每个模型训练 65,536 题。每个低频组合直接训练 32 次，常规组合 672 次。每个模型评估 6,144 道常规题和 4,096 道低频题。别名和措辞变体不独立。</p>
<p>用同一张表，原题和换分部题直接取自评价集。换物品题为开发终点的补充诊断。例子选取表序中第一对答案未变且恰好答对一问的题。并非所有问题都如此。81001 的常规题第 2202 和 2206 题两问都答对了。序号从零开始。</p>
<p>来源为 E10 v0.1 · 作业 pt-ko4j7kc4 · U 组第 1,024 步。示例概率由诊断程序在同一权重上重算。留出题的首选与远端结果全部一致。汇总取自 r02/diagnosis01 的 81001.json 和 81002.json。</p>
</details></main>
<script>
const D=@@DATA@@, el=id=>document.getElementById(id);
function pct(x){return (x*100).toFixed(2)+'%'}
function show(i){
 const a=D[el('panel').value],e=a.example,t=e.text.split(' '),p=e.probs[i],goal=e.correct[i],best=e.predictions[i];
 if(i===1)t[40]=e.other_alias;if(i===2)t[37]=e.other_item;
 const branch=t[t.indexOf(goal)-5],which=t[40],item=t[37];
 const buttons=document.querySelectorAll('button[data-i]');
 buttons.forEach((b,k)=>b.setAttribute('aria-pressed',i===k));
 el('q').innerHTML='问题　<strong>'+which+'（'+branch+'）</strong> 分部的 <strong>'+item+'</strong> 用哪个口令？';
 el('records').innerHTML=e.codes.map((word,k)=>{
 const x=k*8,hit=word===goal,top=word===best;
 return '<div class="row '+(hit?'right':'')+'"><span>'+t[x+2]+'</span><span>'+t[x+4]+'</span><span>'+word+'</span><div class="bars '+(top?'peak':'')+'"><svg role="img" aria-label="'+word+' '+pct(p[k])+'" viewBox="0 0 100 10" preserveAspectRatio="none"><title>'+word+' 的预测概率</title><desc>'+pct(p[k])+'，量程百分之百</desc><rect width="100" height="10" fill="#e1eaf0"/><rect width="'+(100*p[k])+'" height="10" fill="'+(top?'#a75616':'#396991')+'"/></svg><span>'+pct(p[k])+'</span></div></div>';
 }).join('');
 el('verdict').innerHTML='正确口令 <strong>'+goal+'</strong>　模型回答 <mark>'+best+'</mark>　'+(goal===best?'答对':'答错');
 el('stats').innerHTML='换分部的 '+a.branch.n.toLocaleString('en-US')+' 对题中，模型改了 <strong>'+a.branch.changed+'</strong> 次答案。两问都答对的有 <strong>'+a.branch.both+'</strong> 对。<br>只改物品的 '+a.item.n.toLocaleString('en-US')+' 次对照中，模型改了 '+a.item.changed+' 次答案。';
 el('prompt').textContent='原题序号 '+e.index+'，换分部题序号 '+e.paired+'。当前输入为 '+t.join(' ');
}
document.querySelectorAll('button[data-i]').forEach((b,i)=>b.onclick=()=>show(i));
el('panel').onchange=()=>show(0);el('reset').onclick=()=>{el('panel').selectedIndex=0;show(0)};
el('demo').hidden=false;el('chooser').hidden=false;show(0);
</script></html>"""
if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))
