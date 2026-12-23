const path=require('path'),fs=require('fs');
const {page}=require(path.resolve('.agents/skills/visual-research-explanation/scripts/report.cjs'));
const root=process.env.A+'/results/',dst=process.env.F;
const read=name=>JSON.parse(fs.readFileSync(root+name+'.json','utf8'));
const steps=[1000,50000,1422500];
const stage=s=>s.toLocaleString('en-US');
const stats=steps.map(s=>read('stats_'+s)), q=steps.map(s=>read('q3_'+s)),info=steps.map(s=>read(s));
const native=steps.map(s=>read('native_'+s));
const ref=JSON.parse(fs.readFileSync(process.env.A+'/references.json','utf8'));
const fmt=(x,d=3)=>x.toFixed(d).replace(/^-0\.000$/,'0.000');
const metric=(r,k)=>r.metrics[k].mean;
const val=(v,scale=1000,d=3)=>fmt(scale*v.mean,d)+' ['+fmt(scale*v.lo,d)+', '+fmt(scale*v.hi,d)+']';
const fig=name=>'<figure><div class="scroll" tabindex="0">'+fs.readFileSync(dst+'/'+name+'.svg','utf8')+'</div></figure>';
const table=(labels,rows)=>'<div class="scroll" tabindex="0"><table><thead><tr>'+labels.map(l=>'<th>'+l+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const buttons='<div class="controls" hidden>'+steps.map((s,i)=>'<button data-i="'+i+'" aria-pressed="'+(i==2)+'">第 '+stage(s)+' 步</button>').join('')+'</div>';
const body='<small>创智 A1　/　本机冻结测量　/　单层共享四轮</small><h1>局部更相似，深层的值就更好压吗？</h1>'+
'@@lead@@'+
'<h2>一　固定同一个模型，沿四轮计算往后看</h2><p>R1 到 R4 依次运行同一个单头注意力和前馈层，每一轮用当前隐藏状态重新计算 K 和 V。权重矩阵相同，输入会变。保留同一篇文章开头 256 个正文词的历史，在其中一轮压缩 V，然后预测后续 64 个真实目标。其他轮的历史和全部历史 K 都保持原样。</p>'+
'<p>从左到右分别看能量分散在多少个方向、相邻分组多捕获多少能量、统一保留 256 个主坐标会多损失多少。右图越低越好。</p>'+fig('depth')+
'<p>有效维度采用参与率。每篇对 256 个 V 去除各自的文档均值，再将特征值之和的平方除以特征值平方和。均匀分布在 20 个正交方向时，结果就是 20。单篇上限为 255。跨篇合并后只减一次总体均值，包含文章间差异，不能和单篇混用。</p>'+
'<h2>二　同一深度，换一种压法会怎样？</h2><p>切换训练步数，比较每种方法内部的四轮。表中预测损伤以千分之一 nat / 目标为单位。0 表示与未压缩模型相同，越小越好。PCA 的数字表示逐词保留的主坐标个数。三位量化保留全部 1,024 个坐标，先做固定正交旋转再逐行编码。</p>'+fig('contrast')+'<p>上图以零为界，点在右边表示第 4 轮更怕压缩。每列单独标尺。PCA 528 是等预算局部共享的主对照，256、768 是预设的宽松或紧缩预算，三位量化是看到近期降维结果后追加的检验。</p>'+buttons+
stats.map((s,i)=>'<section class="arm" id="arm'+i+'"><h3>第 '+stage(steps[i])+' 步　·　原始续写 NLL '+fmt(s.base,5)+'</h3>'+
table(['轮次','篇内维度','跨篇维度','跨篇 90% 维数','局部增量','PCA 256','PCA 528','PCA 768','三位量化'],s.rounds.map((r,j)=>['R'+(j+1),fmt(metric(r,'pr'),1),fmt(info[i].eval[j].pr,1),info[i].eval[j].d90,fmt(metric(r,'x')*100,2)+'%',...['A256','A528','A768'].map(k=>fmt(metric(r,k+'_delta')*1000)),fmt(q[i][j+1+'_delta'].mean*1000)]))+
'<p>R4 相对 R1 多损失多少？正值表示末轮更难压。括号内是文章配对 95% 区间。</p>'+
table(['PCA 256','PCA 528','PCA 768','三位量化'],[[...['A256','A528','A768'].map(k=>val(s['4minus1'][k+'_delta'])),val(q[i]['4minus1_delta'])]])+
'<p>同一存储预算下，把 A 方案的逐词坐标换成 B 方案的局部均值。下表后三列依次比较预测损伤和两种收益，单位仍为千分之一 nat / 目标。收益为正才支持相邻共享。</p>'+
table(['轮次','相邻共享 B 增损','A − B，胜过逐词','C − B，胜过交错'],s.rounds.map(r=>['R'+r.r,val(r.metrics.B_delta),val(r.metrics.G_delta),val(r.metrics.L_delta)]))+'</section>').join('')+
'<p>不同方法的预算各不相同。每个词的原始 FP16 V 需要 2,048 字节。PCA 256、528、768 分别为 512、1,056、1,536 字节。三位码和 FP16 尺度合计 386 字节。只比较所改轮次的动态 V 字节，固定基底、均值、旋转、K 和其他轮都另计。</p>'+
'<h2>三　局部均值到底帮到了哪一步？</h2><p>固定 256 个正文词。A 逐词保存前 528 个主坐标。B 和 C 逐词保存前 512 个，再把其余坐标每 32 个词存一个均值。B 用连续的 32 个词，C 用每隔 8 个位置取一个词的方式交错分组。三种方法均用 270,336 字节。这里的局部增量 X 是 B 和 C 的组均值相对整篇均值的能量之差，除以原始 V 总能量。</p>'+
'<p>看最晚的权重。每列的点是交错组减相邻组的误差，越靠右，相邻分组越有利。横线跨过零，说明当前证据还无法区分。各列尺度独立。</p>'+fig('shared')+
'@@common@@'+
'<details><summary>同一轮内部，X 大的文章是否更值得共享？</summary><p>固定 R4，每阶段单独按文章的 X 排序，比较最高和最低各 256 篇文章的平均收益差。正值表示 X 较高组获益更多。区间在两组内分别重抽，固定原分组。分半列用独立的两批 512 篇各自重新排序。这里检验预测关联，文章性质仍可能混杂。</p>'+
table(['训练步','A − B 的高低组差','C − B 的高低组差','C − B 差，分半'],stats.map((s,i)=>{let gr=s.rounds[3].groups;let show=v=>val({...v,mean:v.gap});return [stage(steps[i]),show(gr.x_G_delta),show(gr.x_L_delta),gr.x_L_delta.halves.map(v=>fmt(v*1000)).join(' / ')]}))+'</details>'+
'<h2>核验与边界</h2><p>三份权重属于同一轨迹。第 1,000、50,000 步取自固定四轮的共同主干，第 1,422,500 步来自 A1 续训。先在本机按原训练程序的 BF16 和长度 4,096 复算 1,024 段的损失。下表使用 4,194,304 个目标，和主测续写的 65,536 个目标分开。</p>'+
table(['训练步','训练 token 数','创智日志 NLL','本机 NLL','绝对差'],steps.map((s,i)=>[stage(s),stage(info[i].tokens),fmt(ref[s],6),fmt(native[i].loss,6),fmt(Math.abs(native[i].loss-ref[s]),6)]))+
'<p>主测选取 DCLM 留出文章，按 EOT 分段，256 篇校准 PCA，另 1,024 篇测试。EOT 单独保留，正文 1–256 为历史，输入第 257–320 个词，预测第 258–321 个词。逐次只改变一轮的历史 V，之后的隐藏状态和后续计算照常更新。使用 FP32 计算与 FP16 动态编码。95% 区间按文章重抽 4,000 次，未对多重比较校正。</p>'+
'<p>这是冻结干预。不同轮次距离最终预测的路径长度也不同。单个头、一个训练轨迹无法代表所有模型。没有测部署吞吐或总显存，也不能直接外推到恒杰 V6。</p>'+
'<footer>项目记录　1220_a1_depth · rounds.csv · stats_*.json · q3_*.json · native_*.json<br>面板 SHA256　<code>'+info[0].panel_hash+'</code></footer>';
const css='main{width:min(100% - 2rem,1090px)}p{max-width:50em}.scroll svg{min-width:1000px}table{width:100%;font-size:16px}th,td{text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}.controls button{margin:.3em .5em .3em 0}h2{margin-top:1.6em}.arm{margin-top:.7em;padding:.4rem 0}.lead{border-left:4px solid #00796f;padding:.8em 1em;background:#eff8f6}details{margin:1.5em 0}';
const script='const c=document.querySelector(".controls"); c.hidden=false;function pick(i){document.querySelectorAll(".arm").forEach((v,j)=>v.hidden=j!==i); c.querySelectorAll("button").forEach((b,j)=>b.setAttribute("aria-pressed",j===i))}c.querySelectorAll("button").forEach((b,j)=>b.onclick=()=>pick(j));pick(2)';
const intro=JSON.parse(fs.readFileSync(path.join(__dirname,'notes.json')));
fs.writeFileSync(dst+'/index.html',page({title:'A1 循环深度、有效维度与 V 压缩',body:body.replace('@@lead@@',intro.lead).replace('@@common@@',intro.common),css,script}));

