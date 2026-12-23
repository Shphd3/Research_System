"""Offline teaching figures and reader. Run in Research_System."""
import html,json,subprocess,hashlib,base64,math
from pathlib import Path
out=Path(__file__).resolve().parent
prior=out.parent/'v7_v8'
refs=json.loads((prior/'sources.json').read_text())
repo=Path('Projects/small_model')
assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==refs['commit']
v=repo/'users/HengjieCao/code/loop/v8_v9'
def load(p):
 assert refs['files'][str(p)]==hashlib.sha256(p.read_bytes()).hexdigest()
 return p.read_bytes()
cfg=json.loads(load(v/'results_v8/W4_8k_W512_bs32_lr18.json'))['cfg']
source=load(v/'model_v8.py').decode()
image=base64.b64encode(load(v/'loop_v8_1_1024_arch.png')).decode()
assert [cfg[k] for k in ('n_heads','n_kv_heads','head_dim','kv_rank','ngram','hash_rows','hash_dim','d_model','n_routed','top_k','d_shared','stride','vocab','swa_window')]==[16,4,128,0,3,131072,64,1024,768,8,1280,1,50304,512]
assert 'self.gates[s_idx](xf)' in source and 'self.ffn(xf, step_idx=t, shared_stage_idx=self.shared_stage_map[t])' in source
assert cfg['shared_stage_map']==[0]*4+[1]*3+[2]*3 and cfg['kv_refresh_loops']==[1,2,4,6]
assert cfg['swa_loops']==[0,1,2,3,5,6,7,8]
assert refs['example']['matrix']['hash_rows']==[3701,68794] and refs['example']['military']['hash_rows']==[36141,108544]
ink='#15314c';slate='#405c73';blue='#144f96';pale='#edf4fd';sea='#006656';mint='#e2f6f0';rust='#944113';sand='#fef1df'
def start(n,h,t):
 global parts,name
 name=n
 parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{h}" viewBox="0 0 1000 {h}" role="img" aria-label="{t}"><defs><marker id="arr{n}" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z" fill="{slate}"/></marker></defs><rect width="1000" height="{h}" fill="white"/><g font-family="Arial, DejaVu Sans, sans-serif">']
 text(24,37,t,25,ink,700,False)
def text(x,y,t,size=19,c=ink,b=400,mid=True,ident=''):
 parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{b}" fill="{c}" text-anchor="{"middle" if mid else "start"}" '+(f'id="{ident}"' if ident else '')+'>'+html.escape(t)+'</text>')
def rect(x,y,w,h,fill,color='none',id='',r=8):
 parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{color}" stroke-width="1.4" '+(f'id="{id}"' if id else '')+'/>')
def arrow(p,tip=True):
 parts.append(f'<path d="{p}" stroke="{slate}" fill="none" stroke-width="1.7" stroke-linejoin="round" '+(f'marker-end="url(#arr{name})"' if tip else '')+'/>')
def save():
 s=''.join(parts)+'</g></svg>'; (out/(name+'.svg')).write_text(s);return s
start('gqa',344,'GQA in one V8.1 layer: 16 query heads share 4 KV heads')
text(25,68,'One group shares keys and values across four queries. Each query computes its own attention weights.',17,slate,400,False)
for k in range(4):
 x=27+240*k
 rect(x,91,224,51,pale,blue)
 text(x+112,123,'KV head '+str(k+1),20,blue,700)
 for j in range(4):
  xx=x+j*56+4
  arrow(f'M{x+112} 142V159H{xx+24}V177')
  rect(xx,179,48,39,mint,sea)
  text(xx+24,205,'Q'+str(k*4+j+1),17,sea,700)
text(27,257,'Two heads in group 1',18,ink,700,False)
text(27,282,'Illustrative weights',16,slate,400,False)
text(27,308,'Two visible tokens',16,slate,400,False)
for j in range(2):
 y=238+j*46
 text(277,y+24,'Q'+str(j+1),18,sea,700)
 w=630/(1+math.exp(-1 if j==0 else 1))
 rect(311,y,630,33,sand,r=4)
 rect(311,y,w,33,blue,id=f'wt{j}',r=4)
 text(319,y+23,'matrix',17,'white',600,False)
 text(882,y+23,'rank',17,rust,600,False)
gqa=save()
start('experts',400,'Ten routers select from one pool of 768 routed experts')
text(25,67,'Each loop selects eight routed experts per token and also evaluates one stage-specific shared expert.',17,slate,400,False)
X=lambda i:155+86*i
for a,b,st in [(0,0,'Entry'),(1,3,'Stage A'),(4,6,'Stage B'),(7,9,'Stage C')]:
 rect(X(a)-39,85,86*(b-a)+78,33,'#edf2f6')
 text((X(a)+X(b))/2,108,st,17,slate,700)
for a,b,g in [(0,3,0),(4,6,1),(7,9,2)]:
 rect(X(a)-39,133,86*(b-a)+78,42,mint,sea,id=f'sh{g}')
 text((X(a)+X(b))/2,160,'Shared expert '+str(g),18,sea,700)
for i in range(10):
 x=X(i)
 rect(x-34,199,68,33,'#eef3f7',id='loop'+str(i))
 text(x,222,'L'+str(i),17,ink,700)
 arrow(f'M{x} 199V177')
 arrow(f'M{x} 232V251')
 rect(x-34,253,68,38,pale,blue,id='rt'+str(i))
 text(x,279,'R'+str(i),18,blue,700)
 arrow(f'M{x} 291V310')
for y,t in [(159,'Shared'),(222,'Input'),(279,'Router'),(339,'Routed')]:text(22,y,t,17,slate,700,False)
rect(116,312,852,42,blue)
text(542,339,'Same parameters for expert E17 in every loop that selects it',18,'white',700)
text(24,384,'Arrows show which experts can be called. The two outputs are added to the residual stream.',17,slate,400,False)
experts=save()
content="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>从一个词元读懂 V8.1 与 Qwen3</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#1a3348;background:#f2f6f9;font:17px/1.76 system-ui,"Noto Sans CJK SC",sans-serif}main{max-width:1090px;margin:auto;padding:8px 16px 44px}section,header{padding:22px 30px;border-radius:16px;border:1px solid #d5e1eb;margin:18px 0;background:white}header{border-top:5px solid #16579c}.tag{color:#00675c;font-size:15px;font-weight:700}h1,h2,h3{line-height:1.4;margin:12px 0}h1{font-size:clamp(25px,4vw,35px)}h2{font-size:24px}h3{font-size:19px;color:#025d55;margin-top:24px}p{margin:10px 0}b,strong,summary{color:#114d89}summary{cursor:pointer;font-weight:650}details{margin:13px 0}nav{display:flex;gap:4px 20px;flex-wrap:wrap}a{color:#135697;text-underline-offset:4px}table{border-collapse:collapse;width:100%;margin:14px 0;font-size:16px}td,th{border-bottom:1px solid #d4dee7;padding:9px;text-align:left;vertical-align:top}th{background:#eef4fa}form:not([hidden]){display:flex;gap:9px 14px;flex-wrap:wrap;align-items:center;background:#f0f5fa;padding:12px;border-radius:10px}button,select{font:inherit;color:#104774;border:1px solid #abc3d7;border-radius:7px;padding:2px 10px;background:#fff;cursor:pointer}button:hover{background:#d8ebfc}input,select{vertical-align:middle}input{width:145px}code{font-size:.93em;overflow-wrap:anywhere;color:#154a71}.eq,.plot{overflow:auto;margin:14px 0}.eq{background:#f2f6fa;padding:12px 15px;font:19px/1.6 Georgia,serif;white-space:nowrap}.plot svg{display:block;width:100%;min-width:800px;height:auto}.note,.sources{color:#435f74;font-size:15px}.point,output{display:block;padding:12px 16px;background:#e9f8f5;border-left:4px solid #047968;margin:12px 0}.note{margin-bottom:4px}.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,280px),1fr));gap:12px;margin:12px 0}.pair div{background:#edf4fc;padding:14px 18px;border-radius:8px}.pair div:nth-child(2){background:#fef3e5}.sources{overflow-wrap:anywhere}img{width:100%;min-width:1100px;display:block} @media(max-width:680px){main{padding:2px 6px}section,header{padding:14px;border-radius:10px;margin:9px 0}td,th{padding:6px;font-size:14px}body{font-size:16px}h2{font-size:21px}}
</style><main>
<header><div class="tag">架构精读　/　Loop V8.1-1024 · W512</div><h1>跟着一个 rank，看模型怎样读历史、选专家</h1>
<p>先读 <i>the matrix rank</i>。模型要用三个词元的信息预测接下来的词元。把中间的 <i>matrix</i> 换为 <i>military</i>，末尾的 <i>rank</i> 完全相同。两种语境从哪一步开始能够产生不同的向量？</p>
<p><b>读图时记住三种共享。</b> 在同一层，四个查询头共用一份 KV。在最后四轮，四个读取层共用 L6 写入的记忆。在专家端，十个路由器都能选择同一个专家。</p>
<nav><a href="#in">词组输入</a><a href="#loop">跨轮状态</a><a href="#gqa">查询和 GQA</a><a href="#swa">可见范围</a><a href="#v">双路与缓存</a><a href="#moe">专家池</a><a href="#end">输出</a><a href="#map">原图</a></nav>
<table><thead><tr><th>对照项</th><th>Qwen3-0.6B</th><th>恒杰 V8.1</th></tr></thead><tbody>
<tr><td>隐状态与查询宽度</td><td>1024 → 2048</td><td>1024 → 2048</td></tr>
<tr><td>层和写入</td><td>28 层，28 次写入</td><td>10 轮，5 次写入</td></tr>
<tr><td>查询头 / KV 头</td><td>16 / 8</td><td>16 / 4</td></tr>
<tr><td>词位选择</td><td>全局因果</td><td>8 轮局部，2 轮全局</td></tr>
<tr><td>逐词加工</td><td>每层独立的稠密 SwiGLU</td><td>每轮选 8 个路由专家，另有阶段共享专家</td></tr>
</tbody></table><p class="note">千问的对照采用 <a href="https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json">0.6B 官方配置</a>和<a href="https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py">参考实现</a>。为理解稀疏专家，在末节另对照 30B-A3B。结构对照不衡量模型质量。页面的数值演示均为手算或配置推导。</p></header>
<section id="in"><div class="tag">01　/　图 A 左上</div><h2>词元查表后，如何加入两个词和三个词的组合？</h2>
<p>两版都先把词元 ID 映成 1024 维向量。千问用这个向量进入第一层。恒杰在这之前又加一次短语查表。以下例子采用项目中的 GPT-2 分词表，千问有自己的词表。</p>
<form id="lex" hidden><label>切换前文 <select id="word"><option>matrix</option><option>military</option></select></label><button type="reset">复原</button></form>
<output id="lexout">the matrix rank　词元编号 1169、17593、4279。末词元的二元组查表第 3701 行，三元组查表第 68794 行。</output>
<table><thead><tr><th>末词元相同</th><th>二元组地址</th><th>三元组地址</th></tr></thead><tbody><tr><td>the matrix rank</td><td>3701</td><td>68794</td></tr><tr><td>the military rank</td><td>36141</td><td>108544</td></tr></tbody></table>
<p>哈希算出地址，地址对应的 64 维向量由训练学习。二元与三元组各占 65,536 行。加起两个向量并除以 √2，投影到 1024 维，再乘可学习标量 λ 加回原嵌入。λ 初始为 0.5。</p>
<div class="eq">xᵢ = E[idᵢ] + λ W<sub>lex</sub> ( H[bᵢ] + H[cᵢ] ) / √2</div>
<p>第一个词元没有二元或三元组，第二个只有二元组。缺少的查表项取零。哈希地址可能碰撞。例中两处 rank 有机会从 L0 的 V₀ 起就不同，模型是否真的分清了两个词义还需行为证据。</p>
<details><summary>如何复算查表地址？</summary><p>令词表容量 N = 50,304。二元键为上个编号乘 N 再加当前编号。三元键还要加上上个编号乘 N²。源码按整数执行 <code>z = (key ^ (key &gt;&gt; 16)) * 0x45D9F3B</code>，再算 <code>(z ^ (z &gt;&gt; 16)) % 65536</code>。给三元地址加 65536。地址映射固定，梯度更新表内向量、投影和 λ。</p></details>
</section>
<section id="loop"><div class="tag">02　/　图 A 紫色横条</div><h2>每轮之后，哪些结果进入下一轮？</h2>
<p>L0 的注意力参数独立，写下 K₀、V₀，仅用一条 Value 路径。接下来 L1–3、L4–6、L7–9 分 A、B、C 三段，每段内共享主要注意力投影。三段的投影彼此不同，C 段没有 K、V 投影。</p>
<div class="pair"><div><b>Loop Residual</b><br>L6 的最终状态直接成为 L7 的起点。每个子层只计算一份要加回去的更新。相同阶段重复调用参数时，输入已发生变化。</div><div><b>TokMix-V2 Dual</b><br>L7 还能从同一词位的原始输入、L0 到 L6 输出里再取一份加权和。注意力和专家各自学一套混合权重，不会在这一步把 rank 与 matrix 两个位置相加。</div></div>
<div class="eq">uₜ = xₜ + Attentionₜ( Norm(xₜ + αₜ Mix<sub>attn</sub>) )<br>xₜ₊₁ = uₜ + MoEₜ( Norm(uₜ + βₜ Mix<sub>ffn</sub>) )</div>
<p>式中省略注意力对 KV 的读取。<b>RMSNorm</b> 用向量均方根把数值尺度调到相近范围，再施加可学习的通道缩放。两条 Mix 都读本轮开始时的历史列表。专家主输入 u 已含本轮注意力更新。完整一轮结束后才追加一份归一化状态。</p>
<details><summary>TokMix 具体怎样加权？</summary><p>L7 开始时有 8 份同位历史状态。对每份单位均方根状态，计算它与当前轮可学习向量的内积，除以 √1024 再加来源偏置。沿深度做 softmax，权重再乘以来源数 8。按这些权重求和，乘 α 或 β 后注入。L0 没有这个注入步骤。</p></details>
</section>
"""
content+="""
<section id="gqa"><div class="tag">03　/　图 B 上部</div><h2>一份 KV 怎样给四个查询头用？</h2>
<p><b>Over-Parameterized Attention</b> 在这张图里指注意力内部的查询宽度高于残差宽度。输入 1024 维，乘 W<sub>Q</sub> 得到 2048 个数，再拆为 16 份，每份 128 维。写入时 K 和原始 V 则各得到 512 个数，各拆成 4 份。千问 0.6B 的查询同样宽，KV 各拆成 8 份。线性扩展本身不保证新增语义。</p>
<p>在一个固定层，图中 Q1–Q4 共享同一个 KV 头。Q1 等编号表示头号。观察图下两根条，两个查询头使用相同的键和值，对两个词位的分配可以相反。</p>
<div class="plot">%%GQA%%</div>
<p><b>QK-RMSNorm</b> 分头调节 Q 和 K 的尺度。<b>RoPE</b> 旋转 Q、K，让两者的点积受相对位置影响。原始 V 不做这两步。<b>Per-loop focal scale</b> 在旋转后只乘 Q。每轮每个查询头各学一个正标量，同一轮同一头的所有词位共用它。</p>
<div class="eq">score(i, j) = s<sub>t,h</sub> ⟨qᵢ, kⱼ⟩ / √128　　 A(i, ·) = softmax(visible scores)</div>
<p>教学算例只保留 matrix、rank 两个位置。先令两头的基础分数分别为 [1, 0] 和 [0, 1]。拖动滑块只改 Q1 的缩放，Q2 保持原状。看图中蓝条长度和下面的百分比。</p>
<form hidden id="foc"><label>Q1 缩放 <input id="fac" type="range" min=".2" step=".1" max="2" value="1"></label><button type="reset">复原</button></form>
<output id="probs">缩放 1.0　Q1 给 matrix 73.1%，给 rank 26.9%。Q2 给 matrix 26.9%，给 rank 73.1%。</output>
<p>正标量会改变权重的集中度，在固定 Q 方向、K、可见集合时保持分数的排序。若最高权重的位置变了，单凭这项缩放无法解释。V8.1 仅在 L0 还会用 <code>12 tanh(score / 12)</code> 平滑限制极端分数。词表预测在最后才做。</p></section>
<section id="swa"><div class="tag">04　/　图 A 窗口与 KV 行</div><h2>第 801 个词元，能读到第 201 个吗？</h2>
<p>两者相距 600 个词元。全局因果注意力看当前位置及此前所有位置。窗口 W 的滑动注意力只看满足 0 ≤ 距离 &lt; W 的位置。两者都看不到未来。可见不保证有用，无法直接读到也不排除较早计算已经传来证据。</p>
<form id="mask" hidden><label>轮次 <select id="t">%%LAYERS%%</select></label><label>窗口 <select id="w"><option>512</option><option>1024</option></select></label><label>词位距离 <input type="range" id="d" value="600" min="0" max="800"></label><button type="reset">复原</button></form>
<output id="range">L8 复用 K6、F6，局部窗口 512 可直接读第 290 到 801 个词元，读不到第 201 个。换到 L9 可以直读。</output>
<table><thead><tr><th>读取层</th><th>KV 来源</th><th>直接可见范围</th></tr></thead><tbody>%%SWA%%</tbody></table>
<p>Hybrid SWA 的 4∶1 是每四轮局部接一轮全局。GQA 的 4∶1 是四个 Q 头共用一组 KV。L8 切到 L9 时，窗口和 Q 都会变，KV 不会变。</p></section>
<section id="v"><div class="tag">05　/　图 B 中部与下部</div><h2>一个词位上融合 V，跨词位时读取 V</h2>
<p><b>历史 Value 融合。</b> 以 L6 为例。写入时针对同一个词位、同一个 KV 头，从当前输入计算五个权重，softmax 后加权同位的五个原始 V，得到一个 F₆。权重因词位、KV 头而异。K 直接换成 K₆。L3 与 L5 没写，列表中没有 V₃、V₅。</p>
<div class="eq">F₆ = α₀V₀ + α₁V₁ + α₂V₂ + α₄V₄ + α₆V₆　　 Σα = 1</div>
<p><b>Dual-V。</b> 到 L8，当前查询头通过 Q₈ 和 K₆ 得到跨词位权重 A₈。用它加权两份内容。V₀ 直读也用 K₆ 定位。同一头两路选中的位置比例完全相同。</p>
<div class="eq">r = RMSNorm(A₈ V₀)　　 f = RMSNorm(A₈ F₆)<br>Δx = W<sub>O</sub> [ ρ ⊙ (g ⊙ r) + o ⊙ ((1 − g) ⊙ f) ]</div>
<p>括号表示各头展平后的合并。Pre-O Y-Norm 分别归一化读出。Query Gate 由当前归一化输入生成每头一个 g，分别给两路 g 和 1−g。直读路还有本轮可学习的通道缩放 ρ。融合路还有用 1024 → 64 → 2048 的低秩网络生成的输出门 o。合并后用同一个 W<sub>O</sub> 从 2048 维投回 1024 维，再和原状态相加。门的 64 维与缓存维度无关。</p>
<h3>同一层内到底省了哪一维？</h3><p>每个词位，每个写入槽，只算一份 K 和一份有效 V。每个数按 BF16 两字节算。完整保留全部位置，忽略临时空间、批量和系统开销。</p>
<table><thead><tr><th>结构</th><th>单槽 / 词元</th><th>槽数</th><th>全模型 / 词元</th></tr></thead><tbody><tr><td>假设 16 头各自存 KV</td><td>8 KiB</td><td>视架构而定</td><td>只作单层参照</td></tr><tr><td>Qwen3-0.6B</td><td>4 KiB</td><td>28</td><td>112 KiB</td></tr><tr><td>V8.1</td><td>2 KiB</td><td>5</td><td>10 KiB</td></tr></tbody></table>
<p>单槽字节数 = 2 个张量 × KV 头数 × 128 × 2 字节。V8.1 的五槽是 (K₀,V₀)、(K₁,F₁)、(K₂,F₂)、(K₄,F₄)、(K₆,F₆)。读取时可把 V₀ 和 F₆ 临时拼接，V₀ 只需常驻一份。L7–L9 不新增槽。每个词位在生成完最后的融合值之前仍需本词位的原始 V。</p>
<p class="point">GQA 省头，跨轮复用省槽，SWA 限制直接可读的词位。K₆、F₆ 在 L6 虽只局部读，L9 还要全局用它们。即使实现了滑窗缓存，也不能按 L6 的窗口直接丢掉更早位置。此配置 kv_rank = 0、stride = 1，没有启用 MLA 或合并相邻词位。上述容量按手册推算，未实测推理显存。</p>
</section>
"""
content+="""
<section id="moe"><div class="tag">06　/　图 C</div><h2>谁在选专家，谁在跨轮复用？</h2>
<p>从图中灰色的 L7 看起。往上，固定运行绿色的共享专家 2。往下，R7 会从同一套 768 个专家中选 8 个。再看 L8，它会换路由器，候选专家池保持不变。</p>
<div class="plot">%%EXPERTS%%</div>
<form id="routers" hidden><label>查看轮次 <select id="rt">%%LAYERS%%</select></label><button type="reset">复原</button></form><output id="which">L8 用 R8 选择 8 个路由专家，另算共享专家 2，由 L8 自己的门控制。全局共有 768 个候选。</output>
<p><b>带偏置选人，按原得分加权。</b> 路由器将 1024 维专家输入映到 768 个分数，逐个做 sigmoid。加上全局负载均衡偏置后，取前 8 名。计算输出权重时，取这 8 个专家的原始 sigmoid 分数，除以它们的和。训练时偏置依据使用频率调整，帮助均衡负载。</p>
<p><b>专家怎样加工？</b> 每个专家是一个 SwiGLU 前馈网络。同一向量经过两条投影，一条经过 SiLU 后与另一条逐元素相乘，再投影回 1024 维。路由专家内部宽度 768，阶段共享专家内部宽度 1280。共享专家有独立的逐轮标量门，不占八个名额。</p>
<div class="eq">xₜ₊₁ = uₜ + Σ<sub>e∈Top8</sub> wₑ Eₑ(zₜ) + gₜ(zₜ) S<sub>stage</sub>(zₜ)</div>
<p>若 L2 和 L8 都选到 17 号路由专家，用的是同一套参数。两轮输入通常不同，输出仍可不同。图中的示例专家编号没有代表任何已测的语义专长。</p>
<p><b>对照千问。</b> 0.6B 为稠密模型，所有词元都过本层的一套前馈网络。<a href="https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json">Qwen3-30B-A3B</a> 的 48 层各有独立的 128 个路由专家，每个词元每层选 8 个。<a href="https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py#L220-L299">千问 MoE 的参考实现</a>为每层构造单独的专家模块。不同层的同号专家不共享权重。</p></section>
<section id="end"><div class="tag">07　/　最终预测</div><h2>从 1024 个数得到下一个词元的概率</h2>
<p>L9 完成后，模型对每个位置的最终状态做 RMSNorm，再用输入词嵌入矩阵的转置投到词表。图中 V8.1 配置有 50,304 个词表位置。生成时取最后位置的分数做 softmax，即得到下一个词元的分布。Qwen3-0.6B 同样共享词嵌入和词表输出权重。</p>
<p class="point">如果只把 L7 的焦距调大，能直接读到本来在窗口外的 rank 吗？不能。它只能重分配窗口内已有的注意力权重。想读远处的原始位置，需要扩大可见范围。能读到也不保证最终预测会改变。</p></section>
<section id="map"><h2>回看恒杰的蓝图</h2><div class="plot"><img alt="Loop V8.1 全部模块及其连接" src="data:image/png;base64,%%IMG%%"></div>
<div class="sources"><p>协作仓 %%COMMIT%%。主体采用 <code>users/HengjieCao/code/loop/v8_v9/results_v8/W4_8k_W512_bs32_lr18.json</code>。另一窗口版见 W4_8k_W1024_bs16_lr15。逐层推理缓存取自 12 月 22 日手册第 137 行的等价方案。示意和代码阅读都没有测量真实注意力或专家激活。</p>
<p>在 <code>model_v8.py</code> 中，查表见 503–517 和 539–543，逐位混合见 127–141，Query 缩放见 519–533，写入、读出与残差见 584–636，路由与专家见 159–256。对照千问所用官方链接放在对应段落，离线阅读无需网络。</p></div></section></main>
<script>
const $=s=>document.getElementById(s),ids=%%EXAMPLES%%,sh=%%SHARED%%;
function tie(id,draw){
 const f=$(id); f.hidden=false;f.oninput=draw;f.onchange=draw;
 f.onreset=()=>setTimeout(draw,0);draw()
}
tie('lex',()=>{let key=$('word').value,a=ids[key];$('lexout').textContent='the '+key+' rank　词元编号 '+a.ids.join('、')+'。末词元的二元组查表第 '+a.hash_rows[0]+' 行，三元组查表第 '+a.hash_rows[1]+' 行。'})
tie('foc',()=>{let s=+$('fac').value,p=1/(1+Math.exp(-s));$('wt0').setAttribute('width',630*p);$('probs').textContent='缩放 '+s.toFixed(1)+'　Q1 给 matrix '+(100*p).toFixed(1)+'%，给 rank '+(100-100*p).toFixed(1)+'%。Q2 给 matrix 26.9%，给 rank 73.1%。'})
tie('mask',()=>{let t=+$('t').value,src=[0,1,2,2,4,4,6,6,6,6][t],w=+$('w').value,d=+$('d').value,global=t===4||t===9,lo=global?1:Math.max(1,802-w);$('range').textContent='L'+t+(src===t?' 写入并读取 ':' 复用 ')+'K'+src+'、'+(src?'F'+src:'V0')+'。'+(global?'全局注意力':'局部窗口 '+w)+' 可以直读第 '+lo+' 到 801 个词元。距离 '+d+'，第 '+(801-d)+' 个词元'+(801-d>=lo?'可直接读取。':'超出窗口。')})
tie('routers',()=>{let t=+$('rt').value;for(let i=0;i<10;i++){ $('loop'+i).setAttribute('fill',i===t?'#ffdfaa':'#eef3f7');$('rt'+i).setAttribute('stroke-width',i===t?'3.5':'1.4') }for(let i=0;i<3;i++)$('sh'+i).setAttribute('stroke-width',sh[t]===i?'3.5':'1.4');$('which').textContent='L'+t+' 用 R'+t+' 选择 8 个路由专家，另算共享专家 '+sh[t]+'，由 L'+t+' 自己的门控制。全局共有 768 个候选。'})
</script></html>"""
opt=''.join(f'<option value="{t}"'+(' selected' if t==8 else '')+f'>L{t}</option>' for t in range(10))
swa=''.join(f'<tr><td>{layers}</td><td>{source}</td><td>{win}</td></tr>' for layers,source,win in [('L0','K₀、V₀','局部'),('L1','K₁、F₁','局部'),('L2、L3','K₂、F₂','局部'),('L4、L5','K₄、F₄','L4 全局，L5 局部'),('L6、L7、L8、L9','K₆、F₆','L6–8 局部，L9 全局')])
for k,val in dict(GQA=gqa,EXPERTS=experts,IMG=image,COMMIT=refs['commit'][:8],EXAMPLES=json.dumps(refs['example']),SHARED=json.dumps(cfg['shared_stage_map']),LAYERS=opt,SWA=swa).items():content=content.replace('%%'+k+'%%',val)
assert '%%' not in content
(out/'index.html').write_text(content)
