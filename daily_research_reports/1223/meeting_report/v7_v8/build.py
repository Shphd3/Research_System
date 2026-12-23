"""Run from Research_System. Build a self-contained, read-only architecture walkthrough."""
import base64,hashlib,html,json,subprocess,csv
from pathlib import Path
out=Path(__file__).resolve().parent
repo=Path('Projects/small_model')
h=repo/'users/HengjieCao'
v=h/'code/loop/v8_v9'
d=Path('/data/250010109/MoE_Router/experiments')
f=d/'1220_pair/d384'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
assert commit=='de7c3ec9e063f94dc291a19c09a5a7b8c0cf5be6'
runs=[f/'run_base/config.json']+[v/('results_v8/'+x+'.json') for x in ['W1_lr15_base','W4_8k_W512_bs32_lr18','W4_8k_W1024_bs16_lr15']]
names=['V7-Base','V8 W1','V8.1 W512','V8.1 W1024']
cfg=[read(runs[0])['model']]+[read(p)['cfg'] for p in runs[1:]]
orig=v/'loop_v8_1_1024_arch.png'
study=Path('research/small-model-moe/main/explore/1223_native_value/overview.csv')
vocab=d/'1219_loop/hrj/gpt2-tokenizer.json'
files=runs+[orig,study,vocab,h/'code/loop/v7_arch.py',v/'model_v8.py',next((h/'docs').glob('12-22-Loop*'))]
for file in ['v7_arch.py','train_d3_v6_ceiling.py','train_qwen3_vs_loop.py']:
 p=f/'src'/file
 assert sha(p)==read(runs[0])['source_sha256'][file]
 files.append(p)
assert sha(h/'code/loop/v7_arch.py')==sha(f/'src/v7_arch.py')
def trace(c):
 assert c['body_layer_map']==[0]*3+[1]*3+[2]*3 and c['shared_stage_map']==[0]*4+[1]*3+[2]*3
 assert (c['n_loops'],c['n_kv_heads'],c['head_dim'],c['stride'],c['kv_rank'],c['aux_ntp'])==(10,4,128,1,0,0)
 writes=[0]+c['kv_refresh_loops']
 return [dict(src=max(t for t in writes if t<=i),slots=[t for t in writes if t<=i],win=c['swa_window'] if i in c['swa_loops'] else 0,write=i in writes) for i in range(10)]
tr=list(map(trace,cfg))
for i,rows in enumerate(tr):
 assert [r['src'] for r in rows]==([0,1,2,2,4,4,4,7,7,7] if i==0 else [0,1,2,2,4,4,6,6,6,6])
 assert [j for j,r in enumerate(rows) if not r['win']]==([4,7,9] if i<2 else [4,9])
 assert (cfg[i]['n_heads'],cfg[i]['d_model'],cfg[i]['n_routed'],cfg[i]['top_k'],cfg[i]['d_expert'],cfg[i]['d_shared'])==((8,384,224,3,1024,512) if not i else (16,1024,768,8,768,1280))
assert [c['swa_window'] for c in cfg]==[256,256,512,1024] and [c['ngram'] for c in cfg]==[0,0,3,3]
assert [c['seq'] for c in cfg]==[1024,1024,8192,8192]
# Verify the two example strings using the project GPT-2 BPE merges on ASCII words.
m=read(vocab)['model']
merges={tuple(q.split()):i for i,q in enumerate(m['merges'])}
def word(w):
 a=list(w)
 while len(a)>1:
  k=min(range(len(a)-1),key=lambda j:merges.get((a[j],a[j+1]),10**8))
  assert (a[k],a[k+1]) in merges
  a[k:k+2]=[a[k]+a[k+1]]
 return m['vocab'][a[0]]
def addr(k,off):
 k=(k^(k>>16))*0x45D9F3B
 return (k^(k>>16))%65536+off
ex={}
for w in ['matrix','military']:
 ids=list(map(word,['the','Ġ'+w,'Ġrank']))
 base=cfg[2]['vocab']
 pair=ids[1]*base+ids[2]
 ex[w]=dict(ids=ids,hash_rows=[addr(pair,0),addr(ids[0]*base**2+pair,65536)])
assert ex['matrix']['hash_rows']==[3701,68794] and ex['military']['hash_rows']==[36141,108544]
obs=[r for r in csv.DictReader(study.open()) if r['step']=='6000' and r['scale']=='raw' and r['fusion']=='5']
assert [r['reader'] for r in obs]==['5','6']
meta=dict(commit=commit,files={str(p):sha(p) for p in files},traces=dict(zip(names,tr)),example=ex,prior=obs)
(out/'sources.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
ink='#132f48';gray='#405b72';blue='#1455a0';teal='#006558';orange='#a94317';slate='#eaf0f6'
def start(n,height,title):
 global parts,tag
 tag=n
 parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="{height}" viewBox="0 0 1060 {height}" role="img" aria-label="{title}"><defs><marker id="tip{n}" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z" fill="{gray}"/></marker></defs><rect width="1060" height="{height}" fill="#fff"/><g font-family="Arial,DejaVu Sans,sans-serif">']
 text(24,37,title,25,ink,700,False)
def text(x,y,t,s=18,col=ink,w=400,center=True):
 parts.append(f'<text x="{x}" y="{y}" text-anchor="{"middle" if center else "start"}" font-size="{s}" font-weight="{w}" fill="{col}">{html.escape(str(t))}</text>')
def rect(x,y,w,ht,fill=slate,stroke='none',r=8):
 parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{ht}" rx="{r}" stroke="{stroke}" stroke-width="1.4" fill="{fill}"/>')
def line(path,arrow=True):
 parts.append(f'<path d="{path}" stroke="{gray}" stroke-width="2" stroke-linecap="round" fill="none" '+(f'marker-end="url(#tip{tag})"' if arrow else '')+'/>')
def save(name):
 svg=''.join(parts)+'</g></svg>'
 (out/(name+'.svg')).write_text(svg)
 return svg
start(1,399,'The final KV write moves from stage C to stage B')
X=lambda t:179+t*90
for t,n,name in [(0,1,'Entry'),(1,3,'Stage A'),(4,3,'Stage B'),(7,3,'Stage C')]:
 rect(X(t)-43,57,n*90-4,32,'#eaf1f8')
 text(X(t)+45*(n-1),79,name,17,gray,700)
for i in range(10):
 text(X(i),116,'L'+str(i),19,ink,700)
for row,idx in enumerate([0,2]):
 y=129+120*row
 text(19,y+25,['V7-Base','V8.1'][row],20,ink,700,False)
 text(19,y+51,['d = 384','d = 1,024'][row],16,gray,400,False)
 text(19,y+85,'Window',16,gray,400,False)
 for i,e in enumerate(tr[idx]):
  x=X(i);write=e['write']; s=e['src']
  rect(x-39,y,78,58,blue if write else '#e2f4ef',blue if write else '#a5d7c6')
  text(x,y+22,'Write' if write else 'Reuse',16,'white' if write else teal,600)
  text(x,y+45,'L'+str(s),18,'white' if write else teal,700)
  if not e['win']:rect(x-36,y+64,72,30,'#fff0e3')
  text(x,y+85,str(e['win'] or 'Global'),16,gray if e['win'] else orange,700 if not e['win'] else 400)
rect(X(6)-44,96,178,257,'none',orange,10)
text(19,382,'Each cell names the layer that supplied the current key and fused value. L0 supplies the initial value.',17,gray,400,False)
chart=save('schedule')
start(2,464,'L7 in V8.1 reads the memory that L6 wrote')
def box(x,y,w,ht,a,b,fg=ink,bg=slate):
 rect(x,y,w,ht,bg,fg)
 text(x+w/2,y+27,a,18,fg,700)
 text(x+w/2,y+50,b,16,fg)
box(22,70,231,68,'L6 input','Before L6 attention',blue,'#edf4ff')
box(22,193,231,68,'L6 output','After attention and MoE',teal,'#e6f6f1')
box(312,70,234,68,'Stage B writes','K6 and F6, 4 × 128',blue,'#edf4ff')
box(312,193,234,68,'Stage C queries','TokMix + norm → Q7',teal,'#e6f6f1')
box(607,126,190,80,'Position weights','Q7, K6, mask')
box(853,70,182,68,'Initial read','A7 V0',blue,'#edf4ff')
box(853,193,182,68,'Fused read','A7 F6',blue,'#edf4ff')
line('M253 104H310');line('M137 138V191');line('M253 227H310');line('M546 104H574V147H605')
line('M546 227H574V185H605')
line('M797 149H821V104H851');line('M797 182H821V227H851')
text(576,95,"K6",16,blue,700);text(574,249,"Q7",16,teal,700)
text(701,235,'16 query heads',16,gray)
text(701,257,'4 keys per position',16,gray)
line('M1035 104H1047V300H944V327');line('M944 261V300',False)
box(822,329,215,68,'Dual-V output','Gate, scale, project')
box(549,329,221,68,'Attention residual','Add to L6 output',teal,'#e6f6f1')
box(281,329,216,68,'L7 experts','TokMix + norm → MoE')
box(22,329,207,68,'L7 output','Next state for L8',teal,'#e6f6f1')
line('M822 363H772');line('M549 363H499');line('M281 363H231')
line('M137 261V291H658V327')
line('M658 397V414H125V399')
text(387,439,'MoE residual',16,gray)
text(738,439,'Batch and token axes omitted',16,gray)
detail=save('l7')
image=base64.b64encode(orig.read_bytes()).decode()
rows=''.join('<tr><td>L'+r['reader']+'</td>'+''.join('<td>'+format(float(r[k]),'.5f')+'</td>' for k in ('replace_new','restore_history'))+'</tr>' for r in obs)
body="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V7 到 V8.1，最后一份 KV 从哪里来？</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#19354a;background:#f2f5f8;font:17px/1.78 system-ui,"Noto Sans CJK SC",sans-serif}main{max-width:1140px;margin:auto;padding:30px 18px 64px}header,section{background:white;border:1px solid #d7e2ea;border-radius:18px;padding:24px 28px;margin:16px 0}header{border-top:5px solid #17539d}h1,h2,h3{line-height:1.4;margin:12px 0}h1{font-size:clamp(24px,4vw,37px)}h2{font-size:25px}h3{font-size:20px;color:#056357;margin-top:25px}p{margin:10px 0}strong,b{color:#103f79}a{color:#135597;text-underline-offset:4px}nav{display:flex;flex-wrap:wrap;gap:8px 22px;margin:16px 0}button,select{background:#fff;border:1px solid #9fb4c6;color:#183958;font:inherit;padding:4px 11px;border-radius:7px;cursor:pointer}button:hover,button[aria-pressed=true]{background:#e1f1fc}select{margin-left:6px}form:not([hidden]),.flex{display:flex;gap:14px;align-items:center;flex-wrap:wrap}.read{overflow:auto;margin:18px 0 6px}svg{display:block;width:100%;height:auto;min-width:855px}.note,small{color:#425e70;font-size:15px}.tag{font-size:14px;color:#005f57;font-weight:700;letter-spacing:.05em}.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,325px),1fr));gap:14px;margin-top:18px}.pair>div,.aside{padding:14px 17px;border-radius:10px;background:#f1f6fb}.pair>div+div{background:#eaf7f3}.aside{margin:16px 0;border-left:4px solid #17539d}.code,code{font-family:ui-monospace,monospace;overflow-wrap:anywhere;color:#124469;font-size:.92em}.eq{background:#f0f5f9;padding:10px 15px;overflow:auto;font:20px/1.7 Georgia,serif;white-space:nowrap}
table{border-collapse:collapse;width:100%;margin:15px 0;font-size:16px}td,th{padding:10px;text-align:left;border-bottom:1px solid #d2e1ee;vertical-align:top}th{background:#edf3f8}summary{cursor:pointer;color:#124e93;font-weight:600;margin:10px 0}#plan{overflow:auto;margin:16px 0}#panel{position:relative;width:100%;min-width:820px;overflow:hidden;aspect-ratio:1600/1200}#orig{position:absolute;display:block;width:100%;height:auto;max-width:none}#options:not([hidden]){display:flex;flex-wrap:wrap;gap:8px}section,header{scroll-margin:16px}.warn{color:#943c17;font-weight:650}.good{color:#016359;font-weight:650}.ref{font-size:15px;overflow-wrap:anywhere}li{margin:8px 0} @media(max-width:620px){main{padding:5px 6px 30px}header,section{padding:16px 13px}h2{font-size:21px}td,th{padding:6px;font-size:14px}body{font-size:16px}svg{min-width:870px}}
</style><main>
<header><div class="tag">小模型机制研究　/　恒杰的 Loop 架构</div>
<h1>V7 到 V8.1，最后一份 KV 从哪里来？</h1>
<p><strong>同样写五次。V7-Base 让 C 段自己写，V8.1 让 B 段提前写好，C 段三轮都读它。</strong> 在图中找橙框。上排 L6 沿用 L4，下排 L6 写入后，L7 换了一组参数，却继续用这份记忆。</p>
<div class="read">%%CHART%%</div>
<p class="note">蓝色为写入并当场读取，绿色为沿用。格内层号表示来源，格下是注意力窗口。Global 可读当前及此前的全部位置。窄屏可横向滑动。</p>
<nav><a href="#drawing">恒杰原图</a><a href="#a">A · 来源与范围</a><a href="#b">B · 双路读取</a><a href="#c">C · 专家加工</a><a href="#exp">怎样迁移实验</a></nav>
<details open><summary>区分 V8 初版与图中的 V8.1</summary>
<table><thead><tr><th>模型</th><th>最后写入</th><th>全局层</th><th>局部窗口</th><th>输入</th></tr></thead><tbody>
<tr><td>自训 V7-Base</td><td>L7</td><td>L4、7、9</td><td>256</td><td>词嵌入</td></tr>
<tr><td>V8 初版 W1</td><td>L6</td><td>L4、7、9</td><td>256</td><td>词嵌入</td></tr>
<tr><td>图中 V8.1 W4</td><td>L6</td><td>L4、9</td><td>512 或 1024</td><td>词嵌入加短词组</td></tr>
</tbody></table><p>把最后一次写入前移到 L6，在 V8 初版中就已出现。V8.1 的窗口与词组输入是另外两项改动。下文默认讲 W512。三者均保持全部词位，不启用 U-Net 下采样。V7-Full 是另一个每轮都写的实验对照。</p></details>
</header>
<section id="drawing"><h2>原图按 A、B、C 三块读</h2><p>先看上半部蓝色写入槽，再沿左下的 Query 与 Value 两路读到右下的专家。这里的 A、B、C 是图的分区，图 A 内另有三个 Stage。</p>
<div hidden id="options"><button type="button" aria-pressed="true">全图</button><button type="button">A　全局结构</button><button type="button">B　注意力</button><button type="button">C　专家和输出</button></div>
<div id="plan"><div id="panel"><img id="orig" alt="恒杰的 Loop V8.1 1024 架构原图" src="data:image/png;base64,%%IMG%%"></div></div><p class="note">原图由恒杰提供。顶部的节省比例使用图中标注的外部基准。不能据此计算相对我们的 V7 节省了多少。</p>
</section>
<section id="a"><div class="tag">图 A　/　宏观结构</div><h2>先看哪些位置能读，再看读取哪一版记忆</h2>
<h3>① 左上绿色框和 L0</h3>
<p>同一个词 <b>rank</b>，在 <i>the matrix rank</i> 里是矩阵的秩，在 <i>the military rank</i> 里是军衔。以项目 GPT-2 分词表为例，两处最后一个词元的编号都是 4279。</p>
<div class="pair"><div><b>V7-Base</b><br>只查当前词元的嵌入。L0 的 V₀ 在注意力之前产生，所以两处 rank 的 V₀ 相同。L0 做完注意力后的状态可以不同。</div><div><b>V8.1</b><br>还用当前词与前一、前二个词元构成二元和三元组查表，投影后加进输入。因此两处 V₀ 已经可以不同。是否学到了正确词义需要测量。</div></div>
<details><summary>查表位置怎么核对？</summary><p>按图中 50,304 词表容量和 131,072 行哈希表复算。两段的词元编号分别为 1169、17593、4279 和 1169、2422、4279。末词元的二元查表行是 3701 与 36141，三元是 68794 与 108544。这里检验的是输入是否可区分，没有用模型跑词义测试。</p></details>
<h3>② 十轮和五次写入</h3><p>L0 有独立注意力。L1–3、L4–6、L7–9 各用一套阶段内共享的注意力主投影。每轮都算 Query。图中 S4 是从零开始数的第五个存储槽，来自 L6。S3 才来自 L4。L3、L5 虽然不写 KV，却在继续更新隐状态。</p>
<h3>③ 自己切一次 L7 → L9</h3><p>假设正在读第 801 个词元，前文曾出现 <i>the matrix rank</i>。选择它距当前位置多远。下方只判断该位置可否被这一轮直接看到，无法推断注意力大小或答题正确率。</p>
<form id="demo" hidden><label>当前层<select id="layer">%%OPTIONS%%</select></label><label>距离<select id="dist">%%DIST%%</select></label><label>对比版本<select id="version"><option value="2">V8.1 W512</option><option value="3">V8.1 W1024</option><option value="1">V8 W1</option></select></label><button type="reset">复原</button></form>
<div class="pair" id="results" aria-live="polite"><div>V7-Base 的 L7 写 K7、F7，全局可见。</div><div>V8.1 W512 的 L7 沿用 K6、F6，无法直接读到相距 600 的位置。</div></div>
<p class="aside">相距 600 个词元时，V8.1 的 W512 版在 L7、L8 都无法直读那个位置。L9 换成全局注意力，依然用 K6、F6，就能直接读到。更早的 L4 或中间状态也可能间接传来相关信息。若换成 W1024，L7 已能直读。</p>
<p class="note">图 A 的 4∶1 指八轮局部、两轮全局。图 B 的 4∶1 指十六个查询头分成四组，每组共用一个 KV 头。两处数字相同，计数对象不同。</p></section>
"""
body+="""
<section id="b"><div class="tag">图 B　/　一次注意力</div><h2>L6 已经写完，L7 为什么还能读出不同内容？</h2>
<p>沿着图里蓝、绿两条线看同一个位置。<b>蓝线</b>从 L6 做注意力之前的输入分出去。<b>绿线</b>带着 L6 处理之后的结果进入 L7。图中只画 L7 需要的主要路径，V₀ 来自 L0，F₆ 来自 L6。</p>
<div class="read">%%DETAIL%%</div>
<p>两版都在注意力前生成本轮 Q 和要写的 KV。因此 V7-Base 中，L6 算出的结果可以参与构造下一轮 K₇、V₇。V8.1 中，K₆、V₆ 已经写好。L6 算出的结果仍能通过同一位置的隐状态影响 Q₇、门控和专家，但它不会再写成一份新 KV 供其他位置查找。</p>
<div class="aside"><b>最值得带走的推论</b><p>把前文 rank 的位置叫 j，后面要预测答案的位置叫 i。设模型在推理模式，L6 已经计算完。只替换 j 的 L6 输出，保留其他位置的状态和已经写好的缓存。</p>
<p>V7-Base 有一条路径从 j 的新状态到它的 K₇、F₇，再到 i 的注意力。是否影响答案取决于模型的读取。V8.1 中，j 的 K₆、F₆ 已经写好，后续 TokMix 与专家只加工各自位置。即使 L9 能看全局，也读不到在 j 做的这次改动。</p>
<p>若换成修改 i 自己的 L6 输出，两版的 Q₇ 和残差都可能改变。这里讨论的是计算图上的通路，尚未量出它有多重要。修改输入文本会改变更早的缓存，不能模拟这个对照。</p></div><h3>① 紫色 TokMix 和蓝色写入槽分别混合什么？</h3>
<table><thead><tr><th>操作</th><th>固定什么</th><th>在哪些对象中选择</th><th>何时变化</th></tr></thead>
<tbody><tr><td>TokMix</td><td>当前词位</td><td>输入及历轮隐状态</td><td>主体每轮，注意力与专家各算一套</td></tr>
<tr><td>历史 V 融合</td><td>词位和 KV 头</td><td>已写入各层的原始 V</td><td>仅在 L0 后的写入轮重算</td></tr>
<tr><td>注意力</td><td>查询位置和查询头</td><td>可见的历史位置及当前位置</td><td>每轮重新分配</td></tr>
<tr><td>读出门控</td><td>查询位置</td><td>V₀ 直读和 F 读出的贡献</td><td>主体每轮重新调节</td></tr></tbody></table>
<p>在同一词位、同一个 KV 头上，写入时先用当前输入计算一组归一化权重，再混合原始值。下面的下标都指层号。</p>
<div class="eq">V7-Base　 F₇ = α₀V₀ + α₁V₁ + α₂V₂ + α₄V₄ + α₇V₇<br>V8.1　　　 F₆ = β₀V₀ + β₁V₁ + β₂V₂ + β₄V₄ + β₆V₆</div>
<p>两行权重分别求和为 1。图中 slot 是按写入顺序编号的。K 用最近写出的那一份，模型没有把五套 K 拼成一条更长的序列。蓝线上的 F₆ 可以含 V₀，所以没有理由将两条路径分别解释为纯词形与纯语义。</p>
<h3>② 两条 Value 路径共享一次位置选择</h3>
<p>以 V8.1 的一个查询头为例，省略批次轴。Q 已含位置编码、归一化和本轮缩放。M 是可见范围，允许位置为 0，其余为负无穷。</p>
<div class="eq">Aₜ = softmax(Qₜ K₆ᵀ / √128 + Mₜ)　　 t ∈ {6, 7, 8, 9}<br>rₜ = Aₜ V₀　　　 sₜ = Aₜ F₆</div>
<p>同一轮同一头，两个读出用完全相同的位置权重。V₀ 直读也用 K₆ 定位。两路分别归一化，逐头的查询门让直读路乘 g，融合路乘 1−g。融合路再乘逐通道输出门，直读路乘本轮可学习的缩放。两路相加后共用一个输出投影，再加回原隐状态。L0 是例外，只有 V₀ 路。</p>
<p class="aside">回到 rank。若 L7 已经偏向矩阵语境，L8 可以据此构造新 Query，在同一份 K₆ 上改变给 rank 和 matrix 的权重。架构允许这么做。仅凭图不能断言模型实际如此消歧。</p>
</section>
<section id="c"><div class="tag">图 C　/　MoE 与输出</div><h2>只读 KV 的三轮，每轮仍能改写隐状态</h2>
<p>注意力更新先加回当前状态。专家分支以这个新状态为起点，再用另一套 TokMix 读取同一批历史状态。路由器从全局专家池挑选专家，同时当前阶段的共享专家也会运行。两路加回后，完整的本轮输出才加入下一轮可用的历史列表。</p>
<table><thead><tr><th>结构</th><th>自训 V7-Base</th><th>恒杰 V8.1</th></tr></thead>
<tbody><tr><td>隐状态宽度 / 训练序列长度</td><td>384 / 1,024</td><td>1,024 / 8,192</td></tr>
<tr><td>查询头 / KV 头 / 每头维度</td><td>8 / 4 / 128</td><td>16 / 4 / 128</td></tr>
<tr><td>查询投影 / 单份 K 或 V 宽度</td><td>1,024 / 512</td><td>2,048 / 512</td></tr>
<tr><td>路由专家总数 / 每词每轮选取数</td><td>224 / 3</td><td>768 / 8</td></tr>
<tr><td>路由专家 / 共享专家中间宽度</td><td>1,024 / 512</td><td>768 / 1,280</td></tr></tbody></table>
<p>两版每轮都有自己的 Router。全局路由专家池跨轮共享，阶段共享专家按 L0–3、L4–6、L7–9 分三套。阶段内用同一组 Q 投影参数，输入、缩放、路由和门值仍可变化。L9 后是 RMSNorm 和与输入嵌入共享权重的词表输出层。</p>
<details><summary>五个槽怎样计算容量？</summary><p>若每次写入都按每词位一份 K 和一份有效 V 计，采用两字节精度，两版均为 5 × 2 × 4 × 128 × 2 = 10,240 字节，即 10 KiB/词元。这里未计临时状态、窗口淘汰、缓存实现和批量差异。两版本身没有从五个槽减少到四个槽。图 C 下部的批量和学习率属于训练配方。</p></details></section>
<section id="exp"><div class="tag">研究含义　/　既有证据和可检验问题</div><h2>我们的旧实验能迁移到哪里？</h2>
<p><b>已有实测。</b> V7-Full 第 6,000 步，512 篇网页，每篇 128 个输入词元，末 32 个预测目标。保持 F₅ 的来源对照一致，仅改变哪一轮使用受干预的 F₅。下表为相对各自基准的平均增损，单位 nat/目标。</p>
<table><thead><tr><th>读 F₅ 的位置</th><th>把 V₅ 换成 V₄</th><th>将历史 V 比例调回上次</th></tr></thead><tbody>%%ROWS%%</tbody></table>
<p>L5 正常读自己的 F₅。L6 这组特意保留 K₆ 并把 F 改接 F₅。两种改动的损伤排序随接收层改变。将扰动幅度配平后，L5 在该检查点的排序不再明确。两组后续计算也不同，不能把差异全部归因于 Q。</p>
<p><b>下一项可检验的假设。</b> 在 V8.1 同样的局部窗口中，L8 比 L7 更依赖 F₆ 内历史 V 的新配比。若两层增损相同或 L7 更高，该方向就没有得到支持。</p>
<ol><li>在同一批文本上，一次只改 L7 或 L8 读到的 F₆。保持该层 Q、K₆、V₀ 直读和窗口不变。其他层保留原生 KV，后续计算正常重算。</li><li>干预一保留权重，把 V₆ 换成上次写入的 V₄。干预二保留 V₆ 和它的份额，把 V₀、V₁、V₂、V₄ 的相对比例恢复为写 F₄ 时的比例。两项都要配平扰动大小再看预测。</li><li>先比较 L7 与 L8，可同时固定阶段和窗口。再纳入 L9，长文时另做相同局部窗口对照。短至 128 词元时这些窗口都覆盖全部前缀。该比较只能判断现有读者依赖，无法单独证明把写入移到 L6 能改善训练。</li></ol>
<p class="note">这里没有新增 V8 实验。区分深度与窗口后，仍需在具备区分能力的语义材料上测量学科、分支、主题分别受哪条路径影响。</p>
</section>
"""
body+="""
<section class="ref"><h2>复查入口</h2><p>图、设置与前向计算按协作仓 de7c3ec9 核对。本页对架构含义的解释与待测假设由助手整理。</p>
<ol><li>自训配置用 <code>1220_pair/d384/run_base/config.json</code> 的 model 字段。v7_arch.py 第 99–163 行，train_d3_v6_ceiling.py 第 86–160 行。</li><li>恒杰 12 月 22 日手册第 2.2–2.5 节。model_v8.py 第 303–338、392–408、503–517、584–636 行。版本差异核对 W1 与 W4 的 cfg 字段。</li><li>旧实验见 1223_native_value 的 overview.csv 与 log.md。仅使用第 6,000 步原始幅度的 F₅ 对照。</li></ol><details><summary>展开文件清单与 SHA-256</summary>%%SOURCE%%</details></section></main>
<script>
const trace=%%TRACE%%,names=%%NAMES%%;
const get=id=>document.getElementById(id);
const form=get('demo'),layer=get('layer'),dist=get('dist'),version=get('version');
function draw(){
 const i=+layer.value, d=+dist.value;
 get('results').innerHTML=[0,+version.value].map(n=>{
  const a=trace[n][i], s=a.src, ok=!a.win||d<a.win;
  return '<div><b>'+names[n]+'　L'+i+'</b><br>'+(a.write?'写入并读取 ':'沿用 ')+'K'+s+'、'+(s?'F'+s:'V0')+'<br>'+(s?'融合来源 '+a.slots.map(t=>'V'+t).join('、'):'入口层单路读 V0')+'<br>'+(a.win?'窗口 '+a.win:'全局因果')+'　<span class="'+(ok?'good':'warn')+'">'+(ok?'可以直读':'不能直读')+'</span></div>';
 }).join('');
}
form.hidden=false;form.oninput=draw;form.onchange=draw;form.onreset=e=>{e.preventDefault();layer.value='7';dist.value='600';version.value='2';draw()};draw();
get('options').hidden=false;const bs=[...get('options').children];
const cuts=[[0,0,1600,1200],[20,120,1560,520],[20,644,858,535],[889,644,691,535]];
bs.forEach((el,i)=>el.onclick=()=>{
 bs.forEach((b,k)=>b.setAttribute('aria-pressed',String(k===i)));
 const [x,y,w,h]=cuts[i];
 get('panel').style.aspectRatio=w+'/'+h;
 Object.assign(get('orig').style,{width:1600/w*100+'%',left:-x/w*100+'%',top:-y/h*100+'%'});
 get('plan').scrollLeft=0;
});
</script></html>"""
opts=lambda seq,v,prefix:''.join(f'<option value="{i}" {"selected" if v==i else ""}>{prefix}{i}</option>' for i in seq)
for key,val in dict(TRACE=json.dumps(tr),NAMES=json.dumps(names),CHART=chart,DETAIL=detail,IMG=image,ROWS=rows,OPTIONS=opts(range(10),7,'L'),DIST=opts([0,100,255,256,400,511,512,600,800],600,''),SOURCE=''.join('<p>'+html.escape(p)+'<br><code>'+v+'</code></p>' for p,v in meta['files'].items())).items():body=body.replace('%%'+key+'%%',val)
assert '%%' not in body
(out/'index.html').write_text(body)
