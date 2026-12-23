"""Build offline meeting aid from pinned collaborator sources and local run configs. Run in the repository."""
import json,hashlib,html,re,subprocess,base64
from pathlib import Path
R=Path(__file__).resolve().parent
D=Path('/data/250010109/MoE_Router/experiments')
git=Path('Projects/small_model'); src=git/'users/HengjieCao'; v=src/'code/loop/v8_v9'
assert subprocess.check_output(['git','-C',str(git),'rev-parse','HEAD'],text=True).strip()=='de7c3ec9e063f94dc291a19c09a5a7b8c0cf5be6'
load=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
runs=[D/'1220_pair/d384/run_base/config.json',v/'results_v9/R3_8k_W512_bs32.json',D/'1222_v7full/run_full/config.json',D/'1219_v6_long/reserved384c/run_full/config.json',v/'results_v8/W4_8k_W512_bs32_lr18.json',v/'results_v9/R3_8k_W1024_bs16.json']
models=['V7-Base','V9-1280','V7-Full','V6-Mix','V8.1-1024','V9-W1024']
cfg={name:load(f)['model' if 'model' in load(f) else 'cfg'] for name,f in zip(models,runs)}
v8doc=next((src/'docs').glob('12-22-Loop_V8*'))
v9doc=next((src/'docs').glob('12-23-Loop_V9*'))
jsons=lambda p:[json.loads(q) for q in re.findall(r'```json\s*\n(.*?)\n```',p.read_text(),re.S)]
spec=next(d['model'] for d in jsons(v9doc) if 'model' in d)
assert all(cfg['V9-1280'][k]==spec[k] for k in cfg['V9-1280'].keys() & spec.keys())
assert spec['swa_window']==512 and spec['o_raw_mode']=='split_dual' and spec['n_heads']==20 and spec['tokmix_groups']==8
patch=next(d for d in jsons(v8doc) if 'V8.2' in d.get('arch',''))
assert patch['kv_refresh_loops']==spec['kv_refresh_loops']
assert sha(D/'1220_pair/d384/src/v7_arch.py')==sha(D/'1222_v7full/src/v7_arch.py')==sha(src/'code/loop/v7_arch.py')
def trace(c):
    write=[0]+c['kv_refresh_loops'];assert c['body_layer_map']==[0]*3+[1]*3+[2]*3
    assert c['n_loops']==10 and c['n_kv_heads']==4 and c['head_dim']==128
    return [dict(src=max(j for j in write if j<=i),slots=[j for j in write if j<=i],window=c['swa_window'] if i in c['swa_loops'] else 'global',write=i in write) for i in range(10)]
tr={n:trace(c) for n,c in cfg.items()}
assert [r['src'] for r in tr['V9-1280']]==[0,1,2,2,4,4,6,6,6,6]
assert [r['src'] for r in tr['V7-Base']]==[0,1,2,2,4,4,4,7,7,7]
assert all(r['write'] for r in tr['V7-Full'])
for n in models[3:]:assert [r['src'] for r in tr[n]]==[r['src'] for r in tr['V9-1280']]
names=list(models)
evidence=[*runs,v8doc,v9doc,v/'model_v9.py',v/'model_v8.py',src/'code/loop/v7_arch.py',D/'1220_pair/d384/src/v7_arch.py',D/'1222_v7full/src/v7_arch.py',D/'1219_v6_long/reserved384c/src/train_d3_v6_ceiling.py']
(R/'sources.json').write_text(json.dumps(dict(commit='de7c3ec9e063f94dc291a19c09a5a7b8c0cf5be6',files={str(f):sha(f) for f in evidence},layers=tr),indent=2,ensure_ascii=False))
ink='#152e48'; muted='#465f73';line='#b7cbd8';blue='#2455a4';teal='#006c61';orange='#a74715'
def start(n,h,title,sub):
    global S,tag
    tag=n;S=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1090 {h}" width="1090" height="{h}" role="img" aria-label="{title}"><defs><marker id="end{n}" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z" fill="{muted}"/></marker></defs><rect width="1090" height="{h}" fill="white"/><g font-family="Arial,DejaVu Sans,sans-serif">']
    text(27,39,title,26,ink,700)
    text(28,68,sub,16,muted)
def text(x,y,t,size=18,c=ink,b=400,mid=False):
    S.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{b}" text-anchor="{"middle" if mid else "start"}">{html.escape(str(t))}</text>')
def rect(x,y,w,h,f,stroke='none',r=8):
    S.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{f}" stroke="{stroke}" stroke-width="1.4"/>')
def path(d,c=muted,arrow=True,dash=False):
    S.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="1.8" stroke-linejoin="round"'+(f' marker-end="url(#end{tag})"' if arrow else '')+(' stroke-dasharray="6 4"' if dash else '')+'/>')
def save(name):
    S.append('</g></svg>');svg='\n'.join(S);(R/(name+'.svg')).write_text(svg);return svg
start('a',520,'Where does each loop get its keys and values?', 'Each layer computes a fresh query. The number in each cell identifies the layer that wrote the KV pair.')
pos=[202+i*86+(i>=1)*12+(i>=4)*12+(i>=7)*12 for i in range(10)]
for starti,endi,st in [(0,0,'Input'),(1,3,'Stage A'),(4,6,'Stage B'),(7,9,'Stage C')]:
    l=pos[starti]-40;w=pos[endi]-pos[starti]+80
    rect(l,86,w,30,'#edf3f8' if starti!=7 else '#e4f5f2')
    text(l+w/2,107,st,16,teal if starti==7 else muted,700,True)
for t,x in enumerate(pos):text(x,143,'L'+str(t),18,ink,700,True)
rect(pos[6]-43,151,pos[7]-pos[6]+86,154,'#fff1e3','#d69a6d',10)
for i,(name,y) in enumerate(zip(names,[158,236,349,415])):
    text(24,y+24,name,19,ink,700)
    text(24,y+47,str(cfg[name]['d_model'])+' wide',15,muted)
    for t,(x,r) in enumerate(zip(pos,tr[name])):
        w=r['write'];focus=i<2 and t in (6,7)
        rect(x-38,y,76,59,blue if w else '#e6f5f1',blue if w else '#92c8bd')
        text(x,y+20,'WRITE' if w else 'REUSE',13,'#eff7ff' if w else teal,700,True)
        text(x,y+45,'L'+str(r['src']),21,'#fff' if w else teal,700,True)
path('M25 325 H634',line,False);text(646,331,'Final write shifts from L7 to L6',18,orange,700)
text(25,503,'V8.1 and the V8.2 proposal use the same write schedule as V9. All rows include the initial L0 write.',16,muted)
a=save('kv_schedule')
def node(x,y,w,h,title,sub='',fill='#edf3fc',c=blue,st='none'):
    rect(x,y,w,h,fill,st,8);text(x+w/2,y+(h/2+6 if not sub else h/2-3),title,17,c,700,True)
    if sub:text(x+w/2,y+h/2+18,sub,15,muted,400,True)
start('b',679,'V9 at L7   /   A new query reads the memory written at L6','Standard 8K configuration. Shapes omit batch and position axes. F6 mixes values at the same token position.')
node(24,97,245,62,'Input to L7','Residual state · 1,280')
node(320,97,232,62,'TokMix + RMSNorm','8 groups of 160')
node(605,97,210,62,'Query projection C','Q7 · 20 × 128')
node(857,97,208,62,'History at L7','512-token window','#f1f4f7',ink)
path('M269 128 H320');path('M552 128 H605')
node(24,217,245,74,'L6 value sources','V0, V1, V2, V4, V6','#e2f4ef',teal)
node(320,217,232,74,'L6 memory','K6 and F6 · 4 × 128 each','#e2f4ef',teal)
path('M269 254 H320');text(289,201,'Weighted mix',15,teal,600,True)
node(605,217,460,74,'Causal attention  ·  Q7 with K6','One set of weights reads V0 and F6','#e2f4ef',teal)
path('M552 254 H605');path('M710 159 V217');path('M960 159 V217')
path('M145 291 V313 H577 V276 H605');text(176,308,'Direct V0',15,teal,600)
node(605,343,218,66,'V0 readout','Gate + raw output map')
node(847,343,218,66,'F6 readout','Gates + output map C')
path('M714 291 V343');path('M956 291 V343')
node(605,452,460,58,'Add both outputs to the L7 residual','Two projections from 2,560 to 1,280')
path('M714 409 V452');path('M956 409 V452')
path('M58 159 V181 H10 V481 H605')
text(36,470,'Residual connection',16,muted)
node(24,347,500,61,'Stage C does not write K or V','L7, L8 and L9 each compute Q and run the MoE.','#fff2e5',orange)
node(605,550,460,66,'TokMix + RMSNorm → MoE + residual','Top 8 of 1,024 routed experts + shared expert C')
path('M835 510 V550')
node(296,550,243,66,'L8 then L9','Local then global attention','#e2f4ef',teal)
node(24,550,224,66,'Next-token logits','Engram + norm + head')
path('M605 583 H539');path('M296 583 H248')
text(25,656,'The same lexical memory from input 2-grams and 3-grams also feeds the gated output after L9.',16,muted)
b=save('v9_reader')
def panel(n,idx):
    c=cfg[n];r=tr[n][idx];wr=r['src']
    return '<div><b>'+n+'</b>　L'+str(idx)+(' 写入' if r['write'] else ' 复用')+' K'+str(wr)+'、'+('F'+str(wr) if wr else 'V0')+'<br>原始来源　'+'、'.join('V'+str(vv) for vv in r['slots'])+'<br>可见范围　'+('全局因果' if r['window']=='global' else str(r['window'])+' 词元局部窗口')+'</div>'
options=''.join(f'<option value="{i}"'+(' selected' if i==7 else '')+f'>L{i}</option>' for i in range(10))
renderer=json.dumps([''.join(panel(n,i) for n in names[:2]) for i in range(10)],ensure_ascii=False)
s='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V7-Base 到 V9，最后一份 KV 由谁写？</title><style>
*{box-sizing:border-box}body{font:17px/1.8 system-ui,sans-serif;color:#1b344b;max-width:1160px;margin:auto;padding:22px 24px 55px}h1{font-size:clamp(25px,4vw,37px);line-height:1.4;margin:8px 0}h2{font-size:23px;line-height:1.4;margin-top:36px}small,figcaption{color:#486278;font-size:15px}p{margin:12px 0}figure{margin:18px 0}.scroll{overflow:auto}svg{display:block;height:auto;min-width:920px;width:100%}strong,b{color:#00675c}select,button{padding:6px 12px;border:1px solid #a7bdce;background:white;border-radius:6px;font-size:16px;color:#184a68}#out{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:13px}#out div{background:#f0f5f9;padding:12px 16px;border-radius:7px}#out div+div{background:#e5f6f3}table{min-width:660px;border-collapse:collapse;width:100%;font-size:16px}td,th{text-align:left;vertical-align:top;padding:9px;border-bottom:1px solid #dae6ec}th{background:#f1f6f8}li{margin-bottom:10px}summary{cursor:pointer}details{padding:14px 0;overflow-wrap:anywhere}code{font-size:14px}img{width:100%}@media(max-width:720px){#out{grid-template-columns:1fr}body{font-size:16px;padding:16px}h2{font-size:20px}}@media print{svg{min-width:0}figure,table{break-inside:avoid}}
</style></head><body><small>2026.12.23　·　恒杰 small_model / main　·　de7c3ec</small>
<h1>V7-Base 到 V9，最后一份 KV 由谁写？</h1>
<p><strong>两者都写五次，最后一次从 C 段的 L7 移到 B 段的 L6。</strong>V9 的 C 段保留全部三轮 Attention 和 MoE，直接复用 B 段写好的 K6、F6。每轮会根据新的隐状态重算 Query。L9 还能看到更长的历史。</p>
<figure><div class="scroll">'''+a+'''</div><figcaption>蓝格写入并当轮使用，绿格读取指定层的旧 KV。橙框是差异开始的位置。手机可横向滑动。V8.1 和 V8.2 推荐补丁与 V9 的写入层相同。</figcaption></figure>
<form id="pick" hidden>比较第 <select id="sel" aria-label="选层">'''+options+'''</select> 层　<button type="reset">回到 L7</button></form><div id="out" aria-live="polite">'''+panel(names[0],7)+panel(names[1],7)+'''</div>
<p>上面的来源按<strong>实际写入层号</strong>标注。按每个词位、每个 KV 头，F6 是 V0、V1、V2、V4、V6 的加权和。门控只在写入时计算。后续三轮改变不同词位的注意力，不会重新分配 F6 内部的来源比例。</p>
<h2>V9 的 L7 仍然做哪些计算？</h2>
<figure><div class="scroll">'''+b+'''</div><figcaption>同一组注意力权重读 V0 和 F6。每个查询头得到两路 128 维输出，20 个查询头拼成每路 2,560 维。两路分别投影回 1,280 维，再加到残差上。图中省略了 L6 的 K 投影及其他层的内部细节。</figcaption></figure>
<h2>对齐实际配置</h2>
<div class="scroll"><table><tr><th>项目</th><th>自训 V7-Base</th><th>恒杰 V9-1280 标准版</th></tr>
<tr><td>层与参数</td><td colspan="2">L0 使用独立注意力。L1–3、L4–6、L7–9 分别共用各段的主体投影，每轮保留自己的路由器。L0 与 A 段共用共享专家。</td></tr>
<tr><td>写入</td><td>L0、L1、L2、L4、L7</td><td>L0、L1、L2、L4、L6，C 段无 K/V 投影参数</td></tr>
<tr><td>全局注意力</td><td>L4、L7、L9</td><td>L4、L9</td></tr>
<tr><td>上下文 / 局部窗口</td><td>1,024 / 256</td><td>8,192 / 512，另有窗口 1,024 的实测配置</td></tr>
<tr><td>宽度 / Q 头 / KV 头</td><td>384 / 8 / 4</td><td>1,280 / 20 / 4。两版头维均为 128</td></tr>
<tr><td>V0 与 F 的输出</td><td>两路门控后合并，用同一个输出投影</td><td>分别投影后相加。V0 路 L1–6 与 L7–9 使用两套参数</td></tr>
<tr><td>V0 来源</td><td>当前词嵌入经过归一化和投影</td><td>嵌入先加入相邻两词、三词的哈希特征。末层输出另有门控词法通路</td></tr>
<tr><td>TokMix</td><td>按词位混合历史隐状态</td><td>同一词位分 8 组混合。两版都在注意力和专家前各使用一次</td></tr>
<tr><td>路由专家</td><td>224 选 3</td><td>1,024 选 8</td></tr></table></div>
<h2>我们之前的实验适用在哪里？</h2>
<ol><li><strong>干预方法可以保留。</strong>在真实写入点固定融合权重、替换新 V，或保留新 V 和它的权重、恢复旧来源的相对比例。V9 的 L6 应把 V6 换成上次写入的 V4，或把 V0、V1、V2、V4 恢复到 L4 的相对比例。</li>
<li><strong>旧结果不能按层号照搬。</strong>V7-Full 的 L6 受控读 F5，V9 根本没有 F5。前段同样要区分 V7-Full 干预下的 K3、F2 与 V9 原生的 K2、F2。V7-Full 的 K7 与 K8 重合分析，在 V9 的 C 段也没有相应的两次写入。</li>
<li><strong>更直接的检验。</strong>在 V9 各自独立干预 L6、L7、L8、L9 对 F6 的一次读取。只改该读者得到的融合值，后续正常运行。固定原有 K6、V0 直读和该轮 Q，不要全局改写共享缓存。先用不超短窗口的样本控制可见范围，再分析长文本。若各层对两类变化同样敏感，就无法支持各轮用途不同的解释。</li></ol>
<p>我们的 V6-Mix 在写入时机上最接近 V9。旧模型采用不同的窗口、词法输入和输出投影。这里比较了代码与运行配置，未用 V9 权重重跑干预，不能据此判断提前写入提高了训练效果。</p>
<details><summary>核对依据与恒杰原图</summary><p>核对恒杰 12 月 23 日手册第 2.4、2.5、6 节与 model_v9.py 第 272–292、400–477 行。以标准版 512 窗口为主，读入 R3_8k_W512_bs32 的运行记录，另核对 R3_8k_W1024_bs16。函数默认配置与定稿配置有差别。V8.2 是 12 月 22 日手册附录的建议方案。V7-Base 与 V7-Full 的 v7_arch.py 与当前仓库 V7 文件 SHA-256 一致。各次训练的实际写入层取自 run 目录的 config.json。</p><p>下方是作者原图。图中标注的性能与资源数字来自作者，未做独立复现。代码中 V0 路和融合路使用独立输出参数，未见显式正交约束。</p><img alt="恒杰的 V9 架构原图" src="data:image/png;base64,'''+base64.b64encode((v/'loop_v9_1280_arch.png').read_bytes()).decode()+'''"></details>
<script>const content='''+renderer+''';const f=document.querySelector('#pick'),s=document.querySelector('#sel'),o=document.querySelector('#out');f.hidden=false;s.onchange=()=>o.innerHTML=content[Number(s.value)];f.onreset=()=>o.innerHTML=content[7];</script></body></html>'''
(R/'index.html').write_text(s)
