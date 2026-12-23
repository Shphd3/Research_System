"""Run with python -B build.py in the Research_System repo. Figures are independent of JS."""
from figures import *
import re,subprocess,hashlib,html,collections,os
os.chdir(root)
mainfigs();morefigs();variants();zooms()
project=root.parents[2]
def read(fn):return Path(fn).read_text()
def save(fn,s):Path(fn).write_text(s)
def fmt(k):return 'p'+k.replace('.','')
groups=dict(A='写入、跨轮共享与再读',B='值来源、跨深度融合与低秩编码',C='位置压缩、检索与多尺度',D='专家复用、分工与路由历史',E='退出、监督与机制检验')
data=json.loads(read('sources.json'))
lines=[r.split('|') for r in read('atlas.tsv').splitlines() if r.strip()]
front='2611.19446 2612.09634 2606.05014 2611.39694 2605.03953 2512.03870 2606.02780 2611.04137 2610.02383 2610.19975 2412.09871 2611.28171 2609.35751 2610.01153 2610.12582 2610.34639'.split()
lines.sort(key=lambda r:(r[0],front.index(r[1]) if r[1] in front else 100))
num={r[1]:n for n,r in enumerate(lines,1)}
names={r[1]:r[2] for r in lines}
assert len(num)==len(lines)==len(data)
def ref(m,mode='html'):
 a=m[1].split(';')
 if mode=='md':return '['+', '.join('['+str(num[i])+']('+data[i]['url']+')' for i in a)+']'
 if mode=='tex':return '\\cite{'+','.join(fmt(i) for i in a)+'}'
 return '<span class="refs">['+', '.join(f'<a href="#{fmt(i)}" title="{e(names[i])}">{num[i]}</a>' for i in a)+']</span>'
def link(t,mode='html'):return re.sub(r'\[@([^\]]+)\]',lambda m:ref(m,mode),t)
def ext(url,title):
 return f'<a class="ext" href="{e(url)}" rel="noreferrer" target="_blank">{e(title)} ↗</a>'
def fig(name,caption=''):
 return '<figure><div class="scroll">'+read(out/(name+'.svg'))+'</div>'+('<figcaption>'+caption+'</figcaption>' if caption else '')+'</figure>'
tables=False
def format_review():
 outp=[];table=False;lastgroup=False
 for r in read('review.txt').splitlines():
  if not r.strip():continue
  tag,_,s=r.partition(' ');s=link(s)
  if table and tag!='r':outp.append('</tbody></table></div>');table=False
  if tag.startswith('#') and tag!='##':
   if lastgroup:outp.append('</section>')
   outp.append(f'<section id="{tag[1:]}"><div class="eyebrow">{s}</div>');lastgroup=True
  elif tag in ('##','h','p','q','!','*'):
   el={'##':'h2','h':'h3','p':'p','q':'blockquote','!':'aside','*':'p class="point"'}[tag]
   outp.append(f'<{el}>{s}</{el.split()[0]}>')
  elif tag=='f':outp.append(fig(*s.split('|')))
  elif tag=='=':outp.append('<math-block>'+s+'</math-block>')
  elif tag=='t':
   table=True;outp.append('<div class="scroll"><table><thead><tr><th>'+s.replace('|','</th><th>')+'</th></tr></thead><tbody>')
  elif tag=='r':outp.append('<tr><td>'+s.replace('|','</td><td>')+'</td></tr>')
  elif tag=='@variants':
   outp.append('<details><summary>展开 V7-A 另外四条试验路径与限制</summary>')
   for a,c in [('narrow','主残差仍为 512，注意力和 FFN 各自读入 256 维，计算完再写回。'),('kv128','先过 128 维瓶颈，再投影回完整 K、V。按当前实现不能直接推断缓存字节降低。'),('hash','hash2 取二元组，hash23 取二元和三元组。共享同样的哈希总表容量，入口增添词面查表信号。'),('exit','L3 加权重 0.2 的 NTP 监督。评估按置信度保留早退 logits，后续 FFN 只加工活跃词。仍有活跃词时 attention 使用完整序列。')]:
    outp.append(fig(a,c))
   outp.append('</details>')
  elif tag=='@round':
   outp.append('<div class="widget js" hidden><b>逐轮检查 V6</b><div class="row rounds">'+''.join(f'<button data-round="{i}" aria-pressed="{str(i==7).lower()}">L{i}</button>' for i in range(10))+'</div><output id="roundinfo" aria-live="polite"></output></div>')
  elif tag=='@toy':
   outp.append('<div class="widget js" hidden><label>组的总质量 m　<input id="mass" type="range" value="60" min="0" max="100"></label><br><label>第一位份额 p　<input id="part" type="range" value="90" min="0" max="100"></label><p><output id="estimate"></output></p><button id="equal">均匀读</button> <button id="reset">复原算例</button></div>')
  else:raise Exception(tag)
 return ''.join(outp)+'</section>'
def paper():
 a=['<section id="paper"><div class="eyebrow">07　英文论文草稿</div><p>英文稿围绕已完成的两个对照展开。整套 V6 的设计归属曹恒杰，写表搜索及后续策略保留在研究计划中。方括号编号与下方图谱一致。</p><div class="paper" lang="en">']
 for line in read('paper.txt').splitlines():
  if not line:continue
  t,_,s=line.partition(' ')
  if t[0]=='#':
   tag='h'+str(len(t)+1);a.append('<'+tag+'>'+e(s)+'</'+tag+'>')
  else:a.append('<p>'+link(e(line))+'</p>')
 a.append('</div></section>')
 return ''.join(a)
def atlas():
 a=['''<section id="library"><div class="eyebrow">08　逐篇架构与证据图谱</div><h2>按计算操作查找先例</h2>
 <p>每项一幅独立重绘。蓝色表示地址或主要计算，绿色表示保留内容，橙色表示选择与控制。箭头表示数据依赖，分叉表示不同来源、处理路径或明确列出的备选项。诊断类论文画的是干预路径。图只展开和本问题有关的部分，图上未画的组件不能据此判定缺失。</p>
 <p>文献编号可直接定位。点题名查原文。标“摘要”的条目只用于发现机制，不能作精确消融依据。每篇均可独立下载 SVG。清空筛选可恢复全目录。</p>
 <div class="filter js" hidden><div class="row"><input id="search" type="search" placeholder="检索名称、作者、机制或编号" aria-label="检索论文"><select id="field" aria-label="技术方向"><option value="">全部方向</option>''']
 for g,n in groups.items():a.append(f'<option value="{g}">{n}</option>')
 a.append('''</select><select id="risk" aria-label="关系"><option value="">全部关系</option><option>直接</option><option>邻近</option><option>反例</option></select></div><div class="row"><button id="hot" aria-pressed="false">优先精读 16 项</button><button id="clear">清空</button><button id="expand">展开可见条目</button><button id="fold">收起</button><output id="count" aria-live="polite"></output></div></div>''')
 bb=[];refs=[];mrows=[]
 for g,n in groups.items():
  a.append(f'<div class="family" data-group="{g}"><h3>{g}　{n}</h3>')
  for grp,i,title,rank,loc,path,how,why in lines:
   if grp!=g:continue
   s=data[i];id=fmt(i);r=num[i];auth=s['authors'];title2=s['title'];url=s['url']
   quality='技术报告' if i=='MGVR' else '原文可查' if s['body'] else '摘要'
   mark='open' if i in front[:4] else ''
   art=card(id,title,path,'   /   '+i)
   meta=(auth.split(',')[0]+(' et al.' if ',' in auth else '')+' · '+s['date']+' · '+i)
   a.append(f'<details class="entry" id="{id}" data-tag="{rank}" data-hot="{int(i in front)}" data-auth="{e(auth)}" {mark}><summary><span class="idx">{r:02d}</span><strong>{e(title)}</strong><span class="chip {g}">{rank}</span><small>{quality}</small></summary><div class="entrybody"><div class="title">{ext(url,title2)}</div><div class="meta">{e(meta)} · {e(loc)}')
   if i!='MGVR' and s['body']:a.append(' · '+ext('https://arxiv.org/html/'+i,'正文'))
   a.append('</div>'+fig(id)+f'<p><b>原文操作</b>　{e(how)}</p><p><b>与本项目的交点</b>　{e(why)}</p><button class="download js" hidden data-svg="{id}">下载 SVG</button></div></details>')
   def bt(x):return x.replace('&','\\&').replace('%','\\%')
   bb.append('@misc{'+id+',\n  title = {{'+bt(title2)+'}},\n  author = {'+' and '.join('{'+bt(k)+'}' for k in auth.split(', '))+'},\n  year = {'+s['date'][-4:]+'},\n  '+(('eprint = {'+i+'},\n  archivePrefix = {arXiv},\n  ') if i!='MGVR' else '')+'url = {'+url+'}\n}')
   refs.append(f'{r}. {auth}. [{title2}]({url}). {s["date"]}.')
   mrows.append([r,grp,i,title,rank,quality,s['date'],title2,auth,url,loc,how,why])
  a.append('</div>')
 a.append('</section>')
 save('references.bib','\n\n'.join(bb)+'\n')
 used={s for cl in re.findall(r'\[@([^\]]+)\]',read('paper.txt')) for s in cl.split(';')}
 m=link(read('paper.txt'),'md')+'\n## References cited in this draft\n\n'+'\n\n'.join('['+str(num[i])+'] '+refs[num[i]-1].split('. ',1)[1] for i in num if i in used)+'\n'
 save('manuscript.md',m)
 sec=''
 for l in read('paper.txt').splitlines():
  if l.startswith('#'):
   z,_,t=l.partition(' ');t=re.sub(r'^[0-9.]+ +','',t)
   if len(z)==1:sec+='% '+t+'\n'
   elif t=='Abstract':sec+='\\begin{abstract}\n'
   else:
    if t=='Introduction':sec+='\\end{abstract}\n'
    sec+=('\\section{' if len(z)==2 else '\\subsection{')+t+'}\n'
  else:sec+=link(l.replace('%',r'\%').replace('–','--'),'tex')+'\n'
 save('sections.tex',sec)
 with open('literature.csv','w',encoding='utf-8-sig') as f:
  w=csv.writer(f);w.writerow(['number','group','id','name','relation','access','submitted','title','authors','url','locator','method','comparison']);w.writerows(mrows)
 print('citations',len(used),'works',len(data),'access',sum(a['body'] for a in data.values()))
 return ''.join(a)

def sources():
 tag='65131decb31d7978c53905b3a068a222ce805722'
 rel='Projects/small_model/users/HengjieCao/code/loop/'
 path='research/small-model-moe/main/'
 filenames={'K1':'explore/1218_loop_policy/assets.md','H':'problem_anchors/10_loop_mechanisms/anchor_cn_final_report.md','H02':'explore/1218_loop_policy/decisions.md','P':'explore/1218_loop_policy/log.md','S':'experiments/07_frozen_context_kv/E03_sentence_value_pooling/detailed.md','Q':'explore/1216_loop_refresh/log.md','O':'explore/1216_ouro_rank/log.md','M':'explore/1217_unet_moe/log.md','G':'explore/1217_unet_moe/real_end_to_end.md'}
 for sym,file in [('T','log'),('T-small','micro'),('L','long'),('R','readback'),('X1','value_test'),('X2','policy_check')]:filenames[sym]='explore/1219_loop/'+file+'.md'
 a=['''<section id="sources"><div class="eyebrow">09　检索范围和复核入口</div><h2>每一层证据从哪里来</h2>
 <p>检索截止 2026 年 12 月 19 日，上海时间。依据本地 12 月 11–19 日的转写、项目记录和已有文献索引，以操作相似度检索 arXiv 题名、摘要、全文索引、论文正文及引用链。纳入与循环读写、值来源、位置压缩、专家共享、计算退出或机制诊断有直接对照价值的工作。主题检索与引文追踪不能保证没有遗漏。同时期预印本按公开时间列示，不能据此断定互相借鉴或谁最先在内部实现。</p>
 <p>检索词组包括 depth-recurrent KV replay / recurrent cache writer、looped value mixing / cross-layer depth attention / gated value residual、shared token latents / loop compression、semantic chunk merging / query adaptive refinement / causal patch、looped MoE tied experts / recurrent router / route replay、factual acquisition / entity binding / adaptive halting。原文数字是各论文作者报告，无法跨数据、架构与预算直接排名。索引列 89 篇 arXiv 文献及 1 份单列技术报告。76 项取得正文或技术报告片段，14 项按摘要限定，未逐篇复现。论文编号是本页固定编号。团队署名沿用团队名称。</p>
 <h3>内部实现与作者报告</h3><p>仓库 memxlife/small_model。下列链接固定到核验的提交，打开可能需要仓库权限。<br><code>'''+tag+'''</code></p><ol>''']
 manifest=[]
 def check(k,p,source):
  assert p.is_file(),p
  manifest.append([k,source,hashlib.sha256(p.read_bytes()).hexdigest()])
 for k,fn,anchor,loc in [('C1','train_d3_v6_ceiling.py','L224-L296','模型定义 78–164，前向 224–296，配置 374–392'),('C2','loop_l1_v4_explore.py','L122-L143','PerTokenSourceMixer'),('C3','train_qwen3_vs_loop.py','L105-L207','专家投影、选择与权重'),('C4','LOOP_V4_V5_BREAKTHROUGH_REPORT.md','','§§2–6 历史消融和算力口径'),('C4b','train_d3_qwen3_showdown.py','L612-L617','Qwen3 式 6k 对照'),('C5','LOOP_V7_LR_AND_ARCH_REPORT.md','','学习率与架构试验状态'),('C5a','v7_lr.py','L78-L96','读取 V6 主干'),('C5b','v7_arch.py','L12-L182','架构变体')]:
  check(k,project/(rel+fn),rel+fn)
  a.append('<li>'+k+'　'+ext('https://github.com/memxlife/small_model/blob/'+tag+'/'+rel.split('small_model/')[1]+fn+('#'+anchor if anchor else ''),fn)+' · '+loc+'</li>')
 a.append('</ol><h3>研究记录</h3><p>本地条目给出从 Research_System 根目录起算的位置。全文可独立阅读。代码和转写稿保留原权限。下列路径以 <code>'+path+'</code> 为共同前缀。X 指 X1 与 X2。</p><div class="scroll"><table><tbody>')
 for k,f in filenames.items():
  check(k,project/(path+f),path+f)
  a.append(f'<tr><td>{k}</td><td><code>{f}</code></td></tr>')
 a.append('''</tbody></table></div><h3>会议与会前材料</h3><p>M18 是 1218 的两份转写。其余线索按日期与标题回查，同名副本按文件名归并。下列清单只标出处，不随包分发录音和内部原文。</p><ul>''')
 paths={p.name:p for p in sorted(Path('/root/.codex/attachments').glob('*/121[1-8]*md'))}
 for n,p in sorted(paths.items()):
  check(n[:4],p,n)
  a.append('<li>'+e(n)+'</li>')
 a.append('</ul><h3>数据复算</h3><p>在同级的 loop/tables/train_eval.csv 筛 step=1024 和 v6、latest、full。每种子减同起点 latest，再求三颗算术均值。读取 value_test 与 kv_policy 的 tables/boundary.csv，选 round=4、head=all、window=later、metric=L。分别核对三个种子的均值和 pooled 字段。区间直接引用原统计，原新两批分别 512 篇，未重新训练或生成新的置信区间。X2 采用共同文章索引配对重采样 10,000 次，固定三颗权重。</p><p>离线包附 evidence.csv、两份用于绘图的小表、原始矢量图、两倍分辨率 PNG、全文 Markdown、LaTeX 正文与 BibTeX。对外发布前应复核署名、项目授权、预印本版本与完整评估。当前文稿是有证据边界的研究草稿。</p><p><a href="#top">返回开头 ↑</a></p></section>')
 for fn in ['loop/tables/train_eval.csv','loop/tables/policies.csv','value_test/tables/boundary.csv','kv_policy/tables/boundary.csv']:check('raw',root.parent/fn,'daily_research_reports/1219/'+fn)
 with open('evidence.csv','w',encoding='utf-8-sig') as f:
  w=csv.writer(f);w.writerow(['id','relative_path_or_meeting_name','sha256']);w.writerows(manifest)
 return ''.join(a)
head='''<header id="top"><div class="mast"><b>LOOP RESEARCH</b><span>12.11 – 12.19　/　2026</span></div>
<h1>循环 Transformer<br>每次写入要为下一次读取留下什么？</h1>
<p class="standfirst">曹恒杰 V6 的五次写入、两道值门与跨轮专家分工</p>
<div class="sub">会议溯源　·　实现核验　·　90 项相关工作　·　109 幅图　·　英文论文草稿</div>
<p>先从<b>五写条件下保留什么</b>入手。对时间、内容和位置分别做干预，才能判断一次压缩究竟省掉了冗余，还是抹去了下一个问题需要的区别。</p></header>
<nav>''' + ''.join(f'<a href="#{n}">{t}</a>' for n,t in [('start','结论'),('model','架构'),('origin','会议'),('conflict','冲突'),('data','实测'),('test','实验'),('paper','英文稿'),('library','图谱'),('sources','来源')])+'</nav>'
body=head+format_review()+paper()+atlas()+sources()
script="const {tex,page}=require("+json.dumps(str(project/'.agents/skills/visual-research-explanation/scripts/report.cjs'))+");const fs=require('fs');let body=fs.readFileSync(0,'utf8').replace(/<math-block>(.*?)<\\/math-block>/gs,(_,t)=>tex(t,true));fs.writeFileSync('index.html',page({title:'循环 Transformer 的写入策略、语义压缩与专家分工',body,css:fs.readFileSync('style.css','utf8'),script:fs.readFileSync('controls.js','utf8')}));"
subprocess.run(['node','-e',script],input=body,text=True,check=True)

