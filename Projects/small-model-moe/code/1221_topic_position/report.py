import markdown, zipfile,base64,io,os,csv,html,json,re
from pathlib import Path
import numpy as np
from figures import L,D
root=Path(os.environ['OUT']);U=Path(__file__).parent
pre=root.parent/'1221_link'
def archive(k,files,dic,arrays=None):
    with zipfile.ZipFile(D/(k+'_data.zip'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for f in files:z.write(f,Path(f).name)
        z.writestr('README.txt',dic)
        if arrays:
            b=io.BytesIO();np.savez_compressed(b,**arrays);z.writestr('energy.npz',b.getvalue())
    with zipfile.ZipFile(D/(k+'_data.zip')) as z:assert z.testzip()==None and len(z.namelist())==len(set(z.namelist()))
energies={}
for group in ['1219_value_test','1219_flip']:
 for seed in range(1213,1216):
    a=np.load(f'.research/runtime/{group}/value_{seed}.npz')
    energies['energy_'+group+'_'+str(seed)]=a['energy'][:,:,:,0,:]
    energies['ids_'+group]=a['doc_ids']
archive('local',[L/'h1_recheck.csv',U/'verify.py'],'原始能量维度为 512 篇 × 6 轮 × 8 头 × [E,E0,E1B,E1C,E2B,E2C]。逐文逐头 X=100*(E1B-E1C)/E 后求平均。两个批次依次为 1219_value_test 和 1219_flip。verify.py 在原项目目录复算。',energies)
archive('align',[pre/'local_full.npz',pre/'local_latest.npz',L/'previous_docs.csv',L.parent/'1221_link/locality.csv',U.parent/'1221_link/locality.py'],'原始 nll 为 256 篇 × 11 条件 × 16 目标。names 为条件名。S 从 L4 估计。F1、F4、moveF4、F128 依次为全局、四组、错位、恢复 128 真实值。各自减去 native。full 是 Mix。脚本需原项目依赖。')
archive('topic',[root/x for x in ['panel.jsonl','full.npz','latest.npz','prediction.md','before.sha256','input.sha256','frozen.log','verify.log']]+[L/x for x in ['cases.csv','summary.csv','scores.csv','by_class.csv','log.md']]+[U/x for x in ['env.sh','check.sh','panel.py','run.py','stats.py','verify.py']],'''先读 cases.csv。row 从 0 开始。panel.jsonl 的 p 从 0 开始，CSV 的位置从 1 开始。每题四类依次 sports/music/math/science。NPZ score 为 512 题 × 30 条件 × 5 列（4 个 logits 与全词表 logZ），names 是条件名。means 为 512 题 × 4 头 × 128 维的 L6 主题块真均值。dist 是每题六供体逐头距离，donors 给顺序。full 为 Mix。est 和 true 是估计底与真实底。equal 将每头六种均值改动都缩至最短，raw 保留原长。near/sibling/other 为同子类异线索、同大类另一子类、异大类。same/away 为相同来源位置、不同来源位置。gap 为正确主题减配对主题，acc 是四选一，nll 是全词表正确词负对数概率。__theme 是近主题减异主题，两位置平均。__cross 是同主题异位减异主题同位。group 为配对重抽组。附脚本需原项目依赖。''')
s=(D/'meeting.md').read_text()
s=s.split('[测前约定和复核记录]')[0]
body=markdown.markdown(s,extensions=['tables'])
def embed(m):
 f=D/m[1]
 return '<a download="'+f.name+'" href="data:application/octet-stream;base64,'+base64.b64encode(f.read_bytes()).decode()+'">'+m[2]+'</a>'
body=re.sub(r'<a href="([^"]+\.(?:zip|svg))">([^<]*)</a>',embed,body)
for name in ['local','align','topic']:
    body=re.sub('<img[^>]*src="'+name+r'\.png"[^>]*>',lambda m:(D/(name+'.svg')).read_text(),body)
assert 'src="' not in body
body=body.replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
body=re.sub(r'<h3>','<h3>',body)
for i,h in enumerate(['目的','结论','假设','实验分析','一分钟口述']):
 body=body.replace('<h2>'+h+'</h2>',f'<h2 id="s{i}">'+h+'</h2>')
for i in [1,2,3]:
 body=body.replace(f'<h3>{i}　',f'<h3 id="c{i}">{i}　',1)
doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>1221 共同信息与跨层对应</title><style>
:root{--ink:#172f46;--teal:#006857}*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:var(--ink);font:18px/1.72 system-ui,"Noto Sans CJK SC",sans-serif}main{max-width:1110px;margin:auto;padding:32px 52px 90px;background:white}nav{position:sticky;top:0;z-index:1;background:#102a40;padding:12px 4%;display:flex;justify-content:center;gap:22px;flex-wrap:wrap;font-size:16px}nav a{color:white;text-decoration:none}a{color:#204fa2;text-underline-offset:4px}h1{font-size:clamp(26px,3vw,37px);line-height:1.35}h2{margin:30px 0 12px;color:var(--teal);font-size:26px;scroll-margin-top:100px}h3{font-size:22px;margin:25px 0 8px;scroll-margin-top:86px;border-left:5px solid #008277;padding-left:14px}p{margin:12px 0}svg{width:100%;display:block;background:white}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:17px;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{padding:7px 12px;border-bottom:1px solid #dfe7ef}th{background:#eaf1f8}strong{color:var(--teal)}blockquote{background:#edf6f5;padding:12px 22px;margin:0;border-radius:8px}p:has(a[download]){font-size:16px;margin:15px 0 34px}a[download]{font-weight:600}footer{font-size:14px;color:#45647c;margin-top:35px} @media(max-width:650px){body{font-size:16px}main{padding:14px}nav{font-size:14px;gap:8px;padding:10px}h3{font-size:19px}table{font-size:15px}th,td{padding:6px 9px}}@media print{nav{display:none}main{padding:0}body{font-size:14px}h3,svg,table{break-inside:avoid}h3{break-after:avoid}}
</style><nav><a href="#s0">目的</a><a href="#c1">① 共同性</a><a href="#c2">② 对应</a><a href="#c3">③ 拓展</a><a href="#s2">假设</a><a href="#s3">实验分析</a><a href="#s4">一分钟口述</a></nav><main>'''+body+'''<footer>12 月 21 日 · 冻结模型分析 · 本页含全部实测图与三个下载包，离线可读。数据三附测前约定、运行记录和程序。图内区间均为逐项 95% 区间。</footer></main></html>'''
(D/'index.html').write_text(doc)
