"""Render the brief from archived predictions. No model execution or fitting."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import csv, html, re, pathlib
import numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
ROOT=D.parents[3]; E=ROOT/'research/small-model-moe/main/explore/1223_common_update'
RAW=Path('/data/250010109/MoE_Router/experiments/1223_common_update')
data={}
out=[]
boot=np.random.default_rng(122322).multinomial(256,np.full(256,1/256),5000)/256
for step in (3000,6000):
    rows=list(csv.DictReader((E/f'depth_questions{step}.csv').open()))
    z=np.load(RAW/f'question{step}.npz')
    def margin(tag):
        t=z[tag].astype(float)
        return (t[:,0]-t[:,1]).reshape(8,32,2,3,2).mean(-1)
    for stage,a in enumerate((1,4,7)):
        x,y=[margin(str(a)+'KF'+k) for k in 'ab']
        for j,task in enumerate(('Subject','Branch','Topic')):
            def load(tag):return next(r for r in rows if r['task']==str(j+1) and r['stage']==str(a) and r['action']==tag)
            u,v=x[...,j],y[...,j]
            d=(v-u).mean(2).flatten()
            ci=np.quantile(boot@d,[.025,.975])
            values=np.array([d.mean(),*ci])
            assert np.allclose(values,[float(load('KFa-KFb')[k]) for k in ('mean','lo','hi')],rtol=0,atol=1e-7)
            assert [int(load(t)['hits']) for t in ['KFa','KFb']]==[(u>0).sum(),(v>0).sum()]
            data[step,a,j]=values
            acc=(v>0).astype(float)-(u>0).astype(float)
            cilo,cihi=np.quantile(boot@acc.mean(2).flatten(),[.025,.975])
            for k,field in enumerate(['all','math','physics']):
                sl=[slice(8),slice(4),slice(4,8)][k]
                out.append(dict(step=step,reader=a+2,earlier=a,later=a+1,task=task,field=field,families=u[sl].size//2,prompts=u[sl].size,earlier_correct=int((u[sl]>0).sum()),later_correct=int((v[sl]>0).sum()),delta_acc_pp=100*acc[sl].mean(),lo_pp=cilo*100 if not k else '',hi_pp=cihi*100 if not k else '',delta_margin_nat=(v-u)[sl].mean(),lo=ci[0] if not k else '',hi=ci[1] if not k else ''))
with (D/'joint_kv.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
navy='#14324b';sub='#51677b';blue='#135b97';teal='#04766d';grid='#d9e2e9'
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="532" viewBox="0 0 1080 532" role="img"><title>Effects of changing the KV source by stage and label level</title><rect width="1080" height="532" fill="white"/>']
def label(x,y,t,sz=18,color=navy,b=450,align='start'):
    svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="Arial,sans-serif" font-size="{sz}" font-weight="{b}" text-anchor="{align}">{html.escape(t)}</text>')
def line(x,y,x1,y1,c=grid,w=1):svg.append(f'<line x1="{x}" y1="{y}" x2="{x1}" y2="{y1}" stroke="{c}" stroke-width="{w}"/>')
def symbol(x,y,j):
    svg.append(f'<circle cx="{x}" cy="{y}" r="5.8" fill="{blue}"/>' if j==0 else f'<rect x="{x-5.2}" y="{y-5.2}" width="10.4" height="10.4" fill="{teal}"/>')
label(25,40,'Which judgments benefit from a newer KV pair?',29,navy,700)
label(25,73,'V7-Full   /   256 question families × 2 wordings   /   Paired 95% intervals by family',18,sub)
for j,x in enumerate([748,900]):
    symbol(x,105,j);label(x+13,111,['Step 3,000','Step 6,000'][j],18,[blue,teal][j],600)
label(25,110,'Correct vs. alternative log-probability margin',18,navy,600)
for i,title in enumerate(['Subject','Branch','Topic']):label(25,212+85*i,title,19,navy,650)
for y in [163,248,333,418]:line(25,y,1050,y)
for col,a in enumerate([1,4,7]):
    start=146+col*307
    label(start+131,148,f'L{a+2} reads L{a+1} vs. L{a}',19,navy,640,'middle')
    def x(v):return start+250*(v+.15)/.40
    for tick in [-.1,0,.1,.2]:
        line(x(tick),163,x(tick),418,'#768a9c' if tick==0 else grid,1.7 if tick==0 else 1.1)
        label(x(tick),444,f'{tick:+.1f}' if tick else '0',17,sub,450,'middle')
    for j in range(3):
        for k,s in enumerate((3000,6000)):
            mid,l,h=map(x,data[s,a,j]);y=191+29*k+85*j;c=[blue,teal][k]
            line(l,y,h,y,c,3)
            for t in [l,h]:line(t,y-5,t,y+5,c,1.7)
            symbol(mid,y,k)
label(541,480,'Margin change with the later pair (nat)',19,navy,600,'middle')
label(26,514,'Positive values favor the newer pair. The zero line marks no change. Both checkpoints come from one run.',16,sub)
(D/'labels.svg').write_text(''.join(svg)+'</svg>')
import markdown
md=(D/'组会初稿.md').read_text()
body=markdown.markdown(md,extensions=['tables'])
for link in re.findall(r'\]\((.*?)\)',md):assert (D/link.split('#')[0]).exists(),link
body=re.sub(r'<p><img [^>]*src="([^"]+)"[^>]*></p>',lambda m:'<figure tabindex="0">'+(D/m[1]).read_text()+'</figure>',body)
assert body.count('<svg ')==3
body=body.replace('<h2>30 秒口述</h2>','<h2 id="speech">30 秒口述</h2>').replace('<h2>备查　实验边界</h2>','<h2 id="limits">备查　实验边界</h2>').replace('<table>','<div><table>').replace('</table>','</table></div>')
css='''*{box-sizing:border-box}body{margin:0;background:#f5f7f8;color:#192e42;font:17px/1.8 system-ui,sans-serif}main{max-width:1080px;background:white;margin:auto;border-top:5px solid #067467;padding:32px 58px}h1,h2{line-height:1.32}h1{font-size:1.9em}h2{font-size:1.4em;padding-top:20px;border-top:1px solid #d6e2e9;margin-top:30px;color:#0e4a6c}a{color:#13658a;text-underline-offset:3px}figure,div{overflow:auto;margin:1em auto}figure svg{display:block;width:100%;min-width:700px;height:auto}table{border-collapse:collapse;white-space:nowrap;font-size:15px}th,td{text-align:left;padding:8px 13px;border-bottom:1px solid #dce4ef}nav{font-size:15px;color:#40667e}strong{color:#103f60}li{margin-bottom:12px}#speech+p{background:#ecf7f4;padding:14px 20px;border-left:4px solid #00796e}p:has(strong:first-child){font-size:1.08em}@media(max-width:600px){main{padding:15px}body{font-size:16px}h1{font-size:1.6em}ul,ol{padding-left:1.5em}}'''
(D/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>不同阶段新写入的 KV 帮助模型分清什么？</title><style>'+css+'</style><main><nav>V7-Full　/　组会初稿　　 <a href="#speech">30 秒口述</a>　 <a href="#limits">实验边界</a></nav>'+body+'</main></html>')
