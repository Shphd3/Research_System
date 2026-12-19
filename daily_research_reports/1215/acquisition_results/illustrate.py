"""Single pre-specified Ivy example. Same-state replay in A, round four. Reuse the recorded CE."""
from pathlib import Path
import csv, math
folder=Path(__file__).resolve().parent
with (folder/'ivy.csv').open() as f:
    r,=[v for v in csv.DictReader(f) if v['lr']=='0.1' and v['arm']=='A' and v['epoch']=='4']
p=[float(r['pre_prob']),float(r['immediate_prob']),float(r['post_prob']),math.exp(-float(r['immediate'])-float(r['shadow']))]
assert list(v>.5 for v in p)==[False,True,False,True]
s=['<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Ivy 木工第 4 轮，正确物品的概率变化" viewBox="0 0 880 416" font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif"><rect width="880" height="416" rx="14" fill="#fff"/>']
def text(x,y,t,n=19,c='#1e3547',b=400,align='start'):
    s.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{n}" font-weight="{b}" fill="{c}">{t}</text>')
def line(x,y,u,v,col,dash='none'):
    s.append(f'<path d="M{x} {y}L{u} {v}" stroke="{col}" stroke-width="1.5" stroke-dasharray="{dash}"/>')
text(22,38,'Ivy 镇的木工领什么？',26,b=700)
text(855,37,'同一留出句  ·  答案为 compass 的概率',19,'#486674',align='end')
text(22,77,'第 4 轮    /    从同一个刚学完的模型，分别读两组常规句。两组只有 3 句不同。',18)
left=265
width=475
for x in (0,.25,.5,.75,1):
    xx=left+x*width
    text(xx,114,f'{x:.0%}',15,'#486674',align='middle')
for j,(v,cap,c,sub) in enumerate(zip(p,['本轮开始','学一次 Ivy 的例外','随后读同职业常规句','改读其他职业常规句'],['#647689','#12735f','#b44824','#1462a2'],['锤子','指南针','锤子','指南针'])):
    y=[145,198,276,331][j]
    text(22,y+6,cap,19,c,600)
    s.append(f'<rect x="{left}" y="{y-11}" height="22" width="{width}" rx="5" fill="#f0f3f5"/><rect x="{left}" y="{y-11}" height="22" width="{v*width:.2f}" rx="5" fill="{c}"/>')
    text(left+v*width+10,y+6,f'{100*v:.2f}%',18,c,700)
    text(851,y+6,sub,18,c,500,'end')
line(23,234,854,234,'#cfdbde','6 4')
text(22,390,'末两行是从第二行分出的两个结果。换职业只临时回放，没有写回主模型。',17,'#486674')
s.append('</svg>')
(folder/'ivy_replay.svg').write_text(''.join(s))
