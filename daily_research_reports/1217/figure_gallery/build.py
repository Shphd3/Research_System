"""Build the N9w figures from the paired measurements and check the sign of both contrasts."""
import csv
import json
from html import escape
from pathlib import Path
from statistics import mean
from math import isclose

here = Path(__file__).resolve().parent
source = here.parents[3] / 'MoE_Router/experiments/1217_unet_moe/analysis/wiki_n9'
candidate,baseline='h_stack_fg','hl_gg'
def subset(file):
    with (source/file).open() as f:
        return [r for r in csv.DictReader(f) if r['bucket']=='tail_first' and r['metric']=='nll']
pairs={r['condition']:r for r in subset('paired.csv') if r['model']==candidate and r['ref']==baseline}
scores={(r['model'],r['condition']):float(r['mean']) for r in subset('scores.csv')}
for model in (candidate,baseline):
    assert isclose(scores[model,'with']-scores[model,'without'],scores[model,'transfer'],abs_tol=1e-12)
rows=[pairs[k] for k in ('rare','transfer')]
for r in rows:
    k=r['condition']
    delta=float(r['delta'])
    assert isclose(scores[candidate,k]-scores[baseline,k],delta,abs_tol=1e-12)
    for unit,n in [('domain',9),('seed',3)]:
        values=json.loads(r['per_'+unit])
        assert len(values)==n and sum(x<0 for x in values)==int(r[unit+'s_lower'])
        assert isclose(mean(values),delta,abs_tol=1e-12)
with (here/'n9w.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

ink='#122E47'
muted='#4D6376'
grey='#D7E1E8'
blue='#125BA2'
amber='#AE5306'
colors=(blue,amber)
paper='#FFFFFF'
font="Noto Sans CJK SC, PingFang SC, Microsoft YaHei, sans-serif"
def number(n):
    return f'{n:+.5f}'.replace('-','−')
def text(x,y,s,size=18,fill=ink,w=400,anchor='start'):
    return f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" font-weight="{w}" text-anchor="{anchor}">{escape(str(s))}</text>'
def line(x,y,X,Y,color=grey,width=1,dash='none'):
    return f'<line x1="{x}" y1="{y}" x2="{X}" y2="{Y}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}" />'
def dot(x,y,r,c,fill=paper,stroke=2.5):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{c}" stroke-width="{stroke}"/>'
def start(title,sub,tag):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="656" viewBox="0 0 1280 656" role="img" font-family="{font}">',
        f'<title>{title}</title><desc>{sub}</desc>','<rect width="1280" height="656" fill="white"/>',
        '<g id="heading">',text(48,46,'N9w    /    低频首见词',20,blue,700),text(1232,46,tag,19,muted,500,'end'),
        text(46,108,title,39,ink,700),text(48,151,sub,21,muted),'</g>']
def save(name,items):
    (here/(name+'.svg')).write_text('\n'.join(items+['</svg>'])+'\n')

p=start('长尾损失更低，额外迁移收益仍不确定','固定预算和长尾曝光，把 5,120 条无关文本换成相关文本。两种架构都进步了，哪一种多学了一点？','01   /   总体判断')
x=lambda v: 711+v*31000
p+=['<g id="scale">',line(48,181,1232,181),text(48,222,'比较对象',18,muted,600),
    text(401,222,'候选更好',18,blue,600),text(711,222,'无差异',18,muted,500,'middle'),
    text(1021,222,'基线更好',18,muted,500,'end'),text(1232,222,'均值差  /  nat',18,muted,600,'end')]
for i in (-10,-5,0,5,10):
    u=x(i/1000)
    p.extend([line(u,240,u,483,'#8095A8' if not i else grey,2 if not i else 1,'6 6' if not i else 'none'),
              text(u,515,'0' if not i else f'{i/1000:+.3f}'.replace('-','−'),18,muted,400,'middle')])
p.extend(['</g>',line(48,362,1232,362)])
for i,(r,c) in enumerate(zip(rows,colors)):
    y=297+130*i
    a,b,m=[x(float(r[k])) for k in ['lo','hi','delta']]
    label=['低曝光下，谁的损失更低？','换入资料后，谁降得更多？'][i]
    p+=['<g id="'+r['condition']+'">',text(48,y-2,label,23,ink,700),
        text(48,y+33,f"{r['domains_lower']} / 9 个主题候选占优",19,c,500),
        line(a,y,b,y,c,5),line(a,y-13,a,y+13,c,3),line(b,y-13,b,y+13,c,3),
        dot(m,y,11,paper,c,3),text(1232,y+2,number(float(r['delta'])),29,c,700,'end'),
        text(1232,y+34,['区间在零左侧','区间跨过零'][i],18,muted,400,'end'),'</g>']
p+=['<g id="notes">',line(48,548,1232,548),dot(57,582,6,ink,ink),text(74,589,'均值差',18,ink),
    line(189,582,231,582,ink,3),line(189,575,189,589,ink,2),line(231,575,231,589,ink,2),text(245,589,'95% 配对自举区间',18),
    text(1232,589,'候选 h_stack_fg  减  基线 hl_gg    /    3 个种子，9 个固定主题等权',18,ink,400,'end'),
    text(48,627,'首行比较损失，次行比较损失变化（换入后减换入前）。每个主题保留 256 条训练样本，开发集含 98,835 个低频首见位置。',17,muted),'</g>']
save('n9w',p)
p=start('拆到每个主题，两个问题的答案不同','每个点是三个种子的均值。左图九个主题都偏向候选，右图有五个主题偏向基线。两图同尺度，负值有利于候选。','02   /   逐主题')
p.extend([line(48,179,1232,179),text(48,218,'主题',18,muted,600)])
for i,(r,c) in enumerate(zip(rows,colors)):
    mid=364+i*593
    p+=['<g id="'+r['condition']+'">',text(mid,218,['低曝光下的损失差','换入资料后的损失变化之差'][i],22,c,700,'middle')]
    for tick in [-.02,-.01,0,.01,.02]:
        u=mid+tick*12000
        p+=[line(u,236,u,550,'#8D9FAF' if not tick else grey,1.7 if not tick else 1,'5 5' if not tick else 'none'),
            text(u,582,'0' if not tick else f'{tick:+.2f}'.replace('-','−'),17,muted,400,'middle')]
    for j,v in enumerate(json.loads(r['per_domain'])):
        y=255+j*34.5
        u=mid+v*12000
        if not i:p.append(text(64,y+6,j,18,muted,500,'middle'))
        p.extend([line(mid,y,u,y,c,3),dot(u,y,6,c,c if v<0 else paper,2.5)])
    p+=['</g>']
p+=[text(48,633,'主题编号沿用原始评估顺序。单位为 nat / 词元，实心点表示候选占优，空心点表示基线占优。主题数不能替代配对区间。',17,muted)]
save('topics',p)
