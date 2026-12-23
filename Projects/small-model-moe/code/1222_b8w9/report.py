"""Build the offline reader solely from recorded H17 tables."""
from pathlib import Path
import csv,json,os
log=Path(os.environ['H17_LOG'])
dst=Path('daily_research_reports/1222/b8w9_test')
dst.mkdir(exist_ok=True)
ex=json.loads((log/'example.json').read_text())
by={(r['case'],r['material'],r['metric']):r for r in csv.DictReader((log/'effects.csv').open())}
def v(k,t='action_0',s='base-15259'):
    z=by[s,t,k]
    return [float(z[w]) for w in ['est','lo','hi']]
def ci(k,t='action_0',s='base-15259',n=6):
    a,b,c=v(k,t,s)
    return f'{a:+.{n}f} <small>[{b:+.{n}f}, {c:+.{n}f}]</small>'.replace('-','−')
def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in r)+'</tr>' for r in rows)+'</tbody></table></div>'
def figure():
    bits=['<svg xmlns="http://www.w3.org/2000/svg" width="948" height="458" viewBox="0 0 948 458" role="img" aria-label="Changes in the occupational margin after L9 reallocation, including confidence intervals"><rect width="948" height="458" fill="white"/>']
    ink='#152f47';blue='#1854ae';red='#9a4a09'
    def label(x,y,txt,size=16,color=ink,weight=400,anchor='start'):
        bits.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans,Arial,sans-serif" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{txt}</text>')
    def line(x,y,X,Y,color,w):
        bits.append(f'<line x1="{x}" y1="{y}" x2="{X}" y2="{Y}" stroke="{color}" stroke-width="{w}"/>')
    label(22,33,'L9 within-phrase intervention',23,ink,700)
    label(22,61,'V7 Base 15,259 steps  ·  24 pairs per set  ·  Paired 95% intervals',16)
    for typ,name,c,x0 in [('action_0','Original',blue,258),('fresh_0','New occupations',red,614)]:
        label(x0,103,name,18,c,700)
        def X(num):return x0+120*(num+1.25)
        for a in [-1,-.5,0,.5,1]:
            line(X(a),116,X(a),376, '#718397' if a==0 else '#e0e5eb',1.8 if a==0 else 1)
            label(X(a),400,str(a).replace('-','−'),15,ink,400,'middle')
        for i,(k,n) in enumerate([('repair','Repair'),('repair_heat','Temperature only'),('repair_wrong','Position mismatch'),('damage','Reverse damage'),('damage_heat','Temperature only'),('damage_wrong','Position mismatch')]):
            a,b,d=[z*1000 for z in v(k,typ)]
            y=132+40*i+(20 if i>2 else 0)
            if i%3==0:col=c
            else:col='#667789'
            if typ=='action_0':label(22,y+6,n,17,ink,700 if i%3==0 else 400)
            line(X(b),y,X(d),y,col,2.4)
            for xx in [b,d]:line(X(xx),y-5,X(xx),y+5,col,2)
            bits.append(f'<circle cx="{X(a)}" cy="{y}" r="5.6" fill="{col}"/>')
    line(22,243,923,243,'#ccd6df',1.4)
    label(474,439,'Signed change in margin (× 0.001 logit)',17,ink,600,'middle')
    bits.append('</svg>')
    return ''.join(bits)
svg=figure()
(dst/'effects.svg').write_text(svg)
def render(s):
    return s.replace('@svg@',svg).replace('@data@',json.dumps(ex,ensure_ascii=False)).replace('@case@',table(
        ['路径','L8 句间分配','L9 八词比例','职业分差','正确词 NLL','首选词'],
        [[k,*row,f'{ex["cells"][k]["m"]:.6f}',f'{ex["cells"][k]["nll"]:.6f}',ex['cells'][k]['top'].strip()] for k,row in zip('ABCD',[('职业','A 自然产生'),('动物','B 自然产生'),('动物','换回 A'),('职业','换入 B')])])).replace('@main@',table(
        ['实测量','原题组 · 24 对','新职业组 · 24 对'],
        [[txt,ci(k),ci(k,'fresh_0')] for k,txt in [('share_shift','L8 职业句份额 A−B'),('tv_coarse','L9 八词内转移量'),('tv_syn','同义改写的转移量'),('align_coarse','沿异题方向移动'),('aligned_vs_syn','方向效应减同义对照'),('total','分差下降 A−B'),('repair','分差修复 C−B'),('damage','反向损害 A−D'),('gain_nll_total','总增损 B−A'),('gain_nll_repair','修复减损 B−C'),('gain_nll_damage','反向增损 D−A'),('repair_vs_heat','修复超出等熵对照'),('damage_vs_heat','损害超出等熵对照'),('repair_vs_wrong','修复超出错配对照'),('damage_vs_wrong','损害超出错配对照')]])).replace('@robust@',table(
        ['时刻与材料','分差下降 A−B','修复 C−B','损害 A−D'],
        [[t]+[ci(k,tag,'base-'+step) for k in ['total','repair','damage']] for t,tag,step in [('15259 旧保留题','reserved_0','15259'),('15259 改写','action_1','15259'),('15259 移位','actionshift_0','15259'),('30518 原题','action_0','30518'),('30518 新职业','fresh_0','30518')]]))
(dst/'index.html').write_text(render(Path(__file__).with_name('reader.html').read_text()))
