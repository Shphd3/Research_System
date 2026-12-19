"""Standalone measured plot and offline reader. Run tabulate.py first."""
import csv,json,sys,html,math
from pathlib import Path
root=Path(__file__).resolve().parent
def load(name):
    with (root/(name+'.csv')).open() as f:return list(csv.DictReader(f))
curves,guards,totals,paired,qual,ivy,sentences=[load(x) for x in ('curves','guards','totals','paired','qualification','ivy','sentences')]
names=['A 同职业','B 换职业','C 停更']
colors=['#b44824','#1462a2','#12735f']
def pick(table,key):
    return {a:[v for v in table if v['arm']==a and (v['stage'],v['lr'])==key] for a in 'ABC'}
def plot(lines,metric,limit,ticks,pct,axis,scope,threshold=None,kind='all'):
    w,h=580,330
    def X(x):return 63+float(x)*492/64
    def Y(v):return 263-210*(float(v)-limit[0])/(limit[1]-limit[0])
    def val(y):return f'{y*100:.0f}%' if pct else f'{y:.2g}'
    def line(x,y,u,v,c='#dbe2e4',sw=1,dash=''):
        return f'<path d="M{x:.1f} {y:.1f}L{u:.1f} {v:.1f}" stroke="{c}" stroke-width="{sw}" stroke-dasharray="{dash or "none"}" fill="none"/>'
    def text(x,y,s,size=16,weight=400,color='#435565',align='middle'):
        return f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{align}">{s}</text>'
    body=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{scope}，{axis}" font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif"><rect width="100%" height="100%" fill="#fff"/>'
    body+=text(12,25,axis,18,700,'#152f43','start')
    for v in ticks:
        body+=line(X(0),Y(v),X(64),Y(v))
        body+=text(X(0)-7,Y(v)+6,val(v),15,400,'#3b5160','end')
    for x in [0,8,16,24,32,40,48,56,64]:
        body+=text(X(x),286,str(x),15)
    body+=text(305,316,'见到例外的次数 · 每轮一次',16)
    if threshold is not None:body+=line(X(0),Y(threshold),X(64),Y(threshold),'#988063',1.7,'4 4')
    for i,a in enumerate('ABC'):
        if kind=='ab' and a=='C':continue
        pts=[(X(v['epoch']),Y(v[metric])) for v in lines[a]]
        c=colors[i]
        body+=line(278+i*96,19,302+i*96,19,c,3.4,['','7 3','2 3'][i])+text(306+i*96,24,names[i],14,600,c,'start')
        points=' '.join(f'{x:.2f},{y:.2f}' for x,y in pts)
        body+=f'<polyline points="{points}" fill="none" stroke="{c}" stroke-width="3.1" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="{["none","8 4","2 5"][i]}"/>'
        for j,(x,y) in enumerate(pts):
            if len(pts)<=8 or (j+1)%8==0:
                body+=f'<circle cx="{x}" cy="{y}" r="{4-i*.75}" fill="{c}"/>'
    return body+'</svg>'

def charts(k):
    a=pick(curves,k);b=pick(guards,k)
    low=min(float(v['reg_acc']) for u in b.values() for v in u)
    lo=min(.90,math.floor(low*10)/10)
    lab=('独立确认' if k[0]=='confirm' else '开发')+'，常规步长 '+k[1]
    loss=max(float(x['post']) for u in a.values() for x in u)
    high=math.ceil(loss/4)*4
    data=[plot(a,'share',(0,1),[0,.2,.4,.6,.8,1],True,'已连续三次答对',lab,.2),
          plot(b,'reg_acc',(lo,1),[lo,(lo+.95)/2,.95,1],True,'常规三措辞准确率',lab,.95) if lo<.875 else
          plot(b,'reg_acc',(.90,1),[.90,.92,.94,.95,.96,.98,1],True,'常规三措辞准确率',lab,.95),
          plot(a,'post',(0,high),[j*high/4 for j in range(5)],False,'间隔后答案损失 · nat',lab)]
    for i,svg in enumerate(data):
        (root/(k[0]+'_'+k[1]+'_'+['success','guard','loss'][i]+'.svg')).write_text(svg)
    return data
def matrix(k):
    rr=pick(totals,k)
    data=''
    for i,a in enumerate('ABC'):
        x=rr[a][0]
        num=lambda field:float(x[field])
        data+=f'<tr><th style="color:{colors[i]}">{names[i]}</th><td>{x["early"]}</td><td>{x["passed"]} / {x["n"]}</td><td>{100*num("regular"):.3f}%</td><td>{num("R"):.2f}</td><td>{num("G"):.4f}</td><td>{num("D"):+.4f}</td></tr>'
    return '<div class="scroll"><table><thead><tr><th>条件</th><th>4 轮内</th><th>64 轮内</th><th>常规保留</th><th>等待计分</th><th>刚学收益</th><th>间隔回升</th></tr></thead><tbody>'+data+'</tbody></table></div>'
def decisions(x):
    a,b,c=(float(x[k]) for k in ('min_reg','max_early','min_late'))
    msg=[]
    if a<.95:msg.append('常规准确率低于 95%')
    if b>.80:msg.append('前四轮达标超过 80%')
    if c<.20:msg.append('64 轮达标不足 20%')
    return '、'.join(msg) if msg else '分辨率和常规质量均合格'
if __name__=='__main__':
    headline=(root/'reading.txt').read_text().strip().splitlines()
    panels=controls=''
    main=len(qual)-1
    for j,x in enumerate(qual):
        k=x['stage'],x['lr']
        badge='开发' if k[0]=='dev' else '确认'
        lab=badge+' · '+x['lr']
        n=168 if k[0]=='dev' else 504
        controls+=f'<button aria-pressed="{str(j==main).lower()}" data-id="{j}">{lab}</button>'
        svgs=charts(k)
        panels+=f'<article id="p{j}"><h3>{lab}　{decisions(x)}</h3><div class="grid">{svgs[0]}{svgs[1]}</div>'
        panels+='<p class="small">窄屏可左右滑动图表。第一张图按例外计数，虚线为期末 20% 要求。第二张图只在 6 个轮次取样，虚线为期末 95% 要求。注意两图纵轴范围不同。两项只约束 A 和 B。</p>'+matrix(k)
        panels+=f'<p class="small">每组 {n} 道题。前两列数达标题数。未达标者等待计 65。后两列按前 8 轮等权，单位为 nat。回升为正时，正确物品的概率降低。各组按各自轨迹计算。下节的同起点回放另算。</p><details><summary>查看同一步长下，正确物品的损失如何变化</summary><div class="single">{svgs[2]}</div><p>同一组使用同一条留出句评分。越低越好。模型对正确物品更有把握时，第一名仍可能是其他物品。</p></details></article>'
    demo={}
    for lr in ('0.01','0.03','0.1'):
        demo[lr]={a:[[v['pre_word'],v['immediate_word'],v['post_word'],*[float(v[m+'_prob']) for m in ('pre','immediate','post')],int(v['streak3'])] for v in ivy if v['arm']==a and v['lr']==lr] for a in 'ABC'}
        assert all(len(v)==64 for v in demo[lr].values())
    page=(root/'layout.html.in').read_text()
    for key,value in dict(replay=(root/'ivy_replay.svg').read_text(),audit=(root/'audit.html.in').read_text(),title=headline[0],message=headline[1],nextstep=headline[2],controls=controls,panels=panels,main=str(main),demo=json.dumps(demo),sentences=json.dumps(sentences),first=sentences[0]['test'],notes=headline[3]).items():
        page=page.replace('%%'+key+'%%',value)
    assert '%%' not in page
    (root/'index.html').write_text(page)
