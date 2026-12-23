"""Reproduce meeting plots from the frozen E22 results. No fitting or model runs."""
from pathlib import Path
import csv,html,os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parents[3]
SRC=ROOT/'research/small-model-moe/main/explore/1223_common_update'
RAW=Path('/data/250010109/MoE_Router/experiments/1223_common_update')
def table(name):
    with (SRC/(name+'.csv')).open() as f: return list(csv.DictReader(f))
def row(tab,**kw):
    r,=[r for r in tab if all(r[k]==str(v) for k,v in kw.items())]
    return np.array([float(r[k]) for k in ('mean','lo','hi')])
web=table('depth_effects')
lex=table('identity6000')
questions={s:table('depth_questions'+str(s)) for s in [3000,6000]}
def cost(a,k,s=6000):return row(web,stage=a,step=s,action=k)*1000
def margin(a,g,k,s=6000):return row(questions[s],stage=a,task=g,action=k)*1000
def acc(obj,y):return row(lex,task=y,object=obj)*100
def interval(x):
    x=np.asarray(x).ravel().astype(float)
    n=len(x)
    w=np.random.default_rng(122322).multinomial(n,np.repeat(1/n,n),5000)/n
    return np.r_[x.mean(),np.quantile(w@x,[.025,.975])]*1000
def check():
    # Validate signs, units, and denominators directly from stored outputs.
    rows=[];score=[]
    for s in [6000,3000]:
        q=np.load(RAW/f'question{s}.npz')
        w=np.load(RAW/f'depth{s}.npz')
        for a in (1,4,7):
            loss=lambda k:w[str(a)+k].astype(float).mean(1)
            assert w['E'].shape==(512,32)
            d=loss('KFa')-loss('KFb')
            t=loss('KFb')-w['E'].astype(float).mean(1)
            for name,x in [('KFa-KFb',d),('KFb',t),('swap-Fb',loss('swap')-loss('Fb')),('insert-Fb',loss('insert')-loss('Fb'))]:
                np.testing.assert_allclose(interval(x),cost(a,name,s),atol=1e-6)
            rows.append((s,a,'earlier gain minus later gain','document',512,*interval(d-t)))
            def m(k):
                v=q[str(a)+k]
                return (v[:,0]-v[:,1]).reshape(8,32,2,3,-1).mean((2,4))
            def full(name):
                v=q[str(a)+name]
                return (v[:,0]-v[:,1]).reshape(8,32,2,3,2).mean(-1)
            first,second=full('KFa'),full('KFb')
            for g in (1,2,3):
                for tag,t in [('all',slice(None)),('math',slice(0,4)),('physics',slice(4,8))]:
                    x,y=first[t,:,:,g-1],second[t,:,:,g-1]
                    ci=interval((y-x).mean(-1))
                    if tag=='all':
                        np.testing.assert_allclose(ci,margin(a,g,'KFa-KFb',s),atol=1e-5)
                        for val,act in [(x,'KFa'),(y,'KFb')]:
                            assert (val>0).sum()==int(next(j['hits'] for j in questions[s] if int(j['stage'])==a and int(j['task'])==g and j['action']==act))
                    score.append((s,a+2,['subject','branch','topic'][g-1],tag,x.size,(x>0).sum(),(y>0).sum(),((x<=0)&(y>0)).sum(),((x>0)&(y<=0)).sum(),*ci))
                    if g==1 and tag!='all' and s==6000:parts[a,tag]=(ci,(x>0).sum(),(y>0).sum())
                for k in ['B','C','D']:
                    np.testing.assert_allclose((m(k)-m('A'))[:,:,g-1].mean()*1000,margin(a,g,'A-'+k,s)[0],atol=.001)
                diff=(m('B')-m('C'))[:,:,g-1]
                for unit,x in [('family',diff),('topic',diff.mean(1))]:
                    rows.append((s,a,f'G{g} top 8 minus remaining 120',unit,x.size,*interval(x)))
    z=np.load(RAW/'identity6000.npz')
    for obj in ('V1','V4','V7','F7','N7'):
        for y in ('token','prev'):
            np.testing.assert_allclose(interval(z[y+obj])/10,acc(obj,y),atol=1e-5)
    with (D/'labels.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['step','reader','task','group','judgments','first_hits','second_hits','wrong_to_correct','correct_to_wrong','change_millinats','low95_family','high95_family'])
        out.writerows(score)
    with (D/'checks.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['step','stage_start','paired_comparison','unit','n','mean_millinats','low95','high95'])
        out.writerows(rows)
    print('OK: website losses, three stages, two checkpoints, all question levels and ten identity scores')
ink='#14283F';slate='#4C6076';blue='#3657B5';teal='#00796F';grid='#d6e0e8';light='#f2f6fa'
def start(i,title,subtitle,h):
    global arr
    arr=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title{i} desc{i}" width="1080" height="{h}" viewBox="0 0 1080 {h}"><title id="title{i}">{title}</title><desc id="desc{i}">{subtitle}</desc><rect width="1080" height="{h}" fill="white"/><g font-family="Arial, Liberation Sans, sans-serif" font-variant-numeric="tabular-nums">']
    tx(26,39,title,27,ink,700)
    tx(26,70,subtitle,17,slate)
def tx(x,y,v,size=18,c=ink,w=400,anchor='start'):
    arr.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{w}" fill="{c}">{html.escape(str(v))}</text>')
def line(x,y,z,t,c=grid,w=1.3):
    arr.append(f'<line x1="{x}" y1="{y}" x2="{z}" y2="{t}" stroke="{c}" stroke-width="{w}"/>')
def rect(x,y,w,h,c,r=0):arr.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
def mark(x,y,j):
    if j==0:arr.append(f'<circle cx="{x}" cy="{y}" r="6.7" fill="{blue}" stroke="white" stroke-width="1.1"/>')
    else:rect(x-6,y-6,12,12,teal,1)
def key(x,y,j,v):
    mark(x,y-5,j);tx(x+15,y,v,17,[blue,teal][j],600)
def axis(x,x1,lo,hi,ticks,y1,y2):
    f=lambda m:x+(x1-x)*(m-lo)/(hi-lo)
    for v in ticks:
        t=f(v)
        line(t,y1,t,y2,slate if v==0 else grid,1.6 if v==0 else 1.1)
        tx(t,y2+23,str(v).replace('-','−'),16,slate,400,'middle')
    return f
def point(f,y,r,j):
    m,a,b=r;c=[blue,teal][j];line(f(a),y,f(b),y,c,2.6)
    for v in (a,b):line(f(v),y-5,f(v),y+5,c,2)
    mark(f(m),y,j)
def save(name):
    (D/(name+'.svg')).write_text('\n'.join(arr+['</g></svg>']))
def fig1():
    start(1,'What does each KV update add to web prediction?','V7-Full   /   Step 6,000   /   512 documents × 32 targets   /   95% paired bootstrap intervals by document',475)
    line(540,98,540,425)
    for p,x in enumerate((28,561)):
        tx(x,116,['Gain from a newer KV pair','Cost of changing the second value mix'][p],21,ink,700)
        key(x+8,151,0,['First to second','Replace new V'][p])
        key(x+226,151,1,['Second to third','Restore old proportions'][p])
        f=axis(x+93,x+402,-15,90,[-10,0,20,40,60,80],174,360)
        for i,a in enumerate([1,4,7]):
            y=201+65*i
            tx(x,y-2,'Stage '+'ABC'[i],17,ink,600);tx(x,y+18,f'Read L{a+2}',15,slate)
            if i!=2:line(x,y+32,x+485,y+32)
            for j,k in enumerate([['KFa-KFb','KFb'],['swap-Fb','insert-Fb']][p]):
                m=cost(a,k);t=y+(-11 if j==0 else 11)
                point(f,t,m,j);tx(x+485,t+6,f'{m[0]:.2f}'.replace('-','−'),18,[blue,teal][j],700,'end')
        tx(x+248,414,['NLL reduction (0.001 nat per target)','NLL increase (0.001 nat per target)'][p],17,slate,500,'middle')
    line(26,429,1054,429)
    tx(26,457,'Left  /  Same reader, three KV sources.       Right  /  Reader key held fixed. Each change starts from the second mix.',17,slate)
    save('01_update')
def fig2():
    start(2,'Which token can a linear classifier identify?','V7-Full   /   Step 6,000   /   128 frequent tokens   /   256 held-out documents   /   95% intervals by document',458)
    key(36,114,0,'Current token');key(232,114,1,'Previous token')
    tx(918,114,'Current',17,blue,600,'end');tx(1041,114,'Previous',17,teal,600,'end')
    rect(18,272,1040,105,light,8)
    f=axis(279,797,0,100,[0,20,40,60,80,100],132,379)
    for i,(obj,label) in enumerate(zip(['V1','V4','V7','N7','F7'],['Raw V1','Raw V4','Raw V7','F7 without V0','F7 with V0'])):
        y=149+47*i+(31 if i>2 else 0);tx(32,y+6,label,19,ink,600)
        for j,task in enumerate(('token','prev')):
            v=acc(obj,task);point(f,y,v,j);tx([918,1041][j],y+6,'%.2f%%'%v[0],18,[blue,teal][j],650,'end')
    tx(537,430,'Mean accuracy by document (%)',17,slate,500,'middle')
    save('02_tokens')
parts={}
def fig3():
    start(3,'Does a newer KV pair help distinguish the subject, branch or topic?','V7-Full   /   Step 6,000   /   256 question families × 2 wordings   /   First to second KV pair   /   95% intervals by family',472)
    line(526,96,526,428)
    tx(26,110,'Correct-label margin by task',21,ink,700)
    tx(549,110,'Subject task by true label',21,ink,700)
    tx(26,140,'512 judgments per task',17,slate)
    key(561,140,0,'Math');key(658,140,1,'Physics');tx(1050,140,'Correct / 256',17,slate,600,'end')
    f=axis(181,429,-125,225,[-100,0,100,200],154,384)
    b=axis(616,857,-520,520,[-400,0,400],154,384)
    for i,a in enumerate([1,4,7]):
        y=192+77*i
        for l in (27,549):tx(l,y+6,f'L{a+2}',19,ink,700)
        if i!=2:
            line(26,y+39,510,y+39);line(549,y+39,1053,y+39)
        for j,task in enumerate(('Subject','Branch','Topic')):
            m=margin(a,j+1,'KFa-KFb');t=y-23+j*23
            tx(76,t+6,task,17,ink)
            point(f,t,m,0);tx(509,t+6,f'{m[0]:+.1f}'.replace('-','−'),17,blue,650,'end')
        for j,tag in enumerate(('math','physics')):
            ci,x,z=parts[a,tag];t=y-14+28*j
            point(b,t,ci,j)
            tx(937,t+6,f'{ci[0]:+.1f}'.replace('-','−'),17,[blue,teal][j],650,'end')
            tx(1050,t+6,f'{x} → {z}',17,[blue,teal][j],650,'end')
    tx(540,432,'Change in correct-label log margin (0.001 nat)',17,ink,600,'middle')
    tx(540,460,'Positive values favor the correct label. At L9 the two subjects move in opposite directions.',17,slate,400,'middle')
    save('03_labels')
if __name__=='__main__':
    check()
    fig1();fig2();fig3()

