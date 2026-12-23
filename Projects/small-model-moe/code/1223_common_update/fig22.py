import os,csv,math
from pathlib import Path
from html import escape
E=Path(os.environ['XE']);R=Path(os.environ['XR'])
blue='#1465a2';orange='#bb5317';teal='#00796e';ink='#152f46';sub='#4c6576';grid='#dbe4eb'
def data(f):return list(csv.DictReader(open(E/(f+'.csv'))))
def only(f,**keys):
    a=[r for r in data(f) if all(r[k]==str(v) for k,v in keys.items())]
    assert len(a)==1,keys
    return a[0]
def box(x,y,w,h,f,rad=0):out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{f}"/>')
def line(x,y,r,b,c=grid,w=1.35):out.append(f'<line x1="{x}" y1="{y}" x2="{r}" y2="{b}" stroke="{c}" stroke-width="{w}"/>')
def label(x,y,s,sz=18,c=ink,wt=440,anc='start'):out.append(f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-weight="{wt}" font-size="{sz}" fill="{c}" text-anchor="{anc}">{escape(str(s))}</text>')
def begin(h,title,subtitle):
    global out
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{h}" viewBox="0 0 1080 {h}" role="img"><title>{escape(title)}</title>']
    box(0,0,1080,h,'white');label(30,43,title,29,ink,700);label(30,76,subtitle,18,sub)
def end(name):(R/(name+'.svg')).write_text(''.join(out)+'</svg>')
def dot(x,y,c,rect=False):
    if rect:box(x-6,y-6,12,12,c,1)
    else:out.append(f'<circle cx="{x}" cy="{y}" r="6.7" fill="{c}"/>')
def mark(sc,y,r,c,rect=False,factor=1,field=('mean','lo','hi')):
    a,b,d=[sc(float(r[t])*factor) for t in field]
    line(b,y,d,y,c,3.4);line(b,y-6,b,y+6,c,2);line(d,y-6,d,y+6,c,2);dot(a,y,c,rect)
def axis(a,b,l,h,ticks,fmt=str):
    sc=lambda x:a+(x-ticks[0])/(ticks[-1]-ticks[0])*(b-a)
    for t in ticks:
        x=sc(t);line(x,l,x,h,grid if t!=0 else '#8094a3',1.3 if t!=0 else 1.9);label(x,h+25,fmt(t),17,sub,440,'middle')
    return sc
def stage():
    begin(488,'The cost of reusing KV depends on which version is read','V7-Full · Step 6,000 · Stage B · 256 paired web documents × 32 targets · 95% document bootstrap intervals')
    label(30,123,'Reader and source',19,ink,650);label(402,123,'Increase in NLL (nat/target)',19,ink,650)
    scale=axis(381,1010,144,381,[0,.03,.06,.09,.12,.15],lambda t:f'{t:.2f}')
    for j,(src,t,s,c) in enumerate([('adjacent','mid','L5 reads L4',sub),('adjacent','last','L6 reads L5',teal),('fixed','last','L6 reads L4',orange)]):
        r=only('stage',model='Full6000',source=src,reader=t)
        y=179+84*j
        label(30,y+6,s,22,c,700);label(307,y+6,'%.4f'%float(r['mean']),21,c,700,'end')
        mark(scale,y,r,c,j==2)
    label(30,452,'Only the indicated reader changes. Each loss is measured against the intact model.',18,sub)
    end('01_distance')
def key():
    begin(606,'Can a predictor replace the second key update?','V7-Base · Step 61,036 · Reader L3 · 512 paired web documents × 32 targets · 95% document bootstrap intervals')
    label(30,126,'Key supplied to L3',19,ink,650)
    label(351,126,'Key error (% of old)',18,ink,650)
    label(687,126,'NLL increase (0.001 nat/target)',18,ink,650)
    sc=axis(352,552,148,474,[0,25,50,75,100]);sy=axis(691,982,148,474,[-1,0,1,2,3,4,5])
    for i,(tag,name,c) in enumerate([('A','Old key',sub),('B','True top 8 only',blue),('C','True remaining 120',blue),('mlpAll','Predict all 128',orange),('mlp','True top 8 + predict 120',teal)]):
        y=182+i*65
        if i==3:line(30,y-32,1040,y-32,grid)
        r=only('recon',key=tag);q=only('web_eff',measure=tag)
        label(30,y+6,name,19,c,640)
        mark(sc,y,r,c,False,100,('krel','klo','khi'));label(627,y+6,f"{float(r['krel'])*100:.1f}",18,c,650,'end')
        mark(sy,y,q,c,True,1000);label(1050,y+6,f"{float(q['mean'])*1000:.2f}",18,c,650,'end')
    label(30,538,'Lower is better. Both panels compare against the true L2 key. Key error is the sum of squared differences.',17,sub)
    label(30,572,'The last two rows use the same MLP. Only the source of the top eight coefficients changes.',18,ink,600)
    end('02_key')
def ability():
    begin(532,'Recognizing a topic and following a changed condition','V7-Base · Step 61,036 · 128 pairs per wording · Forced choice · 95% pair bootstrap intervals')
    label(32,120,'Task',19,ink,650)
    for i,(name,c) in enumerate([('Wording A',blue),('Wording B',orange)]):
        dot(420+191*i,114,c,i);label(436+191*i,120,name,18,c,600)
    label(1045,120,'Correct / total',17,sub,600,'end')
    sc=axis(328,858,142,431,[0,20,40,60,80,100])
    for j,(g,name) in enumerate([(0,'Subject'),(2,'Topic'),(3,'Numerical answer'),(3,'Both answers correct')]):
        y=175+j*73
        label(32,y+7,name,19,ink,600)
        for i,c in enumerate([blue,orange]):
            r=only('ability',split='new',task=g,style=('joint'+str(i)) if j==3 else 'ab'[i])
            yy=y+13*(2*i-1);mark(sc,yy,r,c,i,100,('acc','lo','hi'))
            label(1038,yy+6,r['correct']+' / '+r['n'],18,c,650,'end')
    label(600,489,'Accuracy (%)',18,ink,600,'middle')
    label(32,515,'The last row counts a pair only when both answers follow the changed condition.',16,sub)
    end('03_semantics')
stage();key();ability()
