"""Measured figures for E21. All points are taken from the public experiment tables."""
from meetdata import *
ink='#14283F';slate='#4C6076';blue='#3657B5';teal='#00796F';warm='#B24929';pale='#F1F5FA'
grid='#D9E2EB';white='#FFFFFF';mist='#E8F4F1';zc='#8294A7'
def start(label,title,sub,h):
    global parts,H
    H=h
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 {h}" role="img"><title>{escape(title)}</title><rect width="1080" height="{h}" fill="white"/>']
    rect(32,20,58,32,ink,5)
    txt(61,43,label,18,white,'middle',700)
    txt(105,45,title,26,ink,'start',650)
    txt(33,83,sub,17,slate)
def finish(name,note):
    line(33,H-52,1047,H-52,grid,1.4)
    txt(33,H-19,note,16,slate)
    (R/(name+'.svg')).write_text(''.join(parts)+'</svg>\n')
def txt(x,y,s,sz=18,c=ink,al='start',weight=400):
    parts.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{al}" fill="{c}" style="font-family:Lexend,Arial,sans-serif;font-size:{sz}px;font-weight:{weight};font-variant-numeric:tabular-nums">{escape(str(s))}</text>')
def rect(x,y,w,h,c,r=0):parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="{r}"/>')
def line(a,b,c,d,col=grid,width=1.2,dot=''):
    dash=f' stroke-dasharray="{dot}"' if dot else ''
    parts.append(f'<path d="M{a:.2f},{b:.2f} L{c:.2f},{d:.2f}" stroke="{col}" fill="none" stroke-width="{width:g}"{dash}/>')
def dot(x,y,c,r=6.2,shape='c'):
    if shape=='c':parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" stroke="#ffffff" stroke-width="1.7" fill="{c}"/>')
    elif shape=='s':
        rect(x-r,y-r,2*r,2*r,c,1.2)
    else:
        parts.append(f'<path d="M{x-r},{y} L{x},{y+r} L{x+r},{y} L{x},{y-r} Z" stroke="white" stroke-width="1.5" fill="{c}"/>')
def scale(x1,x2,u,v):return lambda t:x1+(x2-x1)*(t-u)/(v-u)
def horiz(x,y,val,c,form='c',small=6.8):
    m,l,h=val
    line(x(l),y,x(h),y,c,2.6)
    for v in (l,h):line(x(v),y-5.4,x(v),y+5.4,c,2)
    dot(x(m),y,c,small,form)
def ticks(x,values,y0,y1,fmt=lambda z:f'{z:g}'):
    for v in values:
        u=x(v);line(u,y0,u,y1,zc if abs(v)<1.e-9 else grid,2 if abs(v)<1.e-9 else 1.1)
        txt(u,y1+25,fmt(v),16,slate,'middle')
def heading(x,y,s,c=ink):txt(x,y,s,19,c,'start',600)
def badge(x,y,s,c,kind='c'):
    dot(x+6,y-6,c,6.5,kind);txt(x+22,y,s,17,slate)
def nice(x):
    if x<=0:return 1.
    p=10**math.floor(math.log10(x))
    return p*next(u for u in [1,1.5,2,2.5,3,4,5,6,8,10] if u*p>=x*0.9999999)
def oneline(name,fun):
    if not __import__('sys').argv[1:] or name in __import__('sys').argv[1:]:fun()
def stage():
    ts=[1000]+tim()
    start('A1','What does the next KV write add in stage B?',
          'V7-Full   /   256 web documents × 32 scored targets   /   95% paired bootstrap intervals by document',488)
    labs=['5read4','6read5','6read4']
    names=['L5 reads L4','L6 reads L5','L6 reads L4']
    cs=[ink,teal,blue];shapes=['s','c','d']
    for j in range(3):badge(192+256*j,127,names[j],cs[j],shapes[j])
    data=np.stack([arr(web(s,k)) for s in ts for k in labs+['same_reader']])
    mx=nice(data[:,2].max()*1.12)
    mn=min(0,-nice(abs(data[:,1].min())) if data[:,1].min()<0 else 0)
    txt(36,176,'Step',18,ink,'start',600)
    for xx,tip in [(142,'Extra NLL vs native (nat/target)'),(660,'L6 gain from L4 to L5 (nat/target)')]:
        heading(xx,176,tip)
    for j,s in enumerate(ts):
        y=227+67*j
        rect(30,y-31,1020,62,pale if j%2==0 else white,3)
        txt(38,y+6,f'{s:,}',18,ink,'start',550)
    x=scale(150,585,mn,mx);u=scale(678,950,mn,mx)
    ticks0=[*([mn] if mn<0 else []),0,mx/3,2*mx/3,mx]
    for X in [x,u]:ticks(X,ticks0,195,381,lambda z:f'{z:.2f}')
    line(620,150,620,411,grid,1.5)
    for j,s in enumerate(ts):
        y=227+67*j
        for n,k in enumerate(labs):horiz(x,y+18*(n-1),arr(web(s,k)),cs[n],shapes[n],5.6)
        w=arr(web(s,'same_reader'));horiz(u,y,w,teal);txt(1041,y+6,f'{w[0]:+.4f}',17,teal,'end',600)
    finish('A1_web','Left: only the named reader changes. Right: NLL at L6 reading L4 minus NLL at L6 reading L5.')
def timing():
    start('A2','When does the model distinguish the labels?',
        'V7-Base   /   256 held-out families × 2 phrasings per level   /   Accuracy (%) after averaging label orders',542)
    ticks0=STE['base']
    txt(34,124,'Prompt / task',17,slate,'start',600);txt(234,124,'Training step',17,slate,'start',600)
    W=81.6
    for j,s in enumerate(ticks0):
        txt(234+(j+.5)*W,159,f'{s:,}',16,ink,'middle',600)
    for i,(m,g,k) in enumerate([('plain',1,'Field'),('plain',2,'Branch'),('plain',3,'Topic'),('nocue',3,'Topic, no list'),('code',3,'Topic, A/B')]):
        y=172+54*i+(19 if i>=3 else 0)
        txt(35,y+31,k,18,ink,'start',600 if i<3 else 450)
        if i==3:line(33,y-13,1048,y-13)
        for j,s in enumerate(ticks0):
            z=100*num(p0('base',s,g,m))
            passed=gated('base',s,g,m)
            xx=234+j*W
            col=(blue if i<3 else teal) if passed else pale
            rect(xx+2,y,W-5,48,col,4)
            txt(xx+W/2,y+31,f'{z:.1f}',18,white if passed else slate,'middle',600 if passed else 400)
    finish('A2_time','Filled cells: each phrasing has a 95% lower bound above 50%. The checkpoints come from one training run.')
def probes():
    start('A3','A topic can be easy to decode and hard to name',
          'V7-Base   /   256 held-out families × 2 phrasings   /   95% intervals by family   /   Topic classification',561)
    src=[('Word counts',row('probes',condition='std',obj='bow',level=3),slate),('Random vectors',row('lexical',level=3),slate),
         ('Raw V0',getprobe('V0',3),blue),('F1',getprobe('F1',3),blue),('F2',getprobe('F2',3),blue),
         ('F4',getprobe('F4',3),blue),('F7',getprobe('F7',3),blue),('F7 without V0',slot('no0'),teal),
         ('Model output',p0('base',61036,3),warm)]
    txt(36,125,'Feature or reader',18,ink,'start',600)
    txt(276,125,'Held-out accuracy (%)',18,ink,'start',600)
    txt(1042,125,'Mean',18,ink,'end',600)
    x=scale(268,928,45,95)
    for j in [1,3,5,7]:rect(31,141+36*j,1017,36,pale)
    ticks(x,[50,60,70,80,90],141,467)
    for i,(label,row0,c) in enumerate(src):
        y=160+36*i
        txt(36,y+6,label,17,c,'start',550)
        t=arr(row0)*100
        # Slot tables store paired differences. Plot the point only unless a direct interval was computed.
        if i==7:
            z=np.load(J/'slot_base_061036.npz')
            from probes21 import readout
            y1=readout(z['no07'])[...,2]
            t=100*arr0(stats(hit(y1).mean(-1)))
            assert abs(t[0]/100-num(row0,'accuracy'))<1.e-6
        horiz(x,y,t,c,'d' if i in [7,8] else 'c')
        txt(1042,y+6,f'{t[0]:.1f}%',17,c,'end',600)
    finish('A3_probe','Step 61,036. Linear probes use the opposite phrasing for training. Model output uses no external classifier.')
def arr0(s):return np.array([s[x] for x in ('mean','l95','h95')])
def prompt():
    ts=tim()
    start('A4','Does a newer KV help identify the topic?',
          'V7-Full   /   Same L6 reader, L5 vs L4   /   256 families × 2 phrasings   /   95% paired intervals',467)
    ticks0=[(t,m) for t in ts for m in ['plain','fill']]
    delta=[100*arr(get_fmt(t,m)) for t,m in ticks0]
    prob=[arr(get_fmt(t,m,'margin')) for t,m in ticks0]
    amax=nice(np.max(np.abs(delta))*1.06);bmax=nice(np.max(np.abs(prob))*1.06)
    txt(34,133,'Step / prompt',18,ink,'start',600)
    heading(240,133,'Change in accuracy (pp)')
    heading(675,133,'Change in margin (nat)')
    for i,(s,m) in enumerate(ticks0):
        y=188+i*52+(i//2)*18
        if i%2:rect(30,y-24,1020,48,pale,3)
        if i==2:line(32,y-35,1046,y-35)
    x=scale(238,547,-amax,amax)
    u=scale(682,968,-bmax,bmax)
    ticks(x,np.linspace(-amax,amax,5),157,378,lambda z:f'{z:g}')
    ticks(u,[-bmax,-bmax*.5,0,bmax*.5,bmax],157,378,lambda z:f'{z:g}')
    for i,(s,m) in enumerate(ticks0):
        y=188+i*52+(i//2)*18
        c=blue if m=='plain' else teal
        txt(38,y+5,f'{s:,}',17,ink,'start',550)
        txt(113,y+5,'Labels' if m=='plain' else 'Instruction',17,c,'start',600)
        for X,d0,j,d in [(x,delta[i],640,2),(u,prob[i],1045,3)]:
            horiz(X,y,d0,c,'c' if m=='plain' else 's')
            txt(j,y+6,f'{d0[0]:+.{d}f}',17,c,'end',600)
    finish('A4_prompt','Positive values favor L5. Both prompts have identical token counts and use the same two scored continuations.')
def controls():
    ts=tim()
    start('A5','Separating topic ranking from the final choice',
         'V7-Full   /   L6 reads L5 vs L4   /   256 held-out families   /   95% paired bootstrap intervals',468)
    labels=[('correct','Raw accuracy'),('mean_correct','Adjusted accuracy'),('auc','Within-pair AUC')]
    titles=[(s,m) for s in ts for m in ['plain','fill']]
    vals=np.array([[100*arr(rankrow(s,k,mode=m)) for s,m in titles] for k,_ in labels])
    mm=nice(np.abs(vals).max()*1.08)
    for cidx,(k,name) in enumerate(labels):
        x0=202+285*cidx
        txt(x0+133,130,name,17,ink,'middle',600)
        X=scale(x0+15,x0+250,-mm,mm)
        ticks(X,np.linspace(-mm,mm,3),150,365)
        for i,(s,m) in enumerate(titles):
            y=178+54*i+(i//2)*15
            c=blue if m=='plain' else teal
            horiz(X,y,vals[cidx,i],c,'c' if m=='plain' else 's')
            if not cidx:txt(32,y+7,f"{s:,}  "+('Labels' if m=='plain' else 'Instruction'),16,c,'start',600)
        if cidx<2:line(x0+278,113,x0+278,397,grid)
    txt(34,389,'Change (pp)',16,slate)
    finish('A5_ranking','Offsets come from 256 separate training families. AUC compares both labels within each of four topic pairs.')
def example():
    start('A6','One question, two phrasings, four cache conditions',
        'V7-Full   /   Step 3,000   /   Family 8   /   Matrix analysis vs polynomial theory   /   Individual measurements',496)
    q=[row('examples',step=3000,fam=8,mode='plain',level=3,style=j) for j in [0,1]]
    X=scale(345,869,-.55,.42)
    txt(33,127,'Stem',18,ink,'start',600);txt(166,127,'Other tokens',18,ink,'start',600)
    txt(348,127,'Log probability margin (nat)',18,ink,'start',600)
    txt(956,127,'A',18,blue,'end',600);txt(1044,127,'B',18,teal,'end',600)
    for y in [213,323]:rect(30,y-24,1018,51,pale)
    ticks(X,[-.5,-.25,0,.25],146,396)
    for j,(m,x,y) in enumerate([('L4','L4','L4'),('stem5_only','L5','L4'),('outside5_only','L4','L5'),('L5','L5','L5'),('native','L6','L6')]):
        v=159+54*j
        txt(36,v+7,x,18,ink,'start',600);txt(173,v+7,y,18,ink,'start',600)
        for i,r in enumerate(q):
            col=[blue,teal][i];z=num(r,m)
            yy=v-6+14*i
            line(X(0),yy,X(z),yy,col,3)
            dot(X(z),yy,col,6,'c' if i==0 else 's')
            txt([957,1045][i],v+7,f'{z:+.3f}',17,col,'end',600)
    finish('A6_case','Positive margins favor matrix analysis. A and B are two phrasings of the same held-out problem.')
if __name__=='__main__':
    for label,op in [('stage',stage),('time',timing),('probes',probes),('prompt',prompt),('ranking',controls),('case',example)]:
        oneline(label,op)
