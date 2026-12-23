"""Measured figures linking score sensitivity to the decision on KV sharing."""
from plots21 import *
def bias():
    start('A7','How much of the accuracy contrast follows label preference?',
       'V7-Full   /   L6 reads L5 vs L4   /   256 fit and 256 test families   /   95% intervals with both sets resampled',517)
    rows=[(s,v) for s in tim() for v in ('total','offset','centered')]
    vals=np.stack([100*arr(row('offset_cells',step=s,deck='hold',mode='gap',measure=v,method='resample_fit')) for s,v in rows])
    mn=nice(max(2.,-vals[:,1].min())*1.06);mx=nice(max(2.,vals[:,2].max())*1.07)
    x=scale(381,928,-mn,mx)
    txt(34,130,'Step',18,ink,'start',600)
    heading(152,130,'Component')
    heading(376,130,'Listed minus matched-length prompt (pp)')
    txt(1044,130,'Mean',17,slate,'end',600)
    for i in range(len(rows)):
        y=174+41*i+16*(i//3)
        if i in [0,3]:rect(31,y-19,1017,38,pale)
    step=next(v for v in [1,1.5,2,2.5,4,5,8,10,12,15,20] if (mx+mn)/v<=6)
    ticks(x,step*np.arange(-np.floor(mn/step),np.floor(mx/step)+1),149,425,lambda z:'0' if abs(z)<1e-9 else f'{z:g}')
    for i,(s,k) in enumerate(rows):
        y=174+41*i+16*(i//3);v=vals[i]
        col,shape,title={'total':(ink,'d','Observed change'),'offset':(blue,'c','Label preference'),'centered':(teal,'s','Remaining change')}[k]
        if not i%3:txt(35,y+6,f'{s:,}',18,ink,'start',600)
        txt(153,y+6,title,17,col,'start',530)
        horiz(x,y,v,col,shape);txt(1041,y+6,f'{v[0]:+.2f}',17,col,'end',650)
    finish('A7_offset','Each label pair has one mean preference per prompt and KV source. The two terms sum to the observed contrast.')
def boundary():
    start('A8','Two problems can be ranked correctly and get the same answer',
       'V7-Base   /   Step 6,000   /   Algebra vs calculus   /   Both orders averaged   /   First held-out pair',446)
    ms=margin(panel(p0path('base',6000)))
    v=np.stack([ms[0,0,:,1],-ms[2,0,:,1]])
    assert np.all((v>0)&(v<2.32)) and np.all(v[0]>v[1])
    x=scale(259,920,-.4,2.4)
    txt(33,132,'Problem',18,ink,'start',600)
    heading(260,132,'Log probability of algebra minus calculus (nat)')
    txt(1044,132,'Choice',17,slate,'end',600)
    ticks(x,[0,.5,1,1.5,2],151,300)
    for j in range(2):
        y=184+j*79
        txt(32,y+5,['Nullity of a map','Limit of a sequence'][j],18,ink,'start',550)
        for i in range(2):
            yy=y-13+26*i;val=v[j,i];col=[blue,teal][i]
            line(x(0),yy,x(val),yy,col,2.6)
            dot(x(val),yy,col,6,'c' if i==0 else 's')
            txt(x(val)+14,yy+5,f'{val:+.3f}',16,col,'start',600)
        txt(1044,y+5,'Algebra',18,[teal,warm][j],'end',600)
    badge(38,367,'Phrasing A',blue);badge(257,367,'Phrasing B',teal,'s')
    txt(543,368,'Positive values favor algebra on both problems.',17,slate)
    finish('A8_pair','The algebra problem scores higher. The calculus problem would need a negative score to receive the correct label.')
def signal():
    start('B6','Can lower key overlap predict the cost of reusing a key?',
          '256 web documents   /   First 96 positions for overlap   /   32 targets for NLL   /   95% paired intervals',494)
    panels=[('Base',61036,2),('Base',61036,3)]+[('Full',s,6) for s in tim() if sel('shares_signal',step=s,reader=6)]
    txt(36,127,'Run / step / reader',18,ink,'start',600)
    heading(358,127,'Spearman correlation with NLL increase')
    txt(1042,127,'Estimate',17,slate,'end',600)
    vals=[arr(row('shares_signal',reader=r,metric=k,step=s),'rho l95 h95') for n,s,r in panels for k in ('1-O','1-C')]
    mx=nice(np.abs(np.stack(vals)).max()*1.09)
    x=scale(351,920,-mx,mx)
    ticks(x,np.linspace(-mx,mx,5),149,355)
    for i,(n,s,r) in enumerate(panels):
        y=173+i*51
        txt(36,y+5,f'{n}   /   {s:,}   /   L{r}',17,ink,'start',540)
        for j in range(2):
            val=vals[2*i+j];yy=y-12+24*j
            color=[blue,teal][j]
            horiz(x,yy,val,color,'s' if j else 'c',5.6)
            txt(1042,yy+5,f'{val[0]:+.3f}',17,color,'end',610)
    badge(56,415,'1 minus raw overlap',blue);badge(386,415,'1 minus centered overlap',teal,'s')
    finish('B6_signal','Only K changes. Base compares K1 with K2 at fixed F2. Full compares K4 with K5 at fixed F5.')
if __name__=='__main__':bias();boundary();signal()
def depth():
    start('B7','Same-subject keys stand out more at L7 despite lower overlap',
          'V7-Base   /   Step 61,036   /   K at each write   /   A: 512 questions   /   B: 256 questions   /   Top eight',563)
    txt(33,130,'Write',18,ink,'start',620)
    heading(157,130,'Overlap within a layer (%)')
    heading(676,130,'Same minus other (pp)')
    x=scale(162,546,45,90);u=scale(680,949,0,20)
    for j,l in enumerate([0,1,2,4,7]):
        y=180+56*j
        if j%2==0:rect(31,y-27,1015,54,pale)
        txt(34,y+5,'L'+str(l),18,ink,'start',580)
    ticks(x,[50,60,70,80,90],150,437)
    ticks(u,[0,5,10,15,20],150,437)
    for j,l in enumerate([0,1,2,4,7]):
        y=180+56*j
        for i,p in enumerate(['m32','m24']):
            z=row('bag_depth',order='native',panel=p,form='raw',layer=l)
            yy=y-12+24*i
            txt(103,yy+5,'AB'[i],16,slate,'start',560)
            line(x(num(z,'other')*100),yy,x(num(z,'same')*100),yy,zc,2.2)
            for name,col,sig in [('same',blue,1),('other',teal,-1)]:
                vals=100*arr(z,name+' '+name+'_min '+name+'_max')
                horiz(x,yy,vals,col,'c' if sig==1 else 's',5.5)
                txt(x(vals[0])+12*sig,yy+5,f'{vals[0]:.1f}',16,col,'start' if sig==1 else 'end',550)
            v=100*arr(z,'gap gap_min gap_max')
            horiz(u,yy,v,ink,'d',6)
            txt(1041,yy+5,f'{v[0]:+.2f}',16,ink,'end',580)
    line(613,109,613,442)
    badge(57,492,'Same subject',blue);badge(306,492,'Different broad groups',teal,'s')
    txt(670,492,'Each row compares distinct bags.',17,slate)
    finish('B7_depth','Whiskers span five regroupings. Each bag contains eight questions with 20 tokens each. L0 uses a separate projection.')
if __name__=='__main__':depth()
def value_vs_key():
    start('A9','Does the cost of older KV come from the keys or the values?',
        'V7-Full   /   Fixed L6 reader   /   256 web documents × 32 targets   /   95% paired intervals by document',506)
    def get(s,name):return arr(row('web_delta',step=s,component=name))
    steps=[500,1000]+tim()
    badge(151,123,'Change K only',blue)
    badge(391,123,'Change F only',teal,'s')
    badge(658,123,'Change both',ink,'d')
    txt(34,167,'Step',17,ink,'start',600)
    heading(158,167,'L4 minus L5 NLL (nat/target)')
    heading(696,167,'F only minus K only')
    raw=np.stack([get(s,name) for s in steps for name in ['F','K','KF','F-K']])
    la=min(0,-nice(-np.min(raw[:,1]))) if np.min(raw[:,1])<0 else 0.
    hi=nice(1.07*np.max(raw[:,2]))
    xl=scale(160,611,la,hi);xr=scale(710,946,la,hi)
    for j in range(len(steps)):
        if j%2==0:rect(31,180+57*j,1015,56,pale)
    tt=np.linspace(0,hi,4)
    if la<0:tt=np.r_[la,tt]
    for x in (xl,xr):ticks(x,tt,181,407,lambda q:f'{q:.3f}'.rstrip('0').rstrip('.'))
    line(657,146,657,431)
    for j,s in enumerate(steps):
        y=207+57*j
        txt(35,y+6,f'{s:,}',18,ink,'start',600)
        for i,(name,c,sh) in enumerate([('K',blue,'c'),('F',teal,'s'),('KF',ink,'d')]):
            horiz(xl,y+(i-1)*16,get(s,name),c,sh,5.4)
        v=get(s,'F-K')
        horiz(xr,y,v,warm,'d')
        txt(1043,y+5,f'{v[0]:+.4f}',17,warm,'end',580)
    finish('A9_value','K-only keeps F6. F-only keeps K6. Both keep V0. The three conditions are separate interventions.')
if __name__=='__main__':value_vs_key()
