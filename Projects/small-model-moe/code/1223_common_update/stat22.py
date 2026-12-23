import numpy as np,os,sys,csv,functools
from pathlib import Path
W=Path(os.environ['XW']);E=Path(os.environ['XE']);R=Path(os.environ['XR']);TOP=W.parent
def output(name,arr):
    with open(E/(name+'.csv'),'w',newline='') as f:
        o=csv.DictWriter(f,arr[0].keys());o.writeheader();o.writerows(arr)
@functools.lru_cache(None)
def draws(n):
    return np.random.default_rng(122322).multinomial(n,np.repeat(1/n,n),5000).astype(float)/n
def stats(x):
    x=np.ravel(x).astype(float);assert np.isfinite(x).all()
    lo,hi=np.quantile(draws(len(x))@x,[.025,.975]);return dict(n=len(x),mean=x.mean(),lo=lo,hi=hi)
def costs(panel,ms):
    d={k:v-ms['D'] for k,v in ms.items()};result=[]
    for k,v in d.items():
        result.append(dict(panel=panel,measure=k,**stats(v),topic_lo=stats(v.reshape(8,-1).mean(1))['lo'] if panel!='web' else '',topic_hi=stats(v.reshape(8,-1).mean(1))['hi'] if panel!='web' else ''))
    def contrast(k,u):
        result.append(dict(panel=panel,measure=k,**stats(u),topic_lo=stats(u.reshape(8,-1).mean(1))['lo'] if panel!='web' else '',topic_hi=stats(u.reshape(8,-1).mean(1))['hi'] if panel!='web' else ''))
    for a,b in [('A','B'),('B','mlp'),('A','mlpAll'),('A','linearAll'),('B','linear'),('A','C'),('R0','B'),('A','B32'),('matchR','matchB')]:
        if a not in d or b not in d:continue
        contrast(a+'-'+b,d[a]-d[b])
        if a in ('A','B'):contrast(b+'_test90_vs_'+a,d[b]-.1*d[a])
    if 'R2' in d:contrast('Ravg-B',(d['R0']+d['R1']+d['R2'])/3-d['B'])
    if 'KF' in d:contrast('KF-K-F',d['KF']-d['A']-d['F'])
    return result
def text(tag):
    a=np.load(W/(tag+'_test.npz'));out=[];ct=[]
    for g in ([0,2,3] if tag=='new' else [0,2]):
        def m(key):
            z=a[key][:,g];return (z[:,:,0]-z[:,:,1]).mean(1)
        v={k:-m(k).reshape(-1,4 if tag=='new' else 2).mean(1) for k in a.files}
        out+=costs(tag+str(g),v)
        for k in a.files:
            a0=m(k)>0;a1=m('D')>0
            ct.append(dict(split=tag,task=g,key=k,n=len(a0),hits=int(a0.sum()),lost=int((a1&~a0).sum()),gained=int((~a1&a0).sum()),m=m(k).mean(),a=int(a0[::2].sum()),b=int(a0[1::2].sum())))
    output(tag+'_labels',ct);output(tag+'_eff',out)
def web():
    z=np.load(W/'web.npz')
    keys=[k for k in z if k!='target' and z[k].ndim==2]
    v={k:z[k].astype(float) for k in keys}
    ref=v['D']
    out=costs('web',{k:x.mean(1) for k,x in v.items()})
    output('web_eff',out)
    rec=[]
    for k in keys:
        if k=='D':continue
        row=dict(key=k,nll=v[k].mean())
        for p in ['k','r']:
            x=z[p+'_'+k].astype(float);y=z[p+'_A'].astype(float)
            s=draws(len(x));a=s@x/(s@y)
            for field,val in zip(['rel','lo','hi'],[x.sum()/y.sum(),*np.quantile(a,[.025,.975])]):row[p+field]=val
        rec.append(row)
    output('recon',rec)
    bucket=np.load(TOP/'1220_pair/d384/input/tok_bucket.npy')[z['target']]
    assert np.array_equal(z['target'],np.load(W/'pages.npy')[:,-32:])
    bins=np.floor(ref).clip(max=10).astype(int)
    freq=[]
    for style in ['raw','matched']:
        hh=[(bins==i) for i in range(11) if min(((bins==i)&(bucket==0)).sum(),((bins==i)&(bucket>=3)).sum())>=20] if style=='matched' else [np.ones_like(ref,dtype=bool)]
        m=np.stack([b&r for b in hh for r in (bucket>=3,bucket==0)],axis=-1);counts=m.sum(1)
        w=np.vstack([np.full(512,1.),draws(512)*512])
        den=(w@counts).reshape(len(w),-1,2);ok=den.min((1,2))>0;den=den[ok]
        f=den.min(-1,keepdims=True);f/=f.sum(1,keepdims=True)
        for k,x in v.items():
            dat=(w@(m*(x-ref)[:,:,None]).sum(1))[ok].reshape(den.shape)
            vals=(dat/den*f).sum(1);lo,hi=vals.T
            for name,a in zip(('low','high','low-high'),(lo,hi,lo-hi)):
                freq.append(dict(style=style,part=k,group=name,low=int(den[0,:,0].sum()),high=int(den[0,:,1].sum()),mean=a[0],lo=np.quantile(a[1:],.025),hi=np.quantile(a[1:],.975),reps=len(a)-1))
    output('frequency',freq)
def stages():
    result=[]
    def add(m,stage,source,x,y):
        for name,d in [('mid',x),('last',y),('last-mid',y-x)]:result.append(dict(model=m,stage=stage,source=source,reader=name,**stats(d)))
    for panel in ['main','hold']:
        z=np.load(TOP/('1222_stage_write/'+panel+'_raw.npz'))
        for stage,t,mid in [('A',2,2),('B',4,5),('C',7,8)]:
            diff=lambda i:(z[f'n_one{t}_{i}_KF'].astype(float)-z['ref']).mean(1)
            add('Base61036_'+panel,stage,'fixed',diff(mid),diff(mid+1))
    for s in [500,1000,3000,6000]:
        z=np.load(TOP/(f'1223_semantic_write/web_{s}.npz' if s>=3000 else f'1223_write_mechanism/full-{s}_fresh.npz'))
        g=lambda k:z[k].astype(float).mean(1)
        add('Full'+str(s),'B','adjacent',g('5_dn_KF'),g('6_dn_KF'))
        add('Full'+str(s),'B','fixed',g('5_dn_KF'),g('6_dn_firstKF'))
    output('stage',result)
for a in sys.argv[1:]:
    if a in ['hold','new']:text(a)
    elif a=='stage':stages()
    else:web()
if 'web' in sys.argv[1:]:
    z=np.load(W/'web.npz')
    diffs=[]
    for a,b in [('F','A'),('KF','A'),('KF','F'),('B','C'),('mlpAll','mlp'),('linearAll','linear'),('B','mlp')]:
        x=(z[a].astype(float)-z[b]).mean(1)
        diffs.append(dict(contrast=a+'-'+b,npos=(x>0).sum(),**stats(x)))
    output('check_effects',diffs)
if 'new' in sys.argv[1:]:
    s=np.load(W/'new_test.npz')['D']
    m=(s[:,:,:,0]-s[:,:,:,1]).mean(-1).reshape(128,2,2,4)
    dm=m[:,:,:,3].mean(1)
    vals=[]
    for k in [0,1,2]:
        v=dm[:,k] if k<2 else dm.mean(1)
        vals.append(dict(style=k,positive=(v>0).sum(),**stats(v),topics_lo=stats(v.reshape(8,-1).mean(1))['lo'],topics_hi=stats(v.reshape(8,-1).mean(1))['hi']))
    output('margin_shift',vals)
    out=[]
    for j in range(8):
        for g in (0,2,3):
            z=m[j*16:j*16+16,:,:,g];same=((z[:,0]>0)!=(z[:,1]>0)).sum()
            out.append(dict(topic=j,task=g,style_a=(z[:,:,0]>0).sum(),style_b=(z[:,:,1]>0).sum(),n_per_style=32,same_number_if_numeric=same if g==3 else ''))
    output('topics',out)
