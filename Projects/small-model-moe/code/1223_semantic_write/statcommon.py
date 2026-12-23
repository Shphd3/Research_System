from sources import *
import csv,functools,itertools,collections
def writecsv(name,rows,where=G):
    rows=list(rows)
    assert rows,name
    path=where/name
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def csvread(name,where=G):
    return list(csv.DictReader(open(where/name)))
def hit(x):return (np.sign(x.astype(float))+1)*.5
@functools.lru_cache(None)
def bootw(n_groups=8,size=32,rep=5000):
    # Fixed per-label counts. One draw index resamples all styles and conditions together.
    rng=np.random.default_rng(1223)
    w=rng.multinomial(size,np.ones(size)/size,(rep,n_groups)).reshape(rep,-1)/(size*n_groups)
    return w
def stats(x,k=8,adj=3):
    x=np.asarray(x,dtype='d').reshape(-1)
    if not len(x):return {}
    assert np.isfinite(x).all() and len(x)%k==0,(x.shape,k)
    u=bootw(k,len(x)//k)@x
    l,h,bl,bh=np.quantile(u,[.025,.975,.025/adj,1-.025/adj])
    return dict(n=len(x),mean=float(np.mean(x)),l95=l,h95=h,lo_sim=bl,hi_sim=bh)
def pack(v):
    # [leaf, family within leaf, style, level]
    x=np.asarray(v).reshape(8,32,2,3,-1)
    return x.mean(-1)
def panel(path):
    z=np.load(path)
    assert len(z['g']) in (1536,3072)
    assert (z['g'].reshape(8,32,2,3,-1)==np.arange(3)[:,None]).all()
    idx=z['fam'].reshape(8,32,2,3,-1)
    assert np.array_equal(idx[:,0,0,0,0]//64,np.arange(8))
    return z
def margin(z,field='lp'):
    return pack(z[field][:,0]-z[field][:,1])
def signed(g,y=None):
    if y is None:y=np.arange(8)
    return 1-2*((y>>(2-g))%2)
def pair(m,g,hitpair=True):
    # [8,32,style]
    other=np.arange(8)^(4>>g)
    a=(m+m[other])[other>np.arange(8)]/2
    return hit(a) if hitpair else a
def fit_offset(f,g):
    sign=signed(g)[:,None,None]
    v=(f*sign).reshape(1<<g,-1).mean(-1)
    return v.repeat(8>>g)[:,None,None]*sign
def key(a,s):return f'{a}_{s:06}'
def p0path(a,s,d='questions',m='plain',fold='hold'):
    return J/f'p0_{key(a,s)}_{d}_{m}_{fold}.npz'
def groupmeans(v):
    return np.asarray(v).reshape(8,4,8,-1).mean((2,3))
def groupci(v):
    t=stats(groupmeans(v))
    return dict(subl=t['l95'],subh=t['h95'])
def allpoints():
    for a,steps in STE.items():
        for s in steps:yield a,s
def subselect(a,g,side):
    idx=1<<g
    if side=='left':return a[signed(g)>0]
    if side=='right':return a[signed(g)<0]
    return a.reshape(idx,-1)[side]
