"""Within each draw, each condition uses all positions once and only once."""
import os, csv, numpy as np, itertools, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
O=Path(os.environ['KOUT'])
W=[0,1,2,4,7]
def save(name,rows):
    with (O/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def assignments(n,T,seed):
    rng=np.random.default_rng(seed)
    ids=np.array([rng.permutation(n)+i*n for i in range(16)])
    sub=ids.reshape(-1,8)
    broad=ids.reshape(4,4,n//2,2).transpose(0,2,1,3).reshape(-1,8)
    bands=np.stack([rng.permutation(a.ravel()) for a in ids.reshape(4,-1)])
    mixed=bands.reshape(4,-1,2).transpose(1,0,2).reshape(-1,8)
    for name,a in [('subject',sub),('broad',broad),('mixed',mixed)]:
        assert np.array_equal(np.sort(a.ravel()),np.arange(16*n))
        if name=='subject':assert all(len(set(r//n))==1 for r in a)
        if name=='broad':assert all(len(set(r//n))==4 and len(set(r//(4*n)))==1 for r in a)
        if name=='mixed':assert all(len(set(r//(4*n)))==4 for r in a)
        yield name,(a[...,None]*T+np.arange(T)).reshape(-1,8*T)
    shuffled=np.stack([rng.permutation(16*n)*T+i for i in range(T)],-1).reshape(-1,8*T)
    assert np.array_equal(np.sort(shuffled.ravel()),np.arange(16*n*T))
    yield 'shuffled',shuffled
def ov(a,b):
    return np.square(a.swapaxes(-2,-1)@b).sum((-2,-1))/8
def principal(mat):
    return np.linalg.eigh(mat)[1][...,-8:]
def one(task):
    tag,T,kind,rep=task
    n=32 if tag=='m32' else 16
    seed=1223090+rep
    ds={i:np.load(O/f'{tag}_{kind}{i}.npy',mmap_mode='r')[:,:,:T].transpose(0,2,1,3).reshape(-1,4,128) for i in W}
    out=[]
    for mode,ix in assignments(n,T,seed):
        refs={};header=dict(panel=tag,T=T,kind=kind,draw=rep,grouping=mode,bags=len(ix))
        def add(metric,i,j,values):
            out.append(dict(**header,metric=metric,early=i,late=j,value=float(np.mean(values))))
        for i in W:
            s=ds[i][ix].transpose(0,2,1,3).astype('f8')
            g=s.swapaxes(-2,-1)@s
            mu=s.mean(-2,keepdims=True)
            gc=g-s.shape[2]*(mu.swapaxes(-2,-1)@mu)
            w,v=np.linalg.eigh(gc)
            w=np.maximum(w[...,::-1],0)
            c=w.cumsum(-1)/w.sum(-1,keepdims=True)
            add('mean_energy',i,i,s.shape[2]*np.square(mu).sum((-2,-1))/np.trace(g,axis1=-2,axis2=-1))
            add('centered_top8',i,i,c[...,7])
            add('rank80',i,i,(c<.80).sum(-1)+1)
            refs[i]=[principal(g),v[...,-8:]]
        for j,space in enumerate(['raw','centered']):
            for a,b in itertools.combinations(W,2):
                add('overlap_'+space,a,b,ov(refs[a][j],refs[b][j]))
            if mode=='subject':
                # Each subject's first half and second half have no common question.
                for a,b in [(i,i) for i in W]+list(zip(W,W[1:])):
                    x=refs[a][j].reshape(16,-1,4,128,8)
                    y=refs[b][j].reshape(16,-1,4,128,8)
                    # Reverse roles for the cross-depth comparison.
                    u=x[:,:,None];v=np.roll(y,-n//16,axis=1).transpose(1,0,2,3,4)[None]
                    pair=ov(u,v).mean((1,3))
                    p=np.arange(16)
                    eq=p[:,None]==p; band=p[:,None]//4==p//4
                    for name,mask in [('subject',eq),('broad',band&~eq),('mixed',~band)]:
                        add('other_'+space+'_'+name,a,b,pair[mask])
    return out
if __name__=='__main__':
    tasks=[(tag,20,'K',i) for i in range(5) for tag in ['m32','m24']]
    tasks += [(tag,t,k,0) for tag in ['m32','m24'] for t,k in [(16,'K'),(20,'V')]]
    start=time.monotonic()
    allrows=[]
    with ProcessPoolExecutor(3) as pool:
        for task,rows in zip(tasks,pool.map(one,tasks)):
            allrows+=rows;save('geometry_draws',allrows);print(task,len(rows),round(time.monotonic()-start,1),flush=True)
    by={}
    for r in allrows:
        key=tuple((k,v) for k,v in r.items() if k not in ('draw','value'))
        by.setdefault(key,[]).append(r['value'])
    save('geometry',[dict(**dict(k),value=np.mean(v),draws=len(v),draw_min=min(v),draw_max=max(v)) for k,v in by.items()])
