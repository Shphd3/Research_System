"""Document-level finite NLL contrasts for A22."""
import numpy as np
from real_results import verify,dump
from util import ROOT,seal,sha,shutil


def collect(i):
    src=ROOT/f'a22_{i}'
    info=verify(src)
    out=[];den=[]
    for s in range(0,4096,32):
        with np.load(src/f'part{s:04d}.npz') as z:
            if s==0:ids=z['labels'].tolist()
            assert s==int(z['start']) and ids==z['labels'].tolist()
            den.append(z['n'])
            out.append(z['sums'])
    n=np.concatenate(den);x=np.concatenate(out)
    assert n.shape==(4096,7) and len(set(ids))==len(ids)==13
    assert np.all(n[:,0]==256) and np.all(n[:,1]==n[:,5]) and np.all(n[:,1]==n[:,6])
    assert np.all(n[:,1]+n[:,2]==n[:,3]) and np.all(n[:,3]+n[:,4]==n[:,0])
    assert x.shape==(4096,len(ids),7) and np.isfinite(x).all() and n[:,1].sum()==168573
    assert np.all(x[:,:,5]<=x[:,:,6]+.0001)
    return n,x,ids,info['metrics']


def differences(model,n,x,ids,groups):
    rows=[]
    for side,s in [('full',slice(None)),('A',slice(None,2048)),('B',slice(2048,None))]:
        d=n[s];size=len(d)
        rng=np.random.default_rng(221217)
        scores=[]
        for i in range(21):
            w=(np.ones((1,size)) if i==0 else rng.multinomial(size,np.ones(size)/size,size=100))
            scores.append((w@x[s].reshape(size,-1)).reshape(len(w),len(ids),7)/(w@d)[:,None])
        val=np.concatenate(scores)
        for j,method in enumerate(ids[1:],1):
            controls=['base']
            if method=='gain':controls+=['oppose','roll','share','grad','prior','unscaled','observed']
            for control in controls:
                other=ids.index(control)
                for t,k in enumerate(groups):
                    z=val[:,j,t]-val[:,other,t]
                    lo,hi=np.quantile(z[1:],[.025,.975])
                    rows.append(dict(model=model,side=side,method=method,control=control,group=k,
                        n=int(d[:,t].sum()),value=val[0,j,t],reference=val[0,other,t],
                        delta=z[0],lo=lo,hi=hi,win=int(hi<0)))
    return rows


def main():
    runs=[];gates=[];inputs={}
    for i,tag in enumerate(['f10.3','f5b.4']):
        res=differences(tag,*collect(i))
        p=[q for q in res if q['side']=='full' and q['method']=='gain']
        a=[q for q in p if q['control'] in ('base','roll','oppose','share') and q['group'] in ('all','new')]
        b=[q for q in p if q['control']=='base' and q['group'] in ('tail','choice')]
        assert len(a)==8 and len(b)==2
        gates.append(dict(model=tag,won=sum(q['win'] for q in a),required=8,extra=sum(q['delta']<0 for q in b),
                          passed=all(r['win'] for r in a) and all(r['delta']<0 for r in b)))
        runs.extend(res)
        inputs[tag]=sha(ROOT/f'a22_{i}/manifest.json')
    d=ROOT/'a22_summary'
    d.mkdir()
    shutil.copy(__file__,d)
    dump(d/'summary.csv',runs)
    dump(d/'criteria.csv',gates)
    seal(d,dict(inputs=inputs,unit='documents',seed=221217,draws=2000))
    print(gates)


if __name__=='__main__':main()
