"""Paired rank and direction tests, retaining per-document contrasts and donor dependency."""
import numpy as np
from util import HERE, ROOT, seal, sha, save, shutil
from real_results import verify,dump


def extract(i):
    src=ROOT/f'a18_{i}'
    info=verify(src)
    assert info['docs']==4096 and info['length']==256
    sums=[];counts=[]
    for start in range(0,4096,32):
        with np.load(src/f'part{start:04d}.npz') as z:
            if start==0:labels=z['labels'].tolist()
            assert labels==z['labels'].tolist() and int(z['start'])==start
            counts.append(z['n'])
            sums.append(z['sums'])
    n=np.concatenate(counts)
    z=np.concatenate(sums)
    assert n.shape==(4096,4) and np.all(n[:,0]==256) and np.all(n[:,1]+n[:,2]==n[:,3])
    assert n[2048:,1].sum()==84208 and n[2048:,2].sum()==20589
    assert np.isfinite(z).all()
    return n,z,labels,info['metrics']


def reduce(tag,side,S,N,labels,metrics,rng,size=1):
    docs=2048//size
    y=S.reshape(docs,size,-1).sum(1)
    c=N.reshape(docs,size,-1).sum(1)
    sampled=[]
    for _ in range(20):
        sampled.append(rng.multinomial(docs,np.ones(docs)/docs,size=100))
    draws=np.concatenate([np.ones((1,docs)),*sampled])
    est=(draws@y).reshape(2001,len(metrics),len(labels))/(draws@c)[:,:,None]
    assert np.isfinite(est).all()
    result=[]
    for t,metric in enumerate(metrics):
        idx={k:est[:,t,j] for j,k in enumerate(labels)}
        for group in ['public','exact']:
            for kernel in ['mean','match']:
                k=group+'_'+kernel+'_'
                cur=idx[k+'self']
                for what,h in [('zero',np.zeros_like(cur)),('donor',idx[k+'donor']),('roll',idx[k+'roll'])]:
                    u=cur-h
                    lo,hi=np.quantile(u[1:],[.025,.975])
                    result.append(dict(model=tag,half=side,unit=size,metric=metric,signal=group,
                         pool=kernel,against=what,n=int(N[:,t].sum()),value=float(cur[0]),control=float(h[0]),
                         delta=float(u[0]),lo=float(lo),hi=float(hi),win=int(lo>0),
                         mean_norm=float(idx['norm'][0]),public_norm=float(idx['approx_norm'][0]),
                         nll=float(-idx['logprob'][0])))
    return result


def main():
    all_rows=[];sources={}
    for i,name in enumerate(['f10.3','f5b.4']):
        n,z,l,m=extract(i)
        sources[name]=sha(ROOT/f'a18_{i}/manifest.json')
        for t,side in enumerate(('A','B')):
            sub=slice(t*2048,t*2048+2048)
            for s in (1,32):
                all_rows+=reduce(name,side,z[sub],n[sub],l,m,
                                 np.random.default_rng(121718+100*t+s),size=s)
    groups=[]
    for method in ['public','exact']:
        for pool in ['mean','match']:
            for unit in [1,32]:
                rows=[e for e in all_rows if e['signal']==method and e['pool']==pool and e['unit']==unit and
                      e['metric'] in ('all','new') and e['against'] in ('zero','donor')]
                assert len(rows)==16
                groups.append(dict(signal=method,pool=pool,unit=unit,checked=len(rows),
                      positive=sum(e['delta']>0 for e in rows),passed=sum(e['win'] for e in rows)))
    dest=ROOT/'a18_summary'
    dest.mkdir()
    shutil.copy(__file__,dest)
    dump(dest/'summary.csv',all_rows)
    dump(dest/'criteria.csv',groups)
    seal(dest,dict(inputs=sources,seed=121718,draws=2000,unit='documents and 32-document sensitivity'))
    for r in groups:print(r)


if __name__=='__main__':main()

