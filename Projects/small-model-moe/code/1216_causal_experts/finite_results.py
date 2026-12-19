"""Reproduce finite step contrasts per model, document-half and recipient group."""
import csv
import numpy as np
from util import ROOT, sha, seal, shutil
from real_results import dump, verify


def load(i):
    d=ROOT/f'a19_{i}'
    meta=verify(d)
    counts=[];nums=[];slopes=[]
    for start in range(0,4096,32):
        with np.load(d/f'part{start:04d}.npz') as z:
            if not start:labels=z['labels'].tolist()
            assert z['labels'].tolist()==labels and int(z['start'])==start
            nums.append(z['sums'].sum(0))
            counts.append(z['n'].sum(0))
            slopes.append(z['slope'].sum(0))
    n=np.stack(counts);z=np.stack(nums)
    assert np.all(n[:,1]==n[:,5]) and np.all(n[:,1]+n[:,2]==n[:,3]) and np.all(n[:,0]==8192)
    assert n[64:,1].sum()==84208 and n[64:,2].sum()==20589
    return labels,meta['metrics'],n,z,np.stack(slopes)


def summarize(name,ids,metrics,n,z,slopes):
    out=[]
    for side,b in [('full',slice(None)),('A',slice(0,64)),('B',slice(64,None))]:
        u=n[b];den=u.sum(0);h=len(u)
        rng=np.random.default_rng(191217)
        w=np.concatenate([np.ones((1,h)),rng.multinomial(h,np.ones(h)/h,size=2000)])
        scores=(w@z[b].reshape(h,-1)).reshape(len(w),len(ids),len(metrics))/(w@u)[:,None]
        for i,method in enumerate(ids):
            if method=='base':continue
            comp=['base'] if method!='plus' else ['base','minus','donor','roll','public','mean']
            for against in comp:
                j=ids.index(against)
                for k,metric in enumerate(metrics):
                    delta=scores[:,i,k]-scores[:,j,k]
                    lo,hi=np.quantile(delta[1:],[.025,.975])
                    slope=-slopes[b,k].sum()/den[k] if k<5 else ''
                    out.append(dict(model=name,side=side,method=method,control=against,group=metric,
                        n=int(den[k]),value=scores[0,i,k],base=scores[0,j,k],delta=delta[0],
                        lo=lo,hi=hi,win=int(hi<0),slope=slope))
    return out


def main():
    rows=[];checks=[];inputs={}
    for i,name in enumerate(['f10.3','f5b.4']):
        values=summarize(name,*load(i))
        gate=[r for r in values if r['side']=='full' and r['method']=='plus' and
              r['control'] in ('base','minus','donor','roll') and r['group'] in ('all','new')]
        assert len(gate)==8
        inputs[name]=sha(ROOT/f'a19_{i}/manifest.json')
        checks.append(dict(model=name,required=len(gate),won=sum(x['win'] for x in gate)))
        rows+=values
    d=ROOT/'a19_summary'
    d.mkdir()
    shutil.copy(__file__,d)
    dump(d/'summary.csv',rows)
    dump(d/'criteria.csv',checks)
    print(checks,flush=True)
    seal(d,dict(sources=inputs,unit='32-document block',draws=2000,seed=191217))


if __name__=='__main__':main()

