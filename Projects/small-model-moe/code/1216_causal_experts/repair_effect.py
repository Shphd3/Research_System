"""Fixed-donor, document-paired A8 inference on the original uncalibrated predictor."""
from util import *
from real_results import verify,dump
import sys

def compute(prep='a8prep_b32',replay='a8replay',name='a8',draws=2000,seed=10280):
    p,q,d=ROOT/prep,ROOT/replay,ROOT/name
    m=verify(p);v=verify(q)
    assert v['source']==sha(p/'manifest.json')
    assert m['labels']==v['labels'] and m['n']==v['exact_rows']==57113 and v['pilot']==0
    a=m['labels']
    rows=dict(np.load(p/'rows.npz'))
    doc=rows['doc']
    nwin=m['windows']
    scores=np.stack([np.load(q/(x+'.npz'))['loss'] for x in a],1)
    gates=[np.load(p/(x+'.npz')) for x in a]
    mm=np.stack([x['mse'] for x in gates],1).astype('float64')
    hits=np.stack([x['overlap'] for x in gates],1)/64.
    assert np.all(mm[:,0]==0) and np.all(hits[:,0]==1)
    assert a[:2]==['recipient','donor']
    for i,k in enumerate(['original','foreign']):
        np.testing.assert_allclose(scores[:,i],rows[k],atol=2e-5,rtol=1e-5)
    d.mkdir()
    shutil.copy(HERE/'repair_effect.py',d)
    tables=[];comp=[]
    rng=np.random.default_rng(seed)
    weights=np.empty((draws,nwin),dtype='float64')
    for i in range(draws):weights[i]=np.bincount(rng.integers(0,nwin,nwin),minlength=nwin)
    def interval(b):
        x,y=np.quantile(b,[.025,.975])
        return dict(lo=float(x),hi=float(y))
    for label,mask in (
        ('all',np.ones(len(doc),dtype=bool)),('first',rows['low']&rows['fresh']),
        ('low',rows['low']),('head',~rows['low']),('repeat',~rows['fresh'])
    ):
        valid=doc[mask]
        cnt=np.bincount(valid,minlength=nwin)
        per=np.stack([np.bincount(valid,weights=scores[mask,i],minlength=nwin) for i in range(len(a))],1)
        z=per.sum(0)/cnt.sum()
        boot=(weights@per)/(weights@cnt[:,None])
        den=z[1]-z[0]
        assert den>0 and np.all(boot[:,1]>boot[:,0])
        meta=dict(group=label,n=int(cnt.sum()),nonempty=int((cnt>0).sum()),windows=nwin)
        for i,l in enumerate(a):
            b=(boot[:,1]-boot[:,i])/(boot[:,1]-boot[:,0])
            tables.append(dict(meta,method=l,nll=z[i],delta_from_donor=z[i]-z[1],
                       recovered=(z[1]-z[i])/den,**interval(b),hit=hits[mask,i].mean(),
                       mse=mm[mask,i].mean(),mean_donor=den))
            for j,r in enumerate(a):
                if i!=j:comp.append(dict(meta,method=l,vs=r,delta=z[i]-z[j],**interval(boot[:,i]-boot[:,j])))
    dump(d/'scores.csv',tables);dump(d/'pairs.csv',comp)
    seal(d,dict(source=sha(p/'manifest.json'),results=sha(q/'manifest.json'),sha=sha(HERE/'repair_effect.py'),
                seed=seed,draws=draws,unit='receiver window, same weights, fixed donors',labels=a))
if __name__=='__main__':compute(*sys.argv[1:])

