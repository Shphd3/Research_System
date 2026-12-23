import os,csv,hashlib,sys
from pathlib import Path
import numpy as np
O=Path(os.environ['TW_OUT']);L=Path(os.environ['TW_LOG'])
arms='A B C D D6 Drop Past Self'.split()
def write(name,rows):
    with open(L/(name+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def assess(step,panel):
    X=np.load(O/(panel+'.npz')); d=dict(np.load(O/f'{step}_{panel}.npz'))
    y=d['target'];n,q=y.shape
    assert q==32 and np.array_equal(X['ids'][:,-q:],y) and len(set(X['row']))==n
    meta=dict(step=step,panel=panel,docs=n,targets=n*q)
    assert all(np.isfinite(a).all() for a in d.values())
    s=np.stack([d[k].astype(float) for k in arms],-1)
    diff=abs(s[:,:,0]-d['native'])
    assert diff.mean()<1e-4
    docs=s.mean(1);means=docs.mean(0)
    rand=np.random.default_rng(122218)
    boot=np.vstack([docs[rand.integers(0,n,(100,n))].mean(1) for _ in range(100)])
    def v(e,b):
        lo,hi=np.quantile(b,[.025,.975])
        return dict(mean=float(e),lo=float(lo),hi=float(hi))
    z=[];a=[];by=[]
    for i,k in enumerate(arms):
        top=d['top_'+k]
        a.append(dict(**meta,arm=k,**v(means[i],boot[:,i]),mae_vs_A=np.abs(s[:,:,i]-s[:,:,0]).mean(),kl_from_native=d['kl_'+k].mean(dtype=float),changed=int((top!=d['top_A']).sum()),correct=int((top==y).sum()),broken=int(((top!=y)&(d['top_A']==y)).sum()),fixed=int(((top==y)&(d['top_A']!=y)).sum())))
    for pair in ['C-A','B-A','B-C','D-A','B-D','D6-A','D6-D','Drop-A','Drop-D','Past-A','Self-A','D-Past','D-Self','C-D6','Past-Self']:
        i,j=[arms.index(k) for k in pair.split('-')]
        b=boot[:,i]-boot[:,j];e=means[i]-means[j]
        z.append(dict(**meta,metric=pair,**v(e,b),docs_positive=int((docs[:,i]>docs[:,j]).sum())))
    if z[1]['lo']>.001:
        assert np.all(boot[:,1]>boot[:,0])
        z.append(dict(**meta,metric='recovery',**v((means[1]-means[3])/(means[1]-means[0]),(boot[:,1]-boot[:,3])/(boot[:,1]-boot[:,0])),docs_positive=''))
    for i,row in enumerate(docs):
        by.append(dict(step=step,panel=panel,slot=i,row=int(X['row'][i]),**dict(zip(arms,row))))
    print(meta, 'mae',diff.mean(), 'loss',means.round(6))
    for r in z:print(r['metric'],*[round(r[vv],6) for vv in ('mean','lo','hi')],r['docs_positive'])
    return z,a,by
if __name__=='__main__':
    if len(sys.argv)>1:assess(int(sys.argv[1]),sys.argv[2])
    else:
        result=[assess(s,p) for s in (15259,30518) for p in ('main','confirm')]
        for name,ds in zip(['effects','arms','articles'],zip(*result)):write(name,sum(ds,[]))
