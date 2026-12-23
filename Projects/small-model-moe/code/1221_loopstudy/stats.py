"""Small, reproducible blocked inference utilities. Matched differences use the same resamples."""
import numpy as np
from pathlib import Path
import csv,json,sys
SCENARIOS='base-6000 full-6000 base-15259 full-15259 nomix-6000 unet2-6000 latest-6000 nomix-15259 unet2-15259 latest-15259 full-30518 latest-30518'.split()
def write(dest,rows):
    rows=list(rows); keys=list(dict.fromkeys(k for row in rows for k in row))
    with open(dest,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow({k:(round(v,8) if isinstance(v,(float,np.floating)) else v) for k,v in row.items()})
def weights(n, seed=121801, nrep=5000):
    rng=np.random.default_rng(seed)
    return rng.multinomial(n,np.full(n,1/n),size=nrep)/n
def ci(cols,wt,**meta):
    v=np.column_stack(list(cols.values()))
    assert np.isfinite(v).all()
    means=v.mean(0)
    lo,hi=np.quantile(wt@v,[.025,.975],axis=0)
    return [dict(**meta,measure=k,est=a,lo=b,hi=c) for k,a,b,c in zip(cols,means,lo,hi)]
def unit(x):return x/np.maximum(1e-8,np.linalg.norm(x,axis=-1,keepdims=True))
