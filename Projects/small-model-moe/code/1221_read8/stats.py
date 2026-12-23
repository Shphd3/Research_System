"""Paired document bootstrap. Each column uses identical resamples within a panel."""
import csv
from pathlib import Path
import sys
import numpy as np

def collect(path):
    with np.load(path) as z:
        data = dict(z)
    out = {k:data[k] for k in ('nll_A','tv','rel')}
    a, y = data['top_A'],data['target']
    out['acc'] = a==y
    for name in ['B','C','D','E','p05','p50','p95']:
        for c in [name,'fix_'+name]:
            p = data['top_'+c]
            out['loss_'+c] = data['nll_'+c]-data['nll_A']
            out['kl_'+c] = data['kl_'+c]
            out['flip_'+c] = p!=a
            out['lost_'+c] = (p!=y)&(a==y)
            out['won_'+c] = (p==y)&(a!=y)
        for k in ['loss_','kl_']:
            out['response_'+k+name]=out[k+name]-out[k+'fix_'+name]
        out['h_delta_'+name]=data['h9_'+name]-data['h8_'+name]
    for x,y in [('C','B'),('D','C'),('E','B'),('E','C'),('E','D'),('B','p95')]:
        out[x+'-'+y] = out['loss_'+x]-out['loss_'+y]
    out['interaction'] = out['loss_E']-out['loss_C']-out['loss_D']
    return out

def process(src,dest):
    with open(dest,'w') as f:
        writer=csv.writer(f)
        writer.writerow(['model','panel','docs','tokens','measure','mean','lo','hi','count_if_binary'])
        for model in ['full','latest']:
            a,b=[collect(src/f'{model}_{i}.npz') for i in (256,768)]
            for panel,values in [('original',a),('repeat',b),('pooled',{k:np.concatenate((a[k],b[k])) for k in a})]:
                x=np.stack([v.mean(1) for v in values.values()],axis=1)
                n=len(x)
                draws=np.random.default_rng(122108).multinomial(n,np.ones(n)/n,5000)
                lo,hi=np.quantile(draws@x/n,[.025,.975],axis=0)
                for j,(key,v) in enumerate(values.items()):
                    writer.writerow([model,panel,n,v.size,key,*(f'{val:.10g}' for val in (v.mean(),lo[j],hi[j])),v.sum() if v.dtype==bool else ''])
if __name__=='__main__':
    process(Path(sys.argv[1]),sys.argv[2])
