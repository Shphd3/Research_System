"""Paired within domains, independent between domains, document bootstrap."""
import csv, sys
from pathlib import Path
import numpy as np
src=Path(sys.argv[1])
dest=Path(sys.argv[2])
models=['base','unet2','nomix','full','latest','full30','latest30']
domains=['dclm','news','wiki','math']
def read(m,d):
    p=src/f'{m}_{d}.npz'
    if not p.exists():
        if '--partial' in sys.argv:return
        raise FileNotFoundError(p)
    with np.load(p) as a:
        u=dict(a)
    np.testing.assert_array_equal(u['target'],np.load(src/f'data_{d}.npz')['ids'][:,129:145])
    v={k:u[k] for k in ['A','relative','referr']}
    for name in ['B','C','D','E','p05']:
        v[name]=u[name]-u['A']
        v['KL_'+name]=u['kl_'+name]
        v['flip_'+name]=u['top_'+name]!=u['top_A']
        v['lost_'+name]=(u['top_A']==u['target'])&v['flip_'+name]
        if 'fix_'+name in u:
            v['deltaKL_'+name]=u['kl_'+name]-u['kl_fix_'+name]
            v['deltaNLL_'+name]=u[name]-u['fix_'+name]
    for hi,lo in [('C','B'),('D','C'),('E','D'),('E','B')]:
        v[hi+'-'+lo]=u[hi]-u[lo]
    return {k:x.mean(1) for k,x in v.items()}
history={}
with (dest/'effects.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['model','domain','docs','targets','contrast','estimate','lo','hi'])
    def record(m,d,n,k,mean,draw):
        lo,hi=np.quantile(draw,[.025,.975])
        w.writerow([m,d,n,16*n,k,*[f'{v:.9g}' for v in (mean,lo,hi)]])
        history[(m,d,k)]=(mean,draw)
    for dd,d in enumerate(domains):
        n=len(np.load(src/f'data_{d}.npz')['ids'])
        boot=np.random.default_rng(122100+dd).multinomial(n,np.full(n,1/n),5000)/n
        for m in models:
            v=read(m,d)
            if v is None:continue
            samples=boot@np.column_stack(list(v.values()))
            for j,(k,vec) in enumerate(v.items()):
                record(m,d,n,k,vec.mean(),samples[:,j])
            if d!='dclm':
                for k in ['B','C-B','D-C','E','deltaKL_p05']:
                    a,b=history[m,d,k]
                    ao,bo=history[m,'dclm',k]
                    record(m,d,n,k+' vs dclm',a-ao,b-bo)
        for m,ref in [('base','full'),('unet2','base'),('nomix','base'),('full30','full'),('latest30','latest')]:
            if not all((a,d,'B') in history for a in (m,ref)): continue
            for k in ['B','C-B','D-C','E']:
                a,b=history[m,d,k]
                ao,bo=history[ref,d,k]
                record(m+'-'+ref,d,n,k,a-ao,b-bo)
with (dest/'summary.csv').open('w') as f:
    w=csv.writer(f)
    keys=['A','B','C','D','E','C-B','D-C','relative','p05','deltaKL_p05','deltaNLL_p05','deltaKL_E']
    w.writerow(['model','domain']+keys)
    for m in models:
        for d in domains:
            if (m,d,'A') in history:
                w.writerow([m,d]+[f'{history[m,d,k][0]:.7f}' for k in keys])
