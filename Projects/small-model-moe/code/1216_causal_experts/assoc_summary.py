"""A16. Seed and matched-document-block bootstrap for real query exchanges."""
import csv
import json
import shutil
import sys
import numpy as np
from real_results import dump, verify
from util import ROOT, sha, seal, save


def summarize_blocks(z, resamples, versions, metrics):
    """Start from per-block sums. Equalize seed weights after taking the selected-position mean."""
    assert z.ndim==3 and z.shape[-1]==len(metrics)+2 and z.shape[1]==64
    sw, bw = resamples
    n=z[:,:,0].sum(-1)
    pairs=z[:,:,1].sum(-1)
    docs=(z[:,:,1]!=0).sum(-1)
    eligible=bool((pairs>=100).all() and (docs>=25).all())
    per=z[:,:,2:].sum(1)/np.maximum(n,1)[:,None]
    finite=n>0
    support=np.einsum('db,sb->ds',bw,z[:,:,0])
    covered=(support>0)|(sw==0)
    active=covered.all(-1)
    s=sw[active]/z.shape[0]
    draws=np.einsum('db,sbm->dsm',bw[active],z[:,:,2:])
    est=(s[:,:,None]*draws/np.maximum(support[active],1)[:,:,None]).sum(1)
    rows=[]
    for i,metric in enumerate(metrics):
        total=dict(metric=metric,min_pairs=int(pairs.min()),min_sites=int(n.min()),max_sites=int(n.max()),
                   min_blocks=int(docs.min()),eligible=int(eligible),replicates=int(len(est)),seeds=len(versions))
        if finite.all() and len(est):
            u=per[:,i]
            mean=u.mean()
            mae=per[:,metrics.index('mae')].mean()
            lo,hi=np.quantile(est[:,i],[.025,.975])
            enough=int((u>0).sum())
            total.update(estimate=float(mean),positive=enough,lo=float(lo),hi=float(hi),mae=float(mae),
                  seed_values=json.dumps(u.tolist()),
                  passes=int(metric not in ['baseline','mae'] and eligible and len(u)==5 and
                             enough>=4 and lo>0 and mean>mae))
        rows.append(total)
    return rows


def run(test):
    source=ROOT/('a16_'+test)
    meta=verify(source)
    assert meta['docs']==2048 and meta['block_size']==32 and meta['test']==test
    metrics=meta['metrics']
    rows=list(csv.DictReader(open(source/'blocks.csv')))
    groups=sorted({r['group'] for r in rows})
    ids=sorted({int(r['id']) for r in rows})
    assert ids==([3,4] if test=='pilot' else [40,42,43])
    have={}
    for row in rows:
        key=(int(row['id']),row['group'],int(row['seed']),int(row['block']))
        assert key not in have
        have[key]=[float(row[k]) for k in ['n','pairs',*metrics]]
    n=1 if test=='pilot' else 5
    assert len(have)==len(ids)*len(groups)*n*64
    rng=np.random.default_rng(715741)
    weights=(rng.multinomial(n,np.ones(n)/n,size=2000),rng.multinomial(64,np.ones(64)/64,size=2000))
    output=[]
    for i in ids:
        seeds=sorted({int(r['seed']) for r in rows if r['id']==str(i)})
        assert len(seeds)==n
        for group in groups:
            z=np.array([[have[i,group,seed,b] for b in range(64)] for seed in seeds])
            for r in summarize_blocks(z,weights,seeds,metrics):
                output.append(dict(id=i,group=group,**r))
    verdicts=[]
    for i in ids:
        index={(r['group'],r['metric']):r for r in output if r['id']==i}
        for family,cells in [('use',[(s,m) for s in ('x_all','x_first_tail') for m in ('swap','swap_scale')]),
                             ('specific',[(s,m) for s in ('xy_a','xy_b') for m in ('forced','forced_scale')])]:
            state='passed' if all(index[k].get('passes') for k in cells) else 'failed'
            if test=='pilot':state='DEV only'
            elif not all(index[k]['eligible'] for k in cells):state='insufficient'
            verdicts.append(dict(id=i,family=family,state=state,checks=len(cells),
                              success=sum(int(index[k].get('passes',0)) for k in cells)))
    dest=ROOT/('a16_'+test+'_summary')
    dest.mkdir()
    shutil.copy(__file__,dest)
    dump(dest/'stats.csv',output)
    dump(dest/'verdicts.csv',verdicts)
    seal(dest,dict(test=test,source=sha(source/'manifest.json'),
         positive='donor minus original, or nonpreferred minus preferred for forced directions',
         boot='2000 paired blocks, seeds independently resampled. Block has 32 consecutive paths.'))
    print(verdicts)


if __name__=='__main__':run(sys.argv[1])

