"""Keep the latest true step, replace earlier history with a different held-out problem in the same domain."""
import numpy as np
import pandas as pd
import torch
from b_synthetic import Forecaster
from ot_step_probe import DEST,SEEDS,traces
from b_panels import B

@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    output=[]
    for l in (12,15):
        rows=[r for r in traces(l) if str(r['split'])=='holdout']
        for s in SEEDS:
            src=torch.load(DEST/f'L{l}_{s}_history.pt',map_location='cpu')
            active=src['active'].numpy();idx=np.full(32768,-1);idx[active]=np.arange(len(active))
            z=[];missing=[]
            for r in rows:
                ix=idx[r['feature']]
                a=np.zeros((len(ix),len(active)),np.float32)
                t,j=np.nonzero(ix>=0)
                a[t,ix[t,j]]=r['value'][t,j]
                z.append((torch.from_numpy(a)-src['mean'])/src['scale'])
                missing.append(np.where(ix<0,r['value'],0).__pow__(2).sum(1))
            model=Forecaster(len(active)).eval();model.load_state_dict(src['state'])
            gen=np.random.default_rng(s)
            for i,x in enumerate(z):
                donors=[d for d in range(len(z)) if d!=i and str(rows[d]['domain'])==str(rows[i]['domain']) and str(rows[d]['family'])!=str(rows[i]['family'])]
                if not donors:continue
                sums=np.zeros(3,np.float64)
                for j in range(2,len(x)):
                    true=x[:j]; ref=x[j]
                    d=int(gen.choice(donors))
                    other=z[d]
                    donor_indices=np.rint(np.linspace(0,len(other)-1,j-1)).astype(int)
                    false=torch.cat([other[donor_indices],true[-1:]])
                    pr,_=model(torch.stack([true,false]))
                    sse=((pr[:,-1]-ref)*src['scale']).square().sum(-1).numpy()+missing[i][j]
                    sums[:2]+=sse;sums[2]+=float((ref*src['scale']).square().sum())+missing[i][j]
                output.append(dict(seed=s,layer=l,doc=str(rows[i]['doc']),family=str(rows[i]['family']),
                                   own_error=sums[0]/sums[2],other_error=sums[1]/sums[2],other_minus_own=(sums[1]-sums[0])/sums[2]))
    df=pd.DataFrame(output);df.to_csv(DEST/'context_control.csv',index=False);res=[]
    for l,g in df.groupby('layer'):
        a=g.groupby(['seed','family']).other_minus_own.mean().unstack().values
        rng=np.random.default_rng(120218)
        boot=[a[np.ix_(rng.integers(len(SEEDS),size=len(SEEDS)),rng.integers(a.shape[1],size=a.shape[1]))].mean() for _ in range(1000)]
        lo,hi=np.quantile(boot,[.025,.975])
        res.append(dict(layer=l,delta=a.mean(),lo=lo,hi=hi,docs=g.doc.nunique(),families=a.shape[1],seeds=len(SEEDS)))
    pd.DataFrame(res).to_csv(B/'ot_context_specificity_summary.csv',index=False)
if __name__=='__main__':run()
