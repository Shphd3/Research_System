"""Cluster-aware paired sample-efficiency estimates for the four-person replication."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from paired_efficiency import ARMS, COMPARISONS, SEEDS, UNITS, Q, OUT, load_evidence, evaluated_curve
from thresholds import DATES, bootstrap_indices, ratio_bounds, crossing, quantile_bounds

def run():
    data=Path(json.loads((Q/'qualified_courses.json').read_text())['data_root'])
    unit={}
    for line in (data/'test.jsonl').open():
        row=json.loads(line)
        if int(row['frequency'])==1:
            unit[int(row['row_id'])]=str(next(row[k] for k in ('orbit_id','closure_id','world_block_id','world_id') if k in row))
    if len(unit)!=1024:raise ValueError(('Unexpected rare sample count',len(unit)))
    _,wiki,route,dose,_=load_evidence()
    values=[None]*4
    for s,seed in enumerate(SEEDS):
        for t,step in enumerate(DATES):
            base=Q/f'confirm_{seed}'/f'step_{step:03}'
            with np.load(base/'test_d0_orig.npz') as o,np.load(base/'test_d0_key_edit.npz') as k:
                if not np.array_equal(o['row_id'],k['row_id']):raise ValueError('Counterfactual pairing changed')
                for f in range(4):
                    mask=(o['family_id']==f)&(o['frequency']==1)
                    ids=[unit[int(i)] for i in o['row_id'][mask]]
                    labels,reverse=np.unique(ids,return_inverse=True)
                    count=np.bincount(reverse)
                    if count.max()!=count.min():raise ValueError('Unbalanced questions per independent world')
                    if values[f] is None:values[f]=np.empty((len(ARMS),len(SEEDS),len(DATES),len(labels)))
                    for a,arm in enumerate(ARMS):
                        z=(o[arm+'__pred4'][mask]==o['answer_ids'][mask])&(k[arm+'__pred4'][mask]==k['answer_ids'][mask])
                        values[f][a,s,t]=np.bincount(reverse,weights=z)/count
    seed,fam,dom=bootstrap_indices()
    rng=np.random.default_rng(12046011)
    costs={};main=[];ratios=[]
    dummy=np.zeros((3,len(DATES),4))
    samples=[(np.arange(3),np.arange(4),np.arange(9)),*zip(seed,fam,dom)]
    for i,(s,f,d) in enumerate(samples):
        means=[]
        for family in f:
            arr=values[family];worlds=arr.shape[-1]
            index=np.arange(worlds) if i==0 else rng.integers(worlds,size=worlds)
            means.append(arr[:,s][:,:,:,index].mean(axis=(1,3)))
        estimate=np.mean(means,axis=0)
        for ai,arm in enumerate(ARMS):
            for mode in ('behavior','at_budget','within_budget_throughout','fixed_benchmark'):
                _,_,_,ok=evaluated_curve(dummy,wiki[ai],route,dose,s,f,d,mode,arm)
                for u in UNITS:
                    key=(arm,mode,u)
                    costs.setdefault(key,[]).append(crossing(DATES,dose[u][s].mean(0),estimate[ai],ok))
    for (a,m,u),draw in costs.items():
        point=draw[0];tail=draw[1:]
        lo,hi=quantile_bounds([x.cost for x in tail],[x.cost if x.observed else np.inf for x in tail])
        main.append(dict(arm=a,mode=m,unit=u,observed=point.observed,step=point.step,cost=point.cost,lo95=lo,hi95=hi,
            censored=sum(not x.observed for x in tail),worlds_per_rare_family='/'.join(str(x.shape[-1]) for x in values)))
    for c,p in COMPARISONS:
        for m in ('behavior','at_budget','within_budget_throughout','fixed_benchmark'):
            for u in UNITS:
                dc=costs[c,m,u];dp=costs[p,m,u]
                rr=[ratio_bounds(x,y) for x,y in zip(dc,dp)]
                lo,hi=quantile_bounds([x[0] for x in rr[1:]],[x[1] for x in rr[1:]])
                ratios.append(dict(control=c,proposed=p,mode=m,unit=u,observed=dc[0].observed and dp[0].observed,
                    lower=rr[0][0],upper=rr[0][1],lo95=lo,hi95=hi,
                    both_censored=sum(not x.observed and not y.observed for x,y in zip(dc[1:],dp[1:]))))
    pd.DataFrame(main).to_csv(OUT/'world_thresholds.csv',index=False)
    pd.DataFrame(ratios).to_csv(OUT/'world_ratios.csv',index=False)

if __name__=='__main__':run()
