"""Paired confidence intervals on clean four-person folders for an unchanged trained reader."""
import json
import numpy as np
import pandas as pd
from paired_efficiency import Q,OUT,RUN,ARMS,SEEDS,COMPARISONS
from thresholds import DATES,bootstrap_indices,crossing,ratio_bounds,quantile_bounds,entropy

def analyze():
    src=Q/'balanced_transfer'
    clean=RUN/'data_qwen_balanced_people'
    documents=[json.loads(x) for x in (clean/'test.jsonl').open()]
    keys=('orbit_id','closure_id','world_block_id','world_id')
    grouping=next(k for k in keys if k in documents[0]);group=np.array([r[grouping] for r in documents])
    steps=tuple(DATES)
    exposure=np.stack([[r['rare_exposures'] for r in json.loads((Q/f'fit_{s}/timeline.json').read_text())] for s in SEEDS])
    family=None;rows=[]
    for d in (0,128,256):
        for edits in [('orig','key_edit'),('matched_ctrl_orig','matched_ctrl_edit')]:
            times=steps if d==0 and edits[0]=='orig' else (600,)
            measurements={f:[] for f in range(4)}
            for sj,s in enumerate(SEEDS):
                curve=[[] for _ in range(4)];folder=src/f'seed_{s}'
                for t in times:
                    with np.load(folder/f'{edits[0]}_{d}_{t:03}.npz') as o,np.load(folder/f'{edits[1]}_{d}_{t:03}.npz') as k:
                        assert np.array_equal(o['row_id'],k['row_id']) and np.array_equal(o['row_id'],np.arange(4096))
                        family=o['family_id'];freq=o['frequency']
                        for f in range(4):
                            mask=(family==f)&(freq==1)
                            uu,ix=np.unique(group[mask],return_inverse=True);nn=np.bincount(ix)
                            assert nn.min()==nn.max()
                            v=[]
                            for a in ARMS:
                                both=(o[a]==o['answer_ids'])&(k[a]==k['answer_ids'])
                                v.append(np.bincount(ix,weights=both[mask])/nn)
                            curve[f].append(np.stack(v))
                for f in range(4):measurements[f].append(np.stack(curve[f]))
            si,fi,_=bootstrap_indices();rng=np.random.default_rng(120481)
            samples=[(np.arange(3),np.arange(4)),*zip(si,fi)]
            vals=[np.stack(measurements[f]) for f in range(4)]
            curves=[];cost={a:[] for a in ARMS}
            for i,(idx,fidx) in enumerate(samples):
                per_family=[]
                for f in fidx:
                    x=vals[f];worlds=x.shape[-1]
                    draw=np.arange(worlds) if i==0 else rng.integers(worlds,size=worlds)
                    per_family.append(np.take(x[idx],draw,axis=-1).mean(axis=(0,3)))
                boot=np.stack(per_family).mean(0);curves.append(boot)
                if times==steps:
                    for ai,a in enumerate(ARMS):
                        cost[a].append(crossing(times,exposure[idx].mean(0),boot[:,ai]))
            curve=np.stack(curves)
            for ti,t in enumerate(times):
                for name,cmp in [*((a,None) for a in ARMS),*COMPARISONS]:
                    y=curve[:,ti,ARMS.index(name)].copy()
                    if cmp:y-=curve[:,ti,ARMS.index(cmp)]
                    lo,hi=quantile_bounds(y[1:],y[1:])
                    rows.append(dict(step=t,distance=d,edit=edits[1],arm=name,minus=cmp or '',estimate=y[0],lo95=lo,hi95=hi,cluster_key=grouping,
                        question_pairs_per_seed=1024,independent_worlds_per_family=vals[0].shape[-1]))
            if times==steps:
                ratios=[]
                for c,a in COMPARISONS:
                    vals_ratio=[ratio_bounds(x,z) for x,z in zip(cost[c],cost[a])]
                    lo,hi=quantile_bounds([x[0] for x in vals_ratio[1:]],[x[1] for x in vals_ratio[1:]])
                    ratios.append(dict(control=c,proposed=a,control_cost=cost[c][0].cost,proposed_cost=cost[a][0].cost,
                        control_observed=cost[c][0].observed,proposed_observed=cost[a][0].observed,
                        lower=vals_ratio[0][0],upper=vals_ratio[0][1],lo95=lo,hi95=hi))
                pd.DataFrame(ratios).to_csv(src/'transfer_behavior_ratios.csv',index=False)
    pd.DataFrame(rows).to_csv(src/'transfer_paired.csv',index=False)

if __name__=='__main__':analyze()
