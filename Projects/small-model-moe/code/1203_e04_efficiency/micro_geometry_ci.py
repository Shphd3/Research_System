"""Geometry uncertainty uses seeds and fixed family documents, or seeds for weights independent of documents."""
import numpy as np
import pandas as pd
from thresholds import bootstrap_indices
from micro_panel import SEEDS
BS,BF,_=bootstrap_indices()
FIELDS=['top1','erank_energy','erank_sv','angle_previous','overlap8_previous','overlap8_initial']


def interval(x,docs):
    if docs:
        if x.size!=12:return None
        v=x.reshape(3,4);draw=v[BS[:,:,None],BF[:,None,:]].mean((1,2))
    else:
        if x.size!=3:return None
        draw=x[BS].mean(1)
    if not np.isfinite(x).all():return None
    low,high=np.quantile(draw,[.025,.975]);return (float(x.mean()),float(low),float(high))


def calculate(output,cache,operators,cross,leaves):
    rows=[]
    def group_fits(data,keys,fields,docs):
        for key,by in data.groupby(keys):
            dims=['seed','family'] if docs else ['seed']
            means=by.groupby(dims)[fields].mean().sort_index()
            for col in fields:
                ci=interval(means[col].to_numpy(),docs)
                if ci:
                    rows.append(dict(zip(keys,key),metric=col,mean=ci[0],lo=ci[1],hi=ci[2],sampling='seeds and fixed family documents' if docs else 'seeds (model weights)'))
    group_fits(cache,['arm','step','centered'],FIELDS,True)
    pd.DataFrame(rows).to_csv(output/'cache_bands.csv',index=False);rows.clear()
    # Difference from the very same family's step-75 K, per paired seed.
    ids=['arm','seed','family','centered']
    base=cache[cache.step==75].set_index(ids)[['top1','erank_energy','erank_sv']].add_suffix('_baseline')
    merged=cache.join(base,on=ids,validate='many_to_one')
    for name in ('top1','erank_energy','erank_sv'):merged[name]-=merged[name+'_baseline']
    group_fits(merged,['arm','step','centered'],['top1','erank_energy','erank_sv'],True)
    pd.DataFrame(rows).to_csv(output/'cache_change_from75_ci.csv',index=False);rows.clear()
    cc=cross[cross.la>=6]
    group_fits(cc,['arm','step','op'],['overlap16','overlap8'],False)
    pd.DataFrame(rows).to_csv(output/'consumer_cross_layer_ci.csv',index=False);rows.clear()
    ops=operators.copy()
    ops['stage']=np.select([ops.layer<5,ops.layer==5],['L0-L4','L5'],default='L6-L9')
    group_fits(ops,['arm','step','stage','op'],['erank_energy','erank_sv','top1'],False)
    pd.DataFrame(rows).to_csv(output/'operator_bands.csv',index=False);rows.clear()
    if leaves is not None and len(leaves):
        group_fits(leaves,['arm','step','op'],['overlap16'],False)
        pd.DataFrame(rows).to_csv(output/'leaf_overlap_ci.csv',index=False);rows.clear()

    comparators=[('G2','G1'),('G4','G2'),('G4','G3'),('G4','G6oracle'),('G5gate','G6gate'),('G1','G1plain')]
    ckeys=['step','seed','family','centered'];metrics=['top1','erank_energy','erank_sv']
    for arm,base in comparators:
        left=cache[cache.arm==arm].set_index(ckeys)[metrics]
        right=cache[cache.arm==base].set_index(ckeys)[metrics]
        if len(left) and set(left.index)==set(right.index) and left.index.get_level_values('seed').nunique()==3:
            delta=(left-right).reset_index().assign(arm=arm,baseline=base)
            group_fits(delta,['arm','baseline','step','centered'],metrics,True)
    if rows:pd.DataFrame(rows).to_csv(output/'paired_cache_architectures.csv',index=False)
    rows.clear()
    ckeys=['step','seed','op'];metrics=['overlap16','overlap8']
    r=cc.groupby(['arm',*ckeys])[metrics].mean().reset_index()
    for arm,base in comparators:
        left=r[r.arm==arm].set_index(ckeys)[metrics];right=r[r.arm==base].set_index(ckeys)[metrics]
        if len(left) and set(left.index)==set(right.index) and left.index.get_level_values('seed').nunique()==3:
            group_fits((left-right).reset_index().assign(arm=arm,baseline=base),['arm','baseline','step','op'],metrics,False)
    if rows:pd.DataFrame(rows).to_csv(output/'paired_consumer_architectures.csv',index=False)
