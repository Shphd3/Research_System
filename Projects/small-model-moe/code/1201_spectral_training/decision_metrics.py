"""Combine paired seeds and held-out instances without treating repeated test sets as independent."""
from pathlib import Path
import csv
import json
import numpy as np

ROOT=Path('/data/250010109/MoE_Router/experiments/1201_spectral_training')
DEST=ROOT/'decision'
SEEDS=(17,29,43)
def files(group, seed):
    if group in 'ABCD' and len(group)==1: return ROOT/'split'/f'{group}_s{seed}'/'test_predictions.npz'
    return ROOT/'experts'/f'{group}_s{seed}'/'test_predictions.npz'
def load(g,s):
    with np.load(files(g,s)) as a:
        values=a['candidate_logits']
        ids=a['choices'][values.argmax(axis=1)]
        ties=values==values.max(axis=1,keepdims=True)
        labels=a['labels'] 
        fair=(ties*(labels[:,None]==a['choices'])).sum(1)/ties.sum(1)
        return {'id':a['base_id'],'combo':a['combo'],'freq':a['freq'],'labels':labels,
                'acc':(ids==labels).astype(float),'tie_acc':fair,'ties':(ties.sum(1)>1).astype(float),
                'nll':a['nll'] if 'nll' in a else a['answer_nll']}
def compare(a,b,kind,rows):
    common=[s for s in SEEDS if files(a,s).is_file() and files(b,s).is_file()]
    if not common:return
    left=[load(a,s) for s in common];right=[load(b,s) for s in common]
    for x in left+right:
        for col in ('id','combo','freq','labels'):
            if not np.array_equal(left[0][col],x[col]):raise ValueError((kind,a,b,col))
    for subset in ('rare','common','overall'):
        freq=left[0]['freq'];valid=np.arange(len(freq)) if subset=='overall' else np.flatnonzero(freq==(1 if subset=='rare' else 16))
        combo=left[0]['combo'][valid];strata=[np.where(combo==i)[0] for i in np.unique(combo)]
        rng=np.random.default_rng(12011201)
        # Same cases drawn for every seed within one bootstrap replicate.
        bsids=np.concatenate([rng.choice(ix,(1000,len(ix)),replace=True) for ix in strata],axis=1)
        bsseeds=rng.integers(0,len(common),(1000,len(common)))
        for column in ('acc','tie_acc','nll'):
            l=np.stack([x[column][valid] for x in left]);r=np.stack([x[column][valid] for x in right])
            delta=l-r
            means=np.stack([delta[i][bsids].mean(1) for i in range(len(common))],axis=1)
            lo,hi=np.percentile(np.take_along_axis(means,bsseeds,axis=1).mean(1),[2.5,97.5])
            rows.append(dict(task=kind,arm=a,control=b,subset=subset,measure=column,paired_seeds=len(common),
                             examples_per_seed=len(valid),arm_mean=l.mean(),control_mean=r.mean(),delta=delta.mean(),low=lo,high=hi,
                             seed17=float(delta[common.index(17)].mean()) if 17 in common else None,
                             seed29=float(delta[common.index(29)].mean()) if 29 in common else None,
                             seed43=float(delta[common.index(43)].mean()) if 43 in common else None))
def main():
    DEST.mkdir(exist_ok=True);rows=[]
    comparisons={'Full lookup / split':[('B','A'),('C','A'),('C','B'),('C','D')],
        'Full lookup / routing':[('oracle','random'),('oracle_hint','random_hint'),('oracle_hint','shared_hint'),
              ('feature','load_random'),('sae_feature','sae_load_random'),('oracle','wide_shared')],
        'Endpoint supplied / matched hint':[('oracle_hint_endpoint','random_hint_endpoint'),('oracle_hint_endpoint','shared_hint_endpoint'),
             ('oracle_hint_endpoint','readout_hint_endpoint')],
        'Endpoint supplied / no family hint':[('oracle_endpoint','random_endpoint'),('feature_endpoint','load_random_endpoint'),('feature_endpoint','oracle_endpoint')],
        'Endpoint supplied / uniform mapping':[('oracle_hint_endpoint_uniform','random_hint_endpoint_uniform')]}
    for kind,groups in comparisons.items():
        for a,b in groups: compare(a,b,kind,rows)
    if rows:
        with (DEST/'paired_summary.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(len(rows),'paired comparisons')
if __name__=='__main__':main()
