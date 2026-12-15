"""Compare completed, exposure-matched routes on identical unseen base questions."""
import argparse
import csv
import json
import os
import tempfile
from pathlib import Path
from functools import lru_cache
import numpy as np

ROOT = Path('/data/250010109/MoE_Router/experiments/1201_spectral_training/experts')


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    if not rows:
        return
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False) as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        tmp=f.name
    os.replace(tmp,path)


@lru_cache(maxsize=90)
def predictions(run):
    with np.load(run/'test_predictions.npz') as z:
        return dict(z)


def response(rows, metric):
    if metric=='fractional_tie_accuracy':
        tied=rows['candidate_logits']==rows['candidate_logits'].max(1,keepdims=True)
        gold=rows['choices'][None,:]==rows['labels'][:,None]
        return (tied&gold).sum(1)/tied.sum(1)
    if metric=='accuracy':
        return (rows['choices'][rows['candidate_logits'].argmax(1)]==rows['labels']).astype(float)
    if metric=='full_accuracy':
        return (rows['full_top1']==rows['labels']).astype(float)
    return rows['nll'].astype(float)


def score(run_a,run_b,metric,level,seed):
    a,b=predictions(run_a),predictions(run_b)
    if not np.array_equal(a['base_id'],b['base_id']):
        raise ValueError(f'Test pairing mismatch between {run_a} and {run_b}')
    diff=response(a,metric)-response(b,metric)
    rng=np.random.default_rng(seed)
    indices=np.arange(len(diff))[a['freq']==level]
    combos=sorted(set(a['combo'][indices]))
    draws=[]
    for c in combos:
        ids=indices[a['combo'][indices]==c]
        draws.append(diff[rng.choice(ids,(1000,len(ids)),replace=True)].mean(1))
    avg=np.mean(draws,axis=0)
    lo,hi=np.quantile(avg,[.025,.975])
    return np.mean([diff[indices[a['combo'][indices]==c]].mean() for c in combos]),lo,hi


def main(root):
    runs={}
    rows=[]
    route_stats=[]
    for path in sorted(root.glob('*/result.json')):
        run=path.parent
        if not (run/'config.json').exists():continue
        cfg=read(run/'config.json');res=read(path)
        history=read(run/'validation.json')
        zero=history[0]
        hit=next((v for v in history if v['tokens']==res['threshold_tokens']),None)
        key=(cfg['group'],cfg['hint'],cfg['seed'],cfg.get('uniform_mapping',False),cfg.get('endpoint',False))
        runs[key]=run
        for level in ('common','rare','all'):
            met=res['test'][level]
            p=predictions(run);w=np.ones(len(p['labels']),bool) if level=='all' else p['freq']==(1 if level=='rare' else 16)
            tied=(p['candidate_logits']==p['candidate_logits'].max(1,keepdims=True)).sum(1)>1
            rows.append(dict(group=key[0],hint=key[1],seed=key[2],uniform_mapping=key[3],endpoint=key[4],stratum=level,
                completed_steps=res['step'],train_tokens=res['tokens'],supervised_targets=sum(res['expert_samples']),
                n=met['n'],accuracy=met['acc'],nll=met['nll'],full_accuracy=met['full_acc'],
                tie_fraction=float(tied[w].mean()),fractional_tie_accuracy=float(response(p,'fractional_tie_accuracy')[w].mean()),
                threshold_tokens=res['threshold_tokens'],threshold_rare_examples=hit['rare_examples'] if hit else None,
                final_rare_examples=res['rare_examples'],train_seconds=res['training_s'],
                active_per_answer=cfg['active'],total_trainable=cfg['trainable'],gpu=cfg['gpu'],
                zero_val_accuracy=zero[level]['acc'],zero_val_nll=zero[level]['nll']))
        r=read(run/'routes.json')['test']
        route_stats.append(dict(group=key[0],hint=key[1],seed=key[2],uniform_mapping=key[3],endpoint=key[4],loads=json.dumps(r['expert_loads']),
            p_same_if_same_family=r['fraction_same_expert_if_same_family'],
            p_same_if_different_family=r['fraction_same_expert_if_different_family'],
            p_same_if_different_combinations_same_family=r.get('p_same_expert_if_distinct_combo_same_family')))
    pairs=[('oracle','random'),('oracle','shared'),('feature','load_random'),('sae_feature','sae_load_random'),('sae_feature','feature'),('feature','oracle'),
           ('random','shared'),('oracle','readout'),('oracle','wide_shared'),('feature','wide_shared')]
    contrasts=[]
    for (group,hint,seed,uniform,endpoint),a in runs.items():
        for first,second in pairs:
            if group!=first or (second,hint,seed,uniform,endpoint) not in runs:continue
            b=runs[second,hint,seed,uniform,endpoint]
            ca=read(a/'config.json');cb=read(b/'config.json')
            ra=read(a/'result.json');rb=read(b/'result.json')
            if ca['base']!=cb['base'] or ca['input_order_sha256']!=cb['input_order_sha256'] or ra['tokens']!=rb['tokens']:
                continue
            for level in (1,16):
                for measure in ('accuracy','nll','full_accuracy','fractional_tie_accuracy'):
                    diff,lo,hi=score(a,b,measure,level,seed)
                    contrasts.append(dict(first=first,second=second,seed=seed,hint=hint,uniform_mapping=uniform,endpoint=endpoint,freq=level,
                        metric=measure,difference=diff,paired_item_ci_low=lo,paired_item_ci_high=hi))
    aggregates=[]
    completed={(r['first'],r['second'],r['hint'],r['uniform_mapping'],r['endpoint'])
               for r in contrasts}
    for first,second,hint,uniform,endpoint in sorted(completed):
        seeds=[s for s in (17,29,43) if (first,hint,s,uniform,endpoint) in runs
               and (second,hint,s,uniform,endpoint) in runs]
        if len(seeds)!=3:continue
        a=[predictions(runs[first,hint,s,uniform,endpoint]) for s in seeds]
        b=[predictions(runs[second,hint,s,uniform,endpoint]) for s in seeds]
        for z in a+b:
            if not np.array_equal(z['base_id'],a[0]['base_id']):
                raise ValueError('Seed/item bootstrap requires identical held-out IDs')
        for level in (1,16):
            for metric in ('accuracy','nll','fractional_tie_accuracy','full_accuracy'):
                d=np.stack([response(x,metric)-response(y,metric) for x,y in zip(a,b)])
                w=a[0]['freq']==level
                point=d[:,w].mean(1)
                rng=np.random.default_rng(120142)
                source=rng.integers(0,len(seeds),(1000,len(seeds)))
                samples=np.zeros(1000)
                for combo in np.unique(a[0]['combo'][w]):
                    slots=np.flatnonzero(a[0]['combo']==combo)
                    target=rng.choice(slots,(1000,len(slots)),replace=True)
                    vals=d[source[:,:,None],target[:,None,:]]
                    samples+=vals.mean((1,2))/4
                lo,hi=np.quantile(samples,[.025,.975])
                aggregates.append(dict(first=first,second=second,hint=hint,uniform_mapping=uniform,
                    endpoint=endpoint,freq=level,metric=metric,mean=float(point.mean()),seed17=point[0],
                    seed29=point[1],seed43=point[2],paired_seed_and_item_ci_low=lo,paired_seed_and_item_ci_high=hi))
    interactions=[]
    for measure in ('accuracy','fractional_tie_accuracy','nll'):
        by_seed={}
        for seed in (17,29,43):
            codes=[(g,True,seed,u,True) for u in (False,True) for g in ('oracle','random')]
            if not all(c in runs for c in codes):continue
            pred=[predictions(runs[c]) for c in codes]
            if not all(np.array_equal(p['base_id'],pred[0]['base_id']) for p in pred):
                raise ValueError('Interaction requires paired base instances and supervision arms')
            y=[response(p,measure) for p in pred]
            by_seed[seed]=(y[0]-y[1])-(y[2]-y[3])
        if not by_seed:continue
        d=np.stack(list(by_seed.values()));freq=pred[0]['freq'];combo=pred[0]['combo']
        for level in (1,16):
            rng=np.random.default_rng(3484)
            source=rng.integers(0,len(d),(1000,len(d)))
            boot=np.zeros(1000)
            for c in np.unique(combo[freq==level]):
                ix=np.flatnonzero(combo==c)
                loc=rng.choice(ix,(1000,len(ix)),replace=True)
                boot+=d[source[:,:,None],loc[:,None,:]].mean((1,2))/4
            lo,hi=np.quantile(boot,[.025,.975]);points=d[:,freq==level].mean(1)
            interactions.append(dict(metric=measure,freq=level,seeds=list(by_seed),points=points.tolist(),
                family_specific_minus_uniform_gain=float(points.mean()),paired_ci_low=lo,paired_ci_high=hi))
    root.mkdir(exist_ok=True,parents=True)
    write_csv(root/'paired_three_seeds.csv',aggregates)
    write_csv(root/'mapping_interaction.csv',interactions)
    write_csv(root/'results_by_seed.csv',rows)
    write_csv(root/'paired_by_seed.csv',contrasts)
    write_csv(root/'routes_by_seed.csv',route_stats)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default=ROOT,type=Path)
    main(p.parse_args().out)
