"""Independent E04 analysis from paired per-item confirmation and token ledgers."""
from pathlib import Path
import argparse
import csv
import json
import os
import numpy as np
from thresholds import DATES, TARGET, crossing, ratio_bounds, quantile_bounds, bootstrap_indices, entropy

RUN=Path('/data/250010109/MoE_Router/experiments/1203_e04_efficiency')
Q=Path(os.environ.get('E04_ANALYSIS_QWEN',RUN/'results/qwen'))
OUT=Path(os.environ.get('E04_ANALYSIS_DEST',RUN/'results'))
SEEDS=(17,29,43)
ARMS=('shared','oracle','gate','random_oracle','random_gate','readout')
COMPARISONS=(('shared','oracle'),('random_oracle','oracle'),('shared','gate'),('random_gate','gate'),('readout','oracle'))
MODES=('behavior','at_budget','within_budget_throughout','mean_budget','fixed_benchmark')
UNITS=('rare_exposures','unique_rare','post_prefix_tokens','all_prefix_tokens')

def write(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)

def load_evidence():
    dims=(len(ARMS),len(SEEDS),len(DATES))
    score=np.zeros((*dims,4));wiki=np.zeros((*dims,9)); route=np.zeros((2,len(SEEDS),len(DATES),4,4))
    dose={k:np.zeros(dims[1:]) for k in UNITS}; audit=[]
    approved=json.loads((Q/'qualified_courses.json').read_text())['seeds']
    for si,seed in enumerate(SEEDS):
        fit=Q/f'fit_{seed}'; confirm=Q/f'confirm_{seed}'
        course=json.loads((Path(approved[str(seed)]['path']).parent/'result.json').read_text())
        if not course['gate']:raise ValueError('Unqualified common course')
        timeline=json.loads((fit/'timeline.json').read_text())
        if [x['step'] for x in timeline]!=list(DATES):raise ValueError('Incomplete learning curve')
        info=course['selected']
        initial=info['entity_input_tokens']+info['replay_input_tokens']
        for ti,(step,meta) in enumerate(zip(DATES,timeline)):
            d=confirm/f'step_{step:03}'
            dose['rare_exposures'][si,ti]=meta['rare_exposures']
            dose['unique_rare'][si,ti]=meta['unique_rare']
            dose['post_prefix_tokens'][si,ti]=meta['entity_input_tokens']+meta['replay_input_tokens']
            dose['all_prefix_tokens'][si,ti]=dose['post_prefix_tokens'][si,ti]+initial
            with np.load(d/'test_d0_orig.npz') as orig,np.load(d/'test_d0_key_edit.npz') as key,np.load(d/'wiki_test.npz') as w,np.load(fit/f'step_{step:03}'/'validation_d0_orig.npz') as val:
                assert np.array_equal(orig['row_id'],key['row_id'])
                assert np.all(orig['answer_ids']!=key['answer_ids'])
                assert orig['row_id'].shape==(4096,)
                assert w['frozen_native'].shape==(72,192)
                fam=orig['family_id'];freq=orig['frequency'];dom=w['domain'];assigned=orig['gate__route']
                for f in range(4):
                    route[0,si,ti,f]=np.bincount(assigned[fam==f],minlength=4)
                    route[1,si,ti,f]=np.bincount(val['gate__route'][val['family_id']==f],minlength=4)
                for ai,arm in enumerate(ARMS):
                    y=(orig[arm+'__pred4']==orig['answer_ids'])&(key[arm+'__pred4']==key['answer_ids'])
                    dif=w[arm].astype(np.float64)-w['frozen_native'].astype(np.float64)
                    for domain in range(9):wiki[ai,si,ti,domain]=dif[dom==domain].mean()
                    for f in range(4):
                        mask=(fam==f)&(freq==1);assert mask.sum()==256
                        score[ai,si,ti,f]=y[mask].mean()
                        audit.append(dict(seed=seed,step=step,arm=arm,family=f,n=int(mask.sum()),both=int(y[mask].sum())))
    return score,wiki,route,dose,audit

def evaluated_curve(score,wiki,counts,doses,seed_ix,fam_ix,domain_ix,mode,arm):
    # Entropy is computed within each seed. Pooling arbitrary leaf labels could hide collapse.
    s=score[seed_ix][:,:,fam_ix].mean(axis=(0,2))
    wiki_by_seed=wiki[seed_ix][:,:,domain_ix].mean(axis=2)
    w=wiki_by_seed.mean(axis=0)
    load=counts[:,seed_ix][:,:,:,fam_ix,:].sum(axis=3)
    h_by_split_seed=entropy(load)
    h=h_by_split_seed[0].mean(axis=0)
    eligible=np.ones(len(s),bool)
    if mode!='behavior':
        eligible=w<=.05 if mode=='mean_budget' else wiki_by_seed.max(axis=0)<=.05
        if mode=='fixed_benchmark':
            # Here the measured 9-domain Wikipedia benchmark and balanced deployment
            # population stay fixed while the cost and accuracy are resampled.
            eligible=wiki.mean(axis=-1).max(axis=0)<=.05
        if arm=='gate':
            permitted_entropy=h_by_split_seed.mean(axis=1).min(axis=0) if mode=='mean_budget' else h_by_split_seed.min(axis=(0,1))
            if mode=='fixed_benchmark':
                permitted_entropy=entropy(counts.sum(axis=3)).min(axis=(0,1))
            eligible &= permitted_entropy>1.5
        if mode in ('within_budget_throughout','fixed_benchmark'):eligible=np.logical_and.accumulate(eligible)
    return s,w,h,eligible

def run(n=1000):
    OUT.mkdir(parents=True,exist_ok=True)
    score,wiki,counts,dose,audit=load_evidence()
    write(OUT/'threshold_raw_counts.csv',audit)
    sidx,fidx,didx=bootstrap_indices(n=n)
    seeds=np.vstack([np.arange(3),sidx]);families=np.vstack([np.arange(4),fidx]);domains=np.vstack([np.arange(9),didx])
    all_costs={};curve_rows=[];cost_rows=[];single=[];ratio_rows=[]
    for ai,arm in enumerate(ARMS):
        for mode in MODES:
            per_unit={k:[] for k in UNITS};samps=[];ws=[];hs=[]
            for si,fi,di in zip(seeds,families,domains):
                y,w,h,ok=evaluated_curve(score[ai],wiki[ai],counts,dose,si,fi,di,mode,arm)
                samps.append(y);ws.append(w);hs.append(h)
                for u in UNITS:
                    per_unit[u].append(crossing(DATES,dose[u][si].mean(axis=0),y,ok))
            for si,seed in enumerate(SEEDS):
                y,w,h,ok=evaluated_curve(score[ai],wiki[ai],counts,dose,np.array([si]),np.arange(4),np.arange(9),mode,arm)
                t=crossing(DATES,dose['rare_exposures'][si],y,ok)
                single.append(dict(arm=arm,seed=seed,mode=mode,observed=t.observed,step=t.step,rare_exposures=t.cost,final_accuracy=y[-1],
                                   min_deployment_entropy=h.min() if arm=='gate' else '',max_wiki_delta=w.max()))
            if mode=='behavior':
                for ti,step in enumerate(DATES):
                    row=dict(arm=arm,step=step)
                    for k,arr in [('pair_accuracy',samps),('wiki_delta',ws),('gate_entropy_bits',hs)]:
                        vals=np.asarray(arr)[:,ti];lo,hi=quantile_bounds(vals[1:],vals[1:])
                        if k=='gate_entropy_bits' and arm!='gate':continue
                        row.update({k:vals[0],k+'_low':lo,k+'_high':hi})
                    for k in ('gate_entropy_bits','gate_entropy_bits_low','gate_entropy_bits_high'):row.setdefault(k,'')
                    for u in UNITS:row[u]=dose[u][:,ti].mean()
                    curve_rows.append(row)
            for u,costs in per_unit.items():
                all_costs[arm,mode,u]=costs
                point=costs[0];boot=costs[1:]
                low,high=quantile_bounds([v.cost for v in boot],[v.cost if v.observed else np.inf for v in boot])
                cost_rows.append(dict(arm=arm,mode=mode,unit=u,observed=point.observed,first_or_final_step=point.step,previous_observed_cost=point.previous_observation,
                                      observed_cost_or_censor=point.cost,interpolated_cost=point.interpolated,low95=low,high95=high,right_censored_draws=sum(not v.observed for v in boot),replicates=n))
    for control,proposed in COMPARISONS:
        for mode in MODES:
            for u in UNITS:
                base=all_costs[control,mode,u];treat=all_costs[proposed,mode,u]
                r=[ratio_bounds(c,p) for c,p in zip(base,treat)]
                lo,hi=quantile_bounds([v[0] for v in r[1:]],[v[1] for v in r[1:]])
                ratio_rows.append(dict(control=control,proposed=proposed,mode=mode,unit=u,point_observed=base[0].observed and treat[0].observed,
                                       point_lower=r[0][0],point_upper=r[0][1],ci_lower=lo,ci_upper=hi,
                                       numerator_censored=sum(not x.observed for x in base[1:]),denominator_censored=sum(not x.observed for x in treat[1:]),
                                       doubly_censored=sum(not x.observed and not y.observed for x,y in zip(base[1:],treat[1:])),replicates=n))
    write(OUT/'qwen_learning_curve_ci.csv',curve_rows)
    for filename,rows in [('qwen_threshold_costs',cost_rows),('qwen_threshold_seed',single),('qwen_efficiency_ratios',ratio_rows)]:
        write(OUT/(filename+'.csv'),[r for r in rows if r['mode']!='fixed_benchmark'])
        write(OUT/(filename+'_fixed_benchmark.csv'),[r for r in rows if r['mode']=='fixed_benchmark'])
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--bootstrap',type=int,default=1000)
    run(parser.parse_args().bootstrap)
