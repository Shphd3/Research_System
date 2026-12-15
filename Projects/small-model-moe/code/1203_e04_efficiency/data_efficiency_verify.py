"""Independently verify first 75% crossings and all right-censored paired ratio intervals from the raw cohorts."""
import csv
from pathlib import Path

import numpy as np

from data_control_sources import OUTPUT, RUN, read_json, write_rows, write_json

SEEDS=(17,29,43)
STEPS=(0,20,40,80,120,160,240,320,400,600)
ARMS=('shared','oracle','gate','random_oracle','random_gate','readout')
UNITS=('rare_exposures','unique_rare','post_prefix_tokens','all_prefix_tokens')
COMPS=(('shared','oracle'),('random_oracle','oracle'),('shared','gate'),('random_gate','gate'),('readout','oracle'))
MODES=('behavior','at_budget','within_budget_throughout','mean_budget')


def csv_table(path):
    with path.open() as f:return list(csv.DictReader(f))


def draws(rng,blocks,n):
    selected=rng.integers(blocks,size=(n,blocks))
    counts=np.stack([(selected==b).sum(1) for b in range(blocks)],axis=1)
    return np.concatenate((np.ones((1,blocks),int),counts))


def read_raw():
    q=RUN/'results/qwen'
    size=(len(ARMS),len(SEEDS),len(STEPS))
    accuracy=np.empty((*size,4),float);retention=np.empty((*size,9),float)
    route=np.empty((2,len(SEEDS),len(STEPS),4,4),np.int32);dose=np.empty((len(UNITS),len(SEEDS),len(STEPS)),np.int64)
    sources={r['seed']:int(r['total_input_tokens']) for r in csv_table(OUTPUT/'qualified_course_totals.csv')}
    update={}
    for name in ('qwen_dose_replay.csv','dose_replay.csv'):
        file=OUTPUT/name
        if file.is_file():
            for r in csv_table(file):
                if r['track']=='qwen':update[int(r['seed']),int(r['step'])]=r
        if len(update)==len(SEEDS)*len(STEPS):break
    assert len(update)==len(SEEDS)*len(STEPS)
    for s,seed in enumerate(SEEDS):
        for t,step in enumerate(STEPS):
            d=q/f'confirm_{seed}'/f'step_{step:03}';dev=q/f'fit_{seed}'/f'step_{step:03}'
            with np.load(d/'test_d0_orig.npz') as o,np.load(d/'test_d0_key_edit.npz') as k,np.load(d/'wiki_test.npz') as w,np.load(dev/'validation_d0_orig.npz') as v:
                assert np.array_equal(o['row_id'],np.arange(4096)) and np.array_equal(k['row_id'],o['row_id'])
                assert o['answer_ids'].shape==(4096,) and (o['answer_ids']!=k['answer_ids']).all()
                for split,xx in enumerate((o,v)):
                    for f in range(4):route[split,s,t,f]=np.bincount(xx['gate__route'][xx['family_id']==f],minlength=4)
                for ai,arm in enumerate(ARMS):
                    both=(o[arm+'__pred4']==o['answer_ids'])&(k[arm+'__pred4']==k['answer_ids'])
                    wiki=w[arm].astype(float)-w['frozen_native']
                    assert wiki.shape==(72,192)
                    for f in range(4):
                        mask=(o['family_id']==f)&(o['frequency']==1);assert sum(mask)==256
                        accuracy[ai,s,t,f]=both[mask].sum()/256
                    for domain in range(9):
                        mask=w['domain']==domain;assert mask.sum()==8
                        retention[ai,s,t,domain]=wiki[mask].sum()/1536
            l=update[seed,step]
            cost=int(l['entity_prefixes'])+int(l['wiki_prefixes'])
            dose[:,s,t]=[int(l['rare_draws']),int(l['unique_rare']),cost,cost+sources[str(seed)]]
    return accuracy,retention,route,dose


def evaluate():
    root=RUN/'results';y,nll,route,dose=read_raw();rng=np.random.default_rng(120304);n=1000
    weight=draws(rng,3,n);family=draws(rng,4,n);domain=draws(rng,9,n)
    use=weight>0;w=weight/3
    costs=np.einsum('rs,ust->rut',w,dose)
    aggregate=np.einsum('rf,astf,rs->art',family/4,y,w)
    domain_nll=np.einsum('rd,astd->arst',domain/9,nll)
    leaves=np.einsum('rf,pstfk->rpstk',family,route)
    leaves=leaves/leaves.sum(axis=-1,keepdims=True)
    h=-np.sum(leaves*np.log2(np.where(leaves>0,leaves,1.)),axis=-1)
    good_entropy=np.where(use[:,None,:,None],h>1.5,True).all((1,2))
    mean_entropy=np.einsum('rs,rpst->rpt',w,h).min(1)>1.5
    nt=len(STEPS);first={};table=[]
    for ai,a in enumerate(ARMS):
        good=np.where(use[:,:,None],domain_nll[ai]<=.05,True).all(1)
        mean_good=np.einsum('rs,rst->rt',w,domain_nll[ai])<=.05
        if a=='gate':good &= good_entropy;mean_good &= mean_entropy
        for mode,valid in [('behavior',np.ones_like(good)),('at_budget',good),('within_budget_throughout',np.logical_and.accumulate(good,axis=1)),('mean_budget',mean_good)]:
            crossed=(aggregate[ai]>=.75)&valid;obs=crossed.any(1)
            ix=np.where(obs,crossed.argmax(1),nt-1)
            used=np.take_along_axis(costs,ix[:,None,None],axis=2)[:,:,0]
            first[a,mode]=(obs,used);gcost=used[0]
            for i,u in enumerate(UNITS):
                tab=dict(arm=a,mode=mode,unit=u,point_observed=bool(obs[0]),point_step=STEPS[ix[0]],point_cost=float(gcost[i]),right_censored=int((~obs[1:]).sum()))
                boot=used[1:,i];upper=np.where(obs[1:],boot,np.inf);tab['low95']=float(np.sort(boot)[24]);tab['high95']=float(np.sort(upper)[975]);table.append(tab)
    ref=csv_table(root/'qwen_threshold_costs.csv')
    assert len(table)==len(ref)
    defined={(r['arm'],r['mode'],r['unit']):r for r in ref}
    eq=lambda a,b:bool(np.isclose(float(a),float(b),atol=1e-7,rtol=1e-10))
    for r in table:
        z=defined[r['arm'],r['mode'],r['unit']]
        assert (str(r['point_observed'])==z['observed'] and r['right_censored']==int(z['right_censored_draws']) and int(z['replicates'])==1000
                and r['point_step']==int(z['first_or_final_step']) and all(eq(r[a],z[b]) for a,b in [('point_cost','observed_cost_or_censor'),('low95','low95'),('high95','high95')])),(r,z)
    ratios=[]
    for c,a in COMPS:
        for mode in MODES:
            has_c,cc=first[c,mode];has_a,ac=first[a,mode]
            for i,u in enumerate(UNITS):
                dx=ac[:,i];nx=cc[:,i];quot=np.divide(nx,dx,out=np.full_like(dx,np.inf),where=dx>0)
                lo=np.where(has_a & ~((dx==0)&(nx==0)),quot,0.)
                hi=np.where(has_c,quot,np.inf)
                # Both censored may support any positive ratio, even when costs are positive.
                lo=np.where(~has_a&~has_c,0.,lo);hi=np.where(~has_a&~has_c,np.inf,hi)
                ratios.append(dict(control=c,proposed=a,mode=mode,unit=u,lower=float(lo[0]),upper=float(hi[0]),low95=float(np.sort(lo[1:])[24]),
                    high95=float(np.sort(hi[1:])[975]),num_censored=int((~has_c[1:]).sum()),den_censored=int((~has_a[1:]).sum())))
    ref={(r['control'],r['proposed'],r['mode'],r['unit']):r for r in csv_table(root/'qwen_efficiency_ratios.csv')}
    assert len(ref)==len(ratios)
    for r in ratios:
        z=ref[r['control'],r['proposed'],r['mode'],r['unit']]
        assert all(eq(r[a],z[b]) for a,b in [('lower','point_lower'),('upper','point_upper'),('low95','ci_lower'),('high95','ci_upper'),('num_censored','numerator_censored'),('den_censored','denominator_censored')]),(r,z)
    write_rows(OUTPUT/'efficiency_threshold_recount.csv',table);write_rows(OUTPUT/'efficiency_ratio_recount.csv',ratios)
    write_json(OUTPUT/'efficiency_replay.json',dict(threshold_conditions=len(table),ratio_conditions=len(ratios),paired_draws=1000,all_replayed=True,
        scope='4 rare families within each seed, nine Wikipedia domains, independent validation and confirmation routing entropy, every registered checkpoint and four exposure units. All seeds must satisfy joint operating gates for the strict budget modes.'))
    print('Reproduced',len(table),'threshold conditions and',len(ratios),'censored ratio intervals, 1000 paired replicates.')


if __name__=='__main__':evaluate()
