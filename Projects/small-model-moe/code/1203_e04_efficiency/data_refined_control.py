"""Reconstruct continuous-update and sparsely bracketed threshold claims from raw prediction pairs."""
from collections import defaultdict
import argparse
import csv
import time
from pathlib import Path
import numpy as np
from data_control_sources import RUN,OUTPUT,read_json,write_json,write_rows
from data_generate import digest
from data_run_controls import MARKS,QWEN,SEEDS,schedule
from data_panel import filename


def rows(p):
    with p.open() as f:return list(csv.DictReader(f))


def load_curve(root):
    data=RUN/'data_qwen_single'
    train=np.load(data/filename('train'));test=np.load(data/filename('test'));key=np.load(data/filename('test','key_edit'))
    rare=np.flatnonzero(test['frequency']==1);family=test['family_id'][rare];ans=(test['answer_ids'][rare],key['answer_ids'][rare])
    independent={}
    source_ledger={int(r['seed']):int(r['total_input_tokens']) for r in rows(OUTPUT/'qualified_course_totals.csv')}
    for seed in SEEDS:
        original=root/f'fit_{seed}';refine=root/f'refine_{seed}'
        cfg=read_json(original/'config.json');nstep,b,ls=cfg['step'],cfg['batch'],cfg['replay']
        prompts=schedule(seed+91800,len(train['row_id']),nstep,b)
        wiki_pos=np.random.default_rng(seed+95211).integers(63,255,nstep*ls).reshape(nstep,ls)
        tt=np.r_[0,np.cumsum(train['lengths'][prompts].sum(1))]
        ww=np.r_[0,np.cumsum((wiki_pos+1).sum(1))]
        rare_hit=train['frequency'][prompts]==1
        exposure=np.r_[0,np.cumsum(rare_hit.sum(1))]
        unique=np.asarray([len(np.unique(prompts[:step][rare_hit[:step]])) for step in range(nstep+1)])
        def add(step,a,o,k):
            mem=(np.asarray(o)==ans[0])&(np.asarray(k)==ans[1]);assert len(mem)==len(rare)==1024
            for f in range(4):
                index=(seed,a,step,f);assert index not in independent
                ix=family==f;assert ix.sum()==256
                independent[index]={'both':int(mem[ix].sum()),'n':256,'rare_exposures':int(exposure[step]),'unique_rare':int(unique[step]),
                    'entity_input_tokens':int(tt[step]),'replay_input_tokens':int(ww[step]),'post_prefix_tokens':int(tt[step]+ww[step]),
                    'all_prefix_tokens':int(tt[step]+ww[step]+source_ledger[seed]),'entity_targets':b*step,'replay_targets':ls*step}
        for step in MARKS:
            p=root/f'confirm_{seed}'/f'step_{step:03}'
            with np.load(p/'test_d0_orig.npz') as o,np.load(p/'test_d0_key_edit.npz') as k:
                for a in QWEN[1:]:add(step,a,o[a+'__pred4'][rare],k[a+'__pred4'][rare])
        spec=read_json(refine/'scan_complete.json');assert spec['selection_sha']==digest(root/'selection.json')
        for d in spec['intervals']:
            lo,hi=d['lower'],d['upper'];span=refine/f'{lo:03}_{hi:03}';verified=read_json(span/'verified.json')
            assert max(verified['maximum_parameter_abs_error'].values())<=1e-6 and verified['maximum_training_gate_probability_abs_error']<=2e-5 and verified['all_archived_hard_routes_match']
            with np.load(span/'orig.npz') as o,np.load(span/'key_edit.npz') as k:
                assert np.array_equal(o['row_id'],rare) and np.array_equal(k['row_id'],rare)
                assert np.array_equal(o['gold'],ans[0]) and np.array_equal(k['gold'],ans[1])
                for a in d['arms']:
                    v1,v2=o[a],k[a];assert v1.shape==v2.shape==(hi-lo-1,len(rare))
                    for it,step in enumerate(range(lo+1,hi)):add(step,a,v1[it],v2[it])
    return independent


def certify():
    root=RUN/'results/qwen'
    native=load_curve(root);ref=rows(root/'refined_per_update_family_counts.csv')
    assert len(native)==len(ref)
    for r in ref:
        value=native[int(r['seed']),r['arm'],int(r['step']),int(r['family'])]
        assert all(int(r[k])==v for k,v in value.items())
    sampled=np.random.default_rng(12030117)
    ss=sampled.integers(0,3,(1000,3));ff=sampled.integers(0,4,(1000,4))
    weight=np.einsum('rs,rf->rsf',np.stack([(ss==j).sum(1) for j in range(3)],axis=1),np.stack([(ff==j).sum(1) for j in range(4)],axis=1))/12
    summaries=[];plan=read_json(root/'refine_candidates.json');refcur=rows(root/'refined_update_curves.csv')
    seen=defaultdict(list)
    for r in refcur:
        a,t=r['arm'],int(r['step']);y=np.array([[native[s,a,t,f]['both']/256 for f in range(4)] for s in SEEDS])
        q=np.quantile(np.einsum('rsf,sf->r',weight,y),[.025,.975])
        assert np.allclose([y.mean(),*q],[float(r[k]) for k in ('accuracy','low95','high95')])
        seen[a].append((t,y))
    for arm,data in seen.items():
        for seed in (0,*SEEDS):
            seq=sorted((t,y.mean() if not seed else y[SEEDS.index(seed)].mean()) for t,y in data)
            first=next((t for t,yy in seq if yy>=.75),None);expected=plan['arms'][arm]['singles'][str(seed)] if seed else plan['arms'][arm]['pooled']
            complete=None if first is None else all(t in {k for k,v in seq} for t in range(first+1))
            assert first==(expected and expected['step']) and (expected is None or complete==expected['all_integer_steps_through_first_hit'])
            summaries.append(dict(arm=arm,seed=seed or 'pooled',first_observed_step=first,all_previous_updates_observed=complete,updated_points=len(seq)))
    budget=rows(root/'refined_wiki_certificates.csv')
    for r in budget:
        p=Path(r['source']);assert digest(p)==r['source_sha'] and int(r['wiki_n'])==13824
        with np.load(p) as z:delta=(z[r['arm']].astype(np.float64)-z['frozen_native']).mean()
        assert np.isclose(delta,float(r['wiki_delta']),atol=1e-9)
        valid=delta<=.05 and (r['arm']!='gate' or min(float(r['validation_gate_h']),float(r['test_gate_h']))>1.5)
        assert valid==(r['at_budget']=='True')
    write_rows(OUTPUT/'refined_first_update_recount.csv',summaries)
    summary=dict(test_family_rows=len(native),recomputed_paired_confidence_intervals=len(refcur),rescored_wiki_certificates=len(budget),
                  arms_with_intermediate_or_grid_points=len(seen),preselected_ranges_sha=digest(root/'selection.json'),bootstrap_repeats=1000,
                  scope='The 10 main checkpoints are held fixed. Intermediate update coverage is declared separately per arm and reported as local unless complete from zero.')
    write_json(OUTPUT/'refined_control_certificate.json',summary);print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');a=p.parse_args();ready=RUN/'results/qwen/refined_summary.json'
    if a.wait:
        while not ready.is_file():time.sleep(45)
    if not ready.is_file():raise SystemExit(3)
    certify()
