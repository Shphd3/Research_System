"""Align E06 curves on valid targets and score simultaneous overall/tail thresholds."""
import argparse
import csv
import json
import statistics
from pathlib import Path

ROOT=Path('/data/250010109/MoE_Router/experiments/1203_attention_encoder_split')
comparisons=[('pre_e4','post_e4'),('sharedkv_pre_e4','sharedkv_post_e4'),
             ('pre_e4_fast_common','pre_e4'),('pre_e4_freq','pre_e4'),('pre_e4','pre_random_e4'),
             ('pre_e4','dual_noexpert'),('pre_e8','pre_e2'),('dense_wide','dense_narrow'),
             ('pre_e8','dense_wide'),('sharedkv_pre_e4','pre_e4'),('sharedkv_dense','dense_narrow')]


def matmul_flops(args):
    # Training approximation: 2 FLOP/MAC; forward + gradients w.r.t. inputs & weights.
    fam=args['arm']
    d=args['wide_width'] if fam=='dense_wide' else args['width']
    n=args['layers']; deeper=n-n//2
    dual=fam not in ('dense_narrow','dense_wide','sharedkv_dense')
    routed=dual and fam!='dual_noexpert'
    e=2 if fam=='pre_e2' else 8 if fam=='pre_e8' else 4
    projections=n*12*d*d
    if dual:
        projections+=deeper*d*d
    if fam.startswith('sharedkv'):
        projections-=2*(deeper-1)*d*d
    expert=deeper*(2*d*8+d*e) if routed else 0
    cache_read=(n+deeper*dual)*(args['seq']+1)*d
    return 6*(args['vocab']*d+projections+expert+cache_read)


def write_table(path,rows):
    if not rows:
        return
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def compile_results(folder):
    out=folder/'analysis';out.mkdir(exist_ok=True)
    plan=json.loads((folder/'config/plan.json').read_text())
    runs={}
    rows=[]
    for task in plan['runs']:
        k=(task['arm'],task['seed'])
        ck=folder/'runs'/f'{k[0]}_s{k[1]}'
        if not (ck/'result.json').exists():
            continue
        record=json.loads((ck/'result.json').read_text())
        assert (ck/'final.pt').stat().st_size and record['tokens']==1048576 and record['updates']==512
        assert record['args']['arm']==k[0] and record['args']['seed']==k[1]
        valid=record['validation']; f=matmul_flops(record['args'])
        runs[k]=record
        for v in valid:
            metrics={g:met['nll'] for g,met in v['metrics'].items()}
            rows.append(dict(arm=k[0],seed=k[1],step=v['step'],tokens=v['tokens'],
                             train_seconds=v['train_seconds'],eval_seconds=v['eval_seconds'],
                             flops_estimate=v['tokens']*f,parameters=record['parameters'],**metrics))
    if not runs:
        return
    assert len({r['data']['val_selected_le_u32_sha256'] for r in runs.values()})==1
    assert len({r['data']['train_prefix_le_u32_sha256'] for r in runs.values()})==1
    for seed in {s for _,s in runs}:
        assert len({r['data']['train_order_sha256'] for (a,s),r in runs.items() if s==seed})==1
    def bystep(arm,seed):
        return {v['step']:v for v in runs[arm,seed]['validation']}
    hitrows=[]
    for (arm,seed),r in runs.items():
        for baseline,step in [('dense_wide',256),('dense_wide',512),('dense_narrow',256)]:
            if (baseline,seed) not in runs: continue
            ref=bystep(baseline,seed)[step]
            hit=next((v for v in r['validation'] if all(v['metrics'][g]['nll']<=ref['metrics'][g]['nll'] for g in ['all','tail'])),None)
            bfirst=next(v for v in runs[baseline,seed]['validation'] if all(v['metrics'][g]['nll']<=ref['metrics'][g]['nll'] for g in ['all','tail']))
            data_ratio=bfirst['tokens']/hit['tokens'] if hit and hit['tokens'] else None
            hitrows.append(dict(arm=arm, seed=seed, ref=baseline, ref_step=step,
                overall_limit=ref['metrics']['all']['nll'],tail_limit=ref['metrics']['tail']['nll'],
                hit_step=hit['step'] if hit else None,n=hit['tokens'] if hit else None,
                train_s=hit['train_seconds'] if hit else None,baseline_first_step=bfirst['step'],
                data_ratio=data_ratio,flop_ratio=data_ratio*matmul_flops(runs[baseline,seed]['args'])/matmul_flops(r['args']) if data_ratio else None,
                time_ratio=bfirst['train_seconds']/hit['train_seconds'] if hit and hit['train_seconds'] else None))
    diffrows=[]
    for arm,ref in comparisons:
        for seed in sorted({s for _,s in runs}):
            if (arm,seed) not in runs or (ref,seed) not in runs: continue
            ta,tb=bystep(arm,seed),bystep(ref,seed)
            for t,v in ta.items():
                y=tb[t]
                diffrows.append(dict(arm=arm,baseline=ref,seed=seed,step=t,
                        **{g:v['metrics'][g]['nll']-y['metrics'][g]['nll'] for g in ['all','head','tail','mid','unseen']}))
    term=[]
    for arm in sorted({a for a,_ in runs}):
        final=[v for v in rows if v['arm']==arm and v['step']==512]
        med=statistics.median
        term.append(dict(arm=arm,seeds=len(final),params=final[0]['parameters'],
                        tokens=final[0]['tokens'],**{k:med(v[k] for v in final) for k in
                        ['all','head','tail','mid','unseen','train_seconds','eval_seconds','flops_estimate']}))
    write_table(out/'curves.csv',rows);write_table(out/'first_hits.csv',hitrows)
    write_table(out/'paired_differences.csv',diffrows);write_table(out/'final_by_arm.csv',term)
    ablations=[]
    for (arm,seed),record in sorted(runs.items()):
        diagnostic=record['diagnostics']
        full=diagnostic['full']
        for branch in ('common','special','adapter'):
            if branch in diagnostic:
                deltas={group:diagnostic[branch][group]['nll']-full[group]['nll']
                        for group in ('all','head','tail')}
                ablations.append(dict(arm=arm,seed=seed,mute=branch,**deltas,
                                      head_n=full['head']['count'],tail_n=full['tail']['count']))
    write_table(out/'terminal_ablation.csv',ablations)
    print(f'{len(runs)} of {len(plan["runs"])} final checkpoints verified')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=ROOT)
    compile_results(p.parse_args().folder)
