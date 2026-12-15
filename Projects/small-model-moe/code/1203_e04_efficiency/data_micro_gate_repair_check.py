"""Recount the supplementary automatic-gate experiment from historical validation predictions."""
import argparse
import csv
import time

import numpy as np

from data_control_sources import RUN, OUTPUT, read_json, write_json, write_rows
from data_generate import digest

ROOT = RUN / 'results/micro_gate_repair'
SEEDS = (17,29,43)
ARMS = ('G5gate','G6gate')


def readrows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def entropy(proportions):
    p = proportions[proportions > 0]
    return float(np.sum(-p * np.log2(p)))


def distribution(route):
    return np.bincount(route, minlength=4) / len(route)


def old_gates(seed):
    path = ROOT / f'fixed_bias_cpu_{seed}'
    raw = np.load(path / 'policy_and_indices.npz')
    args = read_json(path / 'bias_calibration.json')
    report = read_json(path / 'policy_gate.json')
    assert not set(raw['train_fit_row']) & set(raw['train_check_row'])
    records = []
    for variant in ('orig','key_edit'):
        p = raw[variant + '_prob']
        _, sizes = np.unique(p, axis=0, return_counts=True)
        major = sizes.max() / len(p)
        bound = entropy(np.array([major] + [(1-major)/3] * 3))
        routes = [(p+np.asarray(args[param],np.float32)).argmax(1) for param in ('ordinary_bias','fitted_bias')]
        calculated = [entropy(distribution(route)) for route in routes]
        saved = report['entropy'][variant]
        assert np.allclose(calculated,[saved['fixed'],saved['train_calibrated']])
        assert all(h <= bound+1e-10 for h in calculated)
        records.append(dict(seed=seed, variant=variant, distinct_inputs=len(np.unique(raw[variant+'_features'],axis=0)),
                            distinct_probability_vectors=len(sizes), largest_identical_probability_group=int(max(sizes)),
                            upper_bits_any_fixed_bias=bound, original_bits=calculated[0], calibrated_bits=calculated[1]))
    raw.close()
    return records


def exposure_at_crossing(all_levels, seed_draws, family_draws):
    steps=tuple(range(0,2001,50))
    first={}
    doses={}
    for a in ARMS:
        curves=np.array([[[all_levels[s,a,t][1][f]['dual'] for t in steps] for f in range(4)] for s in SEEDS])
        pooled=curves.mean((0,1))[None]
        resampled=curves[seed_draws[:,:,None],family_draws[:,None,:]].mean((1,2))
        reached=np.concatenate([pooled,resampled],axis=0)>=.75
        assert reached.any(axis=1).all()
        first[a]=reached.argmax(1)
        records={}
        for s in SEEDS:
            p=ROOT/f'{a}_{s}'
            updates={int(r['step']):r for r in readrows(p/'updates.csv')}
            ref={int(r['step']):int(r['cumulative_reference_prefix_tokens']) for r in readrows(p/'references.csv')}
            for i in steps:
                u=updates.get(i,{'inputs':0,'rare':0,'unique_rare':0})
                records[s,i]=dict(rare=int(u['rare']),unique_rare=int(u['unique_rare']),entity_tokens=int(u['inputs']),
                                  prefix_tokens=int(u['inputs'])+ref[i])
        for measure in ('rare','unique_rare','entity_tokens','prefix_tokens'):
            amounts=np.array([[records[s,i][measure] for i in steps] for s in SEEDS])
            sampled=np.concatenate([amounts.mean(0)[None],amounts[seed_draws].mean(1)],axis=0)
            doses[a,measure]=sampled[np.arange(len(sampled)),first[a]]
    output=[]
    for measure in ('rare','unique_rare','entity_tokens','prefix_tokens'):
        x,y=(doses[a,measure] for a in ARMS)
        ratios=y[1:]/x[1:];cuts=np.sort(ratios)[[24,975]]
        output.append(dict(measure=measure,gate_step=steps[first['G5gate'][0]],random_step=steps[first['G6gate'][0]],
                           gate_cost=x[0],random_cost=y[0],random_over_gate=y[0]/x[0],low95=cuts[0],high95=cuts[1]))
    return output


def audit():
    final = []
    old = []
    counter = dict(scored=0, point_pairs=0, assignment_batches=0, fp32_top_changes=0, max_score_delta=0.)
    all_levels = {}
    valfile = RUN.parent / '1202_entity_routing/data/val.npz'
    with np.load(valfile) as p:
        families = p['family_id']
        frequencies = p['frequency']
    gold = {}
    for v in ('orig','key_edit'):
        with np.load(RUN/'data_micro'/f'val_full_{v}.npz') as p:
            gold[v] = p['answer_ids']
    assert np.all(gold['orig'] != gold['key_edit']) and np.sum(frequencies==1)==512
    for seed in SEEDS:
        old.extend(old_gates(seed))
        dirs = [ROOT/f'{arm}_{seed}' for arm in ARMS]
        metas = [read_json(p/'complete.json') for p in dirs]
        assert all(not c['fresh_blind_access'] for c in metas)
        assert all(digest(p/'model.pt') == c['weights_sha256'] for p,c in zip(dirs,metas))
        with np.load(dirs[0]/'training_routes.npz') as x,np.load(dirs[1]/'training_routes.npz') as y:
            assert np.array_equal(x['rows'],y['rows']) and x['rows'].shape==(2000,32)
            baseline = RUN/f'results/micro_pilot/G5gatebind_{seed}/gate_policy.npz'
            with np.load(baseline) as z: assert np.array_equal(x['rows'],z['row_ids'])
            donor, neg = x['route'], y['route']
            assert np.array_equal((x['prob']+x['bias'][:,None]).argmax(-1),donor)
            counts = np.array([(donor==i).sum(1) for i in range(4)]).T
            assert np.array_equal(counts, np.array([(neg==i).sum(1) for i in range(4)]).T)
        for t in range(0,2001,50):
            snapshot={}
            for tag in ('orig','key_edit'):
                view=[]
                for d in dirs:
                    with np.load(d/'validation'/f'{t:04}_{tag}.npz') as z:
                        ids=z['row_id']
                        assert len(np.unique(ids))==len(ids) and np.array_equal(z['answer_ids'],gold[tag][ids])
                        assert np.array_equal(z['family'],families[ids]) and np.array_equal(z['freq'],frequencies[ids])
                        assert np.array_equal(z['scores_four'].argmax(1),z['pred'])
                        assert np.array_equal(z['choices'][np.arange(len(ids)),z['gold']],z['answer_ids'])
                        counter['scored']+=len(ids)
                        counter['fp32_top_changes']+=int((z['pred']!=z['direct_pred']).sum())
                        counter['max_score_delta']=max(counter['max_score_delta'],float(z['direct_maxerr'].max()))
                        assert not z['route_prefix_mismatch'].any()
                        view.append(dict(ids=ids,correct=z['pred']==z['gold'],full_correct=z['vocab_pred']==z['answer_ids'],route=z['route']))
                assert np.array_equal(view[0]['ids'],view[1]['ids'])
                for lo in range(0,len(ids),96):
                    a,b=[np.bincount(view[i]['route'][lo:lo+96],minlength=4) for i in (0,1)]
                    assert np.array_equal(a,b)
                    counter['assignment_batches']+=1
                snapshot[tag]=view
            for ia,arm in enumerate(ARMS):
                a,b=snapshot['orig'][ia],snapshot['key_edit'][ia]
                assert np.array_equal(a['ids'],b['ids'])
                ids=a['ids']; fam=families[ids]; freq=frequencies[ids]; route=a['route']
                hi=np.array([distribution(route[(freq==16)&(fam==f)]) for f in range(4)])
                rare=np.array([distribution(route[(freq==1)&(fam==f)]) for f in range(4)])
                cross=hi@rare.T; same=np.diag(cross); distant=(cross.sum(axis=1)-same)/3
                by_fam = []
                for f in range(4):
                    mask=(fam==f)&(freq==1)
                    vals={'orig':a['correct'][mask].mean(),'dual':(a['correct'][mask]&b['correct'][mask]).mean(),
                          'full_vocab_dual':(a['full_correct'][mask]&b['full_correct'][mask]).mean(),
                          'rule_selectivity':same[f]-distant[f]}
                    by_fam.append(vals)
                bits=entropy(distribution(route))
                all_levels[seed,arm,t] = (bits,by_fam)
                counter['point_pairs']+=len(ids)
                if t==2000:
                    final.append(dict(arm=arm,seed=seed,original_entropy_bits=bits,
                        rare_dual=int((a['correct']&b['correct']&(freq==1)).sum()),rare_trials=int((freq==1).sum()),
                        full_vocab_rare_dual=int((a['full_correct']&b['full_correct']&(freq==1)).sum()),
                        rule_selectivity=np.mean(same-distant),training_single_leaf_batches=int((counts.max(1)==32).sum()),
                        count_epochs_above_1_5=sum(all_levels[seed,arm,q][0]>1.5 for q in range(0,2001,50)),
                        extra_training_reference_tokens=metas[ia]['extra_reference_tokens'],all_train_entity_tokens=metas[ia]['entity_tokens']))
    rng=np.random.default_rng(120304)
    sd=rng.integers(0,3,(1000,3)); fm=rng.integers(0,4,(1000,4))
    official=readrows(ROOT / 'paired_ci.csv')
    contrasts=[]; checks=0
    for r in official:
        if r['group']!='rare': continue
        t=int(r['step']); m=r['metric']
        dp=[np.array([[all_levels[s,a,t][1][f][m] for f in range(4)] for s in SEEDS]) for a in ARMS]
        v={'G5':dp[0],'G6':dp[1],'G5-G6':dp[0]-dp[1]}[r['arm']]
        band=np.quantile(v[sd[:,:,None],fm[:,None,:]].mean((1,2)),[.025,.975])
        assert np.allclose([v.mean(),*band],[float(r[k]) for k in ('mean','lo','hi')],atol=1e-11,rtol=0)
        checks+=1
        if t==2000: contrasts.append(dict(condition=r['arm'],metric=m,mean=v.mean(),low95=band[0],high95=band[1]))
    assert counter['fp32_top_changes']==0
    crossing=exposure_at_crossing(all_levels,sd,fm)
    write_rows(OUTPUT/'micro_gate_repair_efficiency_recount.csv',crossing)
    write_rows(OUTPUT/'micro_gate_repair_old_probability_recount.csv',old)
    write_rows(OUTPUT/'micro_gate_repair_endpoint_recount.csv', final)
    write_rows(OUTPUT/'micro_gate_repair_paired_recount.csv',contrasts)
    out=dict(subset='Historical validation; no new blind panel',models_verified=len(final),paired_rare_bootstrap_intervals=checks,
             rare075_exposure_metrics=len(crossing),crossing_draws=1000,
             training_batches_with_matching_leaf_counts=3*2000,old_bias_modes_verified=len(old)*2,**counter)
    write_json(OUTPUT/'micro_gate_repair_control_certificate.json',out)
    print(out,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args()
    if args.wait:
        while not (ROOT/'paired_ci.csv').is_file():time.sleep(20)
    audit()
