"""Verify every fixed final adapter amplitude and its family/domain intervals on the original panel."""
from collections import defaultdict
import argparse
import csv
import time
import numpy as np
from data_control_sources import RUN,OUTPUT,read_json,write_rows,write_json
from data_generate import digest
from data_panel import load_panel
from data_run_controls import QWEN,SEEDS

ROOT=RUN/'results'
BASE=ROOT/'qwen'
DATA=RUN/'data_qwen_single'
STRENGTH=(0.,.25,.5,.75,1.)


def read_table(p):
    with p.open() as f:return list(csv.DictReader(f))


def run():
    compare={};pts=[]
    panel={v:load_panel('test',v,root=DATA) for v in ('orig','key_edit','matched_ctrl_orig','matched_ctrl_edit')}
    for seed in SEEDS:
        full=BASE/f'confirm_{seed}/step_600';extra=BASE/f'retention_frontier/seed_{seed}'
        receipt=read_json(extra/'complete.json');assert receipt['checkpoint']==digest(BASE/f'fit_{seed}/step_600/adapters.pt')
        with np.load(full/'wiki_test.npz') as w0,np.load(extra/'wiki.npz') as w1:
            gold=w0['frozen_native'].astype(float);domain=w0['domain'];assert gold.shape==(72,192) and np.array_equal(np.bincount(domain),[8]*9)
            for alpha in STRENGTH:
                raw=alpha in (0,1);chosen=full if raw else extra;dat=w0 if raw else w1
                scored={}
                for v,x in panel.items():
                    file=chosen/(('test_d0_' if raw else '')+v+'.npz')
                    with np.load(file) as z:
                        assert all(np.array_equal(x[k],z[k]) for k in ('row_id','frequency','family_id','answer_ids'))
                        for a in QWEN[1:]:
                            select='course' if alpha==0 else a if alpha==1 else a+'__a'+f'{round(100*alpha):03}'
                            point=z[select+'__pred4' if raw else select]
                            scored[v,a]=(point==x['answer_ids'])
                for a in QWEN[1:]:
                    select='course' if alpha==0 else a if alpha==1 else a+'__a'+f'{round(100*alpha):03}'
                    delta=dat[select].astype(float)-gold
                    assert np.isfinite(delta).all()
                    for d in range(9):compare[seed,a,alpha,'wiki',d]=delta[domain==d].mean()
                    for typ,left,right in [('key','orig','key_edit'),('strict_irrel','matched_ctrl_orig','matched_ctrl_edit')]:
                        both=scored[left,a]&scored[right,a]
                        for f in range(4):
                            ix=(panel[left]['family_id']==f)&(panel[left]['frequency']==1);assert ix.sum()==256
                            compare[seed,a,alpha,typ,f]=both[ix].sum()/256
                        if typ=='key':pts.append(dict(seed=seed,arm=a,amplitude=alpha,rare_correct=int(both[panel[left]['frequency']==1].sum()),
                                n=1024,mean_wiki_delta=float(delta.mean()),heldout_budget=delta.mean()<=.05))
    native=read_table(ROOT/'retention_frontier_raw.csv');assert len(native)==len(compare)
    for r in native:
        key=int(r['seed']),r['arm'],float(r['alpha']),r['metric'],int(r['group'])
        assert np.isclose(compare[key],float(r['value']),atol=1e-12)
    reference=read_table(ROOT/'retention_frontier_ci.csv')
    rng=np.random.default_rng(120304);ss=rng.integers(0,3,(1000,3));ff=rng.integers(0,4,(1000,4));dd=rng.integers(0,9,(1000,9))
    cnt=lambda t,n:np.stack([(t==j).sum(1) for j in range(n)],1)
    seeds=cnt(ss,3)/3;fam=cnt(ff,4)/4;domain=cnt(dd,9)/9
    for row in reference:
        a,alpha,m=row['arm'],float(row['alpha']),row['metric'];ng=9 if m=='wiki' else 4
        y=np.array([[compare[s,a,alpha,m,f] for f in range(ng)] for s in SEEDS]);bw=domain if m=='wiki' else fam
        samples=np.einsum('sj,bj,bs->b',y,bw,seeds);limits=np.quantile(samples,[.025,.975])
        assert np.allclose([y.mean(),*limits],[float(row[k]) for k in ('value','lo95','hi95')],atol=1e-10)
    write_rows(OUTPUT/'retention_frontier_per_seed_recount.csv',pts)
    result=dict(formal_qwen_checkpoint=600,all_registered_amplitudes=STRENGTH,independent_family_domain_points=len(native),
        interval_replays=len(reference),paired_draws=1000,all_arms_all_levels_all_seeds=len(pts),
        raw_data=digest(BASE/'selection.json'),source_summary=digest(ROOT/'retention_frontier_ci.csv'),
        use='descriptive tradeoff after all formal results; zero new training steps, no held-out operating point was chosen')
    write_json(OUTPUT/'retention_frontier_control_certificate.json',result);print(result,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--wait',action='store_true');args=ap.parse_args()
    ref=ROOT/'retention_frontier_ci.csv'
    if args.wait:
        while not ref.is_file():time.sleep(45)
    if not ref.is_file():raise SystemExit(3)
    run()
