"""Read-only SS3 baseline acceptance.

The training driver seals each job separately. This rechecks every run against
its actual inputs and clock and verifies that the two jobs form a full paired
design. All failed warm starts remain in the score table. No model selection.
"""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch

from ss3_checks import one
from ss3_tasks import (
    BATCH, CELLS, END, GRID, HERE, KIND, ROOT, check_files, read, seal, sha, strict, verify,
)

BASE = ('flat0','flat','shared','residual','all_residual','nested','parallel_prob','serial_cap')
FORMAL = {'ss_r3':(.003,BASE),'ss_r3low':(.0015,('flat',))}
DEVELOPMENT = {'ss_p9':(.003,BASE),'ss_p9low':(.0015,('flat0','flat'))}


def design(data, spec, records, families, split, modes, lr):
    """Require the exact Cartesian product and one run per pair."""
    assert data['kind']==spec['kind']==KIND
    assert data['split']==spec['split']==split
    assert spec['data']==('ss_v3' if split=='confirmation' else 'ss_d3')
    assert data['families']==spec['families']==families
    assert spec['lr']==lr and tuple(spec['modes'])==modes
    assert tuple(spec['cells'])==tuple(CELLS)
    assert spec['readers']==[354432]*3 and spec['reader']==data['reader']
    expected = set(product(families,range(4),CELLS,modes))
    seen = set()
    for row in records:
        family,b,cell,mode = (row[k] for k in ('family','sibling','cell','mode'))
        w = 10*family+b
        assert row['w']==w and row['name']==f'w{w}_{cell}_{mode}'
        seen.add((family,b,cell,mode))
    assert expected==seen and len(seen)==len(records)


def replay(root, modes):
    qualified = read(root/'qualified.json')
    assert set(qualified)==set(modes)
    assert len({entry['first'] for entry in qualified.values()})==1
    for mode in modes:
        m = qualified[mode]
        assert m['budget']['total']==m['budget']['trainable']==74752
        assert m['budget']['activated_hidden']==128
        q = root/'check'/mode
        left,part,right = (read(q/p/'metrics.json') for p in ('full','first','second'))
        assert left['final']==right['final']==m['restored']
        assert left['start']==part['start']==m['first']
        assert [r['step'] for r in (left,part,right)]==[16,8,16]
        assert Path(read(q/'second/start.json')['restore'])==q/'first/final.pt'
    return qualified


def load_templates():
    root = ROOT/'ss_p9'
    reference = read(root/'config.json')
    qualified = read(root/'qualified.json')
    templates = {mode: read(root/'check'/mode/'full/config.json') for mode in BASE}
    assert set(qualified)==set(BASE)
    return reference,qualified,templates


def check_one(root,record,item,values,spec,templates,qualified):
    d = root/'train'/record['name']
    cell,mode = record['cell'],record['mode']
    cfg = read(d/'config.json')
    for key in ('w','family','sibling','cell','mode'):
        assert cfg[key]==record[key]
    assert cfg['data']==spec['data'] and cfg['parent']==spec['digest']
    assert cfg['reader']==item['lector']==82400+record['family']%3
    assert cfg['stream']==item['train'] and cfg['target']==item['targets'][cell]
    assert cfg['fingerprint']==spec['source']
    assert cfg['train']==dict(templates[mode]['train'],lr=spec['lr'])
    assert cfg['balance']==templates[mode]['balance']
    assert cfg['schedule']==spec['source']['ss_tasks.py']
    assert cfg['ss3_source']==spec['source']['ss3_train.py']
    assert cfg['ss3_protocol']==spec['source']['ss3_tasks.py']
    start = read(d/'start.json')
    assert start['restore'] is None and start['seed']==cfg['seed']
    assert start['budget']==qualified[mode]['budget']
    events = read(d/'events.json')
    assert events['last_step']==END and events['count']==30
    measured,obs = one(root,record,values)
    assert measured['start']==start['start'] and measured['params']==74752
    assert 0<measured['updates_seconds']<=measured['all_seconds']
    assert all(r['target_zero_modify_n']==item['audit']['held_modified']*32 for r in obs)
    assert len(obs)==len(GRID)*(4 if mode in ('parallel_prob','serial_cap') else 1)
    return dict(**measured,reader=cfg['reader'],balance=cfg['balance']),obs


def timing(runs):
    g = runs.groupby(['tag','mode'])
    stats = g.agg(n=('tokens','size'),tokens=('tokens','sum'),
                  seconds_train=('updates_seconds','sum'),seconds_branch=('all_seconds','sum'),
                  median_train=('updates_seconds','median'),median_branch=('all_seconds','median'),
                  max_allocated=('peak_allocated','max'),params=('params','first'),
                  linear_macs=('linear_macs','first'),warm_min=('warm','min'),
                  warm_passed=('warm_eligible','sum'))
    stats['answers_per_train_second'] = stats.tokens/stats.seconds_train
    stats['answers_per_branch_second'] = stats.tokens/stats.seconds_branch
    return stats


def main(name,development):
    # Never open or initialize a CUDA device during acceptance.
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    if development:
        split,source,families,plan = 'development','ss_d3',[36001,36002],DEVELOPMENT
    else:
        split,source,families,plan = 'confirmation','ss_v3',list(range(36101,36125)),FORMAL
    assert name.isidentifier()
    dest = ROOT/'analysis'/name
    dest.mkdir(parents=True)
    ids = ['um1217_'+k for k in dict.fromkeys(['inputs_'+source,'inputs_ss_reader','ss_p9',*plan])]
    strict(ids,dest/'access.json')
    data = verify('inputs/'+source)
    assert len(data['records'])==len(families)*4
    ref,qualified_dev,templates = load_templates()
    raw,counts,metadata = [],[],{}
    for tag,(lr,modes) in plan.items():
        root = ROOT/tag
        run = verify(tag)
        spec = read(root/'config.json')
        assert run['kind']==KIND and run['families']==families and run['split']==split
        assert spec['source']==ref['source']==run['checks']
        assert spec['digest']==sha(ROOT/'inputs'/source/'manifest.json')
        assert spec['prior']==sha(root/'prior.md')
        assert spec['torch']==ref['torch'] and spec['gpu']==ref['gpu']
        design(data,spec,run['records'],families,split,modes,lr)
        budgets = replay(root,modes)
        for k,v in budgets.items():
            assert v['budget']==qualified_dev[k]['budget']
        groups = defaultdict(list)
        for record in run['records']:
            groups[record['w']].append(record)
        for item in data['records']:
            w = item['w']
            with np.load(ROOT/'inputs'/source/f'w{w}.npz') as z:
                values = {k:z[k] for k in z.files}
            for record in groups[w]:
                assert run['files']['train/'+record['name']+'/final.pt']==record['sha']
                row,obs = check_one(root,record,item,values,spec,templates,budgets)
                raw.append(row)
                counts.extend(obs)
            if item['sibling']==3:
                print('verified',tag,item['family'],len(raw),flush=True)
        metadata[tag] = dict(manifest=sha(root/'manifest.json'),runs=len(run['records']),
                             config_to_manifest_seconds=(root/'manifest.json').stat().st_mtime
                                                        -(root/'config.json').stat().st_mtime)
    runs = pd.DataFrame(raw)
    assert len(runs)==sum(len(modes) for _,modes in plan.values())*len(data['records'])*len(CELLS)
    assert (runs.groupby('family').start.nunique()==1).all()
    assert (runs.assign(n=runs.cell.str[-1]).groupby(['tag','family','n','mode']).warm_hash.nunique()==1).all()
    assert (runs.groupby('family').reader.nunique()==1).all()
    df = pd.DataFrame(counts)
    totals = df.query('kind=="main" and stage=="x16"').groupby(['tag','mode','cell'])
    assert (totals.target_zero_n.sum()==len(data['records'])*512).all()
    expected = sum(rec['audit']['held_modified'] for rec in data['records'])*32
    if not development:
        assert expected==30816
    assert (totals.target_zero_modify_n.sum()==expected).all()
    assert not torch.cuda.is_initialized()
    runs.to_csv(dest/'runs.csv',index=False)
    df.to_csv(dest/'counts.csv',index=False)
    timing(runs).to_csv(dest/'timing.csv')
    for f in ('ss3_confirm_checks.py','ss3_checks.py','ss3_tasks.py','ss_tasks.py','sources.py'):
        shutil.copyfile(HERE/f,dest/f)
    seal(dest,dict(metadata=metadata,source=source,split=split,reader=spec['reader'],
                   scored_answers=len(runs)*END*BATCH,denominator_per_cell=expected,
                   throughput='aggregate effective answers divided by aggregate seconds. Frozen U53 input is cached.',
                   train='update blocks including warmup and CUDA graph capture, excluding evaluation',
                   branch='train plus evaluation, checkpoint and event checks; excludes job-level replay and sealing',
                   warm_start='old pretest below .95 flagged and retained in all tables'))
    check_files(dest,read(dest/'manifest.json')['files'])


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('name')
    cli.add_argument('--development',action='store_true')
    args = cli.parse_args()
    main(args.name,args.development)

