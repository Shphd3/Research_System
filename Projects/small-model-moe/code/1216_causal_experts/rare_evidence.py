"""Paired rare two-query claims on eight worlds, with frozen stream and exposure checks."""
from pathlib import Path
import csv
import hashlib
import json
import shutil
import sys

import numpy as np

from util import ROOT, HERE, sha, seal, save
from real_results import verify, dump

WORLDS = tuple(range(81, 89))
BASE = dict(s60='corpus_rare32w', s61='corpus_thin64w', s63='corpus_rare32w', s65='corpus_rare32w')
ALIGNED = ('trunk_sha256', 'expert_sha256', 'router_start_sha256')
ALL_HASH = (*ALIGNED, 'head_sha256', 'widened_trunk_sha256')
METRICS = ('regular', 'odd', 'badge', 'flag', 'dev512')


def corpus_proof(w):
    a, b = (ROOT / f'{BASE[k]}{w}' for k in ['s60', 's61'])
    m, n = verify(a), verify(b)
    assert n['basis'] == sha(a/'manifest.json')
    for folder, spec, size in [(a,m,32),(b,n,64)]:
        assert spec['exception_reciprocal'] == size
        assert spec['world'] == w and spec['train'] == 65536
        assert spec['vocab'] == 102 and spec['span'] == 35
    for f in ('truth.json','vocab.json','dev.npy','dev_meta.npy','eval.npy','eval_meta.npy'):
        assert sha(a/f) == sha(b/f), (w, f)
    x, y = (np.load(d/'train.npy') for d in (a,b))
    u, v = (np.load(d/'train_meta.npy') for d in (a,b))
    assert x.shape == y.shape == (65536, 36)
    assert x.dtype == y.dtype and u.dtype == v.dtype
    changed = np.any(x != y, axis=1)
    assert np.array_equal(changed, np.load(b/'changed.npy'))
    assert np.array_equal(changed, (u[:,0] > 0) & (v[:,0] == 0))
    assert np.array_equal(changed, np.any(u != v, axis=1))
    assert x[~changed].tobytes() == y[~changed].tobytes()
    assert np.array_equal(x[:,31],y[:,31])
    assert np.bincount(u[:,0]).tolist() == [63488,1024,1024]
    assert np.bincount(u[changed,0]).tolist() == [0,512,512]
    assert np.bincount(v[:,0]).tolist() == [64512,512,512]
    order = np.random.default_rng(w+702000).permutation(65536)
    streams = [hashlib.sha256(z[order].tobytes()).hexdigest() for z in (x,y)]
    return dict(world=w,changed=int(changed.sum()),eval_sha256=sha(a/'eval.npy'),
                large=streams[0],small=streams[1],order=hashlib.sha256(order.tobytes()).hexdigest())


def get(tag, proof):
    data = ROOT / (tag+'_paired')
    meta = verify(data)
    assert meta['parent'] == sha(ROOT/(tag+'_summary')/'manifest.json')
    assert meta['worlds'] == list(WORLDS) and meta['n_boot'] == 8**8
    arms = sum(json.load(open(HERE/'recipes'/(tag+'.json')))['queues'],[])
    assert len(set(arms)) == len(arms)
    with (data/'worlds.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert {row['arm'] for row in rows} == set(arms)
    by_arm = [[r for r in rows if r['arm']==a] for a in arms]
    init = {}
    for k, group in enumerate(by_arm):
        assert sorted(int(r['world']) for r in group) == list(WORLDS)
        for row in group:
            w, seed = int(row['world']), int(row['seed'])
            base = ROOT/f'{tag}_w{w}'
            if k == 0:
                assert sha(base/(tag+'.json')) == sha(HERE/'recipes'/(tag+'.json'))
            loc = base / ('s'+str(seed)+'_'+arms[k])
            cfg, result = (json.load(open(loc/(s+'.json'))) for s in ('config','metrics'))
            assert cfg['dataset_sha256'] == sha(ROOT/(BASE[tag]+str(w))/'manifest.json')
            assert cfg['data_seed'] == w+702000 and result['seed'] == seed == w+2000
            assert not cfg['smoke'] and cfg['epochs'] == 1 and cfg['batch'] == 64
            assert result['budget'] == 2293760 and result['updates'] == 1024
            assert result['stream_sha256'] == proof[w]['small' if tag == 's61' else 'large']
            assert result['tensorboard']['last_token'] == 2293760
            assert abs(float(row['dev512']) - sum(next(r for r in result['history']
                     if r['step']==512)[k]['pair'] for k in ('forward','reverse'))/2) < 1.e-10
            init[k,w] = {h: result[h] for h in ALL_HASH if h in result}
    return arms, by_arm, init


def run(test):
    from rare_comparisons import coverage, compare
    if test not in BASE:
        raise ValueError(test)
    proof = {w:corpus_proof(w) for w in WORLDS}
    tags = list(dict.fromkeys(['s60', test]))
    data = {k:get(k,proof) for k in tags}
    for w in WORLDS:
        for h in ALIGNED:
            # Only homologous router/expert shapes are aligned. Count precisely the common keys.
            assert len({p[h] for _,_,r in data.values() for (i,z),p in r.items()
                        if z == w}) == 1, (w,h)
    cover, pairs, refs = [], [], []
    for tag, (arms, table, keys) in data.items():
        for i, group in enumerate(table):
            values = dict(stage=tag, id=i, arm=arms[i])
            for metric in (*METRICS,'same_total','read','write','off','rotate','uniform','nll','seconds'):
                z = [float(r[metric]) for r in group if r.get(metric)]
                if z:
                    assert len(z) == 8
                    values[metric] = float(np.mean(z))
            if 'same_total' in values:
                passed = coverage(group)
                assert passed['worlds'] == sorted(int(x['world']) for x in group if int(float(x['pass_all'])))
                values.update(passed)
            else:
                assert '_wider' in arms[i]
            cover.append(values)
        with (ROOT/(tag+'_paired')/'paired.csv').open() as f:
            existing = list(csv.DictReader(f))
        for row in existing:
            i,j = map(arms.index, (row['left'],row['right']))
            delta = compare(table[i],table[j])
            for k in METRICS:
                assert delta[k+'_pos'] == int(row[k+'_left_better'])
                assert delta[k+'_tie'] == int(row[k+'_tie'])
                for end in ('','_low','_high'):
                    assert abs(delta[k+end] - float(row[k+end])) <= 1.e-11, (tag,i,j,k,end)
        assert len(existing) == len(arms)*(len(arms)-1)//2

    def pair(label, a, i, b, j):
        left, right = data[a][1][i], data[b][1][j]
        res = compare(left, right)
        pairs.append(dict(comparison=label, left=a, i=i, right=b, j=j, **res))
        return res['pass_gain']

    if test in ('s60','s61'):
        controls = [1,2]+([11,12,13,14,15,16] if test == 's60' else [9,10,11])
        extra = [3,4,5,6,7,8]
        for name, group in [('control',controls), ('writing',extra)]:
            verdicts = [pair(name,test,0,test,j) for j in group]
            refs.append(dict(test=test, i=0, group=name, gained=sum(verdicts), comparisons=len(group)))
        if test == 's61':
            for i,arm in enumerate(data['s61'][0]):
                j = data['s60'][0].index(arm)
                for w in WORLDS:
                    assert data['s61'][2][i,w] == data['s60'][2][j,w]
                pair('half_minus_full','s61',i,'s60',j)
    elif test=='s65':
        for name, group, tag in [
            ('alignment',[1,2,3,4,5,7],test),
            ('learned',[6],test),('sparse',[8],test),('previous',[14,15,16],test),
            ('replicate',[0],'s60'),('control',[1,2,11,12,13,14,15,16],'s60')]:
            verdicts = [pair(name,test,0,tag,j) for j in group]
            refs.append(dict(test=test, i=0, group=name, gained=sum(verdicts), comparisons=len(group)))
    else:
        for i in [0,9]:
            for name, group, tag in [
                ('components',[i+j for j in [1,2,4,5,6,7,8]],'s63'),
                ('raw',[i+3],'s63'), ('control',[1,2,11,12,13,14,15,16],'s60'),
                ('replicate',[0],'s60')]:
                verdicts = [pair(name,test,i,tag,j) for j in group]
                refs.append(dict(test=test, i=i, group=name, gained=sum(verdicts), comparisons=len(group)))
    dest = ROOT/(test+'_adjudication')
    dest.mkdir()
    for file in ('rare_evidence.py','rare_comparisons.py'):
        shutil.copy(HERE/file,dest)
    save(dest/'data.json',proof)
    dump(dest/'summary.csv',cover)
    dump(dest/'comparisons.csv',pairs)
    dump(dest/'verdicts.csv',refs)
    seal(dest,dict(test=test,worlds=list(WORLDS),sources={tag:sha(ROOT/(tag+'_paired')/'manifest.json') for tag in tags},
                   comparisons='paired world by world, exact 8**8 occupancy bootstrap, unadjusted'))
    print(test,refs,flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'input':
        for w in WORLDS:
            print(w,corpus_proof(w)['changed'],flush=True)
    else:
        run(sys.argv[1])

