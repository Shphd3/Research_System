"""Train-only cross-validation of a bank of signed-vote experts."""
import time
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from task import ROOT, dataset, write_json
from stress_data import CODES, N, encode
from rotate_data import SEEDS, PANELS
from stress import observations, residual_groups, DIRECT, lookup
from admission import sparse, admit, measure, setup


def choose(ops, x, y, improved=True):
    """No query labels. Resolve ties by number of demonstrated corrections, then index."""
    if len(ops) == 1:
        return np.full(N, -1)
    hit = encode(np.einsum('ckd,edo->ceko', x, ops[1:])) == encode(y)[:, None]
    change = (x != y).any(2)
    wins = (hit & change[:, None]).sum(2)
    if not improved:
        return np.where(wins.max(1) >= 2, wins.argmax(1), -1)
    total = hit.sum(2)
    eligible = (total > (~change).sum(1, keepdims=True)) & ((wins >= 2) | (total == 4))
    score = np.where(eligible, total * 5 + wins, 0)
    return np.where(score.max(1) > 0, score.argmax(1), -1)


def rotate(train):
    history = []
    relaxed = []
    for i in (3, 0, 1, 2):
        order = [j for j in range(4) if j != i] + [i]
        fold = admit({k: v[:, order] for k,v in train.items()})
        if i == 3:
            first = fold
        history.append(np.unique(fold['ops'][1:], axis=0))
        second = admit({k: v[:, order] for k,v in train.items()}, min_wins=2)
        relaxed.append(np.unique(second['ops'][1:], axis=0))
    pool, repeats = np.unique(np.concatenate(history), axis=0, return_counts=True)
    ops = np.concatenate([DIRECT[None], pool[repeats >= 2]])
    candidates, votes = np.unique(np.concatenate(relaxed), axis=0, return_counts=True)
    low = np.concatenate([DIRECT[None], candidates[votes >= 2]])
    public, x, y, _ = observations(train,4)
    predictions = dict(single=(first['ops'],first['route'],first['public']),
                       gate=(first['ops'],choose(first['ops'],x,y),public),
                       accept=(ops,choose(ops,x,y,False),public),
                       both=(ops,choose(ops,x,y),public),
                       relaxed=(low,choose(low,x,y),public))
    for tag, minimum in [('full',1),('repeat',2)]:
        active = (x != y).any(2).sum(1) >= minimum
        ids = residual_groups(x, np.where(active[:,None,None], y, x))
        predictions[tag] = (sparse(x,y,ids),ids,public)
    return predictions, repeats.tolist()


def run_case(spec):
    stage, seed, case = spec
    out = ROOT / stage / f'{seed}_{case}'
    out.mkdir()
    train = dataset(seed, case,'train','rotate_inputs')
    preds, rep = rotate(train)
    save = {name + '_' + label: arr for name, parts in preds.items()
            for label, arr in zip(('ops','route','public'), parts)}
    np.savez(out/'operators.npz', **save)
    if stage.startswith('smoke'):
        with np.load(out/'operators.npz') as data:
            assert all(np.array_equal(data[name], val) for name,val in save.items())
        assert all((arr[1] >= -1).all() and (arr[1] < len(arr[0])-1).all() for arr in preds.values())
        assert np.array_equal(rotate(train)[0]['both'][1], preds['both'][1])
        return dict(roundtrip=True)
    test = dataset(seed, case,'test','rotate_inputs')
    assert not np.intersect1d(test['hold'], train['j'][test['g']>0]).size
    results = {}
    for name, (ops, route, public) in preds.items():
        r = measure(ops, route, public, test)
        right = encode(lookup(ops, route, public, test['j'])) == test['y']
        changed = test['base'][test['j']] != test['y']
        r['by_group'] = [float(right[(test['g'][:,None]==g) & changed].mean()) for g in range(1,5)]
        r['used'] = int(np.unique(route[route>=0]).size)
        results[name] = r
    row = dict(seed=seed, case=case, k=4, repeats=rep, results=results)
    write_json(out/'metrics.json',row)
    return row


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=('smoke','dev','confirm'))
    p.add_argument('stage')
    args = p.parse_args()
    smoke = args.phase == 'smoke'
    assert smoke == args.stage.startswith('smoke')
    keys = [(args.stage,421601,case) for case in ('four','unstable')] if smoke else [
        (args.stage,seed,case) for seed in SEEDS[args.phase] for case in PANELS]
    out, meta = setup(args.stage, keys, 'rotate_inputs')
    with ProcessPoolExecutor(max_workers=min(4,len(keys))) as pool:
        rows = []
        for row in pool.map(run_case,keys):
            rows.append(row)
            if smoke:
                print(row)
            else:
                m = row['results']['both']
                print(row['seed'],row['case'],m['experts'],round(m['normal'],6),
                      ' '.join(f"{a}={100*mm['tail']:.1f}" for a,mm in row['results'].items()),flush=True)
    write_json(out/'results.json', rows)
    meta.update(completed=True, elapsed=time.time()-meta['start'], checkpoints=len(keys))
    write_json(out/'run.json', meta)
    print('elapsed',meta['elapsed'])
