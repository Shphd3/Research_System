"""Reject candidate experts with no out-of-sample wins, using only training rows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import time

import numpy as np
from scipy.special import expit

from task import ROOT, dataset, write_json
from admit_data import PANELS, SEEDS
from stress_data import CODES, encode, BITS, N
from stress import observations, residual_groups, ridge, DIRECT, lookup
from study import setup


def sparse(x, y, ids):
    """For each output choose the shortest signed vote minimizing training errors."""
    ops = ridge(x, y, ids)
    for e, w in enumerate(ops[1:]):
        a = x[ids == e].reshape(-1, BITS)
        b = y[ids == e].reshape(-1, BITS)
        idx = np.argsort(-np.abs(w), axis=0, kind='stable')
        signs = np.where(w < 0, -1., 1.)
        ranked = np.take_along_axis(signs, idx, axis=0)
        trial = np.cumsum(a[:, idx] * ranked, axis=1)
        errors = ((trial > 0) != (b[:, None] > 0)).sum(0)
        width = errors.argmin(0)+1
        keep = np.argsort(idx, axis=0) < width
        ops[e+1] = signs * keep
    return ops


def compact(route):
    mask = route >= 0
    remap = np.full_like(route, -1)
    _, remap[mask] = np.unique(route[mask], return_inverse=True)
    return remap


def group_by_gradient(x, y, n, seed):
    """Spherical k-means of the gradient at zero residual, with privileged n."""
    active = (x != y).any((1,2))
    x, y = x[active], y[active]
    # d log p(y|2x + xW) / dW at W=0.
    a = np.einsum('ckd,ckb->cdb', x, y*expit(-2*y*x)).reshape(len(x), -1)
    def normalize(m):
        return m / np.maximum(1.e-12, np.linalg.norm(m, axis=1, keepdims=True))
    a = normalize(a)
    rng = np.random.default_rng(seed)
    best = -np.inf
    for _ in range(12):
        centers = a[rng.choice(len(a), n, replace=False)]
        for _ in range(20):
            route = (a @ centers.T).argmax(1)
            new = normalize(np.eye(n)[route].T @ a)
            if np.array_equal(new, centers):
                break
            centers = new
        score = (a @ centers.T).max(1).sum()
        if score > best:
            best = score
            chosen = route
    ids = np.full(N, -1)
    ids[active] = chosen
    return compact(ids)


def admit(train, min_wins=4):
    """Use records 1–3 for discovery. Record 4 tests every proposed function."""
    public, x, y, _ = observations(train, 3)
    has_evidence = (x != y).any(2).sum(1) >= 2
    ids = residual_groups(x, np.where(has_evidence[:, None, None], y, x))
    opts = sparse(x, y, ids)
    xx, yy = CODES[public[train['j']]], CODES[train['y']]
    needs = (xx != yy).any(2)
    predicted = encode(np.einsum('ckd,edo->ceko', xx, opts[1:]))
    hit = predicted == train['y'][:, None]
    accepted = []
    evidence = []
    for e in range(len(opts)-1):
        in_group = ids == e
        baseline = ~needs[in_group, 3]
        wins = int((hit[in_group, e, 3] & ~baseline).sum())
        changed = int((~baseline).sum())
        losses = int((~hit[in_group, e, 3] & baseline).sum())
        evidence.append([int(in_group.sum()), wins, changed, losses])
        if wins >= min_wins and wins > losses and wins >= .60 * changed:
            accepted.append(e)
    def assign(pool):
        if len(pool) == 0:
            return np.full(N, -1)
        # A shared default never counts as evidence for an expert.
        score = (hit[:, pool, :] & needs[:, None]).sum(2)
        return compact(np.where(score.max(1) >= 2, score.argmax(1), -1))
    route = assign(accepted)
    unfiltered = assign(np.arange(len(opts)-1))
    return dict(public=public, x=xx, y=yy, ids=ids, evidence=evidence, accepted=accepted,
                route=route, raw=unfiltered, ops=sparse(xx, yy, route), raw_ops=sparse(xx, yy, unfiltered))


def measure(ops, route, public, test):
    j = test['j']
    truth = test['y']
    needs = test['base'][j] != truth
    ordinary = test['g'] == 0
    pred = encode(lookup(ops, route, public, j))
    hit = pred == truth
    # No duplicates from several addresses using one true operator in exhaustive diagnostics.
    exhaustive, used = 0, []
    for g in range(1, len(test['table'])):
        best = np.bincount(route[test['g'] == g]+1).argmax()
        used.append(int(best))
        exhaustive += int((encode(CODES @ ops[best]) == test['table'][g]).sum())
    return dict(tail=float(hit[needs].mean()), normal=float(hit[ordinary].mean()),
                common=float(hit[~needs].mean()), all=float(hit.mean()), experts=len(ops)-1,
                ordinary_trigger=float((route[ordinary]>=0).mean()),
                rare_trigger=float((route[~ordinary]>=0).mean()), n_changed=int(needs.sum()),
                kept_rules=len(set(used)-{0}), exhaustive=exhaustive, total=256*len(used))


def run_unit(spec):
    stage, seed, panel = spec
    path = ROOT / stage / f'{seed}_{panel}'
    path.mkdir()
    train = dataset(seed, panel, 'train','admit_inputs')
    result = admit(train)
    # Two stronger controls see all four labels from the outset.
    public4, xx, yy, _ = observations(train, 4)
    ids4 = residual_groups(xx, yy)
    grad = group_by_gradient(xx, yy, PANELS[panel][1], seed)
    repeated = (xx != yy).any(2).sum(1) >= 2
    clean = np.where(repeated[:, None, None], yy, xx)
    grad2 = group_by_gradient(xx, clean, PANELS[panel][1], seed)
    direct2 = residual_groups(xx, clean)
    predictions = dict(accepted=(result['ops'], result['route'], result['public']),
                       raw=(result['raw_ops'], result['raw'], result['public']),
                       ridge=(ridge(xx, yy, ids4), ids4, public4),
                       full_sparse=(sparse(xx, yy, ids4), ids4, public4),
                       repeat_sparse=(sparse(xx, yy, direct2), direct2, public4),
                       repeat_gradient=(sparse(xx, yy, grad2), grad2, public4),
                       gradient=(sparse(xx, yy, grad), grad, public4))
    save = {name + '_' + field: arr for name, parts in predictions.items()
            for field, arr in zip(('ops','route','public'), parts)}
    np.savez(path/'operators.npz', **save)
    if stage.startswith('smoke'):
        with np.load(path/'operators.npz') as data:
            for key in save:
                assert np.array_equal(data[key], save[key])
        assert np.array_equal(admit(train)['route'], result['route'])
        return dict(roundtrip=True)
    test = dataset(seed, panel, 'test','admit_inputs')
    assert not np.intersect1d(test['hold'], train['j'][test['g']>0]).size
    metrics = {label: measure(*parts, test) for label, parts in predictions.items()}
    row = dict(seed=seed, case=panel, k=4, candidates=len(result['evidence']), evidence=result['evidence'],
               accepted=result['accepted'], results=metrics,
               public_ok=float((result['public']==test['base']).mean()))
    write_json(path/'metrics.json', row)
    return row


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=('smoke','dev','confirm'))
    p.add_argument('stage')
    args = p.parse_args()
    smoke = args.phase == 'smoke'
    assert smoke == args.stage.startswith('smoke')
    keys = [(args.stage,321601,case) for case in ('four','unstable')] if smoke else [
        (args.stage,seed,case) for seed in SEEDS[args.phase] for case in PANELS]
    out, meta = setup(args.stage, keys, 'admit_inputs')
    with ProcessPoolExecutor(max_workers=min(4,len(keys))) as pool:
        rows = []
        for row in pool.map(run_unit, keys):
            rows.append(row)
            if smoke:
                print(row)
            else:
                print(row['seed'],row['case'],row['candidates'],len(row['accepted']),
                      ' '.join(f"{a}={100*m['tail']:.1f}" for a,m in row['results'].items()),
                      'normal', row['results']['accepted']['normal'],flush=True)
    write_json(out/'results.json', rows)
    meta.update(completed=True, elapsed=time.time()-meta['start'], checkpoints=len(keys))
    write_json(out/'run.json', meta)
    print('elapsed',meta['elapsed'])
