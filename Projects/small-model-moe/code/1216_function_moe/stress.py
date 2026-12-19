"""Test composition of unseen codes, then induction at never-trained addresses."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import time

import numpy as np
from scipy.special import expit, log_expit
import torch

from task import ROOT, dataset, sha, write_json
from stress_data import N, ITEMS, BITS, CODES, TASKS, STRESS_SEEDS, encode
from study import STEPS, ARMS, LR, shuffled, fit, setup
from residual_bank import ResidualMoE, residual_groups

DIRECT = np.eye(BITS) * np.log(999.)


def observations(train, k):
    j, y = train['j'][:, :k], train['y'][:, :k]
    counts = np.zeros((ITEMS, ITEMS), int)
    np.add.at(counts, (j.ravel(), y.ravel()), 1)
    public = counts.argmax(1)
    x, targets = CODES[public[j]], CODES[y]
    active = (x != targets).any((1, 2))
    address = np.repeat(np.arange(N), k)
    keep = active[address]
    # All arms pay the same full-batch loss for bypassed examples.
    batch = (torch.tensor(address), torch.tensor(x.reshape(-1, BITS), dtype=torch.float32),
             torch.tensor(y.ravel()), torch.tensor(targets.reshape(-1, BITS), dtype=torch.float32),
             torch.tensor(keep))
    return public, x, targets, batch


def initialize(arm, ids, seed):
    torch.manual_seed(seed)
    m = ResidualMoE(N, BITS, max(1, int(ids.max())+1), 'soft' if arm == 'soft' else 'top2')
    if arm in ('group', 'shuffle'):
        labels = ids if arm == 'group' else shuffled(ids, seed + 500)
        sel = np.flatnonzero(labels >= 0)
        with torch.no_grad():
            m.router[sel, labels[sel]] += 4.
    return m, torch.optim.Adam(m.parameters(), lr=LR)


def update(m, opt, batch):
    c, x, labels, y, keep = batch
    opt.zero_grad(set_to_none=True)
    ll = m.log_prob(c[keep], x[keep], y[keep])
    public_ll = (len(c) - len(ll)) * BITS * np.log(.999)
    loss = -(ll.sum() + public_ll) / labels.numel()
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    return float(loss.detach())


def ridge(x, y, ids):
    """Bayesian posterior mean for each group's residual, no assumption of a permutation."""
    weights = [DIRECT]
    for group in range(int(ids.max()) + 1):
        a = x[ids == group].reshape(-1, BITS)
        b = y[ids == group].reshape(-1, BITS)
        w = np.linalg.solve(a.T @ a + np.eye(BITS) * (.2/.35), a.T @ (b - a))
        weights.append(np.eye(BITS) + w)
    return np.stack(weights)


def lookup(ops, route, public, j):
    return np.einsum('ckd,cdo->cko', CODES[public[j]], ops[route+1])


def scores(logits, test):
    y = test['y']
    g = test['g']
    true = test['base'][test['j']]
    change = true != y
    labels = CODES[y]
    pred = encode(logits)
    hit = pred == y
    nll = -log_expit(labels * logits).sum(-1)
    result = dict(tail=float(hit[change].mean()), common=float(hit[~change].mean()),
                  all=float(hit.mean()), normal=float(hit[g == 0].mean()),
                  tail_nll=float(nll[change].mean()), normal_nll=float(nll[g == 0].mean()),
                  nll=float(nll.mean()), tail_bit=float(((logits[change] > 0) == (labels[change] > 0)).mean()))
    retain = ~change & (g[:, None] > 0)
    if retain.any():
        result['retained'] = float(hit[retain].mean())
    return result


def induction(ops, public, support, k):
    """One route per address. Only its k past examples may be consulted."""
    x = CODES[public[support['j'][:, :k]]]
    y = CODES[support['y'][:, :k]]
    logits = np.einsum('ckd,edo->ceko', x, ops[1:])
    ll = log_expit(y[:, None] * logits).sum((2, 3))
    return np.where((x != y).any((1, 2)), ll.argmax(1), -1)


def interventions(ops, route, public, test, seed):
    g = test['g']
    true = test['base'][test['j']]
    change = true != test['y']
    row, col = np.where(change)
    vals = CODES[public[test['j'][row, col]]]
    pred = encode(np.einsum('nd,edo->eno', vals, ops))
    hit = pred == test['y'][row, col]
    matrix = np.stack([hit[:, g[row] == i].mean(1) for i in range(1, 5)])
    winners = matrix[:, 1:].argmax(1)
    # Attribution at bit level, stratified by actual need to change that bit.
    pred_code = CODES[encode(lookup(ops, route, public, test['j']))]
    flip = CODES[true] != CODES[test['y']]
    correct_bit = pred_code == CODES[test['y']]
    return dict(n_changed=int(change.sum()), n_stable=int((~change).sum()), matrix=matrix.tolist(),
                winners=(winners+1).tolist(), distinct=len(set(winners)) == 4,
                ceiling=float(hit.any(0).mean()), chosen_winner=float((route[row] == winners[g[row]-1]).mean()),
                flip_ok=float(correct_bit[flip].mean()), unchanged_ok=float(correct_bit[~flip].mean()),
                active=int((route >= 0).sum()), shared_agreement=float((public == test['base']).mean()),
                rule_count=int(len(ops)-1), nz=int(len(set(route[route >= 0]))))


def evaluate(test, support, query, public, x, y, ids, models, seed, path, extra=None):
    active = ids >= 0
    assert not np.intersect1d(support['j'], test['hold']).size
    group = test['g']
    out, fresh = {}, {}
    def assess(name, ops, route, new=False):
        out[name] = scores(lookup(ops, route, public, test['j']), test)
        if new:
            for k in (1, 2, 4):
                choice = induction(ops, public, support, k)
                fresh[f'{name}_{k}'] = scores(lookup(ops, choice, public, query['j']), query)
    empty = np.full(N, -1)
    pool = np.where(active, 0, -1)
    local = np.where(active, active.cumsum() - 1, -1)
    assess('public', DIRECT[None], empty)
    for name, assignment in [('pool', pool), ('local', local), ('ridge', ids), ('true_ridge', group - 1)]:
        params = ridge(x, y, assignment)
        assess(name, params, assignment, name == 'ridge')
    for arm, m in models.items():
        ops = np.concatenate((DIRECT[None], m.delta.detach().numpy() + np.eye(BITS)*2.))
        route = np.where(active, m.router.detach().numpy().argmax(-1), -1)
        assess(arm, ops, route, True)
        if arm == 'group':
            perm = shuffled(route, seed + 1000)
            assess('switch', ops, perm)
            diagnostics = interventions(ops, route, public, test, seed)
            diagnostics['changed_gate'] = int((route != ids).sum())
            # Exact table of observed input/output pairs cannot cover any of these special queries.
            observed = np.unique(encode(x[active]))
            held = np.unique(public[test['j'][group > 0]])
            diagnostics['seen_special_codes'] = int(len(np.intersect1d(observed, held)))
            new_choice = induction(ops, public, support, 2)
            np.savez(path / 'predictions.npz', public=public, ids=ids, ops=ops, route=route, perm=perm,
                     fresh=new_choice, prediction=encode(lookup(ops, route, public, test['j'])),
                     query_prediction=encode(lookup(ops, new_choice, public, query['j'])))
    if extra:
        for label, ops, routes in extra:
            assess(label, ops, routes, True)
    return dict(results=out, fresh=fresh, diagnostics=diagnostics)


def unit(spec):
    stage, seed, case, k = spec
    smoke = stage.startswith('smoke')
    torch.set_num_threads(1)
    path = ROOT / stage / f'{seed}_{case}_{k}'
    path.mkdir()
    def read(part):
        return dataset(seed, case, part, 'stress_inputs')
    parent = sha(ROOT / 'stress_inputs' / f'{seed}_{case}_train.npz')
    public, x, y, batch = observations(read('train'), k)
    started = time.perf_counter()
    ids = residual_groups(x, y)
    elapsed = time.perf_counter() - started
    models, training = {}, {}
    for arm in ARMS:
        models[arm], training[arm] = fit(path / arm, arm, ids, public, batch, seed+k, 6 if smoke else STEPS,
                                         parent, smoke, initialize=initialize, step=update, vocab=ITEMS)
    row = dict(seed=seed, k=k, case=case, train=training, partition_seconds=elapsed)
    if not smoke:
        row.update(evaluate(read('test'), read('support'), read('query'), public, x, y, ids, models, seed, path))
    write_json(path / 'metrics.json', row)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['smoke', 'dev', 'confirm'])
    p.add_argument('stage')
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    smoke = args.phase == 'smoke'
    assert smoke == args.stage.startswith('smoke')
    specs = [(args.stage, 221601, 'rewire', 4)] if smoke else [
        (args.stage, seed, case, k) for seed in STRESS_SEEDS[args.phase] for case in TASKS for k in TASKS[case]]
    out, meta = setup(args.stage, specs, 'stress_inputs')
    with ProcessPoolExecutor(max_workers=min(args.workers, len(specs))) as pool:
        rows = []
        for row in pool.map(unit, specs):
            rows.append(row)
            if smoke:
                print('Exact resume', [v['resume_exact'] for v in row['train'].values()])
            else:
                print(row['seed'], row['case'], row['k'], row['diagnostics']['rule_count'],
                      ' '.join(f"{a}={100*m['tail']:.1f}" for a, m in row['results'].items()),
                      'new2', round(100 * row['fresh']['group_2']['tail'], 1), flush=True)
    write_json(out / 'results.json', rows)
    meta.update(completed=True, elapsed=time.time()-meta['start'],
                checkpoints=len(specs)*len(ARMS)*(2 if smoke else 1))
    write_json(out / 'run.json', meta)
    print('elapsed', meta['elapsed'])


if __name__ == '__main__':
    main()
