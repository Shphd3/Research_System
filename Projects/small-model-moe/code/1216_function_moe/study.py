"""Fit a shared predictor and context-routed correction functions on CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time
import shutil
import platform
from pathlib import Path

import numpy as np
import scipy
import torch

from task import ROOT, HERE, D, C, SEEDS, CASES, dataset, sha, write_json
from function_bank import OperatorMoE, partition, bank

sys.path.insert(0, str(HERE.parent / '1215_attention_update_allocation'))
from telemetry import Events, check_events, save_state

ARMS = ('group', 'top2', 'soft', 'shuffle')
STEPS, LR = 64, 0.15
BYPASS = 0.99 * np.eye(D) + 0.01 / D


def observations(j, y):
    """Both stages see identical labels. Context is the public row number."""
    j, y = j.ravel(), y.ravel()
    c = np.repeat(np.arange(C), len(j) // C)
    votes = np.zeros((2 * D, D), int)
    np.add.at(votes, (j, y), 1)
    public = votes.argmax(1)
    u = public[j]
    counts = np.zeros((C, D, D), int)
    np.add.at(counts, (c, u, y), 1)
    return public, counts, tuple(torch.as_tensor(a, dtype=torch.long) for a in (c, u, y))


def shuffled(ids, seed):
    rng = np.random.default_rng(seed)
    new = ids.copy()
    new[ids >= 0] = rng.permutation(new[ids >= 0])
    assert (new < 0).tolist() == (ids < 0).tolist()
    assert np.array_equal(np.sort(new), np.sort(ids))
    return new


def initialize(arm, ids, seed):
    torch.manual_seed(seed)
    n = max(int(ids.max()) + 1, 1)
    model = OperatorMoE(C, D, n, 'soft' if arm == 'soft' else 'top2')
    if arm in ('group', 'shuffle'):
        labels = ids if arm == 'group' else shuffled(ids, seed + 500)
        with torch.no_grad():
            model.router[torch.arange(C), torch.tensor(labels + 1)] += 4.
    return model, torch.optim.Adam(model.parameters(), lr=LR)


def step(model, optim, x):
    c, u, y = x
    optim.zero_grad(set_to_none=True)
    p, _ = model(c, u)
    loss = -p.gather(1, y[:, None]).log().mean()
    if not torch.isfinite(loss):
        raise FloatingPointError(loss)
    loss.backward()
    optim.step()
    return float(loss.detach())


def fit(out, arm, ids, public, x, seed, steps, parent, smoke=False, *,
        initialize=initialize, step=step, vocab=D):
    started = time.perf_counter()
    model, opt = initialize(arm, ids, seed)
    size = sum(v.numel() for v in model.parameters())
    batch = int(x[2].numel())
    assert batch == len(x[0]) == int(((x[2] >= 0) & (x[2] < vocab)).count_nonzero())
    writer = Events(out)
    loss = []
    def save(t):
        save_state(out / f's{t}.pt', dict(model=model.state_dict(), optimizer=opt.state_dict(),
                   arm=arm, seed=seed, routing_start=ids, public=public, step=t, tokens=t * batch,
                   batch=batch, lr=LR, train_hash=parent, rng=torch.get_rng_state()))
    try:
        for t in range(1, steps + 1):
            v = step(model, opt, x)
            loss.append(v)
            writer.log(t, t * batch, batch, v, LR)
            if smoke and t == 3:
                save(t)
                writer.close()
                state = torch.load(out / 's3.pt', map_location='cpu', weights_only=False)
                fresh, new_opt = initialize(arm, ids, seed + 123)
                fresh.load_state_dict(state['model'])
                new_opt.load_state_dict(state['optimizer'])
                torch.set_rng_state(state['rng'])
                assert state['tokens'] == 3 * batch and state['step'] == 3
                model, opt = fresh, new_opt
                writer = Events(out)
                writer.prev = state['tokens']
        save(steps)
    finally:
        writer.close()
    tb = check_events(out, steps, batch * steps)
    assert tb['count'] == steps
    if smoke:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        events = EventAccumulator(str(out / 'tensorboard')).Reload()
        for tag in tb['tags']:
            scale = batch if tag.startswith('tokens/') or tag == 'progress/optimizer_step' else 1
            assert [e.step for e in events.Scalars(tag)] == list(range(scale, batch * steps + 1 if scale == batch else steps + 1, scale))
        m, opt2 = initialize(arm, ids, seed)
        assert [step(m, opt2, x) for _ in range(steps)] == loss
        assert all(torch.equal(m.state_dict()[key], v) for key, v in model.state_dict().items())
    return model.eval(), dict(train_first=loss[0], train_last=loss[-1], elapsed=time.perf_counter()-started,
                              parameters=size, tags=tb, resume_exact=smoke or None)


def retrieval(counts):
    """Pool other contexts' votes if all observed overlaps agree, weighted by overlap count."""
    active = np.flatnonzero((counts * (1 - np.eye(D))).sum((1, 2)))
    probs = np.broadcast_to(BYPASS, counts.shape).copy()
    x = counts[active]
    present = (x.sum(2) > 0).astype(int)
    overlap = present @ present.T
    flat = (x.reshape(len(x), D * D) > 0).astype(int)
    matches = flat @ flat.T
    weight = np.where(overlap == matches, overlap, 0)
    np.fill_diagonal(weight, 0)
    borrowed = (weight @ x.reshape(len(x), D * D)).reshape(x.shape)
    # Identity fallback if no other context has an answer.
    votes = borrowed + 0.01 + 0.15 * np.eye(D)
    probs[active] = votes / votes.sum(2, keepdims=True)
    return probs


def context_bank(counts, ids):
    return np.concatenate([BYPASS[None], bank(counts, ids)])[ids + 1]


def metrics(p, y, change, selected=None):
    hit = p.argmax(-1) == y
    l = -np.log(p[np.arange(len(y)), y].clip(1e-30))
    out = {}
    for key, mask in [('tail', change), ('common', ~change), ('all', np.ones_like(change))]:
        out[key] = float(hit[mask].mean())
        out[key + '_nll'] = float(l[mask].mean())
    if selected is not None:
        for label, mask in [('retained', ~change & selected), ('normal', ~selected)]:
            if mask.any():
                out[label] = float(hit[mask].mean())
                out[label + '_nll'] = float(l[mask].mean())
    return out


@torch.no_grad()
def predict(model, c, u):
    """Inference reads only c and u. Return a hard lookup and the trained mixture."""
    ops = torch.cat([model.bypass[None], model.ops.softmax(-1)]).numpy()
    route = model.router.argmax(-1).numpy() - 1
    hard = ops[route[c] + 1, u]
    mixed = model(torch.from_numpy(c), torch.from_numpy(u))[0].numpy()
    return hard, mixed, route, ops


def evaluate(test, public, counts, ids, fits, seed, case, out, extras=None):
    j, y = test['j'].ravel(), test['y'].ravel()
    c = np.repeat(np.arange(C), test['j'].shape[1])
    u = public[j]
    latent = test['group'][c]
    change = y != test['base'][j]
    def score(p):
        return metrics(p, y, change, latent > 0)
    results = {'public': score(BYPASS[u]), 'retrieval': score(retrieval(counts)[c, u]),
               'count': score(context_bank(counts, ids)[c, u])}
    diagnostics = {}
    for arm, model in fits.items():
        hard, mixed, route, ops = predict(model, c, u)
        results[arm] = score(hard)
        results[arm + '_mix'] = score(mixed)
        if arm != 'group':
            continue
        perm = shuffled(route, seed + 1000)
        results['switch'] = score(ops[perm[c] + 1, u])
        results['shift_u'] = score(ops[route[c] + 1, (u + 1) % D])
        forced = ops[:, u].argmax(-1) == y
        # Optimistic ceiling, knowing answer after the fact, never used to fit or serve.
        diagnostics['any_correct'] = float(forced[:, change].any(0).mean())
        diagnostics['gate_changed'] = float((route != ids).mean())
        diagnostics['gate_load'] = np.bincount(route + 1, minlength=len(ops)).tolist()
        diagnostics['shared_agreement'] = float((public == test['base']).mean())
        if case != 'separate':
            matrix = np.stack([forced[:, (latent == g) & change].mean(1) for g in range(1, 5)])
            winners = matrix[:, 1:].argmax(1)
            diagnostics.update(matrix=matrix.tolist(), winners=(winners + 1).tolist(),
                               distinct=len(set(winners)) == 4,
                               correct_winner=float((winners[latent[change] - 1] == route[c[change]]).mean()))
        np.savez(out / 'predictions.npz', c=c, j=j, u=u, y=y, prob=hard, route=route, perm=perm, ops=ops,
                 latent=latent, change=change, public=public, ids=ids, counts=counts)
    if extras:
        for name, prob in extras.items():
            results[name] = score(prob[c, u])
    return dict(results=results, diagnostics=diagnostics, n_changed=int(change.sum()),
                n_same=int((~change).sum()), n_groups=int(ids.max()) + 1)


def run_unit(spec):
    stage, seed, case, k = spec
    torch.set_num_threads(1)
    smoke = stage.startswith('smoke')
    path = ROOT / stage / f'{seed}_{case}_{k}'
    path.mkdir()
    train = dataset(seed, case, 'train')
    parent = sha(ROOT / 'inputs' / f'{seed}_{case}_train.npz')
    public, counts, x = observations(train['j'][:, :k], train['y'][:, :k])
    start = time.perf_counter()
    ids = partition(counts)
    duration = time.perf_counter() - start
    models, training = {}, {}
    for arm in ARMS:
        models[arm], training[arm] = fit(path / arm, arm, ids, public, x, seed + k,
                                          6 if smoke else STEPS, parent, smoke=smoke)
    row = dict(seed=seed, case=case, k=k, train=training, partition_seconds=duration)
    if not smoke:
        row.update(evaluate(dataset(seed, case, 'test'), public, counts, ids, models, seed, case, path))
    write_json(path / 'metrics.json', row)
    return row


def setup(stage, keys, inputs='inputs'):
    out = ROOT / stage
    out.mkdir(parents=True, exist_ok=False)
    source = out / 'source'
    source.mkdir()
    files = [*HERE.glob('*.py'), HERE.parent / '1215_attention_update_allocation/telemetry.py']
    for f in files:
        shutil.copyfile(f, source / f.name)
    log = HERE.parents[3] / 'research/small-model-moe/main/explore/1216_function_moe/log.md'
    shutil.copyfile(log, source / log.name)
    meta = dict(completed=False, keys=keys, versions=dict(torch=str(torch.__version__), numpy=np.__version__,
                scipy=scipy.__version__, python=platform.python_version()), device='cpu', stage=stage,
                dataset='data_fnmoe1216_v1' if inputs == 'inputs' else 'data_fnmoe1216_' + inputs,
                dataset_sha256=sha(ROOT / inputs / 'manifest.json'), start=time.time(),
                hashes={f.name: sha(f) for f in source.iterdir()})
    write_json(out / 'run.json', meta)
    return out, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'dev', 'confirm'])
    parser.add_argument('stage')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    smoke = args.phase == 'smoke'
    assert smoke == args.stage.startswith('smoke')
    keys = [(args.stage, 121601, 'shared', 4)] if smoke else [
        (args.stage, seed, case, k) for seed in SEEDS[args.phase] for case in CASES for k in CASES[case]]
    out, meta = setup(args.stage, keys)
    with ProcessPoolExecutor(max_workers=min(len(keys), args.workers)) as pool:
        rows = []
        for i, row in enumerate(pool.map(run_unit, keys)):
            rows.append(row)
            if smoke:
                print('exact resume:', [v['resume_exact'] for v in row['train'].values()], flush=True)
            else:
                print(i + 1, row['seed'], row['case'], row['k'], row['n_groups'], ' '.join(
                    f"{a}={100*row['results'][a]['tail']:.1f}" for a in (*ARMS, 'retrieval', 'count')),
                    flush=True)
    write_json(out / 'results.json', rows)
    meta.update(completed=True, elapsed=time.time() - meta['start'], checkpoints=len(keys)*len(ARMS)*(2 if smoke else 1))
    write_json(out / 'run.json', meta)
    print('elapsed', meta['elapsed'])


if __name__ == '__main__':
    main()
