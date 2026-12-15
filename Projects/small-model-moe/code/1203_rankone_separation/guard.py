"""Prospectively specified recovery after the weight-SVD mismatch in extraction.py."""

import argparse
import csv
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from extraction import B, D, FAST, M, SEEDS, SLOW, STEPS, STRONG_DENSE, THRESHOLDS, error, teacher

METHODS = ('strong_dense', 'original_split', 'scalar_guard', 'block_guard')
MARGIN = 0.8


def rates(cov, v, n, block):
    if not block:
        scalar = MARGIN / np.linalg.eigvalsh(cov)[-1]
        return float(scalar), float(scalar)
    head = 1.0 / (v @ cov @ v)
    tail = 1.0 / np.linalg.eigvalsh(n.T @ cov @ n)[-1]
    scales = np.sqrt(tail) * np.eye(D) + (np.sqrt(head) - np.sqrt(tail)) * np.outer(v, v)
    scale = MARGIN / np.linalg.eigvalsh(scales @ cov @ scales)[-1]
    return float(head * scale), float(tail * scale)


def train(seed, scenario, method):
    rng, _, target, root, signal = teacher(seed, scenario)
    w = np.zeros((M, D))
    cov_sum = np.zeros((D, D))
    compute_cov = method in ('scalar_guard', 'block_guard')
    split = method in ('original_split', 'block_guard')
    previous = event = None
    elapsed = gate_ns = streak = 0
    hits = {}
    last_e = 1.0
    for step in range(1, STEPS + 1):
        start = time.perf_counter_ns()
        x = rng.standard_normal((B, D)) @ root.T
        y = x @ target.T
        if method == 'strong_dense':
            w -= STRONG_DENSE * ((x @ w.T - y).T @ x / B)
        elif event is None:
            if compute_cov:
                cov_sum += x.T @ x
            w -= SLOW * ((x @ w.T - y).T @ x / B)
            if step % 2 == 1:
                left, _, vh = np.linalg.svd(w, full_matrices=False)
                u, v = left[:, 0].copy(), vh[0].copy()
                stable = previous is not None and abs(u @ previous[0]) * abs(v @ previous[1]) >= 0.99
                streak = streak + 1 if stable else 0
                previous = (u, v)
                if streak >= 3:
                    event = step
                    if split:
                        n = np.linalg.svd(v.reshape(1, -1), full_matrices=True)[2][1:].T
                        a, r = w @ v, w @ n
                    if compute_cov:
                        start_gate = time.perf_counter_ns()
                        h, t = rates(cov_sum / (step * B), v, n if split else None, split)
                        gate_ns = time.perf_counter_ns() - start_gate
                    else:
                        h, t = SLOW, FAST
        elif split:
            xv, xn = x @ v, x @ n
            residual = np.outer(xv, a) + xn @ r.T - y
            a -= h * (residual.T @ xv / B)
            r -= t * (residual.T @ xn / B)
        else:
            w -= h * ((x @ w.T - y).T @ x / B)
        elapsed += time.perf_counter_ns() - start
        current_w = np.outer(a, v) + r @ n.T if event is not None and split else w
        last_e = error(current_w, target, root, signal)
        for threshold in THRESHOLDS:
            if threshold not in hits and last_e <= threshold:
                hits[threshold] = (step*B, elapsed)
        if last_e > 1e8:
            break
    # Offline audit of population curvature has no access to training updates.
    true_top = None
    if event is not None:
        scales = np.sqrt(t)*np.eye(D)+(np.sqrt(h)-np.sqrt(t))*np.outer(v, v)
        true_top = float(np.linalg.eigvalsh((scales @ root) @ (scales @ root).T)[-1])
    return {'scenario':scenario, 'seed':seed, 'method':method, 'handoff_step':event,
            'head_lr':h if event is not None else None, 'tail_lr':t if event is not None else None,
            'population_max_eff_step':true_top, 'gate_ns':gate_ns,
            'hits':hits, 'last_step':step, 'last_nmse':last_e, 'unstable':last_e>1e8}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    folder = p.parse_args().out
    plan = folder/'plan.json'
    if not plan.exists():
        raise ValueError('Use the prospectively saved plan supplied with these results')
    # Untimed warm-up including BLAS/SVD/eigh and every branch type.
    for method in METHODS:
        train(555, 'aligned', method)
    records = []
    order = np.random.default_rng(7301)
    for repeat in range(9):
        seeds = SEEDS + tuple(range(10,16)) if repeat == 0 else SEEDS
        jobs = [(s, sc, m) for s in seeds for sc in ['aligned','misaligned'] for m in METHODS]
        for i in order.permutation(len(jobs)):
            seed, scenario, method = jobs[i]
            rec = train(seed, scenario, method)
            rec['repeat'] = repeat
            records.append(rec)
    paths = [Path(__file__),Path(__file__).with_name('extraction.py'),plan]
    payload = dict(design='Post-C-failure guard. See prior plan.json.',
                   hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
                   metadata={'machine':platform.platform(),'numpy':np.__version__,
                             'openblas_threads':os.getenv('OPENBLAS_NUM_THREADS')},records=records)
    (folder/'guard.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    # Rereadable seed-level table. Times are medians of that seed's timing repetitions.
    table = []
    for scenario in ['aligned','misaligned']:
        for seed in SEEDS + tuple(range(10,16)):
            for method in METHODS:
                selected = [r for r in records if r['scenario']==scenario and r['seed']==seed and r['method']==method]
                row = dict(scenario=scenario,seed=seed,method=method,unstable=selected[0]['unstable'],
                           head_lr=selected[0]['head_lr'],tail_lr=selected[0]['tail_lr'],
                           population_max_eff_step=selected[0]['population_max_eff_step'],
                           handoff=selected[0]['handoff_step'],timing_repeats=len(selected),
                           gate_us=np.median([r['gate_ns']/1e3 for r in selected]))
                for e in THRESHOLDS:
                    hits = [r['hits'][e] for r in selected if e in r['hits']]
                    assert not hits or (len(hits)==len(selected) and len({h[0] for h in hits})==1)
                    row[f'samples_{e}']=hits[0][0] if hits else None
                    row[f'train_ms_{e}']=np.median([h[1]/1e6 for h in hits]) if hits else None
                table.append(row)
    with (folder/'guard_by_seed.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


if __name__=='__main__':
    main()
