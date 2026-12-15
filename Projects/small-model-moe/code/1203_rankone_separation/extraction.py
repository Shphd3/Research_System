"""Synthetic weight-SVD handoff in a stationary co-occurring linear prediction task."""

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np


D, M = 12, 8
B, STEPS, SEEDS = 128, 120, tuple(range(6))
SLOW, FAST = 0.025, 0.32
STRONG_DENSE = 0.15
METHODS = ('dense', 'strong_dense', 'uniform_split', 'adaptive_split', 'matched_dense',
           'scale_only_split', 'frozen_split')
THRESHOLDS = [0.01, 0.001]


def teacher(seed, scenario):
    rng = np.random.default_rng(seed)
    q = np.linalg.qr(rng.normal(size=(D, D)))[0]
    u = np.linalg.qr(rng.normal(size=(M, M)))[0]
    sigma = np.ones(D)
    sigma[0] = 9.0
    strengths = np.full(M, 0.5)
    strengths[0] = 2.0
    if scenario == 'misaligned':
        strengths[1] = 20.0
    target = (u * strengths) @ q[:, :M].T
    root_cov = q * np.sqrt(sigma)
    signal = np.linalg.norm(target @ root_cov) ** 2
    return rng, q, target, root_cov, signal


def error(w, target, root_cov, signal):
    return float(np.linalg.norm((w - target) @ root_cov) ** 2 / signal)


def run(seed, scenario):
    rng, q, target, root_cov, signal = teacher(seed, scenario)
    weights = {name: np.zeros_like(target) for name in METHODS}
    rows, trace = [], []
    previous = None
    streak = 0
    handoff = None
    gap_uniform, gap_fast = 0.0, 0.0
    frozen = set()
    hits = {name: {t: None for t in THRESHOLDS} for name in METHODS}

    for step in range(1, STEPS + 1):
        x = rng.standard_normal((B, D)) @ root_cov.T
        y = x @ target.T
        if handoff is None:
            w = weights['dense']
            g = (x @ w.T - y).T @ x / B
            w = w - SLOW * g
            strong = weights['strong_dense']
            strong -= STRONG_DENSE * ((x @ strong.T - y).T @ x / B)
            for name in METHODS:
                if name != 'strong_dense':
                    weights[name] = w.copy()
            if step % 2 == 1:
                left, scales, vh = np.linalg.svd(w, full_matrices=False)
                uu, vv = left[:, 0], vh[0]
                score = None if previous is None else float(abs(uu @ previous[0]) * abs(vv @ previous[1]))
                trace.append({'step': step, 'sv1': float(scales[0]), 'score': score})
                streak = streak + 1 if score is not None and score >= 0.99 else 0
                previous = (uu.copy(), vv.copy())
                if streak >= 3:
                    u, v = uu.copy(), vv.copy()
                    # Remaining rows of V are a complete orthonormal input complement.
                    n = np.linalg.svd(v.reshape(1, -1), full_matrices=True)[2][1:].T
                    a0 = w @ v
                    a = {name: a0.copy() for name in METHODS}
                    r = {name: w @ n for name in METHODS}
                    scale = float(u @ a0)
                    target_on_v = target @ v
                    inv_curvature = float(np.sum((q.T @ v)**2 / np.array([9]+[1]*(D-1))))
                    handoff = dict(step=step, common_overlap_sq=float((q[:, 0] @ v)**2),
                                   weak_input2_overlap_sq=float((q[:, 1] @ v)**2),
                                   handoff_norm=float(np.linalg.norm(a0)),
                                   target_norm_on_detected=float(np.linalg.norm(target_on_v)),
                                   fixed_floor=float(np.linalg.norm(a0-target_on_v)**2/(inv_curvature*signal)),
                                   scale_only_floor=float(np.linalg.norm(u*(u@target_on_v)-target_on_v)**2/(inv_curvature*signal)),
                                   weight_jump_rel=float(np.linalg.norm(np.outer(a0,v)+r['dense']@n.T-w)/np.linalg.norm(w)),
                                   prediction_jump_abs=float(np.max(np.abs(np.outer(x@v,a0)+(x@n)@r['dense'].T-x@w.T))))
        else:
            xv, xn = x @ v, x @ n
            for name in METHODS:
                if name in frozen:
                    continue
                if name in ('dense', 'strong_dense', 'matched_dense'):
                    w = weights[name]
                    g = (x @ w.T - y).T @ x / B
                    if name != 'matched_dense':
                        rate = STRONG_DENSE if name == 'strong_dense' else SLOW
                        w -= rate * g
                    else:
                        w -= FAST * g + (SLOW - FAST) * np.outer(g @ v, v)
                else:
                    residual = np.outer(xv, a[name]) + xn @ r[name].T - y
                    head_grad = residual.T @ xv / B
                    tail_grad = residual.T @ xn / B
                    if name == 'scale_only_split':
                        scale -= SLOW * float(u @ head_grad)
                        a[name] = scale * u
                    elif name != 'frozen_split':
                        a[name] -= SLOW * head_grad
                    r[name] -= (SLOW if name == 'uniform_split' else FAST) * tail_grad
                    weights[name] = np.outer(a[name], v) + r[name] @ n.T
            # Relative gaps remain meaningful in the unstable regime before censoring.
            for method, reference in [('uniform_split','dense'),('adaptive_split','matched_dense')]:
                if method in frozen or reference in frozen:
                    continue
                gap = np.linalg.norm(weights[method]-weights[reference])/max(1.0,np.linalg.norm(weights[reference]))
                if method == 'uniform_split':
                    gap_uniform = max(gap_uniform, float(gap))
                else:
                    gap_fast = max(gap_fast, float(gap))

        for name, w in weights.items():
            if name in frozen:
                continue
            e = error(w, target, root_cov, signal)
            rows.append({'scenario':scenario, 'seed':seed, 'step':step, 'method':name, 'nmse':e})
            for t in THRESHOLDS:
                if e <= t and hits[name][t] is None:
                    hits[name][t] = step * B
            if e > 1e8:
                frozen.add(name)
    diagnostics = dict(scenario=scenario, seed=seed, handoff=handoff, checks=trace,
                       max_rel_gap_uniform=gap_uniform, max_rel_gap_matched=gap_fast,
                       threshold_samples=hits, unstable=sorted(frozen))
    return diagnostics, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    records, rows = [], []
    for scenario in ('aligned','misaligned'):
        for seed in SEEDS:
            result, trajectory = run(seed, scenario)
            records.append(result)
            rows.extend(trajectory)
    source_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report = {'settings':dict(D=D, M=M, B=B, seeds=SEEDS, steps=STEPS, rates=[SLOW, FAST], strong_dense_rate=STRONG_DENSE,
                              svd_first=1, svd_interval=2, threshold=.99, windows=3, unstable_nmse=1e8,
                              first_hit_nmse=THRESHOLDS, python=sys.version, numpy=np.__version__,
                              platform=platform.platform(), blas_threads=os.getenv('OPENBLAS_NUM_THREADS'), source_sha256=source_sha),
              'records':records}
    (out/'extraction.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (out/'trajectory.csv').open('w',newline='') as f:
        wr = csv.DictWriter(f, list(rows[0])); wr.writeheader(); wr.writerows(rows)


if __name__ == '__main__':
    main()
