"""Independent fourth-moment recurrence and paired efficiency audit of stored A runs."""
import argparse
import json
from pathlib import Path

from main import ARMS, OUTPUT, Problem, dump
import numpy as np


def recurrence(problem, arm, scale):
    """M[i,k] multiplies input-row k's squared weight error in input-row i's next error."""
    r, p, s, batch = problem.ranks, problem.p, problem.var, problem.b
    group = np.repeat(np.arange(len(r)), r)
    mu = np.repeat(p * s, r)
    both_active = np.outer(p, p)
    both_active[2:, 2:] = np.diag(p[2:])
    # Same block features always occur together. E[x_i^2 x_k^2] is 3x larger on the diagonal.
    both_active[np.diag_indices_from(both_active)] = p
    sample_moment = (both_active * np.outer(s, s))[np.ix_(group, group)]
    diag = np.diag_indices_from(sample_moment)
    sample_moment[diag] *= 3.
    batch_moment = sample_moment / batch
    batch_moment[diag] += (batch - 1) / batch * mu**2
    lr = np.repeat(problem.rates if arm.endswith('block') else np.ones(len(r)), r) * scale
    operator = lr[:, None] ** 2 * batch_moment
    operator[diag] += 1 - 2 * lr * mu
    if arm in ('sparse_block', 'sparse_scalar', 'dense_mask_block'):
        operator *= problem.mask
    return operator


def read(path):
    return json.loads(path.read_text())


def analyze(out):
    raw = read(out / 'raw_training.json')
    time_rows = read(out / 'timing.json')
    cfg = read(out / 'config.json')
    results = read(out / 'results.json')
    p = Problem(cfg)
    audits, paired = {}, {}
    for arm in ARMS:
        operator = recurrence(p, arm, results['chosen_scale'][arm])
        mse = np.ones(p.w)
        reads = []
        for _ in range(cfg['cap']):
            mse = operator @ mse
            reads.append([p.curvature @ mse / p.curvature.sum(), p.tail_weight @ mse, mse[0]])
        hit = next((i for i, vals in enumerate(reads, 1) if max(vals) <= cfg['threshold']), None)
        # Every seed has reached each step below, keeping empirical means uncensored.
        common_len = min(len(row['arm'][arm]['curve']) for row in raw)
        empirical = np.array([row['arm'][arm]['curve'][:common_len] for row in raw]).mean(axis=0)
        audits[arm] = {'exact_threshold_of_mean_curve_step': hit,
                       'spectral_radius': float(np.max(abs(np.linalg.eigvals(operator)))),
                       'theory_error_curve': reads, 'uncensored_empirical_mean_curve': empirical.tolist()}
        ratios = []
        for row in raw:
            seed = row['seed']
            ticks, hits, flops = {}, {}, {}
            for a in {arm, 'sparse_block'}:
                ticks[a] = np.median([v['seconds'] for v in time_rows if v['arm'] == a and v['seed'] == seed])
                hits[a] = row['arm'][a]['hit']
                if hits[a] is None:
                    continue
                if a.startswith('sparse'):
                    counts = np.array(row['routes_per_step_unmatched_then_specialists'][:hits[a]]).sum(axis=0)
                    flops[a] = 4 * (hits[a] * p.b * sum(p.ranks[:2]**2) + counts[1:] @ (p.ranks[2:]**2))
                else:
                    flops[a] = 4 * hits[a] * p.b * p.w**2
            if hits[arm] is not None and hits['sparse_block'] is not None:
                ratios.append([hits[arm] / hits['sparse_block'], flops[arm] / flops['sparse_block'],
                               ticks[arm] / ticks['sparse_block']])
        paired[arm] = np.median(ratios, axis=0).tolist()
    return {'per_arm': audits, 'baseline_over_sparse_block_paired_medians': paired,
            'ratio_columns': ['samples_to_hit', 'matmul_flops_to_hit', 'training_seconds_to_hit']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    out = parser.parse_args().out
    result = analyze(out)
    dump(out / 'analytic_audit.json', result)
    for arm, values in result['per_arm'].items():
        print(arm, values['exact_threshold_of_mean_curve_step'], values['spectral_radius'],
              result['baseline_over_sparse_block_paired_medians'][arm])
