"""Train and time exact synthetic square-loss comparisons at equal quality (experiment A)."""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

# Small GEMMs are especially sensitive to thread startup. Set before importing NumPy.
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np


OUTPUT = Path('/data/250010109/MoE_Router/experiments/1203_rankone_separation/main')
ARMS = ('dense_scalar', 'sparse_scalar', 'sparse_block', 'dense_mask_block', 'dense_column_block')
METRICS = ('overall', 'tail', 'common')


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


class Problem:
    def __init__(self, cfg):
        self.ranks = np.array(cfg['blocks'])
        self.var = np.array(cfg['conditional_variances'])
        n = len(self.ranks) - 2
        law = np.arange(1, n + 1, dtype=float) ** -cfg['zipf_exponent']
        self.p = np.r_[1, 1, cfg['specialist_coverage'] * law / law.sum()]
        self.b = cfg['batch']
        self.rates = self.b / (self.var * ((self.b - 1) * self.p + self.ranks + 2))
        self.w = int(self.ranks.sum())
        edges = np.r_[0, np.cumsum(self.ranks)]
        self.sl = [slice(a, z) for a, z in zip(edges[:-1], edges[1:])]
        self.mask = np.zeros((self.w, self.w))
        for sl in self.sl:
            self.mask[sl, sl] = 1.
        self.curvature = np.repeat(self.p * self.var, self.ranks)
        self.tail_weight = np.zeros(self.w)
        for sl, r in zip(self.sl[-4:], self.ranks[-4:]):
            self.tail_weight[sl] = 1 / (4 * r)

    def stream(self, seed, cap):
        teacher_rng, data_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
        teacher = np.zeros((self.w, self.w))
        for i, (sl, r) in enumerate(zip(self.sl, self.ranks)):
            teacher[sl, sl] = 1. if i == 0 else np.linalg.qr(teacher_rng.normal(size=(r, r)))[0]
        batches = []
        probabilities = np.r_[1 - self.p[2:].sum(), self.p[2:]]
        for _ in range(cap):
            route = data_rng.choice(len(probabilities), self.b, p=probabilities) - 1
            x = np.zeros((self.b, self.w))
            for i, (sl, r, var) in enumerate(zip(self.sl, self.ranks, self.var)):
                rows = np.arange(self.b) if i < 2 else np.flatnonzero(route == i - 2)
                x[rows, sl] = data_rng.normal(size=(len(rows), r)) * np.sqrt(var)
            batches.append((x, x @ teacher, route))
        return teacher, batches

    def errors(self, matrix, teacher):
        # Row-vector parameterization: row i is the entire output change for coordinate i.
        row_err = np.einsum('ij,ij->i', matrix - teacher, matrix - teacher)
        return np.array([self.curvature @ row_err / self.curvature.sum(), self.tail_weight @ row_err, row_err[0]])


class Trainer:
    def __init__(self, problem, arm, scale):
        self.problem = problem
        self.sparse = arm.startswith('sparse')
        rates = problem.rates if arm.endswith('block') else np.ones(len(problem.ranks))
        self.step_scale = scale * rates / problem.b
        if self.sparse:
            self.blocks = [np.zeros((r, r)) for r in problem.ranks]
        else:
            self.weights = np.zeros((problem.w, problem.w))
            self.dense_rate = np.repeat(self.step_scale, problem.ranks)[:, None]
            if arm == 'dense_mask_block':
                self.dense_rate = self.dense_rate * problem.mask
            elif arm == 'dense_scalar':
                self.dense_rate = self.step_scale[0]

    def update(self, batch):
        x, target, route = batch
        if not self.sparse:
            residual = x @ self.weights - target
            self.weights -= (x.T @ residual) * self.dense_rate
            return
        for i, (block, sl, rate) in enumerate(zip(self.blocks, self.problem.sl, self.step_scale)):
            if i < 2:
                active_x, active_y = x[:, sl], target[:, sl]
            else:
                rows = np.flatnonzero(route == i - 2)
                if not rows.size:
                    continue
                active_x, active_y = x[rows, sl], target[rows, sl]
            residual = active_x @ block - active_y
            block -= rate * (active_x.T @ residual)

    def matrix(self):
        if not self.sparse:
            return self.weights
        out = np.zeros((self.problem.w, self.problem.w))
        for sl, block in zip(self.problem.sl, self.blocks):
            out[sl, sl] = block
        return out


def assess(problem, teacher, batches, arm, scale, threshold, save_curve=False):
    trainer = Trainer(problem, arm, scale)
    history, max_abs = [], 0.
    for step, batch in enumerate(batches, 1):
        trainer.update(batch)
        errors = problem.errors(trainer.matrix(), teacher)
        max_abs = max(max_abs, float(errors.max()))
        if save_curve:
            history.append(errors.tolist())
        if errors.max() <= threshold:
            return step, errors.tolist(), history
        if max_abs > 1.e30:
            break
    return None, errors.tolist(), history


def tune(p, cfg):
    params = {'sparse_block': 1., 'dense_mask_block': 1.}
    table = {}
    streams = [p.stream(seed, cfg['cap']) for seed in cfg['tune_seeds']]
    for arm in ('dense_scalar', 'sparse_scalar', 'dense_column_block'):
        grid = cfg['full_preconditioned_scale_grid'] if arm == 'dense_column_block' else cfg['scalar_grid']
        options = []
        for val in grid:
            hits = [assess(p, t, bs, arm, val, cfg['threshold'])[0] for t, bs in streams]
            penalized = [v if v is not None else cfg['cap'] + 1 for v in hits]
            key = (hits.count(None), float(np.median(penalized)), float(np.mean(penalized)), val)
            options.append((key, {'scale': val, 'hits': hits}))
        table[arm] = [row for _, row in options]
        params[arm] = min(options, key=lambda a: a[0])[1]['scale']
    return params, table


def run_training(p, cfg, params):
    raw = []
    equivalence = 0.
    for seed in cfg['confirm_seeds']:
        t, bs = p.stream(seed, cfg['cap'])
        counts = np.array([np.bincount(j + 1, minlength=len(p.sl) - 1) for _, _, j in bs]).tolist()
        row = {'seed': seed, 'arm': {}, 'routes_per_step_unmatched_then_specialists': counts}
        for arm in ARMS:
            hit, err, curve = assess(p, t, bs, arm, params[arm], cfg['threshold'], True)
            row['arm'][arm] = {'hit': hit, 'last_errors': err, 'curve': curve}
        equivalent = [Trainer(p, arm, 1.) for arm in ('sparse_block', 'dense_mask_block')]
        for batch in bs:
            for alg in equivalent:
                alg.update(batch)
            equivalence = max(equivalence, float(np.abs(equivalent[0].matrix() - equivalent[1].matrix()).max()))
        raw.append(row)
    return raw, equivalence


def time_prefix(problem, arm, scale, stream, count):
    """Single algorithm training wall time; includes initialization and all eligible updates."""
    start = time.perf_counter_ns()
    trainer = Trainer(problem, arm, scale)
    for i in range(count):
        trainer.update(stream[i])
    return (time.perf_counter_ns() - start) * 1.e-9


def run_timing(p, cfg, params, raw):
    timings = []
    rng = np.random.default_rng(cfg['timing_order_seed'])
    for row in raw:
        seed = row['seed']
        hits = {arm: row['arm'][arm]['hit'] for arm in ARMS}
        _, stream = p.stream(seed, max(h or cfg['cap'] for h in hits.values()))
        for arm in ARMS:
            time_prefix(p, arm, params[arm], stream, min(5, len(stream)))
        order = list(rng.permutation(ARMS))
        for rep in range(cfg['timing_repeats']):
            rotation = rep % len(ARMS)
            rotated = order[rotation:] + order[:rotation]
            for pos, arm in enumerate(rotated if rep < len(ARMS) else reversed(rotated)):
                hit = hits[arm]
                duration = time_prefix(p, arm, params[arm], stream, hit or cfg['cap'])
                timings.append({'seed': seed, 'repeat': rep, 'execution_position': pos, 'arm': arm,
                                'hit': hit, 'seconds': duration})
    return timings


def summary(p, raw, timing):
    arms = {}
    for arm in ARMS:
        vals = {'hit_steps': [], 'elapsed_s': [], 'matmul_flop': [], 'baseline_steps_over_arm_steps': [],
                'baseline_time_over_arm_time': [], 'baseline_flop_over_arm_flop': []}
        for row in raw:
            seed = row['seed']
            hit = row['arm'][arm]['hit']
            if hit is None:
                continue
            base = row['arm']['dense_scalar']['hit']
            durations = {a: np.median([v['seconds'] for v in timing if v['seed'] == seed and v['arm'] == a])
                         for a in (arm, 'dense_scalar')}
            flops = 4 * hit * p.b * p.w ** 2
            if arm.startswith('sparse'):
                tokens = np.array(row['routes_per_step_unmatched_then_specialists'][:hit]).sum(axis=0)
                flops = 4 * (hit * p.b * np.sum(p.ranks[:2] ** 2) + np.dot(tokens[1:], p.ranks[2:] ** 2))
            for key, value in zip(vals, (hit, durations[arm], flops, base / hit if base else np.nan,
                    durations['dense_scalar'] / durations[arm] if base else np.nan,
                    4 * base * p.b * p.w ** 2 / flops if base else np.nan)):
                vals[key].append(float(value))
        arms[arm] = {'hit_count': len(vals['hit_steps']), **{k: dict(zip(('min', 'median', 'max'),
            map(float, np.quantile(v, [0, .5, 1])))) for k, v in vals.items() if v and np.isfinite(v).all()}}
    return arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--config', type=Path, default=OUTPUT / 'config.json')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(args.config.read_text())
    p = Problem(cfg)
    params, table = tune(p, cfg)
    dump(args.out / 'tuning.json', {'chosen': params, 'development_runs': table})
    raw, equivalence = run_training(p, cfg, params)
    dump(args.out / 'raw_training.json', raw)
    timing = run_timing(p, cfg, params, raw)
    dump(args.out / 'timing.json', timing)
    result = {'arms': summary(p, raw, timing), 'step_sizes': p.rates.tolist(), 'p': p.p.tolist(),
              'chosen_scale': params, 'max_abs_trajectory_diff': equivalence, 'metrics_order': METRICS,
              'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'config_sha256': hashlib.sha256(args.config.read_bytes()).hexdigest(), 'python': sys.version,
              'host': platform.node(), 'platform': platform.platform(), 'numpy': np.__version__}
    dump(args.out / 'results.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
