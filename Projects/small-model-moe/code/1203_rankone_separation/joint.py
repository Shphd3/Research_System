"""Calibrate and train a rotated common + residual + specialist predictor on CPU."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
from threadpoolctl import threadpool_info

B, D, STEPS, CAL = 128, 36, 220, 8
P = 0.9 / np.arange(1, 9)
P *= 0.9 / P.sum()
PROB = np.r_[0.1, P]
SLICES = [slice(4 + j * 4, 8 + j * 4) for j in range(8)]
ENERGY = np.repeat(np.r_[1, P], 4)
ENERGY[0] = 4.
OUT = Path('/data/250010109/MoE_Router/experiments/1203_rankone_separation/joint')


class Stream:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.left, self.right = [np.linalg.qr(self.rng.normal(size=(D, D)))[0] for _ in range(2)]
        self.teacher = self.left @ self.right.T

    def batch(self):
        # Rows of left.T form the input synthesis matrix. right.T synthesizes outputs.
        route = self.rng.choice(9, B, p=PROB)
        coords = np.zeros((B, D))
        coords[:, :4] = self.rng.normal(size=(B, 4))
        coords[:, 0] *= 2.
        for j, s in enumerate(SLICES, 1):
            rows = route == j
            coords[rows, s] = self.rng.normal(size=(rows.sum(), 4))
        return coords @ self.left.T, coords @ self.right.T, route

    def risk(self, model):
        # Each conditional predictor is linear. Integrate exactly under its Gaussian.
        total = head = tail = 0.
        for j, p in enumerate(PROB):
            axes = self.left[:, :4].T
            if j:
                axes = np.vstack((axes, self.left[:, SLICES[j - 1]].T))
            true = axes @ self.teacher
            err = model.predict_domain(axes, j) - true
            per_axis = np.square(err).sum(axis=1)
            head += p * per_axis[0]
            total += p * (4 * per_axis[0] + per_axis[1:].sum())
            if j >= 5:
                tail += p * per_axis[4:].sum()
        return (total / ENERGY.sum(), tail / (4 * P[4:].sum()), head)


class Dense:
    def __init__(self, lr, adam=False):
        self.w = np.zeros((D, D))
        self.lr, self.adam = lr, adam
        if adam:
            self.m, self.v, self.t = self.w.copy(), self.w.copy(), 0

    def predict_domain(self, x, j):
        return x @ self.w

    def update(self, x, y, route):
        g = x.T @ (x @ self.w - y) / B
        if self.adam:
            self.t += 1
            self.m = .9 * self.m + .1 * g
            self.v = .999 * self.v + .001 * g ** 2
            g = (self.m / (1 - .9**self.t)) / (np.sqrt(self.v / (1 - .999**self.t)) + 1e-8)
        self.w -= self.lr * g


def basis(samples, dimension):
    _, s, vt = np.linalg.svd(samples, full_matrices=False)
    if len(s) < dimension or s[dimension - 1] < 1e-9 * s[0]:
        raise ValueError("insufficient calibration rank")
    return vt[:dimension].T


class Split(Dense):
    def __init__(self, rule):
        super().__init__(.15)
        self.rule = rule
        self.buffer, self.diagnostics = [], {}
        self.active = False

    def transfer(self):
        x = np.vstack([b[0] for b in self.buffer])
        route = np.concatenate([b[1] for b in self.buffer])
        self.buffer.clear()
        common = basis(x[route == 0], 4)
        stripped = x - (x @ common) @ common.T
        specials = [basis(stripped[route == j], 4) for j in range(1, 9)]
        # SVD in input chart of the learned shared operator, not PCA of the teacher.
        u, s, _ = np.linalg.svd(common.T @ self.w, full_matrices=False)
        self.q = [common @ u[:, :1], common @ u[:, 1:], *specials]
        self.local = [q.T @ self.w for q in self.q]
        self.lr_block = []
        for k, q in enumerate(self.q):
            subset = x if k < 2 else x[route == k - 1]
            z = subset @ q
            sigma = np.square(z).sum() / z.size
            p = len(z) / len(x)
            eta = .5 * B / (sigma * ((B - 1) * p + q.shape[1] + 2))
            self.lr_block.append(eta if self.rule == 'estimated' else self.lr)
        self.active = True
        jump = max(np.abs(self.predict_domain(x[route == j], j) -
                          x[route == j] @ self.w).max() for j in range(9))
        self.diagnostics = {'handoff_max': float(jump), 'first_singular': float(s[0]),
                            'rates': self.lr_block, 'counts': np.bincount(route, minlength=9).tolist()}

    def parts(self, x, j):
        indices = [0, 1] + ([j+1] if j else [])
        remainder = x.copy()
        active = []
        for k in indices:
            z = x @ self.q[k]
            remainder -= z @ self.q[k].T
            active.append((k, z))
        return active, remainder

    def evaluate_parts(self, active, remainder):
        out = remainder @ self.w
        for k, z in active:
            out += z @ self.local[k]
        return out

    def predict_domain(self, x, j):
        if not self.active:
            return super().predict_domain(x, j)
        return self.evaluate_parts(*self.parts(x, j))

    def update(self, x, y, route):
        if not self.active:
            super().update(x, y, route)
            self.buffer.append((x, route))
            if len(self.buffer) == CAL:
                self.transfer()
            return
        g_rest = np.zeros_like(self.w)
        grad = [np.zeros_like(a) for a in self.local]
        for j in np.unique(route):
            rows = route == j
            active, remainder = self.parts(x[rows], j)
            err = self.evaluate_parts(active, remainder) - y[rows]
            g_rest += remainder.T @ err
            for k, z in active:
                grad[k] += z.T @ err
        self.w -= self.lr / B * g_rest
        for k, g in enumerate(grad):
            self.local[k] -= self.lr_block[k] / B * g


def make_model(arm, lr):
    if arm in ('sgd', 'adam'):
        return Dense(lr, adam=(arm == 'adam'))
    return Split(arm)


def train(seed, arm, lr, history=False):
    stream = Stream(seed)
    model = make_model(arm, lr)
    records = []
    for t in range(1, STEPS + 1):
        model.update(*stream.batch())
        errs = stream.risk(model)
        if history:
            records.append((seed, arm, t, *errs))
        if max(errs) <= .05:
            return t, records, getattr(model, 'diagnostics', {})
        if max(errs) > 1e8:
            break
    return None, records, getattr(model, 'diagnostics', {})


def timed_replay(seed, arm, lr, batches):
    start = perf_counter()
    model = make_model(arm, lr)
    for b in batches:
        model.update(*b)
    return perf_counter() - start


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    grids = {'sgd': [.04, .08, .15, .24, .32, .39, .43, .46, .48],
             'adam': [.003, .01, .02, .04, .08, .12]}
    tuning, chosen = {}, {}
    for arm, grid in grids.items():
        tuning[arm] = [[lr, [train(seed, arm, lr)[0] for seed in range(1200, 1203)]]
                       for lr in grid]
        def rank(row):
            vals = [n or STEPS+1 for n in row[1]]
            return (np.median(vals), np.mean(vals))
        chosen[arm] = min(tuning[arm], key=rank)[0]
    chosen.update({'uniform': .15, 'estimated': .15})
    rows, all_steps = [], []
    for seed in range(1300, 1312):
        per_seed = []
        for arm, lr in chosen.items():
            n, trajectory, diagnostic = train(seed, arm, lr, True)
            all_steps.extend(trajectory)
            per_seed.append({'seed': seed, 'arm': arm, 'steps': n,
                             'diagnostics': diagnostic, 'seconds': []})
        stream = Stream(seed)
        batches = [stream.batch() for _ in range(max(r['steps'] or STEPS for r in per_seed))]
        shuffle = np.random.default_rng(7000+seed)
        for rep in range(8):
            for i in shuffle.permutation(len(per_seed)):
                row = per_seed[i]
                secs = timed_replay(seed, row['arm'], chosen[row['arm']],
                                    batches[:row['steps'] or STEPS])
                if rep:
                    row['seconds'].append(secs)
        rows.extend(per_seed)
    with (out/'risk.csv').open('w') as f:
        w = csv.writer(f); w.writerow(['seed','arm','step','overall','tail','common']); w.writerows(all_steps)
    summary = {arm: {'samples_median': float(128*np.median([r['steps'] for r in rows if r['arm']==arm and r['steps']])),
                     'hits': sum(r['steps'] is not None for r in rows if r['arm']==arm),
                     'milliseconds_median': float(1000*np.median([np.median(r['seconds']) for r in rows if r['arm']==arm]))}
               for arm in chosen}
    doc = dict(config={'batch':B,'dim':D,'calibration_steps':CAL,'cap_steps':STEPS,'guard':.05},
               selected=chosen,tuning=tuning,rows=rows,summary=summary,
               sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               version=np.__version__,blas=threadpool_info(),affinity=sorted(os.sched_getaffinity(0)))
    (out/'joint.json').write_text(json.dumps(doc, indent=2))
    print(json.dumps(summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    run(parser.parse_args().out)
