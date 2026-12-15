"""Dense covariance control, matched calibration streams and held-out seed check."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter
from joint import B, CAL, D, OUT, STEPS, Dense, Split, Stream
import numpy as np


class Covariance(Dense):
    def __init__(self, gain, ridge):
        super().__init__(.15)
        self.cov = np.zeros_like(self.w)
        self.h = None
        self.n = 0
        self.gain, self.ridge = gain, ridge

    def update(self, x, y, route):
        grad = x.T @ (x @ self.w - y) / B
        if self.h is None:
            self.w -= self.lr * grad
            self.cov += x.T @ x / B
            self.n += 1
            if self.n == CAL:
                c = self.cov / self.n
                self.h = self.gain * np.linalg.solve(c + self.ridge * np.trace(c) / D * np.eye(D), np.eye(D))
        else:
            self.w -= self.h @ grad


def first(seed, create):
    stream, model = Stream(seed), create()
    for t in range(1, STEPS + 1):
        model.update(*stream.batch())
        values = stream.risk(model)
        if max(values) <= .05:
            return t
        if max(values) > 1e8:
            break
    return None


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    grid = []
    for gain in [.125, .25, .5, .75, 1.]:
        for ridge in [.01, .05, .2]:
            steps = [first(s, lambda: Covariance(gain, ridge)) for s in range(1200,1203)]
            grid.append([gain, ridge, steps])
    def key(row):
        values = [t or STEPS+1 for t in row[2]]
        return np.median(values), np.mean(values)
    gain, ridge, _ = min(grid, key=key)
    methods = {'covariance':lambda: Covariance(gain,ridge), 'estimated':lambda: Split('estimated'),
               'adam':lambda: Dense(.08, adam=True)}
    rows = []
    for seed in [*range(1300,1312), *range(1400,1406)]:
        hits = {arm: first(seed, create) for arm, create in methods.items()}
        assert all(hits.values())
        stream = Stream(seed)
        batches = [stream.batch() for _ in range(max(hits.values()))]
        rng = np.random.default_rng(2971+seed)
        for rep in range(8):
            for arm in rng.permutation(list(methods)):
                start = perf_counter()
                model = methods[arm]()
                for batch in batches[:hits[arm]]:
                    model.update(*batch)
                secs = perf_counter()-start
                if rep:
                    rows.append([seed, arm, hits[arm], rep, secs])
    with (out/'timing.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['seed','arm','steps','replay','seconds'])
        writer.writerows(rows)
    (out/'config_results.json').write_text(json.dumps(dict(grid=grid,chosen=[gain,ridge],
        sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        benchmark_key='exclude synthetic generation/evaluation, include warmup updates and calibration'), indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT/'covariance')
    run(parser.parse_args().out)
