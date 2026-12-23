"""P0. Score candidate pairs with a shared block bootstrap over lexical groups."""
import argparse
import json
from pathlib import Path

import numpy as np


GROUPS, DRAWS, SEED = 96, 10_000, 122014
# g, style, k-1, ask, a, b, c
SHAPE = (GROUPS, 2, 3, 2, 2, 2, 2)
N = int(np.prod(SHAPE))


def index_panel(rows):
    """Build the dense factorial design without assuming the generator's row order."""
    if len(rows) != N:
        raise ValueError(f"expected {N} rows")
    index = np.full(SHAPE, -1, dtype=np.int64)
    labels = {}
    for i, row in enumerate(rows):
        g, style, k, ask, a, b, c = (row[x] for x in ('g', 'style', 'k', 'ask', 'a', 'b', 'c'))
        key = (g, style, k - 1, ask, a, b, c)
        if row['id'] != i or any(not 0 <= x < d for x, d in zip(key, SHAPE)):
            raise ValueError(f"invalid row or factor at {i}")
        if index[key] != -1:
            raise ValueError(f"duplicate factor cell at {i}")
        index[key] = i
        target = ask ^ c ^ (b if k >= 2 else 0) ^ (a if k == 3 else 0)
        if row['ans'] != target:
            raise ValueError(f"invalid answer at {i}")
        pair = tuple(row['labels'])
        if len(pair) != 2 or pair[0] == pair[1] or pair != labels.setdefault(g, pair):
            raise ValueError(f"candidate order or identity changed at {i}")
    return index


def score(rows, logits, nll):
    index = index_panel(rows)
    logits, nll = np.asarray(logits, dtype=float), np.asarray(nll, dtype=float)
    if logits.shape != (N, 2) or nll.shape != (N,):
        raise ValueError("unexpected shape")
    if not (np.all(np.isfinite(logits)) and np.all(np.isfinite(nll)) and np.all(nll >= 0)):
        raise ValueError("invalid scores")
    ans = np.array([r['ans'] for r in rows])
    delta = logits[:, 1] - logits[:, 0]
    margin = (2 * ans - 1) * delta
    metrics = []

    def collect(values):
        flat = values.reshape(GROUPS, -1)
        rec = dict(num=flat.sum().item(), den=flat.size, mean=float(flat.mean()))
        metrics.append((rec, flat.mean(axis=1)))
        return rec

    cells = {}
    for style in range(2):
        for k in (1, 2, 3):
            sub = index[:, style, k - 1]
            gap = margin[sub]
            pred = np.sign(delta[sub])
            hit = gap > 0
            edges = {}
            for axis, name in enumerate("abc", 2):  # g, ask, a, b, c
                p0, p1 = np.moveaxis(pred, axis, 0)
                h0, h1 = np.moveaxis(hit, axis, 0)
                edges[name] = dict(active=axis >= 5 - k, both_correct=collect(h0 & h1),
                                   flip_rate=collect(p0 * p1 < 0))
            cells[f"style{style}_k{k}"] = dict(
                accuracy=collect(hit), margin=collect(gap), nll=collect(nll[sub]),
                tie_rate=collect(pred == 0), edges=edges)

    # Every group contributes equally many rows to each mean, including matched pairs.
    draws = np.random.default_rng(SEED).integers(GROUPS, size=(DRAWS, GROUPS))
    counts = np.zeros((DRAWS, GROUPS))
    np.add.at(counts, (np.arange(DRAWS)[:, None], draws), 1)
    boot = counts @ np.column_stack([data for _, data in metrics]) / GROUPS
    intervals = np.quantile(boot, [0.025, 0.975], axis=0)
    for (rec, _), (lo, hi) in zip(metrics, intervals.T):
        rec.update(lo95=float(lo), hi95=float(hi))

    for cell in cells.values():
        bounds = {key: edge['both_correct']['lo95'] for key, edge in cell['edges'].items()
                  if edge['active']}
        cell['weakest_active_edge'] = min(bounds, key=bounds.get)
        cell['passed'] = cell['accuracy']['lo95'] > 0.5 and min(bounds.values()) > 0.5
    depths = {}
    eligible = True
    for k in (1, 2, 3):
        passed = all(cells[f"style{s}_k{k}"]['passed'] for s in range(2))
        eligible = eligible and passed
        depths[str(k)] = dict(passed=passed, eligible=eligible)
    return dict(bootstrap=dict(unit="g", groups=GROUPS, draws=DRAWS, seed=SEED,
                               method="equal-tailed percentile 95%"),
                cells=cells, depths=depths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['panel', 'model', 'result']:
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with args.panel.open() as stream:
        rows = [json.loads(line) for line in stream]
    with np.load(args.model, allow_pickle=False) as data:
        result = score(rows, data['logits'], data['nll'])
    args.result.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
