"""Measure the block moments of held-out low-dimensional SAE reconstructions."""
import argparse
import csv
from pathlib import Path

import numpy as np


ROOT = Path('/data/250010109/MoE_Router/experiments/1203_qwen_representation_hypothesis')


def matrices(z):
    dim = z.shape[-1]
    positions_first = z.transpose(1, 0, 2).reshape(z.shape[1], -1).astype(np.float64)
    gram = (positions_first.T @ positions_first) / len(positions_first)
    by_block = gram.reshape(z.shape[0], dim, z.shape[0], dim).transpose(0, 2, 1, 3)
    sizes = np.linalg.norm(by_block, axis=(2, 3))
    diagonal = np.diag(sizes)
    norms = sizes / np.sqrt(np.outer(diagonal, diagonal)).clip(1e-16)
    return by_block, norms


def analyze(path, model, method):
    with np.load(path) as record:
        z = record['coordinates']
        active = record['active'].astype(bool)
        positions = record['test_positions']
        group_ids = record['groups'] if 'groups' in record else np.arange(len(z))
    assert z.shape[:2] == active.shape and np.all(z[~active] == 0)
    whole, cross = matrices(z)
    rng = np.random.default_rng(120365)
    coord = positions % 64
    bins = [np.flatnonzero(coord == p) for p in range(64)]
    null = []
    for _ in range(12):
        shuffled = np.empty_like(z)
        for indices in bins:
            for gid in range(len(z)):
                shuffled[gid, indices] = z[gid, rng.permutation(indices)]
        null.append(matrices(shuffled)[1])
    null = np.mean(null, axis=0)
    p = active.mean(axis=1)
    marginals, pair_rows = [], []
    for i in range(len(z)):
        local = z[i, active[i]].astype(np.float64)
        conditional = (local.T @ local) / max(1, len(local))
        eig = np.linalg.eigvalsh(conditional)[::-1]
        error = np.max(np.abs(whole[i, i] - p[i]*conditional))
        marginals.append(dict(model=model, method=method, group=int(group_ids[i]),
                              positions=z.shape[1], group_hits=int(active[i].sum()),
                              hit_fraction=float(p[i]), local_trace=float(eig.sum()),
                              local_largest_eigenvalue=float(eig[0]),
                              marginal_largest_eigenvalue=float(np.linalg.eigvalsh(whole[i, i])[-1]),
                              incidence_scaling_error=float(error)))
        for j in range(i + 1, len(z)):
            pair_rows.append(dict(model=model, method=method, first=int(group_ids[i]), second=int(group_ids[j]),
                                  positions=z.shape[1], group_pair_hits=int((active[i] & active[j]).sum()),
                                  relative_cross_moment=float(cross[i,j]), position_shuffle_mean=float(null[i,j]),
                                  difference=float(cross[i,j]-null[i,j])))
    return marginals, pair_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scale', default='pilot')
    parser.add_argument('--method', default='token_ppmi_doc')
    args = parser.parse_args()
    folder = ROOT / 'structure' / args.scale
    marginal, pair = [], []
    for model in ('qwen3', 'qwen35'):
        path = folder / f'{model}_pca_{args.method}_rank16_coordinates.npz'
        m, p = analyze(path, model, args.method)
        marginal.extend(m)
        pair.extend(p)
    for name, rows in [('block_diagonal_moments', marginal), ('block_cross_moments', pair)]:
        with (folder / (name+'.csv')).open('w') as stream:
            out = csv.DictWriter(stream, fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)


if __name__ == '__main__':
    main()
