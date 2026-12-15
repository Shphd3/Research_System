#!/usr/bin/env python3
"""Audit initial-position leverage on the fitted native PC1 without holdout inputs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from representation_analysis import conditions


def diagnostics(run, layer, samples, seed):
    alignment = [json.loads(line) for line in (run / 'token_alignment.jsonl').read_text().splitlines()]
    positions = np.concatenate([np.linspace(0, row['tokens'] - 1, min(row['tokens'], samples), dtype=int)
                                for row in alignment if row['split'] == 'discovery'])
    with np.load(run / f'L{layer:02}.npz', allow_pickle=False) as arrays:
        fit = arrays['pca_fit']
    if len(positions) != len(fit):
        raise ValueError(f'Discovery token schedule does not align in {run}')
    mean, basis, explained = conditions(fit, seed)
    _, basis_no_first, explained_no_first = conditions(fit[positions != 0], seed)
    centered = fit - mean
    pc = basis['minus_pc1'][0]
    score_energy = (centered @ pc).astype(np.float64) ** 2
    centered_energy = np.einsum('ij,ij->i', centered, centered, dtype=np.float64)
    first = positions == 0
    return {
        'dataset': run.parent.name,
        'model': run.name,
        'layer': layer,
        'n_fit_tokens': len(positions),
        'n_position_zero': int(first.sum()),
        'pc1_explained_variance': explained['1'],
        'pc1_energy_at_pos0_share': float(score_energy[first].sum() / score_energy.sum()),
        'pc1_energy_positions_0_3_share': float(score_energy[positions < 4].sum() / score_energy.sum()),
        'total_centered_energy_at_pos0_share': float(centered_energy[first].sum() / centered_energy.sum()),
        'refit_without_pos0_pc1_explained_variance': explained_no_first['1'],
        'refit_without_pos0_pc1_abs_cosine': float(abs(pc @ basis_no_first['minus_pc1'][0])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='append', required=True, help='RUN_DIR:LAYER. Repeat for each model and panel.')
    parser.add_argument('--positions-per-document', type=int, default=128)
    parser.add_argument('--seed', type=int, default=1130)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    with threadpool_limits(limits=args.threads):
        for item in args.run:
            folder, layer = item.rsplit(':', 1)
            rows.append(diagnostics(Path(folder), int(layer), args.positions_per_document, args.seed))
    with args.output.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
