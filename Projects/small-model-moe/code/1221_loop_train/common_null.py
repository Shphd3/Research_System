"""Test held-document boundary transfer from the shared FFN's write null space."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import gate_transfer as g


SHARED = 512
RIDGE = .01
BASIS_SEED = 121883
SHIFT = 17
STEPS = {'base': 6000, 'full': 30518}
CONTROLS = ('head', 'weak', 'random', 'null_shift', 'x8', 'c7')


def load_weights(path, arm):
    ck = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
    cfg = ck['config']['model']
    stages = cfg['shared_stage_map']
    g.require(ck['step'] == STEPS[arm] and (cfg['d_model'], cfg['d_shared']) == (g.DIM, SHARED)
              and stages[7] == stages[8] == 2, 'Unexpected checkpoint step or shared FFN configuration')
    state = ck['arms'][arm]
    w1, w3, w2 = (state[f'ffn.sh_w{i}_list.2.weight'] for i in (1, 3, 2))
    g.require(w1.shape == w3.shape == (SHARED, g.DIM) and w2.shape == (g.DIM, SHARED),
              'Unexpected shared FFN weight shapes')
    g.require(all(bool(w.isfinite().all()) for w in (w1, w3, w2)), 'Non-finite shared FFN weights')
    return w1.float(), w3.float(), w2.float()


@torch.inference_mode()
def reconstruct(x7, c7, gate7, w1, w3, w2):
    g.require(gate7.shape == x7.shape[:2] and ((0 <= gate7) & (gate7 <= 1)).all(), 'Invalid applied gate7 scalars')
    x = torch.from_numpy(x7.astype(np.float32, copy=False))
    gate = torch.from_numpy(gate7.astype(np.float32, copy=False)).unsqueeze(-1)
    with torch.autocast('cpu', enabled=False):
        hidden = gate * (F.silu(x @ w1.T) * (x @ w3.T))
        expected = torch.from_numpy(c7.astype(np.float32, copy=False))
        error = hidden @ w2.T - expected
    relative = float(error.double().norm() / expected.double().norm())
    g.require(np.isfinite(relative) and relative <= .01, f'Shared output reconstruction relative error {relative:.6g}')
    return hidden.numpy(), relative


def bases(w2):
    w2 = np.asarray(w2, dtype=np.float64)
    _, singular, vh = np.linalg.svd(w2, full_matrices=True)
    rows, cols = w2.shape
    rank = int(np.count_nonzero(singular > singular[0] * max(rows, cols) * np.finfo(np.float64).eps))
    g.require(rank == rows, 'W2 must have full row rank')
    width = cols - rows
    null = vh[rows:].T
    leakage = float(np.linalg.norm(w2 @ null) / np.linalg.norm(w2))
    g.require(leakage < 1e-10, f'Excessive W2 null-space leakage {leakage:.6g}')
    random, _ = np.linalg.qr(np.random.default_rng(BASIS_SEED).standard_normal((cols, width)))
    return dict(null=null, head=vh[:width].T, weak=vh[rows - width:rows].T, random=random), dict(
        rank=rank, basis_width=width, largest_singular_value=float(singular[0]),
        smallest_singular_value=float(singular[-1]), relative_null_leakage=leakage)


def standardize(fit, held):
    mean = fit.mean(axis=0)
    scale = np.maximum(fit.std(axis=0), 1e-8)
    return (fit - mean) / scale, (held - mean) / scale


def conditional_residuals(fit_x, held_x, fit_y, held_y, gram):
    mean = fit_y.mean(axis=0)
    fit_centered = fit_y - mean
    held_centered = held_y - mean
    coef = np.linalg.solve(gram, fit_x.T @ fit_centered / len(fit_x))
    return fit_centered - fit_x @ coef, held_centered - held_x @ coef


def measure(h, d, k, boot):
    metrics, gain = g.measure(h, d, k, boot)
    numerator, square = g.sampled_means(np.stack((h * (d + k), h * h), axis=-1), boot).T
    return metrics, dict(normalized_h_centered=g.normalized(numerator, np.sqrt(square)), gain=gain)


def paired_contrast(null_metrics, other_metrics, null_draws, other_draws):
    return {key: dict(delta=null_metrics[key] - other_metrics[key],
                      **g.interval(null_draws[key] - other_draws[key])) for key in null_draws}


def analyze(ids, rank, a, b, d, k, vectors, hidden, directions):
    keep = g.keep_held_rows(ids[:g.FIT], ids[g.FIT:])
    g.require(keep.any(), 'No held rows remain after prefix filtering')
    boot = g.block_draws(keep)
    held_d, held_k = d[g.FIT:][keep], k[g.FIT:][keep]
    scopes = {'all': slice(None), 'first': slice(0, 1)}

    def flatten(value):
        return value.reshape(-1, *value.shape[2:])

    def split(value):
        return flatten(value[:g.FIT]), flatten(value[g.FIT:][keep])

    fit_rank, held_rank = split(rank)
    fit_a, held_a = split(a)
    fit_b, held_b = split(b)
    target = flatten((d + k)[:g.FIT])
    metrics, samples, energies = {}, {}, {}

    def record(name, fit, held):
        h = g.predict_dense(fit, held, fit_rank, held_rank, fit_a, fit_b, held_a, held_b, target, g.EXPERTS)
        g.require(np.isfinite(h).all(), f'Non-finite {name} boundary predictions')
        h = h.reshape(held_d.shape)
        metrics[name], samples[name] = {}, {}
        for scope, pos in scopes.items():
            metrics[name][scope], samples[name][scope] = measure(h[:, pos], held_d[:, pos], held_k[:, pos], boot)

    keys = ('x8', 'c7')
    fit_x, held_x = standardize(*(np.concatenate([split(vectors[key])[i] for key in keys], axis=1).astype(np.float64)
                                 for i in (0, 1)))
    gram = (fit_x.T @ fit_x) / len(fit_x) + RIDGE * np.eye(fit_x.shape[1])
    for name, basis in directions.items():
        projected = hidden @ basis
        fit, held = split(projected)
        if name == 'null':
            null_energy = float(np.vdot(projected, projected))
            record('null_raw', fit, held)
        fit, held = conditional_residuals(fit_x, held_x, fit, held, gram)
        energies[name] = float(np.mean(np.einsum('nd,nd->n', held, held)))
        record(name, fit, held)
        if name == 'null':
            width = basis.shape[1]
            shifted = (np.roll(features.reshape(-1, g.POSITIONS, width), SHIFT, axis=0).reshape(-1, width)
                       for features in (fit, held))
            record('null_shift', *shifted)
        del projected, fit, held
    for name in keys:
        record(name, *(values.astype(np.float64) for values in split(vectors[name])))
    record('ones', np.ones((len(fit_rank), 1)), np.ones((len(held_rank), 1)))

    contrasts = {f'null_minus_{name}': {
        scope: paired_contrast(metrics['null'][scope], metrics[name][scope],
                               samples['null'][scope], samples[name][scope]) for scope in scopes} for name in CONTROLS}
    total_energy = float(np.einsum('ntd,ntd->', hidden, hidden, dtype=np.float64))
    g.require(np.isfinite(total_energy) and total_energy > 0, 'Invalid total shared activation energy')
    return dict(fit_rows=g.FIT, fit_positions=len(fit_rank), held_rows_before_filter=len(keep),
                held_rows_kept=int(keep.sum()), held_rows_removed=int((~keep).sum()),
                held_positions=len(held_rank), removed_packed_row_indices=(g.FIT + np.flatnonzero(~keep)).tolist(),
                null_activation_energy_fraction=null_energy / total_energy,
                conditional_residual_mean_squared_norm_held=energies, features=metrics, paired_contrasts=contrasts,
                bootstrap=dict(rows_per_block=g.BLOCK, draws=g.DRAWS, seed=g.SEED), ridge=RIDGE,
                random_basis_seed=BASIS_SEED, null_shift_rows=SHIFT, fit_target='d_plus_k')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('teacher', 'sources', 'weights', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--arm', choices=tuple(STEPS), required=True)
    args = parser.parse_args(argv)
    if os.path.lexists(args.output):
        raise FileExistsError(args.output)
    ids, rank, a, b, d, k, vectors = g.load(args.teacher, args.sources)
    with np.load(args.sources, allow_pickle=False) as sources:
        gate7 = sources['gate7']
    w1, w3, w2 = load_weights(args.weights, args.arm)
    hidden, error = reconstruct(vectors['x7'], vectors['c7'], gate7, w1, w3, w2)
    directions, svd = bases(w2.numpy())
    result = analyze(ids, rank, a, b, d, k, vectors, hidden, directions)
    result.update(teacher=str(args.teacher), sources=str(args.sources), weights=str(args.weights), arm=args.arm,
                  step=STEPS[args.arm], shared_stage=2, reconstruction_relative_frobenius_error=error, svd=svd,
                  sign='Positive h selects 124. Positive d is CE123 minus CE124.')
    encoded = json.dumps(result, indent=2, allow_nan=False) + '\n'
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(encoded)


if __name__ == '__main__':
    main()
