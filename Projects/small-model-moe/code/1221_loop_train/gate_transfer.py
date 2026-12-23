"""Measure cross-document transfer of one frozen boundary-gate direction."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


FIT, HELD, POSITIONS, PREFIX, DIM, EXPERTS = 2048, 1024, 16, 128, 384, 224
ACTIONS = ('123', '12', '1', '13', '14', '124', 'reuse')
BLOCK, DRAWS, SEED = 8, 2000, 121821


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(teacher_path, sources_path):
    shape = (FIT + HELD, POSITIONS)
    with (np.load(teacher_path, allow_pickle=False) as teacher,
          np.load(sources_path, allow_pickle=False) as sources):
        ids, rank = teacher['ids'], teacher['rank']
        other_ids, other_rank = sources['ids'], sources['rank8']
        require(ids.shape == (shape[0], PREFIX + POSITIONS + 1) and ids.dtype.kind in 'iu'
                and other_ids.dtype.kind in 'iu' and np.array_equal(ids, other_ids), 'Input token IDs differ or have invalid layout')
        require(rank.shape == (*shape, 4) and rank.dtype.kind in 'iu' and other_rank.dtype.kind in 'iu'
                and np.array_equal(rank, other_rank), 'Candidate ranks 1 through 4 differ or have invalid layout')
        require(((0 <= rank) & (rank < EXPERTS)).all()
                and (np.diff(np.sort(rank, axis=-1), axis=-1) != 0).all(), 'Invalid candidate expert IDs')
        actions = teacher['actions']
        require(actions.shape == (len(ACTIONS),) and np.array_equal(actions, ACTIONS), 'Unexpected action column order')
        losses = []
        for key in ('nll', 'kl'):
            value = teacher[key]
            require(value.shape == (*shape, len(ACTIONS)) and np.isfinite(value).all(), f'Invalid {key} array')
            losses.append(value)
        nll, kl = losses
        a, b = ACTIONS.index('123'), ACTIONS.index('124')
        d = nll[..., a].astype(np.float64) - nll[..., b]
        k = kl[..., b].astype(np.float64) - kl[..., a]
        names, cheap = teacher['cheap_names'], teacher['cheap']
        require(names.ndim == 1 and names.dtype.kind == 'U' and np.unique(names).size == names.size
                and cheap.shape == (*shape, names.size) and np.isfinite(cheap).all(), 'Invalid cheap feature columns')
        columns = {name: i for i, name in enumerate(names)}
        a, b = boundary_slopes(*(cheap[..., columns[key]].astype(np.float64) for key in ('s3', 's4', 'b3', 'b4')))
        vectors = {key: archive[field] for key, archive, field in
                   (('x8', teacher, 'hidden'), ('x7', sources, 'x7'), ('c7', sources, 'c7'))}
        for key, value in vectors.items():
            require(value.shape == (*shape, DIM) and value.dtype in (np.float16, np.float32, np.float64)
                    and np.isfinite(value).all(), f'Invalid {key} representation')
    return ids, rank[..., 2:].astype(np.int64), a, b, d, k, vectors


def boundary_slopes(s3, s4, b3, b4):
    mass = s3 + s4
    require(((s3 >= 0) & (s3 <= 1) & (s4 >= 0) & (s4 <= 1) & (mass > 0) & (b3 >= b4)).all(),
            'Invalid sigmoid scores or biased boundary order')
    p = 1 / (1 + np.exp(-2 * (b3 - b4) / mass))
    scale = 2 * p * (1 - p) / mass
    return scale * s3 * (1 - s3), scale * s4 * (1 - s4)


def keep_held_rows(fit, held, prefix=PREFIX, positions=POSITIONS):
    """Reject a held row if any of its windows occurs at any fit position."""
    windows = {row[j + 1:j + prefix + 1].tobytes() for row in fit for j in range(positions)}
    return np.array([all(row[j + 1:j + prefix + 1].tobytes() not in windows for j in range(positions))
                     for row in held], dtype=bool)


def predict_dense(fit_x, test_x, fit_rank, test_rank, fit_a, fit_b, test_a, test_b, target, experts):
    table = np.zeros((experts, fit_x.shape[-1]), dtype=np.float64)
    np.add.at(table, fit_rank[:, 0], fit_x * (target * fit_a)[:, None])
    np.add.at(table, fit_rank[:, 1], -fit_x * (target * fit_b)[:, None])
    table /= len(target)
    c = np.einsum('nd,nd->n', test_x, table[test_rank[:, 0]])
    d = np.einsum('nd,nd->n', test_x, table[test_rank[:, 1]])
    return test_a * c - test_b * d


def predict_tokens(fit_ids, test_ids, fit_rank, test_rank, fit_a, fit_b, test_a, test_b, target, experts):
    fit_keys = fit_ids[:, None].astype(np.int64) * experts + fit_rank
    keys, inverse = np.unique(fit_keys.ravel(), return_inverse=True)
    table = np.zeros(len(keys), dtype=np.float64)
    np.add.at(table, inverse.reshape(-1, 2), target[:, None] * np.column_stack((fit_a, -fit_b)))
    test_keys = test_ids[:, None].astype(np.int64) * experts + test_rank
    index = np.searchsorted(keys, test_keys)
    present = index < len(keys)
    present[present] = keys[index[present]] == test_keys[present]
    values = np.zeros(test_keys.shape, dtype=np.float64)
    values[present] = table[index[present]] / len(target)
    return test_a * values[:, 0] - test_b * values[:, 1]


def rms_rows(x):
    scale = np.sqrt(np.mean(x * x, axis=-1, keepdims=True))
    return np.divide(x, scale, out=np.zeros_like(x), where=scale != 0)


def residual(x, c):
    energy = np.einsum('...d,...d->...', c, c)
    dot = np.einsum('...d,...d->...', x, c)
    coef = np.divide(dot, energy, out=np.zeros_like(dot), where=energy != 0)
    return x - coef[..., None] * c


def representations(vectors):
    x8, x7, c7 = (vectors[key].astype(np.float64) for key in ('x8', 'x7', 'c7'))
    a, b = x8[:FIT], x8[FIT:]
    constant = np.ones((*x8.shape[:2], 1), dtype=np.float64)
    yield 'ones', constant[:FIT], constant[FIT:]
    yield 'x8', a, b
    center = a.mean(axis=(0, 1))
    yield 'x8_centered', a - center, b - center
    yield 'x7', x7[:FIT], x7[FIT:]
    yield 'c7', c7[:FIT], c7[FIT:]
    yield 'rms_difference', rms_rows(a) - rms_rows(x7[:FIT]), rms_rows(b) - rms_rows(x7[FIT:])
    yield 'x8_residual_c7', residual(a, c7[:FIT]), residual(b, c7[FIT:])
    yield 'c7_shifted', np.roll(c7[:FIT], 17, axis=0), np.roll(c7[FIT:], 17, axis=0)


def block_draws(keep, block=BLOCK, draws=DRAWS, seed=SEED):
    blocks = (len(keep) + block - 1) // block
    row_blocks = np.flatnonzero(keep) // block
    weights = np.random.default_rng(seed).multinomial(blocks, np.full(blocks, 1 / blocks), size=draws)
    sampled_rows = weights @ np.bincount(row_blocks, minlength=blocks)
    require((sampled_rows > 0).all(), 'A bootstrap draw has no retained held rows')
    return weights, row_blocks, sampled_rows


def sampled_means(values, boot):
    weights, row_blocks, sampled_rows = boot
    sums = np.zeros((weights.shape[1], values.shape[-1]), dtype=np.float64)
    np.add.at(sums, row_blocks, values.sum(axis=1))
    return (weights @ sums) / (sampled_rows * values.shape[1])[:, None]


def normalized(value, scale):
    return np.divide(value, scale, out=np.zeros_like(value), where=scale != 0)


def interval(values):
    lo, hi = np.quantile(values, (.025, .975))
    return dict(lo=float(lo), hi=float(hi))


def measure(h, d, k, boot):
    switched = h > 0
    centered = d + k
    terms = np.stack((h * d, h * centered, h * h, d * switched), axis=-1)
    mean_hd, mean_hcenter, square_h, gain = terms.mean(axis=(0, 1))
    rms = np.sqrt(square_h)
    boot_hd, boot_hcenter, boot_h2, boot_gain = sampled_means(terms, boot).T
    boot_rms = np.sqrt(boot_h2)
    count = int(switched.sum())
    return dict(mean_hd=float(mean_hd), mean_h_centered=float(mean_hcenter), rms_h=float(rms),
                normalized_hd=float(normalized(mean_hd, rms)),
                normalized_h_centered=float(normalized(mean_hcenter, rms)),
                cosine_to_d=float(normalized(mean_hd, rms * np.sqrt(np.mean(d * d)))),
                switch_count=count, switch_fraction=float(switched.mean()), gain=float(gain),
                switched_mean_d=float(d[switched].mean()) if count else None,
                switched_mean_k=float(k[switched].mean()) if count else None,
                ci95=dict(gain=interval(boot_gain), normalized_hd=interval(normalized(boot_hd, boot_rms)),
                          normalized_h_centered=interval(normalized(boot_hcenter, boot_rms)))), boot_gain


def baseline(d, k):
    return dict(n=d.size, mean_d=float(d.mean()), mean_k=float(k.mean()), mean_d_plus_k=float((d + k).mean()),
                mean_d_squared=float(np.mean(d * d)), mean_2k=float((2 * k).mean()),
                mean_2k_squared=float(np.mean((2 * k) ** 2)), oracle_gain=float(np.maximum(d, 0).mean()))


def analyze(ids, rank, a, b, d, k, vectors):
    keep = keep_held_rows(ids[:FIT], ids[FIT:])
    require(keep.any(), 'No held rows remain after prefix filtering')
    boot = block_draws(keep)

    def fit(values):
        return values[:FIT].reshape(-1, *values.shape[2:])

    def held(values):
        return values[FIT:][keep].reshape(-1, *values.shape[2:])

    inputs = (fit(rank), held(rank), fit(a), fit(b), held(a), held(b))
    held_d, held_k = d[FIT:][keep], k[FIT:][keep]
    scopes = {'all': slice(None), 'first': slice(0, 1)}
    teachers = {'d': fit(d), 'd_plus_k': fit(d + k)}
    results, gains = {}, {}

    def record(name, teacher, prediction):
        h = prediction.reshape(held_d.shape)
        results.setdefault(name, {})[teacher] = {}
        for scope, pos in scopes.items():
            metrics, samples = measure(h[:, pos], held_d[:, pos], held_k[:, pos], boot)
            results[name][teacher][scope] = metrics
            gains[name, teacher, scope] = samples

    for name, train_x, test_x in representations(vectors):
        x = train_x.reshape(-1, train_x.shape[-1])
        y = test_x[keep].reshape(-1, test_x.shape[-1])
        for teacher, target in teachers.items():
            record(name, teacher, predict_dense(x, y, *inputs, target, EXPERTS))
    token = ids[:, PREFIX:PREFIX + POSITIONS]
    for teacher, target in teachers.items():
        record('input_token', teacher, predict_tokens(fit(token), held(token), *inputs, target, EXPERTS))

    contrasts = {}
    for lhs, rhs in (('c7', 'c7_shifted'), ('x8', 'ones')):
        contrasts[f'{lhs}_minus_{rhs}'] = {
            teacher: {scope: dict(delta=results[lhs][teacher][scope]['gain'] - results[rhs][teacher][scope]['gain'],
                                  **interval(gains[lhs, teacher, scope] - gains[rhs, teacher, scope]))
                      for scope in scopes} for teacher in teachers}
    return dict(fit_rows=FIT, fit_positions=FIT * POSITIONS, held_rows_before_filter=len(keep),
                held_rows_kept=int(keep.sum()), held_rows_removed=int((~keep).sum()),
                removed_packed_row_indices=(FIT + np.flatnonzero(~keep)).tolist(),
                bootstrap=dict(rows_per_block=BLOCK, draws=DRAWS, seed=SEED),
                baseline={scope: baseline(held_d[:, pos], held_k[:, pos]) for scope, pos in scopes.items()},
                features=results, paired_gain_differences=contrasts)


def save_report(path, report):
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, prefix=f'.{path.name}.', delete=False) as tmp:
        staged = Path(tmp.name)
        try:
            json.dump(report, tmp, indent=2, allow_nan=False)
            tmp.write('\n')
            tmp.flush()
            os.link(staged, path)
        finally:
            staged.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('teacher', 'sources', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args(argv)
    if os.path.lexists(args.output):
        raise FileExistsError(args.output)
    report = analyze(*load(args.teacher, args.sources))
    report.update(teacher=str(args.teacher), sources=str(args.sources),
                  sign='Positive h selects 124. Positive d is CE123 minus CE124.')
    save_report(args.output, report)


if __name__ == '__main__':
    main()
