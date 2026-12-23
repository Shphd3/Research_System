"""Analyze a frozen V7 intervention panel with a fixed train/holdout split."""

import argparse
import json
from pathlib import Path

import numpy as np


ROWS, FIT_ROWS, BATCH, TARGETS, DIM = 256, 128, 8, 1023, 384
BLOCK = 8
RIDGE = .01
LAYERS = (4, 8, 9)
SOURCES = ('x', 'prev_x', 'prev_sh', 'prev_p')
DIAG_NAMES = ('s1', 's2', 's3', 'biased_margin_34', 'top3_weight_entropy', 'prev_shared_gate',
              'prev_shared_over_routed_norm', 'prev_shared_cos_x', 'prev_routed_cos_x', 'prev_x_cos_x')
ARMS = ('base', 'C4', 'P4', 'CP4', 'C8', 'P8', 'CP8', 'C9', 'P9', 'CP9')
FEATURES = ('gate', 'base', 'cheap', 'prev_x', 'prev_sh', 'prev_p', 'mul_x', 'mul_sh', 'mul_p')
MULTIPLIERS = dict(mul_x='prev_x', mul_sh='prev_sh', mul_p='prev_p')
CONTRASTS = tuple((name, 'base') for name in FEATURES if name != 'base') + (
    ('prev_sh', 'prev_x'), ('mul_sh', 'mul_x'), ('prev_sh', 'prev_p'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_panel(path):
    with (path / 'done.json').open(encoding='utf-8') as stream:
        done = json.load(stream)
    require((done['rows'], done['batch'], done['targets']) == (ROWS, BATCH, ROWS * TARGETS),
            'Expected 256 rows, batches of 8 and 1023 targets per row')
    require(tuple(done['layers']) == LAYERS and tuple(done['interventions']) == ARMS
            and tuple(done['diag_names']) == DIAG_NAMES, 'Unexpected layer, intervention or diagnostic order')
    require(tuple(done['active_expert_layers']) == tuple(range(10)), 'Unexpected active-expert layer order')
    row_indices = np.asarray(done['row_indices'])
    require(row_indices.shape == (ROWS,) and row_indices.dtype.kind in 'iu'
            and np.unique(row_indices).size == ROWS, 'Invalid sampler row indices')
    require(len(done['batches']) == ROWS // BATCH, 'Unexpected number of batches')
    files, active = [], []
    nll = np.empty((len(ARMS), ROWS, TARGETS), dtype=np.float32)
    for i, batch in enumerate(done['batches']):
        name = f'batch_{i:03d}.npz'
        require(batch['file'] == name and batch['rows'] == BATCH, f'Unexpected order or row count at {name}')
        file = path / name
        with np.load(file, allow_pickle=False) as archive:
            ids, loss, used = (archive[key] for key in ('ids', 'nll', 'active_experts'))
        require(ids.shape == (BATCH, TARGETS + 1) and ids.dtype.kind in 'iu', f'Invalid ids in {name}')
        require(loss.shape == (len(ARMS), BATCH, TARGETS) and loss.dtype == np.float32
                and np.isfinite(loss).all() and (loss >= 0).all(), f'Invalid target losses in {name}')
        require(used.shape == (10,) and used.dtype.kind in 'iu' and (used >= 3).all()
                and np.array_equal(used, batch['active_experts']), f'Invalid active expert counts in {name}')
        nll[:, i * BATCH:(i + 1) * BATCH] = loss
        files.append(file)
        active.append(used)
    return done, files, nll, np.stack(active)


def load_layer(files, layer_index):
    specs = {name: (DIM, np.float16) for name in SOURCES}
    specs.update(diag=(len(DIAG_NAMES), np.float32), selected=(3, np.int16))
    result = {key: np.empty((ROWS, TARGETS, width), dtype=dtype) for key, (width, dtype) in specs.items()}
    for i, path in enumerate(files):
        with np.load(path, allow_pickle=False) as archive:
            for key, (width, dtype) in specs.items():
                values = archive[key]
                require(values.shape == (len(LAYERS), BATCH, TARGETS, width) and values.dtype == dtype,
                        f'Invalid {key} array in {path.name}')
                layer = values[layer_index]
                require(np.isfinite(layer).all(), f'Non-finite {key} in {path.name}')
                result[key][i * BATCH:(i + 1) * BATCH] = layer
    require((result['selected'] >= 0).all() and (np.diff(np.sort(result['selected'], axis=-1), axis=-1) != 0).all(),
            'Expected three distinct nonnegative expert IDs at every position')
    return result


def effects(nll, layer):
    base, shared, routed, both = (nll[ARMS.index(name)].astype(np.float64)
                                 for name in ('base', f'C{layer}', f'P{layer}', f'CP{layer}'))
    y = routed - base
    return dict(shared_delta=shared - base, target_y=y, joint_delta=both - base,
                interaction_z=(both - shared) - y)


def feature_matrix(layer, name):
    diagonal = layer['diag'][..., :5]
    x = layer['x']
    if name == 'gate':
        return diagonal
    if name == 'base':
        return np.concatenate((diagonal, x), axis=-1)
    if name == 'cheap':
        added = layer['diag'][..., 5:]
    elif name in MULTIPLIERS:
        added = np.multiply(x, layer[MULTIPLIERS[name]], dtype=np.float32)
    else:
        added = layer[name]
    return np.concatenate((diagonal, x, added), axis=-1)


def fit_ridge(x, y):
    width = x.shape[-1]
    x = x.reshape(-1, width)
    y = y.reshape(-1)
    center = x.mean(axis=0, dtype=np.float64)
    scale = x.std(axis=0, dtype=np.float64)
    constant = scale == 0.
    scale[constant] = 1.
    intercept = y.mean(dtype=np.float64)
    gram = np.zeros((width, width), dtype=np.float64)
    rhs = np.zeros(width, dtype=np.float64)
    for start in range(0, len(y), BLOCK * TARGETS):
        sl = slice(start, start + BLOCK * TARGETS)
        z = ((x[sl] - center) / scale).astype(np.float32)
        z[:, constant] = 0.
        gram += z.T @ z
        rhs += z.T @ (y[sl] - intercept).astype(np.float32)
    gram.flat[::width + 1] += len(y) * RIDGE
    return center, scale, constant, intercept, np.linalg.solve(gram, rhs)


def predict_ridge(x, fitted):
    center, scale, constant, intercept, coef = fitted
    matrix = x.reshape(-1, x.shape[-1])
    prediction = np.empty(len(matrix), dtype=np.float64)
    for start in range(0, len(matrix), BLOCK * TARGETS):
        sl = slice(start, start + BLOCK * TARGETS)
        z = (matrix[sl] - center) / scale
        z[:, constant] = 0.
        prediction[sl] = z @ coef + intercept
    return prediction.reshape(x.shape[:-1])


def top_fifth(prediction):
    score = prediction.ravel()
    keep = (len(score) + 4) // 5
    ranked = np.lexsort((np.arange(len(score)), -score))
    selected = np.zeros(len(score), dtype=bool)
    selected[ranked[:keep]] = True
    return selected.reshape(prediction.shape)


def block_weights(draws, seed):
    nblocks = (ROWS - FIT_ROWS) // BLOCK
    return np.random.default_rng(seed).multinomial(nblocks, np.full(nblocks, 1. / nblocks), size=draws)


def ratio(values, mask, weights, block=BLOCK):
    """Compute a weighted mean for the original positions and for each block draw."""
    counts = mask.reshape(-1, block * values.shape[1]).sum(axis=1, dtype=np.int64)
    sums = np.where(mask, values, 0.).reshape(len(counts), -1).sum(axis=1, dtype=np.float64)
    denominators = weights @ counts
    require(counts.sum() > 0 and (denominators > 0).all(), 'Empty original or bootstrap denominator')
    return float(sums.sum() / counts.sum()), (weights @ sums) / denominators


def interval(mean, draws):
    lo, hi = np.quantile(draws, (.025, .975))
    return dict(mean=float(mean), lo=float(lo), hi=float(hi))


def difference(lhs, rhs):
    return interval(lhs[0] - rhs[0], lhs[1] - rhs[1])


def route_summary(layer):
    ids = layer['selected'][FIT_ROWS:]
    counts = np.bincount(ids.ravel())
    present = np.flatnonzero(counts)
    probs = counts[present] / ids.size
    most_used = present[np.lexsort((present, -counts[present]))[:3]]
    coverage = counts[most_used] / ids.size
    diag = layer['diag'][FIT_ROWS:, :, :5].mean(axis=(0, 1), dtype=np.float64)
    return dict(diag_means=dict(zip(DIAG_NAMES[:5], diag.tolist(), strict=True)), selections=ids.size,
                effective_experts=float(np.exp(-np.sum(probs * np.log(probs)))),
                most_used_expert_ids=most_used.tolist(), most_used_counts=counts[most_used].tolist(),
                most_used_fractions=coverage.tolist(), top3_coverage=float(coverage.sum()))


def analyze_layer(layer, shifts, weights):
    target = shifts['target_y']
    y = target[FIT_ROWS:]
    observed = np.ones(y.shape, dtype=bool)
    effect_stats = {name: interval(*ratio(value[FIT_ROWS:], observed, weights)) for name, value in shifts.items()}
    fit_avg = float(target[:FIT_ROWS].mean(dtype=np.float64))
    constant_mse = float(np.square(y - fit_avg).mean(dtype=np.float64))
    require(constant_mse > 0., 'Holdout R2 has zero mean-predictor MSE')
    models, paired = {}, {}
    for name in FEATURES:
        x = feature_matrix(layer, name)
        fitted = fit_ridge(x[:FIT_ROWS], target[:FIT_ROWS])
        prediction = predict_ridge(x[FIT_ROWS:], fitted)
        del x
        require(np.isfinite(prediction).all(), f'Non-finite predictions for {name}')
        selected = top_fifth(prediction)
        mse = ratio(np.square(prediction - y), observed, weights)
        selected_y = ratio(y, selected, weights)
        models[name] = dict(feature_width=fitted[0].size, mse=mse[0], r2=1. - mse[0] / constant_mse,
                            selected_targets=int(selected.sum()), selected_y_mean=selected_y[0])
        paired[name] = mse, selected_y
    contrasts = [dict(lhs=lhs, rhs=rhs, direction='lhs minus rhs',
                      mse=difference(paired[lhs][0], paired[rhs][0]),
                      selected_y=difference(paired[lhs][1], paired[rhs][1])) for lhs, rhs in CONTRASTS]
    return dict(effects=effect_stats, routing=route_summary(layer), fit_y_mean=fit_avg,
                fit_mean_predictor_holdout_mse=constant_mse, models=models, contrasts=contrasts)


def analyze(path, draws, seed):
    done, files, nll, active = load_panel(path)
    weights = block_weights(draws, seed)
    results = {}
    for i, layer in enumerate(LAYERS):
        results[f'L{layer}'] = analyze_layer(load_layer(files, i), effects(nll, layer), weights)
    features = dict(gate='diag[:5]', base='gate + x', cheap='base + diag[5:]',
                    prev_x='base + prev_x', prev_sh='base + prev_sh', prev_p='base + prev_p',
                    mul_x='base + x*prev_x', mul_sh='base + x*prev_sh', mul_p='base + x*prev_p')
    return dict(source=dict(path=str(path.resolve()), parent=done['parent'], parent_step=done['parent_step'],
                            row_indices=done['row_indices'], batch_files=[file.name for file in files]),
                config=dict(rows=ROWS, fit_rows=[0, FIT_ROWS], holdout_rows=[FIT_ROWS, ROWS],
                            targets_per_row=TARGETS, fit_targets=FIT_ROWS * TARGETS,
                            holdout_targets=(ROWS - FIT_ROWS) * TARGETS, layers=LAYERS, arms=ARMS,
                            diag_names=DIAG_NAMES, features=features, ridge_per_fit_target=RIDGE,
                            scaling='Fit-only column mean and population std; constant columns zero',
                            selection='Ceil of top 20 percent on fixed holdout; flat index breaks ties',
                            bootstrap=dict(draws=draws, row_block=BLOCK, seed=seed, quantiles=[.025, .975],
                                           paired=True, holdout_membership_fixed=True)),
                mean_active_experts_by_loop=dict(zip(map(str, done['active_expert_layers']),
                                                     active.mean(axis=0).tolist(), strict=True)), layers=results)


def positive(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--draws', type=positive, default=4000)
    parser.add_argument('--seed', type=int, default=20261221)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    report = analyze(args.input, args.draws, args.seed)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
