"""Predict finite-update transfer with both features held out of each fit."""
import argparse
import csv
from itertools import combinations_with_replacement
import os
from pathlib import Path
import shutil
import sys

if __name__ == '__main__':
    for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[variable] = '1'

import numpy as np
import scipy
from scipy.stats import rankdata, t

FOLDS = 6
RIDGE = .05
ETAS = (.01, .03, .09)
SUBSETS = ('all', 'clean', 'no_switch')
ADDITIONS = ('cooccurrence', 'geometry', 'sae', 'random', 'hidden', 'pca', 'scores', 'utility', 'gradient')
SIMPLE = ('hidden', 'pca', 'scores', 'random')
MODELS = {
    'nuisance': (),
    **{name: (name,) for name in ADDITIONS},
    'simple': SIMPLE,
    'simple_sae': (*SIMPLE, 'geometry', 'sae', 'cooccurrence'),
    'simple_grad': (*SIMPLE, 'gradient'),
    'simple_util': (*SIMPLE, 'utility'),
    'full': ADDITIONS,
}


class EmptyCondition(ValueError):
    pass


def load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    for name, array in arrays.items():
        if array.dtype.kind in 'fciub':
            assert np.isfinite(array).all(), (path, name)
    return arrays


def read_collection(root, u):
    path = root / 'manifest.json'
    manifest_sha = u.sha(path)
    manifest = u.read(path)
    assert manifest['kind'] == 'v5_sae_step_transfer'
    u.check_files(root, manifest['files'])
    cfg = u.read(root / 'config.json')
    assert cfg == manifest['config'] and tuple(cfg['etas']) == ETAS
    calibration = u.read(root / 'calibration.json')
    assert calibration['passed'] and calibration['samples'] >= 8 and calibration['pair_mismatch'] == 0
    assert all(calibration['gradients'][group]['passed'] for group in cfg['groups'])
    assert u.read(root / 'model.json')['fingerprint'] == u.read(root / 'finish.json')['fingerprint'] == manifest['fingerprint']
    meta = load_arrays(root / 'meta.npz')
    m, n = cfg['m'], cfg['n']
    assert (int(meta['m']), int(meta['n'])) == (m, n)
    frequency = meta['dev_document_frequency']
    ranks = np.rint(np.linspace(17, 272, m)).astype(np.int64)
    np.testing.assert_array_equal(meta['rank'], ranks)
    order = np.lexsort((np.arange(len(frequency)), -frequency))
    np.testing.assert_array_equal(meta['feature'], order[ranks - 1])
    splits = {name: load_arrays(root / (name + '.npz')) for name in ('fit', 'source', 'target')}
    verify_samples(splits, meta['feature'], n)
    for name in ('config.json', 'calibration.json', 'model.json', 'finish.json', 'meta.npz',
                 'fit.npz', 'source.npz', 'target.npz', *(group + '.npz' for group in cfg['groups'])):
        assert name in manifest['files'], name
    assert u.sha(path) == manifest_sha
    return cfg, meta, splits, dict(tag=root.name, path=str(path), sha256=manifest_sha)


def verify_samples(splits, features, n):
    seen = [set(), set(), set()]
    for name, rows in splits.items():
        np.testing.assert_array_equal(rows['feature'], np.repeat(features, n))
        np.testing.assert_array_equal(rows['sample'], np.tile(np.arange(n), len(features)))
        index = rows['index']
        keys = (index['text'].tobytes(), index['tokens'].tobytes(), zip(index['shard'], index['line'], strict=True))
        text, tokens, locations = keys
        for values, known in zip((np.frombuffer(text, dtype='V32'), np.frombuffer(tokens, dtype='V32'), locations),
                                 seen, strict=True):
            ids = [v.tobytes() if isinstance(v, np.void) else v for v in values]
            unique = set(ids)
            assert len(ids) == len(unique) == len(features) * n and not (unique & known), name
            known.update(unique)
        assert ((16 <= rows['pos']) & (rows['pos'] <= 255)).all()
        assert (rows['activation'] > 0).all()
        np.testing.assert_allclose(rows['activation_check'], rows['activation'], atol=1e-5, rtol=2e-5)


def verify_group(block, target, m, n):
    shape = (m, len(ETAS), m * n)
    assert all(block[key].shape == shape for key in ('improvement', 'pair', 'switched', 'margin'))
    np.testing.assert_array_equal(block['etas'], ETAS)
    np.testing.assert_array_equal(block['baseline_pair'], target['pair'])
    np.testing.assert_allclose(block['before'], target['nll'], atol=3e-5, rtol=2e-6)
    np.testing.assert_allclose(block['baseline_margin'], target['margin'], atol=3e-5, rtol=2e-6)
    np.testing.assert_array_equal(block['switched'], block['pair'] != block['baseline_pair'][None, None, :])
    assert block['switched'].dtype == np.bool_ and ((0 <= block['pair']) & (block['pair'] < 6)).all()
    assert (block['margin'] >= 0).all() and (block['before'][None, None, :] - block['improvement'] >= 0).all()
    assert block['source_self_improvement'].shape == (m, len(ETAS), n)
    assert block['source_grad_norm'].shape == block['fit_grad_norm'].shape == (m,)
    assert (block['source_grad_norm'] >= 0).all() and (block['fit_grad_norm'] >= 0).all()
    assert block['fit_cosine'].shape == (m, m)
    zero = block['source_grad_norm'] == 0
    expected = (~zero)[:, None] * np.asarray(ETAS)
    applied = block['applied_norm']
    assert applied.shape == expected.shape and (applied[~zero] > 0).all()
    tolerance = 4 * np.finfo(np.float32).eps * (float(block['parameter_norm']) + np.asarray(ETAS))
    assert (np.abs(applied - expected) <= tolerance).all()
    assert not applied[zero].any() and not block['improvement'][zero].any() and not block['switched'][zero].any()
    assert not block['source_self_improvement'][zero].any()


def unit_rows(values):
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, norms, out=np.zeros_like(values), where=norms > 0)


def similarity(columns, name, vectors):
    unit = unit_rows(vectors)
    columns[name + '_cosine'] = unit @ unit.T
    columns[name + '_dot'] = vectors @ vectors.T


def build_design(fit, meta, fit_grad_norm, fit_cosine, hook):
    """All predictors come from DEV fit positions or the frozen DEV dictionary statistics."""
    m, n = int(meta['m']), int(meta['n'])
    features = meta['feature']
    columns, families = {}, {}

    def record(family, start):
        families[family] = tuple(columns)[start:]

    def mean(values):
        return np.asarray(values, dtype=np.float64).reshape(m, n, -1).mean(axis=1)

    def histogram(ids):
        counts = np.zeros((m, 8192), dtype=np.float64)
        np.add.at(counts, (np.repeat(np.arange(m), n), ids), 1 / n)
        return counts

    token_hist, target_hist = histogram(fit['token']), histogram(fit['target'])
    endpoints = {
        'doc_frequency': meta['dev_document_frequency'][features] / int(meta['dev_document_count']),
        'activation': mean(fit['activation'])[:, 0], 'pos': mean(fit['pos'])[:, 0],
        'nll': mean(fit['nll'])[:, 0],
        'token_log_count': mean(np.log1p(fit['token_count']))[:, 0],
        'target_log_count': mean(np.log1p(fit['target_count']))[:, 0],
        'token_repeated': mean(fit['token_repeated'])[:, 0],
        'target_in_prefix': mean(fit['target_in_prefix'])[:, 0],
        'fit_grad_norm': fit_grad_norm,
        'token_concentration': np.square(token_hist).sum(1),
        'target_concentration': np.square(target_hist).sum(1),
    }
    for name, values in endpoints.items():
        columns[name + '_source'] = np.broadcast_to(values[:, None], (m, m))
        columns[name + '_target'] = np.broadcast_to(values[None, :], (m, m))
        columns[name + '_absdiff'] = np.abs(values[:, None] - values[None, :])
    columns['token_hist_dot'] = token_hist @ token_hist.T
    columns['target_hist_dot'] = target_hist @ target_hist.T
    record('nuisance', 0)

    start = len(columns)
    joint = meta['dev_top16_gram'].astype(np.float64) / int(meta['dev_position_count'])
    p = joint.diagonal()
    independent = p[:, None] * p[None, :]
    variance = p * (1 - p)
    scale = np.sqrt(variance[:, None] * variance[None, :])
    phi_defined = scale > 0
    pmi_defined = (joint > 0) & (independent > 0)
    # Numeric basis columns and their definition indicators jointly encode undefined pairs.
    phi = np.divide(joint - independent, scale, out=np.zeros_like(joint), where=phi_defined)
    pmi = np.zeros_like(joint)
    pmi[pmi_defined] = np.log(joint[pmi_defined] / independent[pmi_defined])
    columns.update(dev_phi=phi, dev_phi_defined=phi_defined, dev_pmi=pmi, dev_pmi_defined=pmi_defined)
    record('cooccurrence', start)

    start = len(columns)
    for key in ('encoder', 'decoder'):
        similarity(columns, key, meta[key][features].astype(np.float64))
    record('geometry', start)
    for name in ('sae', 'random'):
        start = len(columns)
        values = fit[name + '_values']
        rows, slots = np.nonzero(values > 0)
        code = np.zeros((m, len(meta['encoder'])), dtype=np.float64)
        np.add.at(code, (rows // n, fit[name + '_idx'][rows, slots]), values[rows, slots] / n)
        similarity(columns, name, code)
        record(name, start)

    hidden = fit[hook].astype(np.float64)
    center = hidden.mean(0)
    centered = hidden - center
    _, basis = np.linalg.eigh(centered.T @ centered)
    components = basis[:, -16:][:, ::-1]
    for name, vectors in (('hidden', mean(hidden)), ('pca', mean(centered @ components))):
        start = len(columns)
        similarity(columns, name, vectors)
        record(name, start)
    for name, key in (('scores', 'scores'), ('utility', 'pair_nll')):
        start = len(columns)
        values = fit[key].astype(np.float64)
        similarity(columns, name, mean(values - values.mean(1, keepdims=True)))
        record(name, start)
    start = len(columns)
    columns['fit_gradient_cosine'] = fit_cosine
    record('gradient', start)
    names = tuple(columns)
    design = np.stack(tuple(columns.values()), axis=-1).astype(np.float64)
    assert np.isfinite(design).all()
    index = {name: i for i, name in enumerate(names)}
    model_columns = {name: [index[key] for family in ('nuisance', *extra) for key in families[family]]
                     for name, extra in MODELS.items()}
    return design, names, model_columns, center, components


def clean_positions(source, target, m, n):
    """The same source-i exclusion test is applied to every target position."""
    current = source['token'].reshape(m, n)
    labels = source['target'].reshape(m, n)
    return np.stack([~np.isin(target['token'], current[i]) & ~np.isin(target['target'], labels[i])
                     for i in range(m)]).reshape(m, m, n)


def condition_values(improvement, switched, clean, subset):
    if subset == 'all':
        keep, minimum = np.ones_like(switched, dtype=bool), 1
    elif subset == 'clean':
        keep, minimum = clean, 8
    else:
        assert subset == 'no_switch'
        keep, minimum = ~switched, 1
    count = keep.sum(-1)
    good = count >= minimum
    means = np.full(count.shape, np.nan, dtype=np.float64)
    np.divide(np.where(keep, improvement, 0).sum(-1, dtype=np.float64), count, out=means, where=good)
    return means, count, keep & good[..., None]


def blocks(m):
    fold = np.arange(m) % FOLDS
    source, target = np.indices((m, m))
    distinct = source != target
    for a, b in combinations_with_replacement(range(FOLDS), 2):
        hold = (fold == a) | (fold == b)
        test = ((fold[:, None] == a) & (fold[None, :] == b)) | ((fold[:, None] == b) & (fold[None, :] == a))
        train = ~hold[:, None] & ~hold[None, :]
        yield a, b, train & distinct, test & distinct


def ridge_predict(x, y, test):
    center = x.mean(0)
    scale = x.std(0)
    active = (x.max(0) != x.min(0))
    z = (x[:, active] - center[active]) / scale[active]
    intercept = y.mean()
    penalty = len(y) * RIDGE * np.eye(z.shape[1])
    weights = np.linalg.solve(z.T @ z + penalty, z.T @ (y - intercept))
    estimate = intercept + ((test[:, active] - center[active]) / scale[active]) @ weights
    return estimate, int(active.sum())


def cross_validate(design, y, model_columns):
    eligible = np.isfinite(y) & ~np.eye(len(y), dtype=bool)
    if not eligible.any():
        raise EmptyCondition('No eligible directed off-diagonal edges')
    oof = {name: np.full(y.shape, np.nan) for name in ('train_mean', *model_columns)}
    block_id = np.full(y.shape, -1, dtype=np.int64)
    details = []
    for number, (a, b, train, test) in enumerate(blocks(len(y))):
        train, test = train & eligible, test & eligible
        if not test.any():
            continue
        if not train.any():
            raise EmptyCondition(f'Fold pair {(a, b)} has test edges but no eligible training edges')
        assert (block_id[test] == -1).all()
        block_id[test] = number
        actual = y[test]
        baseline = float(y[train].mean())
        oof['train_mean'][test] = baseline
        baseline_loss = np.square(actual - baseline).mean()
        details.append(dict(fold_a=a, fold_b=b, predictor='train_mean', train_n=int(train.sum()),
                            test_n=len(actual), active_columns=0, mse=float(baseline_loss), train_mean=baseline))
        x_train, x_test = design[train], design[test]
        for name, cols in model_columns.items():
            pred, active = ridge_predict(x_train[:, cols], y[train], x_test[:, cols])
            oof[name][test] = pred
            details.append(dict(fold_a=a, fold_b=b, predictor=name, train_n=int(train.sum()),
                                test_n=len(actual), active_columns=active,
                                mse=float(np.square(actual - pred).mean()), train_mean=baseline))
    np.testing.assert_array_equal(block_id >= 0, eligible)
    assert all(np.isfinite(values[eligible]).all() for values in oof.values())
    return oof, eligible, block_id, details


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def spearman(a, b):
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def jackknife_interval(estimate, replicates):
    if estimate is None or len(replicates) < 2 or any(value is None for value in replicates):
        return None, None
    values = np.asarray(replicates)
    se = np.sqrt((len(values) - 1) * np.square(values - values.mean()).mean())
    half = t.ppf(.975, len(values) - 1) * se
    return float(estimate - half), float(estimate + half)


def metrics(y, predictions, mask):
    source, target = np.nonzero(mask)
    actual = y[mask]
    pred = {key: values[mask] for key, values in predictions.items()}
    squared = {key: np.square(actual - values) for key, values in pred.items()}
    baseline_mse = squared['train_mean'].mean()
    rows = []
    for name, values in pred.items():
        error = squared[name]
        quantile = len(actual) // 4
        order = np.argsort(values, kind='stable')
        spread = float(actual[order[-quantile:]].mean() - actual[order[:quantile]].mean()) if quantile and np.ptp(values) else None
        row = dict(predictor=name, n=len(actual), y_mean=float(actual.mean()), y_sd=float(actual.std()),
                   mse=float(error.mean()), r2=ratio(baseline_mse - error.mean(), baseline_mse),
                   spearman=spearman(values, actual), sign_agreement=float((np.sign(values) == np.sign(actual)).mean()),
                   positive_sign_rate=ratio(((actual > 0) & (values > 0)).sum(), (actual > 0).sum()),
                   negative_sign_rate=ratio(((actual < 0) & (values < 0)).sum(), (actual < 0).sum()),
                   observed_positive_rate=float((actual > 0).mean()), observed_negative_rate=float((actual < 0).mean()),
                   predicted_positive_rate=float((values > 0).mean()), predicted_negative_rate=float((values < 0).mean()),
                   top_bottom=float(spread) if spread is not None else None)
        for reference in ('nuisance', 'simple'):
            gain = squared[reference] - error
            delta = ratio(gain.sum(), squared['train_mean'].sum())
            replicates = []
            for node in np.union1d(source, target):
                retained = (source != node) & (target != node)
                replicates.append(ratio(gain[retained].sum(), squared['train_mean'][retained].sum()))
            low, high = jackknife_interval(delta, replicates)
            row.update({f'delta_r2_{reference}': delta, f'delta_r2_{reference}_lo': low,
                        f'delta_r2_{reference}_hi': high})
        rows.append(row)
    return rows


def diagonal(improvement, keep, switched, self_improvement, features):
    m, _, n = improvement.shape
    rows = []
    for j, feature in enumerate(features):
        other = keep[:, j].copy()
        other[j] = False
        controls = other.sum(0)
        match = keep[j, j] & (controls > 0)
        values = improvement[j, j, match] - (
            np.where(other[:, match], improvement[:, j, match], 0).sum(0, dtype=np.float64) / controls[match])
        rows.append(dict(feature=int(feature), eligible_diagonal=int(keep[j, j].sum()), n=int(match.sum()),
                         available=n, control_edges=int(controls[match].sum()),
                         positive=int((values > 0).sum()), negative=int((values < 0).sum()),
                         effect=float(values.mean()) if len(values) else None,
                         diagonal_switch_rate=float(switched[j, j].mean()),
                         matched_switch_rate=float(switched[j, j, match].mean()) if len(values) else None,
                         source_self_improvement=float(self_improvement[j].mean(dtype=np.float64))))
    values = np.asarray([row['effect'] for row in rows if row['effect'] is not None])
    if not len(values):
        raise EmptyCondition('No diagonal positions have an eligible same-position control')
    effect = float(values.mean())
    replicates = [(values.sum() - value) / (len(values) - 1) for value in values] if len(values) > 1 else []
    low, high = jackknife_interval(effect, replicates)
    summary = dict(features=len(values), feature_total=m, n=sum(row['n'] for row in rows),
                   eligible_diagonal=sum(row['eligible_diagonal'] for row in rows), available=m * n,
                   positive=sum(row['positive'] for row in rows), negative=sum(row['negative'] for row in rows),
                   positive_features=int((values > 0).sum()), negative_features=int((values < 0).sum()),
                   effect=effect, effect_lo=low, effect_hi=high,
                   diagonal_switch_rate=float(np.mean([row['diagonal_switch_rate'] for row in rows])),
                   source_self_improvement=float(self_improvement.mean(dtype=np.float64)))
    summary['coverage'] = summary['n'] / summary['available']
    return summary, rows


def raw_correlations(design, names, y, mask):
    columns = {name: design[..., k] for k, name in enumerate(names)}
    for name, values in columns.items():
        valid = mask
        if name in ('dev_phi', 'dev_pmi'):
            valid = mask & columns[name + '_defined'].astype(bool)
        yield dict(column=name, n=int(valid.sum()), spearman=spearman(values[valid], y[valid]))


def analyze_group(dest, identity, cfg, meta, splits, group, block, append):
    m, n = cfg['m'], cfg['n']
    verify_group(block, splits['target'], m, n)
    fit = splits['fit']
    design, names, model_cols, center, components = build_design(fit, meta, block['fit_grad_norm'],
                                                                  block['fit_cosine'], cfg['hook'])
    clean = clean_positions(splits['source'], splits['target'], m, n)
    np.savez_compressed(dest / (group + '_design.npz'), design=design, columns=names,
                        feature=meta['feature'], rank=meta['rank'], fold=np.arange(m) % FOLDS,
                        pca_center=center, pca_components=components, clean=clean,
                        **{'cols_' + name: cols for name, cols in model_cols.items()})
    for index, eta in enumerate(ETAS):
        improvement = block['improvement'][:, index].reshape(m, m, n)
        switched = block['switched'][:, index].reshape(m, m, n)
        for subset in SUBSETS:
            key = dict(identity, group=group, eta=eta, primary_eta=eta == .03, subset=subset)
            y, counts, keep = condition_values(improvement, switched, clean, subset)
            try:
                predictions, valid, block_id, folds = cross_validate(design, y, model_cols)
                diag_summary, diag_rows = diagonal(improvement, keep, switched,
                                                   block['source_self_improvement'][:, index], meta['feature'])
            except EmptyCondition as error:
                raise EmptyCondition(dict(key, detail=str(error))) from error
            base = dict(key, target_positions=int(counts[valid].sum()),
                        switch_rate_all=float(switched[valid].mean()),
                        switch_rate_subset=float(switched[valid][keep[valid]].mean()))
            append('summary', base, metrics(y, predictions, valid))
            append('folds', key, folds)
            append('correlations', key, raw_correlations(design, names, y, valid))
            append('diagonal_summary', key, [diag_summary])
            append('diagonal_features', key, diag_rows)
            np.savez_compressed(dest / f'{group}_eta{index}_{subset}.npz', eta=eta, y=y, count=counts,
                                position_keep=keep, valid=valid, block=block_id, **predictions)


def run(destination, tags):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import universal as u

    assert len(tags) == len(set(tags)) and tags
    assert all(Path(name).name == name and name not in ('', '.', '..') for name in (destination, *tags))
    root = u.ROOT / 'analysis'
    output = root / destination
    output.mkdir()
    source = Path(__file__).resolve()
    source_sha = u.sha(source)
    shutil.copyfile(source, output / source.name)
    assert u.sha(output / source.name) == source_sha
    settings = dict(tags=tags, command=sys.argv, python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                    ridge=RIDGE, folds=FOLDS, primary_eta=.03, clean_min=8,
                    pca='Global unsupervised basis on selected DEV fit document states only',
                    nuisance_concentration='Sum of squared empirical token probabilities',
                    utility='Mean centered pair NLL vectors',
                    cooccurrence='Positive DEV Top-16 position incidence. Undefined phi/PMI use a definition flag and zero-valued basis column.',
                    interval='95% t jackknife, delete each feature and its incident edges for fixed OOF gain. Diagonal intervals delete one feature effect.',
                    diagonal='Equal feature weight. Each effect contrasts the same target positions with eligible other sources.',
                    missing='CSV null is empty. NPZ NaN means no eligible edge or no OOF prediction.',
                    top_bottom='Floor(N/4) at each end, stable source-major tie order, blank for constant prediction')
    u.save(output / 'settings.json', settings)
    inputs = []

    def append(name, key, rows):
        path = output / (name + '.csv')
        first = not path.exists()
        with path.open('a', newline='') as handle:
            writer = None
            for row in rows:
                combined = dict(key, **row)
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(combined))
                    if first:
                        writer.writeheader()
                writer.writerow(combined)

    try:
        for tag in tags:
            path = root / tag
            cfg, meta, splits, provenance = read_collection(path, u)
            inputs.append(provenance)
            u.save(output / 'inputs.json', inputs)
            identity = dict(tag=tag, lm=cfg['lm'], seed=cfg['seed'], hook=cfg['hook'], draw=cfg['draw'])
            dest = output / tag
            dest.mkdir()
            for group in cfg['groups']:
                block = load_arrays(path / (group + '.npz'))
                analyze_group(dest, identity, cfg, meta, splits, group, block, append)
                print(tag, group, flush=True)
    except EmptyCondition as error:
        u.save(output / 'failure.json', error.args[0])
        raise
    assert u.sha(source) == source_sha
    for item in inputs:
        assert u.sha(item['path']) == item['sha256']
    u.seal(output, dict(kind='v5_sae_transfer_prediction', settings=settings, inputs=inputs,
                        source_sha256=source_sha))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination')
    parser.add_argument('tags', nargs='+')
    args = parser.parse_args()
    run(args.destination, args.tags)
