"""Report lexical transfer and prefix-only prediction from sealed T2 runs."""
import argparse
import csv
from pathlib import Path
import shutil
import sys

import numpy as np
import scipy
from scipy.stats import rankdata

import lex_pairs
from sae_predict import FOLDS, RIDGE, blocks, jackknife_interval, load_arrays, ratio, ridge_predict, unit_rows


HALVES = 100
WIDTH = 1024
GROUP_PREFIX = {'qk': ('last.attn.q_proj', 'last.attn.k_proj'), 'v': ('last.attn.v_proj',),
                'ffn': ('last.expert_w1', 'last.expert_w2'), 'router': ('last.router.weight',)}
SIMPLE = ('hidden', 'pca', 'random', 'scores')
ADDITIONS = ('F', 'G', 'pca', 'sae', 'random', 'scores', 'utility', 'fit_gradient', 'source_fit')
TRANSFER_MODELS = {'nuisance': (), **{name: (name,) for name in ADDITIONS}, 'simple': SIMPLE,
                   **{'simple_' + name: (*SIMPLE, name) for name in ('sae', 'utility', 'fit_gradient', 'source_fit')},
                   'full': (*ADDITIONS,)}
CLASS_MODELS = {name: (name,) for name in ('hidden', 'pca', 'sae', 'random', 'scores', 'metadata')}
CLASS_MODELS.update(simple=SIMPLE, simple_sae=(*SIMPLE, 'sae'))


def sealed(root, kind, files, u):
    path = root / 'manifest.json'
    sha = u.sha(path)
    manifest = u.read(path)
    assert manifest['kind'] == kind and set(files) <= manifest['files'].keys()
    u.check_files(root, manifest['files'])
    assert u.sha(path) == sha
    return manifest, dict(path=str(path), sha256=sha)


def load_pairs(root, dclm, u):
    names = tuple(name + '.npz' for name in lex_pairs.SPLITS)
    manifest, identity = sealed(root, 'v5_lexical_pairs', ('config.json', 'token_blocks.npy', *names), u)
    cfg = manifest['config']
    assert u.read(root / 'config.json') == cfg and tuple(cfg['line_range']) == (lex_pairs.START, lex_pairs.STOP)
    assert cfg['blocks'] >= FOLDS and cfg['n'] >= 2 and cfg['bin'] in lex_pairs.BINS
    assert lex_pairs._input_identity(dclm, u) == manifest['input']
    arrays = lex_pairs._load_inputs(dclm)
    assignment = lex_pairs.token_blocks(cfg['blocks'], np.random.default_rng(np.random.SeedSequence([cfg['seed'], 0])))
    np.testing.assert_array_equal(np.load(root / 'token_blocks.npy', allow_pickle=False), assignment)
    folds = {name: load_arrays(root / (name + '.npz')) for name in lex_pairs.SPLITS}
    lex_pairs.verify_samples(folds, *arrays, np.arange(lex_pairs.START, lex_pairs.STOP),
                             assignment, cfg['blocks'], cfg['n'], cfg['bin'])
    train, index = arrays[:2]
    lines = np.concatenate([folds[name]['line'] for name in lex_pairs.SPLITS])
    selected = index[lines]
    for key in ('text', 'tokens'):
        assert np.unique(selected[key]).size == len(lines)
        assert not np.isin(index[:lex_pairs.START][key], selected[key]).any()
    def locations(rows):
        return set(zip(rows['shard'].tolist(), rows['line'].tolist(), strict=True))
    assert len(locations(selected)) == len(lines) and not locations(selected) & locations(index[:lex_pairs.START])
    words = set(map(bytes, train[lines]))
    assert len(words) == len(lines) and words.isdisjoint(map(bytes, train[:lex_pairs.START]))
    return folds, cfg, identity, train, manifest['input']


def load_run(root, pairs, pair_cfg, train, u):
    cfg = u.read(root / 'config.json')
    groups = cfg['groups']
    assert groups and len(set(groups)) == len(groups) and set(groups) <= GROUP_PREFIX.keys()
    assert cfg['hook'] in ('F', 'G') and cfg['etas'] and all(np.isfinite(e) and e >= 0 for e in cfg['etas'])
    required = ('config.json', 'pairs.json', 'model.json', 'finish.json', 'calibration.json',
                *(name + '.npz' for name in (*lex_pairs.SPLITS, *groups)))
    manifest, identity = sealed(root, 'v5_lexical_step_transfer', required, u)
    assert cfg == manifest['config'] and (cfg['m'], cfg['n']) == (2 * pair_cfg['blocks'], pair_cfg['n'])
    assert manifest['pairs'] == u.read(root / 'pairs.json')
    assert manifest['fingerprint'] == u.read(root / 'model.json')['fingerprint'] == u.read(root / 'finish.json')['fingerprint']
    calibration = u.read(root / 'calibration.json')
    gradient = calibration['fit_gradient']
    assert gradient['passed'] and gradient['samples'] >= 8 and gradient['pair_mismatch'] == 0
    marks = np.asarray(gradient['fit_indices'])
    size = cfg['m'] * cfg['n']
    assert len(marks) == gradient['samples'] == len(np.unique(marks)) and ((0 <= marks) & (marks < size)).all()
    assert set(gradient['gradients']) == set(groups) and all(gradient['gradients'][g]['passed'] for g in groups)
    folds = {}
    for name in lex_pairs.SPLITS:
        check = calibration['forward'][name]
        assert check['samples'] == size and check['pair_mismatch'] == 0
        assert all(np.isfinite(check[key]) and check[key] >= 0 for key in ('max_logit_error', 'max_nll_error', 'max_score_error'))
        data = load_arrays(root / (name + '.npz'))
        for key, val in pairs[name].items():
            np.testing.assert_array_equal(data[key], val, err_msg=f'{name}.{key}')
        assert all(data[key].shape == (size, 256) for key in ('F', 'G', 'X'))
        assert data['scores'].shape == (size, 4)
        assert all(data[key].shape == (size,) for key in ('nll', 'pair', 'margin', 'token_repeated'))
        assert (data['nll'] >= 0).all() and (data['margin'] >= 0).all() and ((0 <= data['pair']) & (data['pair'] < 6)).all()
        for kind in ('sae', 'random'):
            idx, val = data[kind + '_idx'], data[kind + '_values']
            assert idx.shape == val.shape == (size, 16) and idx.dtype.kind in 'iu'
            assert ((0 <= idx) & (idx < WIDTH)).all() and (val >= 0).all()
            assert (np.diff(np.sort(idx, axis=1), axis=1) > 0).all()
        rows = train[data['line']]
        earlier = np.arange(rows.shape[1]) < data['pos'][:, None]
        np.testing.assert_array_equal(data['token_repeated'], ((rows == data['token'][:, None]) & earlier).any(1))
        if name == 'fit':
            assert data['pair_nll'].shape == (size, 6) and (data['pair_nll'] >= 0).all()
            np.testing.assert_allclose(data['pair_nll'][np.arange(size), data['pair']], data['nll'], atol=3e-5, rtol=2e-6)
        folds[name] = data
    return cfg, folds, manifest, identity


def verify_group(values, target, group, cfg):
    m, n, etas = cfg['m'], cfg['n'], np.asarray(cfg['etas'])
    shape = (m, len(etas), m * n)
    assert all(values[key].shape == shape for key in ('improvement', 'pair', 'switched', 'margin'))
    assert values['source_self_improvement'].shape == (m, len(etas), n)
    np.testing.assert_array_equal(values['etas'], etas)
    np.testing.assert_array_equal(values['baseline_pair'], target['pair'])
    for key, ref in (('before', 'nll'), ('baseline_margin', 'margin')):
        np.testing.assert_allclose(values[key], target[ref], atol=3e-5, rtol=2e-6)
    np.testing.assert_array_equal(values['switched'], values['pair'] != values['baseline_pair'])
    assert values['switched'].dtype == np.bool_ and ((0 <= values['pair']) & (values['pair'] < 6)).all()
    assert (values['margin'] >= 0).all() and (values['before'] - values['improvement'] >= 0).all()
    names = values['parameter_names'].tolist()
    prefixes = GROUP_PREFIX[group]
    assert names and len(set(names)) == len(names)
    for prefix in prefixes:
        assert any(name == prefix or name.startswith(prefix + '.') for name in names)
    assert all(any(name == prefix or name.startswith(prefix + '.') for prefix in prefixes) for name in names)
    assert int(values['parameter_count']) > 0 and float(values['parameter_norm']) >= 0
    for key in ('source_grad_norm', 'fit_grad_norm'):
        assert values[key].shape == (m,) and (values[key] >= 0).all()
    for key in ('fit_cosine', 'source_fit_cosine'):
        assert values[key].shape == (m, m) and (np.abs(values[key]) <= 1 + 3e-6).all()
    fit = values['fit_grad_norm'] > 0
    src = values['source_grad_norm'] > 0
    np.testing.assert_allclose(values['fit_cosine'].diagonal(), fit, atol=3e-6, rtol=0)
    np.testing.assert_allclose(values['fit_cosine'], values['fit_cosine'].T, atol=3e-6, rtol=0)
    assert not values['fit_cosine'][~fit].any()
    assert not values['source_fit_cosine'][~src].any() and not values['source_fit_cosine'][:, ~fit].any()
    expected = src[:, None] * etas
    applied = values['applied_norm']
    assert applied.shape == expected.shape
    active = expected > 0
    tolerance = 4 * np.finfo(np.float32).eps * (float(values['parameter_norm']) + etas)
    assert (np.abs(applied - expected) <= tolerance).all() and (applied[active] > 0).all()
    assert not applied[~active].any()
    for key in ('improvement', 'switched', 'source_self_improvement'):
        assert not values[key][~active].any()


def four_cells(change, switched, fixed):
    """Axes are source block, source state, target block, target state, sample."""
    keep = ~(switched[:, :1] | switched[:, 1:2]) if fixed else np.ones_like(switched[:, :1])
    count = keep.sum(-1)[:, 0]
    total = np.where(keep, change, 0).sum(-1, dtype=np.float64)
    cells = np.divide(total, count[:, None], out=np.full_like(total, np.nan), where=count[:, None] > 0)
    first = cells[:, 0, :, 0] - cells[:, 1, :, 0]
    repeat = cells[:, 1, :, 1] - cells[:, 0, :, 1]
    return cells, count, first, repeat, (first + repeat) / 2


def mean_or_none(values):
    available = values[np.isfinite(values)]
    return float(available.mean()) if available.size else None


def effect_rows(cells, count, first, repeat, d):
    b = len(d)
    source, target = np.indices(d.shape)
    names = {f'g{c}{s}': cells[:, c, :, s] for c in range(2) for s in range(2)}
    names.update(first=first, repeat=repeat, D=d)
    for diagonal in (False, True):
        use = (source == target) == diagonal
        strata = [('overall', -1, use)]
        for i in range(b):
            strata.extend((('source', i, use & (source == i)), ('target', i, use & (target == i))))
        for axis, block, mask in strata:
            row = dict(scope='same' if diagonal else 'different', axis=axis, block=block,
                       block_pairs=int(mask.sum()), complete_pairs=int(np.isfinite(d[mask]).sum()),
                       first_positions=int(count[..., 0][mask].sum()), repeat_positions=int(count[..., 1][mask].sum()),
                       first_pairs=int(np.isfinite(first[mask]).sum()), repeat_pairs=int(np.isfinite(repeat[mask]).sum()),
                       **{key: mean_or_none(val[mask]) for key, val in names.items()})
            replicate = [mean_or_none(d[mask & (source != i) & (target != i)]) for i in range(b)]
            row['D_lo'], row['D_hi'] = jackknife_interval(row['D'], replicate) if axis == 'overall' else (None, None)
            yield row


def pearson(a, b):
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def half_reliability(change, seed):
    b, _, _, _, n = change.shape
    rng = np.random.default_rng(seed)
    allowed = np.arange(b)[:, None] != np.arange(b)
    allowed = np.broadcast_to(allowed[:, None, :, None], change.shape[:-1])
    selection = np.empty((HALVES, b, n), dtype=np.int64)
    residual = np.empty((HALVES, 2, int(allowed.sum())))
    reports = []
    for k in range(HALVES):
        selection[k] = np.stack([rng.permutation(n) for _ in range(b)])
        for h, picks in enumerate(np.split(selection[k], [n // 2], axis=-1)):
            # Both states of a target block use the same held-out word-pair indices.
            avg = np.take_along_axis(change, picks[None, None, :, None, :], axis=-1).mean(-1, dtype=np.float64)
            col = np.where(allowed, avg, 0).sum((0, 1))
            others = (col - avg) / (2 * (b - 1) - 1)
            residual[k, h] = (avg - others)[allowed]
        reports.append(dict(draw=k, directed_cells=int(allowed.sum()), first_half=n // 2,
                            second_half=n - n // 2, pearson=pearson(*residual[k])))
    return reports, selection, residual


def dense_code(rows, name, width=WIDTH):
    idx, value = rows[name + '_idx'], rows[name + '_values']
    code = np.zeros((len(idx), width), dtype=np.float64)
    code[np.arange(len(idx))[:, None], idx] = value
    return code


def row_center(x):
    x = np.asarray(x, dtype=np.float64)
    return x - x.mean(1, keepdims=True)


def prefix_views(rows, hook):
    """All classifier inputs are functions of the visible prefix."""
    return dict(hidden=np.asarray(rows[hook], dtype=np.float64), scores=row_center(rows['scores']),
                sae=dense_code(rows, 'sae'), random=dense_code(rows, 'random'),
                metadata=np.column_stack((rows['pos'], np.log1p(rows['token_count']), rows['token_repeated'])))


def pca16(train):
    center = train.mean(0)
    centered = train - center
    _, basis = np.linalg.eigh(centered.T @ centered)
    return center, basis[:, -16:][:, ::-1]


def group_mean(x, b, n):
    return np.asarray(x, dtype=np.float64).reshape(b, 2, n, -1).mean(2)


def cosines(v):
    unit = unit_rows(v.reshape(-1, v.shape[-1]))
    return unit @ unit.T


def contrast(matrix, b):
    first, repeat = matrix.reshape(b, 2, b, 2).transpose(1, 0, 2, 3)
    return first - repeat


def transfer_columns(fit, views, data, hook, b, n):
    representations = {key: group_mean(views[key], b, n) for key in ('sae', 'random', 'scores')}
    representations.update(F=group_mean(fit['F'], b, n), G=group_mean(fit['G'], b, n),
                           utility=group_mean(-row_center(fit['pair_nll']), b, n))
    families = {key: contrast(cosines(val), b)[..., None] for key, val in representations.items()}
    families.update(hidden=families[hook], fit_gradient=contrast(data['fit_cosine'], b)[..., None],
                    source_fit=contrast(data['source_fit_cosine'], b)[..., None])
    nuisance = dict(position=fit['pos'], nll=fit['nll'], target_log_count=np.log1p(fit['target_count']),
                    current_log_count=np.log1p(fit['token_count']), current_repeat=fit['token_repeated'],
                    activation_norm=np.linalg.norm(fit['sae_values'], axis=-1))
    means = {key: group_mean(val, b, n)[..., 0] for key, val in nuisance.items()}
    means['fit_grad_norm'] = data['fit_grad_norm'].reshape(b, 2)
    shape = (b, b, 2)
    columns = {}
    for key, value in means.items():
        columns[key + '_source_difference'] = np.broadcast_to((value[:, 0] - value[:, 1])[:, None, None], shape)
        columns[key + '_target_mean'] = np.broadcast_to(value[None], shape)
    families['nuisance'] = np.stack(tuple(columns.values()), axis=-1)
    return families, tuple(columns)


def transfer_design(fit, views, data, hook, b, n):
    families, nuisance_names = transfer_columns(fit, views, data, hook, b, n)
    hidden = views['hidden']
    keys = ('nuisance', *ADDITIONS)
    names = (*nuisance_names, *ADDITIONS)
    offset = len(nuisance_names)
    index = {key: [offset + j] for j, key in enumerate(ADDITIONS)}
    index['hidden'] = index[hook]
    model_cols = {name: np.asarray([*range(offset), *(i for key in extra for i in index[key])])
                  for name, extra in TRANSFER_MODELS.items()}
    designs, centers, bases, train_masks, test_masks = [], [], [], [], []
    for _, _, train, test in blocks(b):
        incident = train.any(0) | train.any(1)
        center, basis = pca16(hidden[np.repeat(incident, 2 * n)])
        families['pca'] = contrast(cosines(group_mean((hidden - center) @ basis, b, n)), b)[..., None]
        designs.append(np.concatenate([families[key] for key in keys], axis=-1))
        centers.append(center)
        bases.append(basis)
        train_masks.append(train)
        test_masks.append(test)
    return (np.stack(designs), names, model_cols, np.stack(centers), np.stack(bases),
            np.stack(train_masks), np.stack(test_masks))


def transfer_oof(designs, y, model_cols, train_masks, test_masks):
    mask = ~np.eye(len(y), dtype=bool)
    np.testing.assert_array_equal(test_masks.sum(0), mask)
    pred = {name: np.full(y.shape, np.nan) for name in ('train_mean', *model_cols, 'oracle')}
    active = np.empty((len(designs), len(model_cols)), dtype=np.int64)
    for k, (design, train, test) in enumerate(zip(designs, train_masks, test_masks, strict=True)):
        assert train.any() and np.isfinite(y[train]).all() and np.isfinite(y[test]).all()
        pred['train_mean'][test] = y[train].mean()
        pred['oracle'][test] = (1, -1)
        for j, (name, cols) in enumerate(model_cols.items()):
            estimated, active[k, j] = ridge_predict(design[train][..., cols].reshape(-1, len(cols)),
                                                    y[train].ravel(), design[test][..., cols].reshape(-1, len(cols)))
            pred[name][test] = estimated.reshape(-1, 2)
    return pred, active


def transfer_metrics(y, pred):
    mask = ~np.eye(len(y), dtype=bool)
    actual = y[mask].ravel()
    error = {name: np.square(actual - estimate[mask].ravel()).mean() for name, estimate in pred.items()}
    baseline = error['train_mean']
    for name, estimate in pred.items():
        value = estimate[mask].ravel()
        sign = np.sign(value)
        yield dict(predictor=name, n=len(actual), mse=float(error[name]),
                   r2=ratio(baseline - error[name], baseline), delta_r2_simple=ratio(error['simple'] - error[name], baseline),
                   sign_hit=float((sign == np.sign(actual)).mean()), gain=float((sign * actual / 2).mean()))


def prefix_oof(fit, target, fit_labels, target_labels, b, n):
    fold = np.repeat(np.arange(b) % FOLDS, 2 * n)
    pred = {name: np.full(len(fold), np.nan) for name in CLASS_MODELS}
    centers, bases = [], []
    for k in range(FOLDS):
        train, test = fold != k, fold == k
        center, basis = pca16(fit['hidden'][train])
        centers.append(center)
        bases.append(basis)
        train_view = {key: val[train] for key, val in fit.items()}
        test_view = {key: val[test] for key, val in target.items()}
        train_view['pca'] = (train_view['hidden'] - center) @ basis
        test_view['pca'] = (test_view['hidden'] - center) @ basis
        for name, keys in CLASS_MODELS.items():
            x_train = np.concatenate([train_view[key] for key in keys], axis=-1)
            x_test = np.concatenate([test_view[key] for key in keys], axis=-1)
            pred[name][test], _ = ridge_predict(x_train, fit_labels[train], x_test)
    assert all(np.isfinite(value).all() for value in pred.values())
    np.testing.assert_array_equal(target_labels.reshape(b, 2, n)[:, 0], -np.ones((b, n)))
    np.testing.assert_array_equal(target_labels.reshape(b, 2, n)[:, 1], np.ones((b, n)))
    return pred, fold, np.stack(centers), np.stack(bases)


def classification_metrics(labels, pred, b, n):
    positive = labels == 1
    p, q = int(positive.sum()), int((~positive).sum())
    for name, score in pred.items():
        auc = (rankdata(score)[positive].sum() - p * (p + 1) / 2) / (p * q)
        paired = score.reshape(b, 2, n)
        gap = paired[:, 1] - paired[:, 0]
        yield dict(predictor=name, n=len(labels), auc=float(auc), accuracy=float((np.sign(score) == labels).mean()),
                   ties=int((score == 0).sum()), pairs=b * n, pair_accuracy=float(((gap > 0) + .5 * (gap == 0)).mean()))


def write_csv(path, rows):
    rows = list(rows)
    with path.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report_group(dest, cfg, group, data, fit, fit_views):
    b, n = cfg['m'] // 2, cfg['n']
    design, names, cols, centers, bases, train, test = transfer_design(fit, fit_views, data, cfg['hook'], b, n)
    stem = dest / group
    np.savez_compressed(stem.with_name(group + '_design.npz'), design=design, columns=names,
                        pca_center=centers, pca_basis=bases, train_mask=train, test_mask=test,
                        fold=np.arange(b) % FOLDS, models=tuple(cols), **{'cols_' + key: val for key, val in cols.items()})
    effects, updates, halves, scores = [], [], [], []
    for k, eta in enumerate(cfg['etas']):
        change = data['improvement'][:, k].reshape(b, 2, b, 2, n)
        switched = data['switched'][:, k].reshape(change.shape)
        payload = dict(change=change, switched=switched, eta=eta)
        for subset in ('all', 'both_unchanged'):
            cells, count, first, repeat, d = four_cells(change, switched, subset == 'both_unchanged')
            effects.extend(dict(eta=eta, subset=subset, **row) for row in effect_rows(cells, count, first, repeat, d))
            payload.update({subset + '_' + name: val for name, val in
                            dict(cells=cells, count=count, first=first, repeat=repeat, D=d).items()})
        for i, c in np.ndindex(b, 2):
            own = 2 * i + c
            for diagonal in (False, True):
                target_mask = (np.arange(b) == i) == diagonal
                for d in range(2):
                    events = switched[i, c, target_mask, d]
                    updates.append(dict(eta=eta, block=i, source_state=c, target_state=d,
                                        scope='same' if diagonal else 'different', positions=events.size,
                                        switch_rate=float(events.mean()), source_positions=n,
                                        source_self_improvement=float(data['source_self_improvement'][own, k].mean(dtype=np.float64)),
                                        applied_norm=float(data['applied_norm'][own, k]),
                                        gradient_norm=float(data['source_grad_norm'][own])))
        reliability, permutations, residual = half_reliability(change, cfg['draw'])
        halves.extend(dict(eta=eta, **row) for row in reliability)
        y = payload['all_cells'][:, 0] - payload['all_cells'][:, 1]
        pred, active = transfer_oof(design, y, cols, train, test)
        scores.extend(dict(eta=eta, **row) for row in transfer_metrics(y, pred))
        np.savez_compressed(stem.with_name(f'{group}_eta{k}.npz'), **payload, y=y, active_columns=active,
                            half_permutation=permutations, half_residual=residual,
                            **{'pred_' + key: val for key, val in pred.items()})
    for name, table in (('effects', effects), ('updates', updates), ('halves', halves), ('transfer', scores)):
        write_csv(dest / f'{group}_{name}.csv', table)


def run(destination, tags):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import universal as u
    import sae_predict

    assert tags and len(set(tags)) == len(tags)
    assert all(Path(name).name == name and name not in ('', '.', '..') for name in (destination, *tags))
    root = u.ROOT / 'analysis'
    out = root / destination
    out.mkdir()
    paths = [Path(module).resolve() for module in (__file__, lex_pairs.__file__, sae_predict.__file__, u.__file__)]
    sources = {}
    src = out / 'src'
    src.mkdir()
    for path in paths:
        sources[str(path)] = u.sha(path)
        shutil.copyfile(path, src / path.name)
    dclm = u.ROOT / 'inputs/dclm'
    pairs_tag = u.read(root / tags[0] / 'config.json')['pairs']
    assert Path(pairs_tag).name == pairs_tag and pairs_tag not in ('', '.', '..')
    pair_root = root / pairs_tag
    pairs, pair_cfg, pairs_identity, train, dclm_identity = load_pairs(pair_root, dclm, u)
    b, n = pair_cfg['blocks'], pair_cfg['n']
    inputs = []
    for tag in tags:
        collection = root / tag
        cfg, splits, manifest, identity = load_run(collection, pairs, pair_cfg, train, u)
        assert cfg['pairs'] == pairs_tag
        assert manifest['pairs']['manifest_sha256'] == pairs_identity['sha256']
        assert Path(manifest['pairs']['root']).resolve() == pair_root.resolve()
        assert manifest['inputs'][str(dclm)]['manifest_sha256'] == dclm_identity['manifest_sha256']
        inputs.append(identity)
        dest = out / tag
        dest.mkdir()
        fit, target = splits['fit'], splits['target']
        fit_views, target_views = (prefix_views(rows, cfg['hook']) for rows in (fit, target))
        fit_labels, target_labels = (2 * rows['repeated'].astype(np.int64) - 1 for rows in (fit, target))
        pred, fold, center, basis = prefix_oof(fit_views, target_views, fit_labels, target_labels, b, n)
        write_csv(dest / 'prefix.csv', classification_metrics(target_labels, pred, b, n))
        np.savez_compressed(dest / 'prefix_oof.npz', fold=fold, fit_label=fit_labels, target_label=target_labels,
                            fit_line=fit['line'], target_line=target['line'], pca_center=center, pca_basis=basis,
                            **{'pred_' + key: val for key, val in pred.items()})
        for group in cfg['groups']:
            data = load_arrays(collection / (group + '.npz'))
            verify_group(data, target, group, cfg)
            report_group(dest, cfg, group, data, fit, fit_views)
        assert u.sha(identity['path']) == identity['sha256']
    assert u.sha(pairs_identity['path']) == pairs_identity['sha256']
    assert u.sha(dclm / 'manifest.json') == dclm_identity['manifest_sha256']
    for path in paths:
        assert u.sha(path) == u.sha(src / path.name) == sources[str(path)]
    settings = dict(command=sys.argv, python=sys.version, numpy=np.__version__, scipy=scipy.__version__, ridge=RIDGE,
                    folds='block modulo 6; transfer holds out both endpoint folds; PCA fits only training fit documents',
                    states='0 first, 1 repeat; transfer y is first update minus repeat update for either target state',
                    effects='Equal directed block-pair weight. D averages the two state advantages. Empty state cells are excluded from that state mean and from D.',
                    both_unchanged='Per target document both update routes must equal the original Top2 pair. Counts sum over directed block pairs, once per document and target state per pair.',
                    interval='95% t jackknife deletes each vocabulary block and its incident rows and columns',
                    halves='100 Pearson correlations; same word-pair permutation across target states; each column excludes the focal row from its off-block source mean',
                    transfer_design='fold, source block, target block, target state, column; target nuisance is the fit mean of that target state',
                    prefix='Repeat positive, first negative; zero score is a sign tie, paired and AUC ties receive half credit',
                    oracle='Fixed +1 for first target, -1 for repeat target; reference only',
                    missing='Blank CSV is undefined; NPZ NaN marks an empty effect cell or diagonal transfer prediction')
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_lexical_report', sources=sources, inputs=inputs, pairs=pairs_identity,
                     dclm=dclm_identity, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination')
    parser.add_argument('tags', nargs='+')
    args = parser.parse_args()
    run(args.destination, args.tags)
