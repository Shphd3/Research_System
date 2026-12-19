"""Predict held-out E71 write utility from frozen E74 prefix features."""
import argparse
import csv
from pathlib import Path
import shutil
import sys
import time

import numpy as np

import e71_summary as summary


GROUPS = ('l4.qk', 'l4.v', 'l4.ffn', 'l4.router', 'l5.qk', 'all')
PREFIX = ('pos', 'frequency_group', 'prior_x_count', 'prior_x_distance',
          'prior_pair_count', 'prior_pair_distance', 'successor_types')
HEAD = ('successor_mass_strict', 'attention_entropy', 'attention_self', 'attention_max',
        'query_norm', 'head_output_norm')
DENSE = ('z', 'read', 'post', 'router_scores')
CAL_FIELDS = ('line', 'pos', 'token', 'frequency_group', 'z', 'read')
PANEL_FIELDS = tuple(dict.fromkeys((*PREFIX, *HEAD, *DENSE, 'line', 'token')))


def arrays(path, names):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in names}


def align(features, panel):
    for name in ('line', 'pos', 'token'):
        np.testing.assert_array_equal(features[name], panel[name], err_msg=name)
    assert all(len(value) == len(panel['line']) for value in features.values())


def utilities(arms, keep):
    """Return [target row, group, source A/B/C] in sealed panel order."""
    return np.stack([np.stack([arms[group, 'info', i]['gain'].ravel(order='C')[keep]
                               for i in range(3)], axis=-1) for group in GROUPS], axis=1)


def prefix_matrix(data):
    columns = []
    for key in PREFIX:
        value = data[key]
        if key.endswith('_distance'):
            missing = value == -1
            columns.append(np.log1p(np.where(missing, 0, value)))
            columns.append(missing)
        else:
            columns.append(np.log1p(value.astype(np.float64)))
    return np.column_stack(columns)


def calibrate(data, vocab):
    """Fit only on the independent calibration positions."""
    z = data['z'].astype(np.float64)
    read = data['read'].astype(np.float64)
    z_mean, read_mean = z.mean(axis=0), read.mean(axis=0)
    frequency = {int(group): z[data['frequency_group'] == group].mean(axis=0)
                 for group in np.unique(data['frequency_group'])}
    token = data['token']
    counts = np.bincount(token, minlength=vocab)
    token_mean = np.zeros((vocab, z.shape[1]), dtype=np.float64)
    np.add.at(token_mean, token, z)
    seen = counts > 0
    token_mean[seen] /= counts[seen, None]
    token_mean[~seen] = z_mean
    z -= z_mean
    read -= read_mean
    gram = z.T @ z
    _, directions = np.linalg.eigh(gram)
    basis = directions[:, -8:][:, ::-1].copy()
    ridge = .001 * np.trace(gram) / len(gram)
    read_weight = np.linalg.lstsq(gram + ridge * np.eye(len(gram)), z.T @ read, rcond=None)[0]
    return dict(z_mean=z_mean, read_mean=read_mean, frequency=frequency, token_mean=token_mean,
                token_seen=seen, basis=basis, read_weight=read_weight, read_ridge=float(ridge))


def feature_views(data, cal):
    """Build views from prefix fields. Current token IDs only index calibration means."""
    z = data['z'].astype(np.float64)
    centered = z - cal['z_mean']
    projected = centered @ cal['basis']
    mean_by_group = np.stack([cal['frequency'][int(group)] for group in data['frequency_group']])
    views = dict(position=data['pos'][:, None], P=prefix_matrix(data),
                 **{name: data[name] for name in DENSE},
                 z_frequency_residual=z - mean_by_group, z_token_residual=z - cal['token_mean'][data['token']],
                 z_pca8=projected, z_pca_residual=centered - projected @ cal['basis'].T,
                 read_residual=data['read'] - (cal['read_mean'] + centered @ cal['read_weight']))
    for name, layer in (('Hprev', 3), ('H', 4)):
        views[name] = np.concatenate([data[key][:, layer, :] for key in HEAD], axis=1)
    return views


def dense_code(indices, values, width):
    code = np.zeros((len(indices), width), dtype=np.float64)
    row, slot = np.nonzero(values > 0)
    code[row, indices[row, slot]] = values[row, slot]
    return code


def code_views(data, seed, common, remaining, width):
    sae = dense_code(data['sae_idx'], data['sae_value'], width)
    random = dense_code(data['random_idx'], data['random_value'], width)
    return {f'{name}_{seed}': code for name, code in (
        ('sae', sae), ('sae_pattern', sae > 0), ('sae_common', sae[:, common]),
        ('sae_remaining', sae[:, remaining]), ('random', random), ('random_pattern', random > 0))}


def normalized_pair(fit, test, *, standardize=False):
    fit = fit.astype(np.float64, copy=False)
    center = fit.mean(axis=0)
    a, b = fit - center, test.astype(np.float64, copy=False) - center
    if standardize:
        sd = fit.std(axis=0)
        # A constant fit column has no evidence for a coefficient.
        vary = sd > 0
        a, b = a[:, vary] / sd[vary], b[:, vary] / sd[vary]
    for x in (a, b):
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        np.divide(x, norm, out=x, where=norm != 0)
    return a, b


def kernels(fit_views, test_views):
    assert fit_views.keys() == test_views.keys()
    result = {}
    for name, fit in fit_views.items():
        a, b = normalized_pair(fit, test_views[name], standardize=name == 'P')
        result[name] = (a @ a.T, b @ a.T)
    return result


def centered_response(y):
    return y - y.mean(axis=-1, keepdims=True)


def predict(parts, names, fit_y):
    """Equal-weight linear kernels, alpha=1, with a fit-only response intercept."""
    train, test = (sum(parts[name][axis] for name in names) / len(names) for axis in (0, 1))
    response = centered_response(fit_y)
    intercept = response.mean(axis=0)
    rhs = (response - intercept).reshape(len(response), -1)
    weight = np.linalg.solve(train + np.eye(len(train)), rhs)
    return (test @ weight).reshape(len(test), *intercept.shape) + intercept


def evaluate(y, prediction, action, constant, blocks, kinds):
    """Score choices with raw utilities and summarize paired block differences."""
    best = y == y.max(axis=1, keepdims=True)
    weights = np.full_like(y, 1. / 3) if action is None else np.eye(3)[action]
    gain = (weights * y).sum(axis=1)
    hit = (weights * best).sum(axis=1)
    delta = gain - y[:, constant]
    actual = y[:, 2] - y[:, 0]
    estimate = prediction[:, 2] - prediction[:, 0]
    for label in ('all', 0, 1, 2):
        rows = np.ones(len(y), dtype=bool) if label == 'all' else kinds == label
        selected = blocks[rows]
        block_delta = np.array([delta[rows][selected == block].mean() for block in np.unique(selected)])
        mean, low, high = summary.interval(block_delta)
        obs, pred = actual[rows], estimate[rows]
        sst = ((obs - obs.mean()) ** 2).sum()
        pearson = float(np.corrcoef(obs, pred)[0, 1]) if np.ptp(obs) and np.ptp(pred) else None
        r2 = float(1 - ((obs - pred) ** 2).sum() / sst) if sst else None
        yield dict(target_kind=label, n=int(rows.sum()), n_blocks=len(block_delta), gain=float(gain[rows].mean()),
                   gain_vs_constant=mean, lo=low, hi=high, max_action_hit=float(hit[rows].mean()),
                   pearson_c_minus_a=pearson, r2_c_minus_a=r2,
                   **{f'load_{i}': float(weights[rows, i].mean()) for i in range(3)})


def overlap(left, right):
    return {field: int(np.intersect1d(left[field], right[field]).size) for field in ('token', 'target')}


def _abc(panel):
    keep = panel['kind'] < 3
    return keep, {name: panel[name][keep] for name in ('line', 'index', 'pos', 'block', 'kind', 'sample', 'token', 'target')}


def check_splits(fit, test):
    fit_meta, fit_panels, _, fit_binding = fit
    test_meta, test_panels, _, test_binding = test
    assert fit_meta['fold'] != test_meta['fold']
    assert all(fit_meta[key] == test_meta[key] for key in ('parent', 'step', 'lr'))
    assert fit_binding['inputs'] == test_binding['inputs']
    refs, lines = {}, {}
    summary.check_panels(refs, fit_meta['fold'], fit_panels, lines)
    summary.check_panels(refs, test_meta['fold'], test_panels, lines)
    fit_target, test_target = (_abc(panels['target'])[1] for panels in (fit_panels, test_panels))
    for panel in (fit_target, test_target):
        np.testing.assert_array_equal(np.bincount(panel['kind']), [144, 144, 144])
    left = np.union1d(fit_target['token'], fit_target['target'])
    right = np.union1d(test_target['token'], test_target['target'])
    assert not np.intersect1d(left, right).size, 'fit and test target vocabulary overlaps'
    return dict(fit_target_test_target=overlap(fit_target, test_target),
                fit_source_test_target=overlap(_abc(fit_panels['source'])[1], test_target),
                test_source_fit_target=overlap(_abc(test_panels['source'])[1], fit_target))


def read_capture(u, folder, tags, runs):
    path = folder / 'manifest.json'
    digest = u.sha(path)
    manifest = u.read(path)
    assert manifest['kind'] == 'v5_e74_capture'
    files = manifest['files']
    u.check_files(folder, files)
    assert all(files[f'src/{name}'] == sha for name, sha in manifest['code'].items())
    assert 'e74_capture.py' in manifest['code']
    cfg = u.read(folder / 'config.json')
    provenance = manifest['provenance']
    assert cfg == manifest['config'] and set(tags) <= set(cfg['panels'])
    assert cfg['layer'] == 4 and cfg['precision'] == 'FP32 without TF32'
    assert provenance['hook'] == 'l4.norm1' and provenance['train_line_range'] == [0, 8192]
    assert provenance['calibration_sha256'] == files['calibration.npz']
    panels = []
    for tag, (meta, rows, _arms, binding) in zip(tags, runs, strict=True):
        receipt = manifest['inputs'][tag]
        assert Path(receipt['path']) / 'manifest.json' == Path(binding['path'])
        assert receipt['manifest_sha256'] == binding['manifest_sha256'] and receipt['inputs'] == binding['inputs']
        e71_path = Path(binding['path'])
        archived = u.read(e71_path)
        e71_cfg = archived['config']
        assert receipt['files']['target.npz'] == archived['files']['target.npz']
        assert cfg['checkpoint_config'] == e71_cfg['checkpoint_config']
        checkpoint = provenance['checkpoint']
        assert (checkpoint['parent'], checkpoint['step'], checkpoint['fingerprint']) == (
            meta['parent'], meta['step'], e71_cfg['checkpoint_fingerprint'])
        file = 'train/final.pt' if meta['step'] == summary.STEPS[-1] else f"train/step{meta['step']}.pt"
        assert checkpoint['sha256'] == binding['inputs']['parent']['files'][file]
        assert provenance['corpus_manifest_sha256'] == binding['inputs']['corpus']['manifest_sha256']
        assert provenance['panels'][tag] == files[f'{tag}.npz']
        feature = arrays(folder / f'{tag}.npz', PANEL_FIELDS)
        align(feature, rows['target'])
        panels.append(feature)
    calibration = arrays(folder / 'calibration.npz', CAL_FIELDS)
    np.testing.assert_array_equal(calibration['line'], np.repeat(np.arange(8192), 8))
    assert (calibration['pos'].reshape(8192, 8)[:, 1:] > calibration['pos'].reshape(8192, 8)[:, :-1]).all()
    assert calibration['z'].shape == calibration['read'].shape == (65536, 256)
    for _, rows, _, _ in runs:
        for data in rows.values():
            assert not np.intersect1d(calibration['line'], data['line']).size
    assert u.sha(path) == digest
    return cfg, provenance, calibration, panels, digest


def sparse_features(u, folder, seed, provenance, calibration, tags, panels, keep):
    path = folder / f'sae_{seed}'
    config = u.read(path / 'config.json')
    assert config['seed'] == seed and config['shape'] == dict(dim=256, width=1024, k=16)
    assert all(config['provenance'][key] == value for key, value in provenance.items())
    width = config['shape']['width']
    saved = arrays(path / 'calibration_codes.npz', ('line', 'pos', 'sae_idx', 'sae_value'))
    for key in ('line', 'pos'):
        np.testing.assert_array_equal(saved[key], calibration[key], err_msg=key)
    count = np.bincount(saved['sae_idx'][saved['sae_value'] > 0], minlength=width)
    np.testing.assert_array_equal(count, arrays(path / 'usage.npz', ('sae_count',))['sae_count'])
    order = np.lexsort((np.arange(width), -count))
    common, remaining = order[:64], order[64:]
    output = []
    for tag, panel, selected in zip(tags, panels, keep, strict=True):
        codes = arrays(path / f'{tag}_codes.npz', ('line', 'pos', 'sae_idx', 'sae_value', 'random_idx', 'random_value'))
        for key in ('line', 'pos'):
            np.testing.assert_array_equal(codes[key], panel[key], err_msg=f'{tag}.{key}')
        output.append(code_views({key: value[selected] for key, value in codes.items()}, seed, common, remaining, width))
    return output, common.tolist()


def view_timing(names):
    if any(name in ('H', 'read', 'read_residual', 'post', 'router_scores') for name in names):
        return 'post_l4_read'
    if 'Hprev' in names:
        return 'pre_l4_previous_head_history'
    if any(name.startswith(('sae_', 'random_')) for name in names):
        return 'pre_l4_sparse_projection'
    if 'P' in names:
        return 'pre_l4_prefix_history'
    return 'pre_l4'


def run(tag, capture_tag, fit_tag, test_tag):
    import universal as u

    started = time.monotonic()
    assert len({tag, capture_tag, fit_tag, test_tag}) == 4
    assert all(name.isidentifier() for name in (tag, capture_tag, fit_tag, test_tag))
    analysis = u.ROOT / 'analysis'
    out, folder = analysis / tag, analysis / capture_tag
    assert not out.exists(), out
    tags = fit_tag, test_tag
    runs = tuple(summary.open_run(u, name) for name in tags)
    overlaps = check_splits(*runs)
    cfg, provenance, calibration, panels, capture_sha = read_capture(u, folder, tags, runs)
    cal = calibrate(calibration, cfg['checkpoint_config']['arch']['vocab'])
    splits = [_abc(run[1]['target']) for run in runs]
    keep = [selected for selected, _ in splits]
    metadata = [data for _, data in splits]
    views = [feature_views({name: values[selected] for name, values in panel.items()}, cal)
             for panel, selected in zip(panels, keep, strict=True)]
    common_features = {}
    for seed in cfg['seeds']:
        codes, common = sparse_features(u, folder, seed, provenance, calibration, tags, panels, keep)
        common_features[str(seed)] = common
        for view, code in zip(views, codes, strict=True):
            view.update(code)
    parts = kernels(*views)
    combinations = [('P', 'z'), ('P', 'z', 'Hprev'), ('P', 'z', 'H')]
    combinations.extend(('P', 'z', 'H', f'{kind}_{seed}') for seed in cfg['seeds'] for kind in ('sae', 'random'))
    fit_y, test_y = (utilities(run[2], selected) for run, selected in zip(runs, keep, strict=True))
    test = metadata[1]
    intercept = centered_response(fit_y).mean(axis=0)
    constant = intercept.argmax(axis=-1)
    predictions = dict(constant=(np.broadcast_to(intercept, test_y.shape), 'fixed'),
                       uniform=(np.zeros_like(test_y), 'benchmark'),
                       oracle=(centered_response(test_y), 'benchmark'))
    for names in (*(tuple([name]) for name in parts), *combinations):
        predictions['+'.join(names)] = (predict(parts, names, fit_y), view_timing(names))

    metrics, actions, values = [], [], []
    for method, (prediction, timing) in predictions.items():
        action = None if method == 'uniform' else prediction.argmax(axis=-1)
        actions.append(np.full(test_y.shape[:2], -1, dtype=np.int64) if action is None else action)
        values.append(prediction)
        for i, group in enumerate(GROUPS):
            chosen = None if action is None else action[:, i]
            for row in evaluate(test_y[:, i], prediction[:, i], chosen, constant[i], test['block'], test['kind']):
                metrics.append(dict(group=group, method=method, timing=timing, **row))

    out.mkdir(exist_ok=False)
    with (out / 'metrics.csv').open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    np.savez_compressed(out / 'predictions.npz', group=GROUPS, method=list(predictions), action=np.stack(actions),
                        prediction=np.stack(values), y=test_y,
                        **{key: test[key] for key in ('line', 'pos', 'block', 'kind', 'sample', 'token', 'target')})
    source_dir = out / 'src'
    source_dir.mkdir()
    script = Path(__file__).resolve()
    code = {}
    for path in (script, script.with_name('test_e74_policy.py'), Path(summary.__file__), Path(u.__file__)):
        code[path.name] = u.sha(path)
        dest = source_dir / path.name
        shutil.copyfile(path, dest)
        assert u.sha(dest) == code[path.name]
    assert u.sha(folder / 'manifest.json') == capture_sha
    receipts = {name: run[3] for name, run in zip(tags, runs, strict=True)}
    for binding in receipts.values():
        assert u.sha(Path(binding['path'])) == binding['manifest_sha256']
    settings = dict(command=sys.orig_argv, fit=fit_tag, test=test_tag, checkpoint=provenance['checkpoint'],
                    overlap_unique_tokens=overlaps, common_sae_features=common_features,
                    fit_rows=len(fit_y), test_rows=len(test_y), calibration_rows=len(calibration['line']),
                    read_ridge=cal['read_ridge'], numpy=np.__version__, seconds=time.monotonic() - started,
                    axes=dict(y=['row', 'group', 'source'], prediction=['method', 'row', 'group', 'source'],
                              action=['method', 'row', 'group']),
                    utility='Per-panel source-class Adam CE gain minus matching zero-write gain in nats.',
                    regression='Center each response row over A/B/C and then center each fit response column. '
                               'Center views by fit means, divide P by fit standard deviations, and L2-normalize each row. '
                               'Average requested kernels with equal weights, solve with alpha=1 and add the fit response intercept.',
                    controls='Constant chooses the largest fit mean. Uniform reports exact expectation and action -1. '
                             'Oracle uses the test utility for an upper bound only. Ties in argmax use the first action. '
                             'All is the real full-parameter write. A pooled-source Adam update was not measured.',
                    interval='Mean paired improvement over the constant by target word block, with bounds '
                             'mean ± 2.571 × sample block SD / sqrt(6), conditional on the fixed source writes.',
                    features='Pre-l4 views use norm1 or causal prefix information. Hprev needs preceding-head history statistics. '
                             'H, read, post, router scores and the read residual require the l4 read. '
                             'Seen token identity only indexes a calibration conditional mean. Gold token and target kind '
                             'are reserved for audits and scoring. The two panels use their own sealed source writes.')
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_e74_policy', capture=dict(path=str(folder / 'manifest.json'), manifest_sha256=capture_sha),
                     inputs=receipts, settings=settings, code=code))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('tag', 'capture', 'fit_panel', 'test_panel'):
        parser.add_argument(name)
    args = parser.parse_args(argv)
    return run(args.tag, args.capture, args.fit_panel, args.test_panel)


if __name__ == '__main__':
    main()
