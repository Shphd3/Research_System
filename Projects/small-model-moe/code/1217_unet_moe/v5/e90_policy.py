"""Predict held-out A/C AdamW utility from sealed E74 prefix features."""
import argparse
import csv
from pathlib import Path
import shutil
import sys
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

import e71_summary as summary
import e74_policy as features
import e88_sources as effects


DIRECTIONS = (('b1024', 'a1024', 'e74m'), ('b2048', 'a2048', 'e74b'), ('a2048', 'b2048', 'e74a'))
SEEDS = (61, 62)
COLUMNS = (*effects.direct.COLUMNS, 'x')
PLAN = ('block_ids', 'subsets', 'complement', 'source_rows')
VIEWS = ('P', 'z', 'z_frequency_residual', 'z_token_residual', 'z_pca8', 'z_pca_residual',
         'position', 'Hprev', 'H', 'router_scores', 'read', 'read_residual')
SUBSETS = np.arange(1, 21)


def equal_columns(actual, expected, names):
    for name in names:
        assert actual[name].dtype == expected[name].dtype, name
        np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)


def check_matched(panel):
    for name in ('token', 'target'):
        values = panel[name].reshape(6, 4, 24)[:, :3]
        np.testing.assert_array_equal(values, np.broadcast_to(values[:, :1], values.shape), err_msg=name)
    np.testing.assert_array_equal(panel['x'][np.arange(576), panel['pos']], panel['token'], err_msg='prefix token')


def check_effects(data, panels):
    gain, zero, baseline = (data[name] for name in ('gain', 'zero_gain', 'baseline_nll'))
    assert gain.shape == (21, 2, 8, 576) and zero.shape == (8, 576) and baseline.shape == (576,)
    assert all(np.isfinite(value).all() for value in (gain, zero, baseline)) and (baseline >= 0).all()
    assert tuple(data['groups']) == effects.GROUPS and tuple(data['source_ids']) == effects.SOURCES
    for side in summary.SIDES:
        panel = panels[side]
        equal_columns({name: data[f'{side}_{name}'] for name in COLUMNS}, panel, COLUMNS)
        check_matched(panel)
    for name, expected in zip(PLAN, effects.subset_plan(panels['source']), strict=True):
        np.testing.assert_array_equal(data[name], expected, err_msg=name)


def open_effects(u, coordinate, run):
    meta, panels, arms, binding = run
    folder = u.ROOT / 'analysis' / f'e88{coordinate}'
    path = folder / 'manifest.json'
    digest = u.sha(path)
    manifest = u.read(path)
    settings, files = manifest['settings'], manifest['files']
    assert manifest['kind'] == 'v5_e88_sources' and manifest['finish']['status'] == 'passed'
    assert {'effects.npz', 'identity.npz', 'replay.npz', 'config.json', 'finish.json'} <= files.keys()
    u.check_files(folder, files)
    assert all(files[f'src/{name}'] == sha for name, sha in manifest['code'].items())
    assert u.read(folder / 'config.json') == settings and u.read(folder / 'finish.json') == manifest['finish']
    assert manifest['input'] == binding and settings['panel'] == meta
    assert (meta['parent'], meta['step']) == effects.PANELS[meta['run']]
    assert meta['run'] == f'e71{coordinate}'
    e71 = u.read(Path(binding['path']))
    assert settings['e71_config'] == e71['config']
    filename = 'train/final.pt' if meta['step'] == 2048 else f"train/step{meta['step']}.pt"
    assert settings['checkpoint'] == filename
    assert settings['checkpoint_sha256'] == binding['inputs']['parent']['files'][filename]
    assert settings['replay_atol'] == effects.REPLAY_ATOL
    names = ('gain', 'zero_gain', 'baseline_nll', 'source_ids', 'groups', *PLAN,
             *(f'{side}_{key}' for side in summary.SIDES for key in COLUMNS))
    data = features.arrays(folder / 'effects.npz', names)
    check_effects(data, panels)
    identity_names = names[3:]
    equal_columns(features.arrays(folder / 'identity.npz', identity_names), data, identity_names)
    with np.load(folder / 'replay.npz', allow_pickle=False) as replay:
        assert replay['failed'].shape == (25, 576) and not replay['failed'].any()
        np.testing.assert_array_equal(replay['gain'], data['gain'][0])
        np.testing.assert_array_equal(replay['zero_gain'], data['zero_gain'])
        np.testing.assert_array_equal(replay['baseline_nll'], data['baseline_nll'])
    for g, group in enumerate(effects.GROUPS):
        for i, source in enumerate(effects.SOURCES):
            np.testing.assert_allclose(data['gain'][0, i, g], arms[group, 'adam', source]['gain'].ravel(),
                                       atol=effects.REPLAY_ATOL, rtol=0)
        np.testing.assert_allclose(data['zero_gain'][g], arms[group, 'zero', -1]['gain'].ravel(),
                                   atol=effects.REPLAY_ATOL, rtol=0)
    assert u.sha(path) == digest
    return data, dict(path=str(path), manifest_sha256=digest, effects_sha256=files['effects.npz'], input=binding)


def student_views(u, coordinate, capture, run, keep):
    folder = u.ROOT / 'analysis' / capture
    tag = f'e71{coordinate}'
    cfg, provenance, calibration, (panel,), digest = features.read_capture(u, folder, (tag,), (run,))
    cal = features.calibrate(calibration, cfg['checkpoint_config']['arch']['vocab'])
    all_views = features.feature_views({name: values[keep] for name, values in panel.items()}, cal)
    views = {name: all_views[name] for name in VIEWS}
    combinations = [('P', 'z'), ('P', 'z', 'Hprev')]
    manifest_path = folder / 'manifest.json'
    manifest = u.read(manifest_path)
    files = manifest['files']
    receipt = dict(path=str(manifest_path), manifest_sha256=digest, provenance=provenance, dictionaries={})
    if coordinate == 'b2048':
        assert set(SEEDS) <= set(cfg['seeds'])
        for seed in SEEDS:
            relative = f'sae_{seed}'
            filenames = ('config.json', 'metrics.json', 'evaluation.json', 'usage.npz',
                         'calibration_codes.npz', f'{tag}_codes.npz', 'final.pt', 'random.pt')
            bound = {name: files[f'{relative}/{name}'] for name in filenames}
            directory = folder / relative
            metric, evaluation = (u.read(directory / f'{name}.json') for name in ('metrics', 'evaluation'))
            dictionary = u.read(directory / 'config.json')
            assert metric['config'] == dictionary and metric['checkpoint'] == bound['final.pt']
            assert evaluation['fit'] == metric and evaluation['seed'] == seed
            assert evaluation['random_seed'] == seed + 71219 and evaluation['random_sha256'] == bound['random.pt']
            assert dictionary['sha'] == dictionary['provenance']['activation_sha256']
            (encoded,), common = features.sparse_features(u, folder, seed, provenance, calibration,
                                                          (tag,), (panel,), (keep,))
            for name in ('sae', 'sae_pattern', 'sae_common', 'sae_remaining', 'random'):
                key = f'{name}_{seed}'
                views[key] = encoded[key]
            combinations.extend(('P', 'z', f'{name}_{seed}') for name in ('sae', 'random'))
            receipt['dictionaries'][str(seed)] = dict(files=bound, common_features=common)
    assert u.sha(manifest_path) == digest
    return views, [*((name,) for name in views), *combinations], receipt


def residual(values, samples):
    """Center each matched triplet, then each block-by-relation cell. Rows lead."""
    assert len(values) % (3 * samples) == 0
    shape = (-1, 3, samples, *values.shape[1:])
    block = values.astype(np.float64, copy=False).reshape(shape)
    within_triplet = block - block.mean(axis=1, keepdims=True)
    return (within_triplet - within_triplet.mean(axis=2, keepdims=True)).reshape(values.shape)


def predict(parts, names, response):
    """Alpha-one ridge for a matrix of real-valued responses."""
    fit, test = (sum(parts[name][axis] for name in names) / len(names) for axis in (0, 1))
    intercept = response.mean(axis=0)
    weight = np.linalg.solve(fit + np.eye(len(fit)), response - intercept)
    return test @ weight + intercept


def oof(views, combinations, blocks, label, teacher_net):
    """Return [view,row,subset,group] predictions and the fit-only constant action."""
    pred = np.empty((len(combinations), *label.shape), dtype=np.float64)
    constant_c = np.empty(label.shape, dtype=bool)
    for block in np.unique(blocks):
        test = blocks == block
        fit = ~test
        parts = features.kernels({name: view[fit] for name, view in views.items()},
                                 {name: view[test] for name, view in views.items()})
        response = label[fit].reshape(int(fit.sum()), -1)
        for i, names in enumerate(combinations):
            pred[i, test] = predict(parts, names, response).reshape(int(test.sum()), *label.shape[1:])
        means = teacher_net[fit].mean(axis=0)
        constant_c[test] = means[..., 1] > means[..., 0]
    return pred, constant_c


def decision_values(prediction, net, constant_c, samples):
    a, c = np.moveaxis(net, -1, 0)
    action_c = prediction > 0
    take = action_c.reshape(-1, 3, samples, *action_c.shape[1:])
    probability = np.broadcast_to(take.mean(axis=1, keepdims=True), take.shape).reshape(action_c.shape)
    return dict(action_c=action_c, chosen_net=np.where(action_c, c, a), all_a_net=a, all_c_net=c,
                fit_constant_net=np.where(constant_c, c, a), shuffled_net=a + probability * (c - a),
                oracle_net=np.maximum(a, c))


def score(pred, truth, values, take):
    p, y = pred[take], truth[take]
    p0, y0 = p - p.mean(), y - y.mean()
    norm = np.linalg.norm(p0) * np.linalg.norm(y0)
    means = {name: float(value[take].mean()) for name, value in values.items() if name != 'action_c'}
    comparisons = {f'chosen_minus_{name}': means['chosen_net'] - value for name, value in means.items()
                   if name != 'chosen_net'}
    return dict(n=int(take.sum()), pearson=float((p0 @ y0) / norm) if norm else None,
                sign_agreement=float(np.mean(np.sign(p) == np.sign(y))),
                c_rate=float(values['action_c'][take].mean()), **means, **comparisons)


def overlap(left, right):
    a, b = (effects.identity_columns(panel) for panel in (left, right))
    found = {name: np.intersect1d(a[name], b[name]) for name in a}
    words = [np.union1d(panel['token'], panel['target']) for panel in (left, right)]
    shared = np.intersect1d(*words)
    return dict(**{name: len(value) for name, value in found.items()}, lines=found['line'].tolist(),
                joint_vocabulary=len(shared), joint_token_ids=shared.tolist())


def restrict(panel, mask):
    return {key: value[mask] for key, value in panel.items()}


def overlap_audit(teacher, student, tdata, sdata, target):
    train_source, eval_source = (panels['source'] for panels in (teacher, student))
    records = []
    for s in SUBSETS:
        other = sdata['complement'][s]
        train = restrict(train_source, tdata['source_rows'][s].any(axis=0))
        test = restrict(eval_source, sdata['source_rows'][other].any(axis=0))
        records.append(dict(subset=int(s), complement=int(other),
                            teacher_source_student_source=overlap(train, test),
                            teacher_source_target=overlap(train, target), student_source_target=overlap(test, target)))
    folds = []
    for block in np.unique(target['block']):
        take = target['block'] == block
        folds.append(dict(block=int(block), **overlap(restrict(target, ~take), restrict(target, take))))
    return dict(source_subsets=records, target_folds=folds)


def net_arrays(data, selected, keep):
    gain = data['gain'][selected][..., keep].transpose(3, 0, 2, 1).astype(np.float64)
    zero = data['zero_gain'][:, keep].T.astype(np.float64)
    return gain, zero, gain - zero[:, None, :, None]


def write_csv(path, rows):
    with path.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(out, student, teacher, panels, tdata, sdata, views, combinations):
    keep = panels['target']['kind'] < 3
    target = restrict(panels['target'], keep)
    np.testing.assert_array_equal(np.bincount(target['kind']), [144, 144, 144])
    blocks = target['block']
    np.testing.assert_array_equal(np.unique(blocks, return_counts=True)[1], np.full(6, 72))
    complement = sdata['complement'][SUBSETS]
    teacher_gain, teacher_zero, teacher_net = net_arrays(tdata, SUBSETS, keep)
    gain, zero, net = net_arrays(sdata, complement, keep)
    # The shared zero cancels in the label. Use the raw actual gain contrast.
    fit_label = residual(teacher_gain[..., 1] - teacher_gain[..., 0], 24)
    eval_label = residual(gain[..., 1] - gain[..., 0], 24)
    pred, constant_c = oof(views, combinations, blocks, fit_label, teacher_net)
    rows, block_rows, choices, chosen = [], [], [], []
    for names, raw in zip(combinations, pred, strict=True):
        view = '+'.join(names)
        timing = features.view_timing(names)
        centered = residual(raw, 24)
        decisions = decision_values(raw, net, constant_c, 24)
        choices.append(decisions['action_c'])
        chosen.append(decisions['chosen_net'])
        for i, (s, other) in enumerate(zip(SUBSETS, complement, strict=True)):
            for g, group in enumerate(effects.GROUPS):
                identity = dict(student=student, teacher=teacher, view=view, timing=timing, group=group,
                                subset=int(s), complement=int(other))
                p, y = centered[:, i, g], eval_label[:, i, g]
                values = {name: value[:, i, g] for name, value in decisions.items()}
                rows.append(dict(**identity, **score(p, y, values, np.ones(len(blocks), dtype=bool))))
                for block in np.unique(blocks):
                    block_rows.append(dict(**identity, block=int(block), **score(p, y, values, blocks == block)))
    np.savez_compressed(out / f'{student}.npz', student=student, teacher=teacher, subset=SUBSETS,
                        complement=complement, groups=effects.GROUPS, source_ids=effects.SOURCES,
                        view=['+'.join(names) for names in combinations], prediction=pred,
                        action_c=np.stack(choices), chosen_net=np.stack(chosen), constant_c=constant_c,
                        teacher_gain=teacher_gain, teacher_zero_gain=teacher_zero, teacher_label=fit_label,
                        gain=gain, zero_gain=zero, net_gain=net, eval_label=eval_label,
                        **{key: target[key] for key in COLUMNS if key != 'x'})
    return rows, block_rows, target


def run(tag):
    import universal as u

    start, cpu_start = perf_counter(), process_time()
    assert tag.isidentifier()
    out = u.ROOT / 'analysis' / tag
    if out.exists():
        raise FileExistsError(out)
    coordinates = ('a1024', 'b1024', 'a2048', 'b2048')
    runs = {name: summary.open_run(u, f'e71{name}') for name in coordinates}
    loaded = {name: open_effects(u, name, runs[name]) for name in coordinates}
    receipt, overlaps, rows, block_rows = {}, {}, [], []
    out.mkdir(exist_ok=False)
    with threadpool_limits(limits=1):
        pools = threadpool_info()
        assert all(pool['num_threads'] == 1 for pool in pools)
        for student, teacher, capture in DIRECTIONS:
            smeta, spanels, _, sbind = runs[student]
            tmeta, tpanels, _, tbind = runs[teacher]
            assert smeta['step'] == tmeta['step'] and smeta['parent'] != tmeta['parent']
            for name in ('corpus', 'triples'):
                assert sbind['inputs'][name] == tbind['inputs'][name]
            equal_columns(spanels['target'], tpanels['target'], COLUMNS)
            sdata, tdata = loaded[student][0], loaded[teacher][0]
            equal_columns(sdata, tdata, ('block_ids', 'subsets', 'complement'))
            views, combinations, receipt[student] = student_views(u, student, capture, runs[student],
                                                                  spanels['target']['kind'] < 3)
            level, by_block, target = analyze(out, student, teacher, spanels, tdata, sdata, views, combinations)
            rows.extend(level)
            block_rows.extend(by_block)
            overlaps[student] = overlap_audit(tpanels, spanels, tdata, sdata, target)
    write_csv(out / 'metrics.csv', rows)
    write_csv(out / 'block.csv', block_rows)
    u.save(out / 'overlap.json', overlaps)
    src = out / 'src'
    src.mkdir()
    script = Path(__file__).resolve()
    modules = (features, effects, summary, effects.direct, effects.dynamics, effects.e70_train,
               effects.direct.lex_pairs, effects.direct.lex_triples, u)
    paths = (script, script.with_name('test_e90_policy.py'), *(Path(module.__file__).resolve() for module in modules))
    code = {path.name: u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)
        assert u.sha(path) == u.sha(src / path.name) == code[path.name]
    upstream = {name: binding for name, (_, binding) in loaded.items()}
    for binding in (*upstream.values(), *receipt.values(), *(run[3] for run in runs.values())):
        assert u.sha(Path(binding['path'])) == binding['manifest_sha256']
    settings = dict(command=sys.orig_argv, python=sys.version, numpy=np.__version__, threadpools=pools,
                    cpu_seconds=process_time() - cpu_start, wall_seconds=perf_counter() - start,
                    directions=DIRECTIONS, fit_rows_per_fold=360, eval_rows_per_fold=72, pooled_rows=432,
                    prediction_axes=['view', 'target row', 'teacher subset', 'module'],
                    gain_axes=['target row', 'teacher subset', 'module', 'source A/C'],
                    response='Teacher subset s and student complement[s]. Within each target block, center '
                             'actual C-minus-A gain across the matched ABC triplet, then within each relation class.',
                    ridge='Leave one target block out. Fit-only view centering and P scaling, unit row norms, '
                          'equal-weight kernels, alpha one and a fit-only intercept. Use sealed calibration for '
                          'derived E74 feature views.',
                    decision='Raw OOF prediction strictly above zero chooses C. Net gain subtracts the student '
                             'zero-gradient write. The fit constant chooses the teacher’s larger mean net gain '
                             'on the five training blocks for the same s. Ties choose A. Shuffle is the exact '
                             'within-triplet uniform expectation preserving the number of C actions.',
                    metrics='Pearson and exact sign agreement compare doubly centered OOF scores and labels. '
                            'A constant score or label leaves Pearson blank. All utility means are row-weighted.',
                    timing='Layers use zero-based E74 names. H, read, read_residual and router_scores follow '
                           'the l4 read and are diagnostics for l4 QK. Hprev uses previous-layer head history.')
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_e90_policy', settings=settings, effects=upstream, captures=receipt, code=code))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    return run(parser.parse_args(argv).tag)


if __name__ == '__main__':
    main()
