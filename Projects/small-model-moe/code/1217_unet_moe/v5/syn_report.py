"""T5 signed transfer prediction and one-source selection on held-out worlds.

Usage: python v5/syn_report.py OUTPUT TRANSFER_RUN
Outputs are sealed under analysis/OUTPUT. Positive gain means lower target CE.
"""
import argparse
import csv
from itertools import combinations
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

import qk_data as data


FIT = tuple(range(173101, 173111))
TEST = tuple(range(173111, 173121))
STEPS = (48, 384)
SITES = ('qk', 'v', 'gate')
ALPHA, SEED, DRAWS = .001, 121706, 4096
CUES, WIDTH = 144, 128
VIEWS = ('h', 'pca', 'random', 'sae', 'scores', 'gradient', 'utility', 'oracle')
SIMPLE = ('C', 'h', 'pca', 'random', 'scores')
DESIGNS = {'C': ('C',), **{'C+' + name: ('C', name) for name in VIEWS}, 'simple': SIMPLE,
           'simple+sae': (*SIMPLE, 'sae'), 'simple+amplitude': (*SIMPLE, 'amplitude'),
           'simple+amplitude+sae': (*SIMPLE, 'amplitude', 'sae'),
           'simple+gradient': (*SIMPLE, 'gradient'), 'simple+utility': (*SIMPLE, 'utility'),
           'simple+gradient+sae': (*SIMPLE, 'gradient', 'sae'), 'simple+oracle': (*SIMPLE, 'oracle')}
CONTRASTS = [(name, 'C') for name in DESIGNS if name != 'C'] + [
    (name, 'simple') for name in DESIGNS if name.startswith('simple+')
] + [('simple+amplitude+sae', 'simple+amplitude'), ('simple+gradient+sae', 'simple+gradient')]
PERFORMANCE = ('true_mean', 'true_sd', 'mse', 'r2', 'rank_corr', 'sign_accuracy',
               'selected_gain', 'random_gain', 'best_gain')


def write_csv(path, rows):
    with path.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dense_codes(indices, values):
    dense = np.zeros((len(indices), WIDTH), dtype=np.float64)
    dense[np.arange(len(dense))[:, None], indices] = values
    return dense


def cosine(left, right):
    numerator = np.einsum('ij,ij->i', left, right)
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def jaccard(left, right):
    left, right = left > 0, right > 0
    union = (left | right).sum(axis=1)
    return np.divide((left & right).sum(axis=1), union, out=np.zeros(len(union)), where=union > 0)


def eligible_pairs(source, target, zero, displacement, eta):
    """Indices into the source and target axes, in source-major order."""
    assert zero.shape == displacement.shape == source.shape and zero.dtype == np.bool_
    assert np.isfinite(displacement).all()
    np.testing.assert_array_equal(displacement[zero], 0.)
    np.testing.assert_allclose(displacement[~zero], eta, atol=1e-12, rtol=1e-10)
    cross = ((source[:, None] // 12 != target[None, :] // 12)
             & (source[:, None] % 12 != target[None, :] % 12))
    i, j = np.nonzero(cross & ~zero[:, None])
    return i, j, dict(zero_sources=int(zero.sum()), excluded_zero_pairs=int(cross[zero].sum()),
                      excluded_shared_token_pairs=int(cross.size - cross.sum()))


def features(a, site, i, j):
    """Build predictors from collector support data and visible cue features."""
    source, target = a['source_cue'][i], a['target_cue'][j]
    blocks = {name: {} for name in ('C', *VIEWS, 'amplitude')}
    controls = blocks['C']
    cue_controls = {'log_train_count': np.log1p(a['train_count']), 'support_n': a['support_n'],
                    'support_nll': a['support_nll'], 'hidden_norm': np.linalg.norm(a['centered'], axis=1),
                    'log_support_grad_norm': np.log1p(a['support_grad_norm_' + site])}
    for name, value in cue_controls.items():
        controls['source_' + name], controls['target_' + name] = value[source], value[target]
    controls['source_n'] = a['source_n'][i]
    for field in ('alias', 'item', 'answer'):
        hist = a[f'support_{field}_hist']
        controls[field + '_overlap'] = np.minimum(hist[source], hist[target]).sum(axis=1)

    def similarity(block, name, vectors):
        blocks[block][name] = cosine(vectors[source], vectors[target])

    similarity('h', 'hidden_cos', a['centered'])
    similarity('pca', 'pca_cos', a['pca4'])
    for name in ('random', 'sae'):
        codes = dense_codes(a[name + '_idx'], a[name + '_values'])
        similarity(name, name + '_cos', codes)
        blocks[name][name + '_jaccard'] = jaccard(codes[source], codes[target])
        norm = np.log1p(np.linalg.norm(codes, axis=1))
        blocks['amplitude']['source_log_' + name + '_norm'] = norm[source]
        blocks['amplitude']['target_log_' + name + '_norm'] = norm[target]
    similarity('scores', 'gate_scores_cos', a['gate_scores'])
    similarity('scores', 'gate_prior_cos', a['gate_prior'])
    pick = a['gate_prior'].argmax(axis=1)
    blocks['scores']['gate_argmax_equal'] = pick[source] == pick[target]
    similarity('gradient', 'support_gradient_cos', a['support_grad_' + site])
    utility = a['utilities']
    similarity('utility', 'centered_utility_cos', utility - utility.mean(axis=1, keepdims=True))
    best = utility.argmax(axis=1)
    blocks['utility']['best_route_equal'] = best[source] == best[target]
    blocks['oracle']['same_function'] = a['pair_e'][source] == a['pair_e'][target]
    return blocks


def design_matrix(blocks, view):
    columns = {name: values for block in DESIGNS[view] for name, values in blocks[block].items()}
    matrix = np.column_stack(list(columns.values())).astype(np.float64, copy=False)
    assert np.isfinite(matrix).all()
    return tuple(columns), matrix


def fit_ridge(x, y):
    """Fit mean squared error + ALPHA times the standardized slope norm squared."""
    assert len(x) > 0 and len(x) == len(y)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    constant = np.ptp(x, axis=0) == 0
    scale[constant] = 1.
    mean[constant] = x[0, constant]
    z = (x - mean) / scale
    intercept = float(y.mean())
    gram = z.T @ z / len(z) + ALPHA * np.eye(z.shape[1])
    beta = np.linalg.solve(gram, z.T @ (y - intercept) / len(z))
    return mean, scale, intercept, beta


def ranks(values):
    _, index, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts + 1) / 2)[index]


def rank_corr(actual, predicted):
    a, b = ranks(actual), ranks(predicted)
    a, b = a - a.mean(), b - b.mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm else None


def selection(actual, predicted, source, target):
    selected, random, best = [], [], []
    for cue in np.unique(target):
        rows = np.flatnonzero(target == cue)
        rows = rows[np.argsort(source[rows])]
        outcome = actual[rows]
        selected.append(outcome[predicted[rows].argmax()])
        random.append(outcome.mean())
        best.append(outcome.max())
    assert selected
    return dict(n_targets=len(selected), selected_gain=float(np.mean(selected)),
                random_gain=float(np.mean(random)), best_gain=float(np.mean(best)))


def score(actual, prediction, source, target):
    mse = float(np.mean((actual - prediction) ** 2))
    variance = float(np.var(actual))
    return dict(n_pairs=len(actual), true_mean=float(actual.mean()), true_sd=variance ** .5,
                mse=mse, r2=1 - mse / variance if variance else None,
                rank_corr=rank_corr(actual, prediction),
                sign_accuracy=float(np.mean(np.sign(actual) == np.sign(prediction))),
                **selection(actual, prediction, source, target))


def function_summary(values, same):
    equal, other = values[same], values[~same]
    a = float(equal.mean()) if len(equal) else None
    b = float(other.mean()) if len(other) else None
    return dict(n_same=len(equal), n_other=len(other), mean_same=a, mean_other=b,
                same_minus_other=a - b if a is not None and b is not None else None)


def interval(values, draws):
    values = np.array([np.nan if value is None else value for value in values], dtype=np.float64)
    defined = np.isfinite(values)
    if not defined.any():
        return dict(point=None, lower=None, upper=None, n_worlds=0, valid_draws=0)
    sampled = values[draws]
    n = np.isfinite(sampled).sum(axis=1)
    means = np.nansum(sampled, axis=1)[n > 0] / n[n > 0]
    lower, upper = np.percentile(means, (2.5, 97.5)).tolist()
    return dict(point=float(values[defined].mean()), lower=lower, upper=upper,
                n_worlds=int(defined.sum()), valid_draws=len(means))


def reconstruction(a, state, cfg, world, step):
    seen, held = a['source_cue'], a['target_cue']
    np.testing.assert_array_equal(state['fit_cues'].numpy(), seen)
    assert state['seed'] == cfg['seed'] + world and state['step'] == cfg['sae_steps']
    assert a['sae_mse'].shape == (cfg['sae_steps'],) and np.isfinite(a['sae_mse']).all()
    for name, endpoint in (('sae', 'model'), ('random', 'initial')):
        model = state[endpoint]
        decoder, bias = model['decoder'].numpy().astype(np.float64), model['b_dec'].numpy()
        decoded = dense_codes(a[name + '_idx'], a[name + '_values']) @ decoder + bias
        error = ((decoded - a['z']) ** 2).mean(axis=1)
        assert np.isfinite(error).all()
        for group, indices in (('seen', seen), ('unseen', held)):
            yield dict(world=world, world_split='fit' if world in FIT else 'test', step=step,
                       encoder=name, cue_split=group, n_cues=len(indices), mse=float(error[indices].mean()))


def verify_panels(raw, a):
    first, second, tail = (a[name + '_columns'] for name in ('support', 'source', 'target'))
    assert first.shape == second.shape == (data.EVAL_ROWS // 2,)
    np.testing.assert_array_equal(np.sort(np.r_[first, second]), np.arange(data.EVAL_ROWS))
    np.testing.assert_array_equal(tail, np.arange(data.EVAL_ROWS))
    sets = {}
    for use, panel, columns, field in (
        ('support_seen', 'old_seen', first, 'old_seen_support_index'),
        ('support_held', 'old_held', first, 'old_held_support_index'),
        ('source', 'old_seen', second, 'source_index'), ('target', 'tail_held', tail, 'target_index'),
    ):
        np.testing.assert_array_equal(a[field], raw[panel + '_idx'][:, columns])
        sets[use] = np.unique(data.table_keys(raw[panel + '_x'][:, columns]))
    support = np.union1d(sets['support_seen'], sets['support_held'])
    for left, right in combinations((support, sets['source'], sets['target']), 2):
        assert not np.intersect1d(left, right, assume_unique=True).size


def verify_snapshot(a, cfg, step):
    assert int(a['mix_step']) == step and int(a['global_step']) == data.WARM + step
    np.testing.assert_array_equal(a['site'], SITES)
    np.testing.assert_array_equal(a['eta'], cfg['etas'])
    np.testing.assert_array_equal(a['cue_id'], np.arange(CUES))
    source, target = a['source_cue'], a['target_cue']
    assert source.shape == (96,) and target.shape == (48,)
    assert (np.diff(source) > 0).all() and (np.diff(target) > 0).all()
    np.testing.assert_array_equal(np.sort(np.r_[source, target]), a['cue_id'])
    np.testing.assert_array_equal(np.flatnonzero(a['train_count']), source)
    assert a['train_count'].sum() == step * data.BATCH
    assert (a['source_n'] >= 2).all() and (a['support_n'] >= 2).all() and (a['target_n'] >= 2).all()
    for field in ('answer', 'alias', 'item'):
        hist = a['support_' + field + '_hist']
        assert hist.shape == (CUES, 16) and (hist >= 0).all()
        np.testing.assert_allclose(hist.sum(1), 1., rtol=0, atol=1e-12)
    shape = (len(SITES), len(cfg['etas']), len(source), len(target))
    assert a['gain'].shape == shape and a['gain'].dtype == np.float64 and np.isfinite(a['gain']).all()
    assert a['zero_direction'].shape == a['actual_step_norm'].shape == shape[:-1]
    np.testing.assert_array_equal(a['gain'], a['target_before'] - a['target_after'])
    np.testing.assert_array_equal(a['gain'][a['zero_direction']], 0.)


def checked_manifest(u, identity, path):
    assert path.resolve() == Path(identity['path']).resolve()
    assert u.sha(path) == identity['sha256'], path
    manifest = u.read(path)
    for name, digest in identity['files'].items():
        assert manifest['files'][name] == digest, name
    u.check_files(path.parent, identity['files'])
    assert u.sha(path) == identity['sha256'], path
    return manifest


def load_world(u, root, files, cfg, world, inputs, source_manifest):
    folder = f'w{world}'

    def member(name):
        path = f'{folder}/{name}'
        assert path in files, path
        return root / path

    rec, = (row for row in source_manifest['records'] if (row['world'], row['label']) == (world, cfg['label']))
    source = inputs['source']
    raw_root = Path(source['path']).parent
    prefix = f'train/w{world}_{cfg["label"]}'
    replay = u.read(member('replay.json'))
    assert replay['world'] == world and replay['stream_sha256'] == rec['stream_sha256']
    assert replay['joint_sha256'] == rec['joint']['weights_sha256'] == replay['snapshots'][str(data.MIX)]
    assert replay['snapshots'].keys() == {str(step) for step in STEPS}
    for name in ('config.json', 'updates.npz', 'joint.pt'):
        assert f'{prefix}/{name}' in source['files']
    arm = u.read(raw_root / prefix / 'config.json')
    assert arm['world'] == world and arm['arm']['label'] == cfg['label']
    assert replay['fork_sha256'] == arm['fork_weight_sha256'] and replay['stream_sha256'] == arm['stream_sha256']
    assert source['files'][prefix + '/joint.pt'] == rec['joint']['file_sha256']
    numbers = np.arange(data.WARM + 1, data.WARM + data.MIX + 1)
    with np.load(member('replay.npz'), allow_pickle=False) as saved, np.load(
            raw_root / prefix / 'updates.npz', allow_pickle=False) as original:
        np.testing.assert_array_equal(saved['step'], numbers)
        np.testing.assert_array_equal(saved['mix_step'], numbers - data.WARM)
        np.testing.assert_array_equal(original['step'][numbers - 1], numbers)
        np.testing.assert_array_equal(saved['loss'], saved['archived_loss'])
        np.testing.assert_array_equal(saved['loss'], original['loss'][numbers - 1])
        assert np.isfinite(saved['loss']).all()
    dataset = inputs['dataset']
    raw_file = f'w{world}.npz'
    assert dataset['files'][raw_file] == arm['data_file_sha256']
    with np.load(Path(dataset['path']).parent / raw_file, allow_pickle=False) as raw:
        for step in STEPS:
            with np.load(member(f's{step}.npz'), allow_pickle=False) as saved:
                a = dict(saved)
            verify_snapshot(a, cfg, step)
            verify_panels(raw, a)
            np.testing.assert_array_equal(a['pair_e'], raw['pair_e'].reshape(CUES))
            yield step, a, member(f's{step}_sae.pt')


def analyze(snapshots, cfg):
    worlds = FIT + TEST
    draws = np.random.default_rng(SEED).integers(len(TEST), size=(DRAWS, len(TEST)))
    world_rows, summaries, pairs, function_rows, function_intervals, scalers = [], [], [], [], [], []
    for step in STEPS:
        for s, site in enumerate(SITES):
            for e, eta in enumerate(cfg['etas']):
                base = dict(step=step, site=site, eta=eta)
                batches, by_function = {}, {}
                for world in worlds:
                    a = snapshots[world, step]
                    i, j, excluded = eligible_pairs(a['source_cue'], a['target_cue'], a['zero_direction'][s, e],
                                                     a['actual_step_norm'][s, e], eta)
                    actual = a['gain'][s, e, i, j]
                    blocks = features(a, site, i, j)
                    sources, targets = a['source_cue'][i], a['target_cue'][j]
                    counts = dict(**excluded, n_sources_total=len(a['source_cue']), n_targets_total=len(a['target_cue']))
                    batches[world] = blocks, actual, sources, targets, counts
                    if world in TEST:
                        same = blocks['oracle']['same_function']
                        values = {'gain': actual}
                        values.update({k: v for block in ('h', 'pca', 'random', 'sae', 'scores', 'gradient', 'utility')
                                       for k, v in blocks[block].items()})
                        for name, value in values.items():
                            row = dict(**base, world=world, metric=name, **function_summary(value, same))
                            function_rows.append(row)
                            by_function.setdefault(name, []).append(row['same_minus_other'])
                for name, values in by_function.items():
                    function_intervals.append(dict(**base, metric=name, **interval(values, draws)))

                evaluated = {}
                for view in DESIGNS:
                    fit_design = [design_matrix(batches[world][0], view) for world in FIT]
                    columns = fit_design[0][0]
                    assert all(names == columns for names, _ in fit_design)
                    x_fit = np.concatenate([x for _, x in fit_design])
                    y_fit = np.concatenate([batches[world][1] for world in FIT])
                    mean, scale, intercept, beta = fit_ridge(x_fit, y_fit)
                    scalers.append(dict(**base, view=view, columns=list(columns), mean=mean.tolist(),
                                        scale=scale.tolist(), intercept=intercept, beta=beta.tolist(),
                                        n_fit_pairs=len(y_fit), fit_worlds=list(FIT)))
                    rows = []
                    for world in TEST:
                        blocks, actual, sources, targets, counts = batches[world]
                        names, x = design_matrix(blocks, view)
                        assert names == columns
                        if len(actual):
                            result = score(actual, intercept + ((x - mean) / scale) @ beta, sources, targets)
                        else:
                            result = dict(n_pairs=0, n_targets=0, **dict.fromkeys(PERFORMANCE))
                        rows.append(result)
                        world_rows.append(dict(**base, world=world, view=view, **counts, **result))
                    evaluated[view] = rows
                    for metric in PERFORMANCE:
                        summaries.append(dict(**base, view=view, metric=metric,
                                              **interval([row[metric] for row in rows], draws)))
                for added, ref in CONTRASTS:
                    for metric, sign in (('mse', -1), ('selected_gain', 1)):
                        values = [sign * (a[metric] - b[metric]) if a[metric] is not None and b[metric] is not None else None
                                  for a, b in zip(evaluated[added], evaluated[ref], strict=True)]
                        name = 'mse_reduction' if metric == 'mse' else 'selected_gain_improvement'
                        pairs.append(dict(**base, added=added, reference=ref, metric=name, **interval(values, draws)))
    return world_rows, summaries, pairs, function_rows, function_intervals, scalers


def run(tag, input_tag):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import universal as u

    assert tag.isidentifier() and input_tag.isidentifier() and tag != input_tag
    root = u.ROOT / 'analysis' / input_tag
    seal = root / 'manifest.json'
    digest = u.sha(seal)
    manifest = u.read(seal)
    assert manifest['kind'] == 'v5_synthetic_transfer'
    files = manifest['files']
    assert {'config.json', 'inputs.json'} <= files.keys()
    u.check_files(root, files)
    assert u.sha(seal) == digest
    cfg, inputs = u.read(root / 'config.json'), u.read(root / 'inputs.json')
    assert cfg == manifest['config'] and inputs == manifest['inputs']
    assert cfg.keys() == {'source', 'label', 'worlds', 'steps', 'etas', 'sae_steps', 'seed'}
    assert len(cfg['worlds']) == len(FIT + TEST) and set(cfg['worlds']) == set(FIT + TEST)
    assert tuple(cfg['steps']) == STEPS and cfg['etas'] and cfg['sae_steps'] > 0
    assert cfg['source'].isidentifier() and cfg['label'].isidentifier()
    assert len(cfg['etas']) == len(set(cfg['etas'])) and all(np.isfinite(eta) and eta > 0 for eta in cfg['etas'])
    for name, value in manifest['sources'].items():
        assert files['src/' + name] == value
    source_path = u.ROOT / 'v5' / cfg['source'] / 'manifest.json'
    dataset_path = u.ROOT / 'inputs' / 'v5a2' / 'manifest.json'
    source = checked_manifest(u, inputs['source'], source_path)
    dataset = checked_manifest(u, inputs['dataset'], dataset_path)
    assert source['kind'] == 'v5_qk_run' and source['id'] == u.registry_id('v5/' + cfg['source'])
    assert dataset['kind'] == 'v5_qk_evidence' and dataset['id'] == source['data_asset'] == u.registry_id('inputs/v5a2')
    assert source['data_manifest_sha256'] == inputs['dataset']['sha256']

    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    snapshots, recon = {}, []
    for world in FIT + TEST:
        for step, arrays, sae_path in load_world(u, root, files, cfg, world, inputs, source):
            state = torch.load(sae_path, map_location='cpu', weights_only=True)
            recon.extend(reconstruction(arrays, state, cfg, world, step))
            snapshots[world, step] = arrays
        print(world, 'verified', flush=True)
    world, aggregate, paired, strata, strata_ci, models = analyze(snapshots, cfg)
    for name, rows in (('world', world), ('aggregate', aggregate), ('paired', paired),
                       ('functions', strata), ('function_intervals', strata_ci), ('reconstruction', recon)):
        write_csv(out / (name + '.csv'), rows)
    u.save(out / 'models.json', models)
    script = Path(__file__).resolve()
    code_hash = u.sha(script)
    shutil.copyfile(script, out / script.name)
    assert u.sha(script) == u.sha(out / script.name) == code_hash
    for path, expected in ((seal, digest), (source_path, inputs['source']['sha256']),
                           (dataset_path, inputs['dataset']['sha256'])):
        assert u.sha(path) == expected
    settings = dict(command=[sys.executable, *sys.argv], numpy=np.__version__, torch=str(torch.__version__),
                    fit_worlds=FIT, test_worlds=TEST, ridge_alpha=ALPHA, bootstrap_seed=SEED, bootstrap_draws=DRAWS,
                    interval='Equal-world means and 95% percentile intervals, paired draw indices shared throughout.',
                    zero='Exclude zero-direction source rows. Empty cosine and positive Jaccard return zero.',
                    selection='One admissible source per covered target, highest prediction then lowest source cue ID. Random is the mean over admissible sources. Best uses observed gain.',
                    oracle='Same-function equality is a separate posthoc diagnostic; feature designs are prespecified.',
                    overlap='Histogram intersection, sum of per-bin minima on the independent support panel.',
                    undefined='Empty metrics and constant R2 or rank correlations are blank. Intervals use defined worlds within each bootstrap draw.')
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_synthetic_transfer_report', source=dict(path=str(seal), sha256=digest),
                     inputs=inputs, transfer_sources=manifest['sources'], config=cfg, code_sha256=code_hash,
                     settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    cli.add_argument('transfer_run')
    args = cli.parse_args()
    run(args.tag, args.transfer_run)
