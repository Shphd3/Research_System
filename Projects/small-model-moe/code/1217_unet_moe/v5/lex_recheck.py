"""Transfer the fixed T6 fold policies to T7 targets and measure QK gain."""
import argparse
import importlib
from pathlib import Path
import sys
from time import monotonic

import numpy as np

import lex_fresh as fresh
import lex_policy as policy
import lex_report as report
import lex_triple_report as triples_report
from sae_predict import load_arrays


TAGS = ('lt31', 'lt32', 'lt33', 'lt34')
T6 = 't6real'
ETA, ETA_INDEX = .03, 1
POLICIES = tuple(name for name in policy.POLICIES if name != 'individual')
KINDS = policy.KINDS


def prefix_views(train, lines, positions, counts, observed):
    """Only current-token metadata and prefix activations cross into the fit."""
    return dict(P=policy.prefix_matrix(train, lines, positions, counts),
                H=observed['G'].astype(np.float64), S=report.row_center(observed['scores']),
                A=report.dense_code(observed, 'sae'), R=report.dense_code(observed, 'random'))


def external_kernel(gram, external, train, test):
    within, old_cross, scale = policy.center_kernel(gram, train, test)
    center = gram[np.ix_(train, train)].mean(axis=0)
    new_cross = (external - external.mean(axis=1, keepdims=True) - center + center.mean()) / scale
    return within, np.concatenate((old_cross, new_cross)), scale


def transfer(old, new, effects, old_block, new_block, old_kind, new_kind):
    """Fit once per fold on old target rows and apply that fit to both held sets."""
    assert effects.shape[0] == 1
    blocks = effects.shape[1]
    old_pred, new_pred = [np.empty((len(POLICIES), len(block), 1, KINDS)) for block in (old_block, new_block)]
    old_actual = np.empty((len(old_block), 1, KINDS))
    grams = {name: value @ value.T for name, value in old.items()}
    counts, centers, bases, intercepts, scales = [], [], [], [], []
    for held in range(blocks):
        train = np.flatnonzero(old_block != held)
        test = np.flatnonzero(old_block == held)
        external = np.flatnonzero(new_block == held)
        gains, source_counts = policy.fold_gains(effects, held)
        old_actual[test] = gains[test]
        labels = policy.project(gains[train])
        intercept = labels.mean(axis=0)
        center, basis = report.pca16(old['H'][train])
        coords = (old['H'] - center) @ basis
        new_coords = (new['H'][external] - center) @ basis
        cross = {name: new[name][external] @ value[train].T for name, value in old.items()}
        cross['D'] = new_coords @ coords[train].T
        kernels = {name: external_kernel(gram, cross[name], train, test)
                   for name, gram in dict(grams, D=coords @ coords.T).items()}
        predictions = {name: policy.fit_design(kernels, name, labels, intercept) for name in policy.DESIGNS}
        shape = (len(test) + len(external), 1, KINDS)
        predictions.update({'always_' + action: np.broadcast_to(policy.project(row), shape)
                            for action, row in zip(policy.ACTIONS, np.eye(KINDS), strict=True)})
        predictions['constant'] = np.broadcast_to(intercept, shape)
        by_kind = np.stack([labels[old_kind[train] == k].mean(axis=0) for k in range(KINDS)])
        predictions['type'] = by_kind[np.concatenate((old_kind[test], new_kind[external]))]
        scores = np.stack([predictions[name] for name in POLICIES])
        old_pred[:, test], new_pred[:, external] = np.split(scores, [len(test)], axis=1)
        counts.append(source_counts)
        centers.append(center)
        bases.append(basis)
        intercepts.append(intercept)
        scales.append([kernels[name][2] for name in (*old, 'D')])
    assert np.isfinite(old_pred).all() and np.isfinite(new_pred).all()
    return dict(pred=new_pred, choice=new_pred.argmax(axis=-1), old_pred=old_pred, old_actual=old_actual,
                source_counts=np.stack(counts), pca_center=np.stack(centers), pca_basis=np.stack(bases),
                intercept=np.stack(intercepts), kernel_scale=np.asarray(scales), scale_views=np.array([*old, 'D']))


def verify_old(result, archived, target, prefix):
    np.testing.assert_array_equal(archived['policy'], policy.POLICIES)
    np.testing.assert_array_equal(archived['action'], policy.ACTIONS)
    assert (archived['group'][ETA_INDEX], archived['eta'][ETA_INDEX]) == ('qk', ETA)
    for key in ('line', 'index', 'block', 'kind', 'sample', 'pos', 'token', 'target'):
        np.testing.assert_array_equal(archived[key], target[key], err_msg=key)
    np.testing.assert_array_equal(archived['prefix'], prefix)
    rows = [policy.POLICIES.index(name) for name in POLICIES]
    eta = slice(ETA_INDEX, ETA_INDEX + 1)
    np.testing.assert_allclose(result['old_actual'], archived['actual'][:, eta], atol=1e-12, rtol=0)
    expected = archived['pred'][rows, :, eta, :]
    np.testing.assert_allclose(result['old_pred'], expected, atol=1e-12, rtol=1e-9)
    np.testing.assert_array_equal(result['old_pred'].argmax(-1), archived['choice'][rows, :, eta])
    for key in ('source_counts', 'scale_views'):
        np.testing.assert_array_equal(result[key], archived[key])
    np.testing.assert_allclose(result['intercept'], archived['intercept'][:, eta], atol=1e-12, rtol=0)
    np.testing.assert_allclose(result['kernel_scale'], archived['kernel_scale'], atol=1e-12, rtol=1e-9)
    return float(np.abs(result['old_pred'] - expected).max())


def direction_effects(improvement, blocks, n):
    """Restore source block, action, target block, kind and sample axes."""
    assert improvement.shape == (blocks * KINDS, 1, blocks * KINDS * n)
    return improvement.reshape(1, blocks, KINDS, blocks, KINDS, n)


def held_actual(effects):
    _, blocks, _, _, _, n = effects.shape
    actual = []
    for held in range(blocks):
        gains, counts = policy.fold_gains(effects, held)
        assert counts[held] == blocks - 1
        actual.append(gains.reshape(blocks, KINDS * n, 1, KINDS)[held])
    return np.concatenate(actual)


def score_blocks(result, keep):
    blocks, n = keep.shape
    actual = result['actual'].reshape(blocks, KINDS, n, KINDS)
    pred = result['pred'].reshape(len(POLICIES), *actual.shape)
    choice = result['choice'].reshape(pred.shape[:-1])
    gain = result['gain'].reshape(choice.shape)
    gap = pred[..., 2] - pred[..., 0]
    rank = (gap[:, :, 2] > gap[:, :, 0]) + .5 * (gap[:, :, 2] == gap[:, :, 0])
    mask = keep[:, None, :]
    triples = keep.sum(1)
    return dict(n=KINDS * triples, triples=triples,
                actual=np.where(mask[..., None], actual, 0).sum((1, 2)),
                pred=np.where(mask[..., None], pred, 0).sum((2, 3)),
                choices=np.stack([((choice == k) & mask).sum((2, 3)) for k in range(KINDS)], axis=-1),
                gain=np.where(mask, gain, 0).sum((2, 3)),
                rank=np.where(keep, rank, 0).sum(2))


def summary_rows(identity, stats, subset):
    mean = policy.mean_or_blank
    constant = POLICIES.index('constant')
    for block in (*range(len(stats['n'])), 'all'):
        use = slice(None) if block == 'all' else slice(block, block + 1)
        n, triples = (int(stats[key][use].sum()) for key in ('n', 'triples'))
        actual = stats['actual'][use].sum(0)
        for i, name in enumerate(POLICIES):
            pred = stats['pred'][i, use].sum(0)
            gain = stats['gain'][i, use].sum()
            counts = stats['choices'][i, use].sum(0)
            yield dict(**identity, subset=subset, target_block=block, group='qk', eta=ETA, policy=name,
                       n=n, triples=triples, gain=mean(gain, n),
                       gain_minus_constant=mean(gain - stats['gain'][constant, use].sum(), n),
                       rank_C_over_A=mean(stats['rank'][i, use].sum(), triples),
                       **{f'choice_{a}': float(v) for a, v in zip(policy.ACTIONS, counts, strict=True)},
                       **{f'actual_{a}': mean(v, n) for a, v in zip(policy.ACTIONS, actual, strict=True)},
                       **{f'pred_{a}': mean(v, n) for a, v in zip(policy.ACTIONS, pred, strict=True)},
                       **{'actual_' + key: mean(v, n) for key, v in policy.contrast_columns(actual).items()},
                       **{'pred_' + key: mean(v, n) for key, v in policy.contrast_columns(pred).items()})


def paired_rows(models, subset, draws):
    counts = next(iter(models.values()))['n']
    assert all(np.array_equal(counts, stats['n']) for stats in models.values())
    n = int(counts.sum())
    for name, base in policy.COMPARISONS:
        i, j = POLICIES.index(name), POLICIES.index(base)
        delta = np.stack([stats['gain'][i] - stats['gain'][j] for stats in models.values()])
        pooled = delta.mean(0)
        low, high, supported = policy.paired_interval(pooled, counts, draws)
        means = [policy.mean_or_blank(value, n) for value in delta.sum(1)]
        yield dict(subset=subset, group='qk', eta=ETA, policy=name, base_policy=base, n=n, triples=n // KINDS,
                   blocks=len(counts), supported_blocks=int(np.count_nonzero(counts)),
                   gain_difference=policy.mean_or_blank(pooled.sum(), n), lower=low, upper=high,
                   bootstrap_seed=fresh.SEED, bootstrap_draws=len(draws), supported_draws=supported,
                   positive_models=sum(value is not None and value > 0 for value in means),
                   negative_models=sum(value is not None and value < 0 for value in means),
                   tied_models=sum(value == 0 for value in means),
                   **{f'delta_{tag}': value for tag, value in zip(models, means, strict=True)})


def load_frozen(cfg, original_model, dest, u):
    import engine
    import nat_train
    import probe_capture
    import sae_collect as collect
    import sae_step
    import torch

    assets = ('inputs/dclm', 'remote/n10e/results', 'remote/n11a/results')
    fresh.check_assets(dest, assets, u)
    dclm, sae_dir, spec, inputs = collect.assets(u, cfg, dest)
    assert spec == original_model['source']
    torch.manual_seed(cfg['seed'])
    model = probe_capture.load_model(spec)
    assert engine.fingerprint(model) == original_model['fingerprint']
    stepper = sae_step.Stepper(model)
    encoders = nat_train.load_encoders(sae_dir, spec, cfg, stepper.device, u)
    u.save(dest / 'model.json', original_model)
    return stepper, encoders, dclm, inputs


def source_directions(stepper, cache, cfg, qk):
    import lex_step
    import sae_collect as collect
    import torch

    m, n = cfg['m'], cfg['n']
    assert len(cache) == m * n and m == fresh.BLOCKS * KINDS
    directions = collect.feature_gradients(stepper, cache, 'qk', m, n)
    parameter_names = stepper.groups['qk']
    np.testing.assert_array_equal(parameter_names, qk['parameter_names'])
    matrix = lex_step.direction_rows(directions)
    assert matrix.shape == (m, int(qk['parameter_count']))
    norms = collect._array(torch.stack([direction.grad_norm for direction in directions]))
    np.testing.assert_allclose(norms, qk['source_grad_norm'], atol=1e-7, rtol=3e-5)
    unit_norms = collect._array(torch.linalg.vector_norm(matrix.double(), dim=1))
    np.testing.assert_allclose(unit_norms, qk['source_direction_norm_fp64'], atol=2e-6, rtol=2e-6)
    return directions, norms, unit_norms, collect._array(matrix)


def check_capture(actual, archived, fields):
    for key in fields:
        if key in ('F', 'G', 'X', 'nll', 'scores', 'margin'):
            np.testing.assert_allclose(actual[key], archived[key], atol=3e-5, rtol=2e-6, err_msg=key)
        elif key in ('sae_values', 'random_values'):
            np.testing.assert_allclose(actual[key], archived[key], atol=1e-5, rtol=2e-5, err_msg=key)
        else:
            np.testing.assert_array_equal(actual[key], archived[key], err_msg=key)


def calibrate_source(stepper, encoders, train, selection, origin, cfg, qk, u):
    import lex_step
    import sae_collect as collect
    import torch

    saved = u.read(origin / 'calibration.json')
    marks = np.asarray(saved['fit_gradient']['fit_indices'])
    fit = selection['fit']
    words, pos, y = lex_step.prefix_batch(train[fit['line'][marks]], fit['pos'][marks], stepper.device)
    cache = lex_step.lexical_cache(stepper, words, pos, y)
    calibration = collect.calibrate(stepper, cache, words, ('qk',))
    assert calibration['passed'] and calibration['samples'] == saved['fit_gradient']['samples']
    np.testing.assert_allclose(calibration['gradients']['qk']['norm'],
                               saved['fit_gradient']['gradients']['qk']['norm'], atol=1e-7, rtol=3e-5)
    source, cache, forward = lex_step.capture_split(stepper, encoders['sae'], encoders['random'], train,
                                                    selection['source'], cfg['hook'], fit=False)
    assert forward['samples'] == saved['forward']['source']['samples']
    fields = ('line', 'index', 'pos', 'token', 'target', 'F', 'G', 'X', 'nll', 'scores', 'pair', 'margin',
              'sae_idx', 'sae_values', 'random_idx', 'random_values', 'token_repeated')
    check_capture(source, load_arrays(origin / 'source.npz'), fields)
    row = torch.arange(len(cache), device=stepper.device)
    source_words, source_pos, source_y = lex_step.prefix_batch(train[source['line']], source['pos'], stepper.device)
    np.testing.assert_array_equal(collect._array(source_words[row, source_pos]), source['token'])
    np.testing.assert_array_equal(collect._array(source_y), source['target'])
    directions, norms, unit_norms, matrix = source_directions(stepper, cache, cfg, qk)
    audit = dict(fit_gradient=dict(calibration, fit_indices=marks.tolist()), source_forward=forward,
                 archived_source_forward=saved['forward']['source'], source_fields=list(fields),
                 direction_shape=list(matrix.shape), direction_sha256=u.digest(matrix),
                 source_grad_norm_max_error=float(np.abs(norms - qk['source_grad_norm']).max()))
    return directions, norms, unit_norms, audit


def run_model(dest, origin, t6, cfg, old, old_data, target, n, masks, expected_assets, u):
    import engine
    import lex_step
    import sae_collect as collect
    import torch

    dest.mkdir()
    torch.cuda.reset_peak_memory_stats()
    timings = {}
    begin = monotonic()
    stepper, encoders, dclm, assets = load_frozen(cfg, u.read(origin / 'model.json'), dest, u)
    assert assets == expected_assets
    train = np.load(dclm / 'train.npy', mmap_mode='r', allow_pickle=False)

    def mark(name, started):
        torch.cuda.synchronize()
        timings[name] = monotonic() - started

    mark('load', begin)
    begin = monotonic()
    observed, target_cache, calibration = lex_step.capture_split(stepper, encoders['sae'], encoders['random'],
                                                                train, target, cfg['hook'], fit=False)
    old_target = old['target']
    old_observed = load_arrays(origin / 'target.npz')
    old_views, new_views = (prefix_views(train, rows['line'], rows['pos'], rows['token_count'], capture)
                            for rows, capture in ((old_target, old_observed), (target, observed)))
    old_effects = direction_effects(old_data['improvement'][:, ETA_INDEX:ETA_INDEX + 1], fresh.BLOCKS, cfg['n'])
    predictions = transfer(old_views, new_views, old_effects, old_target['block'], target['block'],
                           old_target['kind'], target['kind'])
    archived = load_arrays(t6 / origin.name / 'predictions.npz')
    parity = verify_old(predictions, archived, old_target, old_views['P'])
    del predictions['old_pred'], predictions['old_actual']
    prediction_path = dest / 'predictions.npz'
    np.savez_compressed(prediction_path, **predictions, policy=POLICIES, action=policy.ACTIONS, eta=ETA,
                        prefix=new_views['P'], line=target['line'], block=target['block'])
    prediction_sha = u.sha(prediction_path)
    u.save(dest / 'prediction_seal.json', dict(sha256=prediction_sha, old_prediction_max_abs=parity))
    np.savez_compressed(dest / 'observed.npz', **observed)
    mark('capture_and_predict', begin)

    begin = monotonic()
    directions, norms, unit_norms, audit = calibrate_source(stepper, encoders, train, old, origin, cfg, old_data, u)
    u.save(dest / 'calibration.json', dict(audit, fresh_forward=calibration, old_prediction_max_abs=parity))
    mark('source_calibration_and_directions', begin)
    begin = monotonic()
    sweep = {key: collect._array(value) for key, value in
             stepper.sweep(target_cache, directions, (ETA,), batch_size=collect.BATCH).items()}
    np.testing.assert_array_equal(sweep['baseline_pair'], observed['pair'])
    np.testing.assert_allclose(sweep['before'], observed['nll'], atol=3e-5, rtol=2e-6)
    np.testing.assert_allclose(sweep['applied_norm'][:, 0], old_data['applied_norm'][:, ETA_INDEX], atol=1e-7, rtol=3e-5)
    actual = held_actual(direction_effects(sweep['improvement'], fresh.BLOCKS, n))
    choice = predictions['choice']
    gain = np.take_along_axis(actual[None], choice[..., None], axis=-1)[..., 0]
    assert u.sha(prediction_path) == prediction_sha
    np.savez_compressed(dest / 'transfer.npz', **sweep, actual=actual, choice=choice, gain=gain, eta=ETA,
                        policy=POLICIES, action=policy.ACTIONS, source_grad_norm=norms,
                        source_direction_norm_fp64=unit_norms, parameter_names=old_data['parameter_names'],
                        source_block=old['source']['block'][::cfg['n']], source_kind=old['source']['kind'][::cfg['n']],
                        line=target['line'], matched=masks['matched_positions'])
    mark('sweep_and_measure', begin)
    fingerprint = engine.fingerprint(stepper.model)
    assert fingerprint == u.read(dest / 'model.json')['fingerprint']
    u.save(dest / 'finish.json', dict(fingerprint=fingerprint, timings=timings, seconds=sum(timings.values()),
                                      prediction_sha256=prediction_sha,
                                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                      peak_reserved_bytes=torch.cuda.max_memory_reserved()))
    return {name: score_blocks(dict(actual=actual, gain=gain, **predictions), keep) for name, keep in masks.items()}


def run(tag, fresh_tag):
    import lex_step
    import lex_triples
    import torch
    import universal as u

    started = monotonic()
    for name in (tag, fresh_tag):
        lex_triples.check_tag(name)
    assert u.os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    root, dclm = u.ROOT / 'analysis', u.ROOT / 'inputs/dclm'
    out, t6 = root / tag, root / T6
    out.mkdir(exist_ok=False)
    # Check access before opening the corpus or model artifacts.
    fresh.check_assets(out, ('inputs/dclm',), u)
    target, cfg, old, pair_manifest, inputs, fresh_identity = fresh.verify(root / fresh_tag, dclm)
    pair_path = Path(inputs['t3']['path'])
    assert (pair_manifest['config']['blocks'], pair_manifest['config']['n']) == (policy.BLOCKS, policy.N)
    policy.verify_target_ids(old, policy.BLOCKS, policy.N)
    required = ('settings.json', 'src/lex_policy.py', *(f'{name}/predictions.npz' for name in TAGS))
    t6_manifest, t6_identity = report.sealed(t6, 'v5_lexical_policy', required, u)
    assert t6_manifest['pairs'] == inputs['t3'] and t6_manifest['dclm'] == inputs['dclm']
    assert t6_manifest['exclusion'] == pair_manifest['exclusion']
    t6_settings = u.read(t6 / 'settings.json')
    assert t6_settings == t6_manifest['settings']
    assert t6_settings['ridge'] == policy.RIDGE == 10. and t6_settings['primary'] == ['qk', ETA]
    assert tuple(t6_settings['designs']) == policy.DESIGNS and tuple(t6_settings['actions']) == policy.ACTIONS
    assert u.sha(policy.__file__) == t6_manifest['files']['src/lex_policy.py']
    origins = {entry['tag']: entry for entry in t6_manifest['inputs']}
    assert len(t6_manifest['inputs']) == len(origins) == len(TAGS) and origins.keys() == set(TAGS)
    assert len({entry['fingerprint'] for entry in origins.values()}) == len(TAGS)
    modules = ('lex_fresh', 'lex_policy', 'lex_triple_report', 'lex_report', 'lex_triples', 'lex_pairs', 'sae_predict',
               'lex_step', 'sae_collect', 'sae_step', 'nat_train', 'nat_data', 'nat_gain', 'universal', 'util',
               'engine', 'per_layer', 'pyramid', 'probe_capture', 'pair_response', 'topk_sae', 'joint_query',
               'phase_layout', 'text_verify')
    paths = [Path(__file__).resolve(), *(Path(importlib.import_module(name).__file__).resolve() for name in modules)]
    sources = fresh.snapshot(out, paths, u)
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    u.save(out / 'environment.json', dict(command=[sys.executable, *sys.argv], python=sys.version,
           numpy=np.__version__, torch=str(torch.__version__), cuda=torch.version.cuda,
           gpu=torch.cuda.get_device_name(), cublas_workspace=u.os.environ['CUBLAS_WORKSPACE_CONFIG']))
    n = cfg['n']
    matched = triples_report.matched_positions(target, fresh.BLOCKS, n)
    masks = dict(all=np.ones_like(matched), matched_positions=matched)
    by_subset = {subset: {} for subset in masks}
    model_assets = {}
    for name in TAGS:
        origin = root / name
        old_cfg, data, observed_identity = triples_report.read_run(
            origin, pair_path.parent, inputs['t3']['sha256'], old, pair_manifest, dclm, u)
        assert observed_identity == origins[name]
        assert {key: value for key, value in old_cfg.items() if key != 'lm'} == t6_settings['config']
        assert old_cfg['hook'] == 'G' and tuple(old_cfg['etas']) == policy.ETAS
        manifest = u.read(observed_identity['path'])
        model_assets[name] = manifest['inputs']
        assert u.sha(lex_step.__file__) == manifest['files']['src/lex_step.py']
        for subset, stats in run_model(out / name, origin, t6, old_cfg, old, data['qk'], target, n, masks,
                                       model_assets[name], u).items():
            by_subset[subset][name] = stats
        print(name, 'verified and measured', flush=True)
    draws = np.random.default_rng(fresh.SEED).integers(fresh.BLOCKS, size=(policy.DRAWS, fresh.BLOCKS))
    summaries, paired = [], []
    for subset, models in by_subset.items():
        members = list(models.values())
        for name, stats in models.items():
            summaries.extend(summary_rows(dict(tag=name, lm=origins[name]['lm']), stats, subset))
        pooled = {key: np.mean([item[key] for item in members], axis=0) for key in members[0]}
        summaries.extend(summary_rows(dict(tag='pooled', lm='equal_weight_four'), pooled, subset))
        paired.extend(paired_rows(models, subset, draws))
    report.write_csv(out / 'summary.csv', summaries)
    report.write_csv(out / 'paired.csv', paired)
    np.save(out / 'bootstrap_blocks.npy', draws)
    for entry in (fresh_identity, t6_identity, *origins.values(), inputs['t3'], inputs['t2']):
        fresh.check_identity(entry, u)
        manifest = u.read(entry['path'])
        u.check_files(Path(entry['path']).parent, manifest['files'])
        fresh.check_identity(entry, u)
    for assets in model_assets.values():
        for location, entry in assets.items():
            directory = Path(location)
            assert u.sha(directory / 'manifest.json') == entry['manifest_sha256']
            u.check_files(directory, entry['files'])
    fresh.check_snapshot(out, paths, sources, u)
    identities = dict(selection=inputs, fresh=fresh_identity, t6=t6_identity, models=origins, assets=model_assets)
    u.save(out / 'inputs.json', identities)
    settings = dict(group='qk', eta=ETA, ridge=policy.RIDGE, bootstrap_seed=fresh.SEED, draws=policy.DRAWS,
                    policy=POLICIES, comparisons=policy.COMPARISONS, triples_per_block=n,
                    features='T6 prefix statistics and current-token frequency, frozen G, centered router scores, SAE and random codes. PCA and kernel scaling use only old training rows. Type alone receives the held kind.',
                    gain='Before minus after NLL. Each held action averages the 11 source blocks other than its own. Old training labels omit the folded-out source block and each training row’s own block.',
                    matching='The T3 matched-position rule applies to all three documents together and affects evaluation only.',
                    intervals='Paired percentile bootstrap of held blocks, shared across models and policies. Equal model weight and retained document weighting. Zero-support draws are omitted.',
                    axes='Predictions use policy, document, eta, action. Actual uses document, eta, action. Sweep uses source direction, eta, document. Source directions are block then action.',
                    seconds=monotonic() - started)
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_lexical_policy_recheck', settings=settings, sources=sources, inputs=identities))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    cli.add_argument('--fresh', required=True)
    args = cli.parse_args()
    run(args.tag, args.fresh)
