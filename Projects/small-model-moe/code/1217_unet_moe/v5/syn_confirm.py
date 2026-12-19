"""Collect and evaluate the preregistered C2 replication of T5 transfer."""
import argparse
from itertools import product
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch

import syn_report as sr


WORLDS = tuple(range(173201, 173241))
SOURCE_REL = 'v5/q12c'
DATA_REL = 'inputs/v5b2'
DATA_SHA256 = '9d490dfbda41765a38714b5afd103e930f31ae6a10e27101c9789d6922cad095'
MODELS_SHA256 = 'c788bfa22b755a268db7c89512982a3fcc7d00fa56c81947b377dbd712abbb44'
ETAS = (.03,)
BOOTSTRAP_SEED, DRAWS, DRAW_BATCH = 12171215, 20000, 1024
CONTRASTS = (
    ('simple+sae', 'simple'),
    ('simple+amplitude+sae', 'simple+amplitude'),
    ('simple+gradient+sae', 'simple+gradient'),
    ('simple+gradient', 'simple'),
    ('C+sae', 'C+random'),
)
PAIRED_METRICS = (
    ('selected_gain', 'selected_gain_improvement', 1),
    ('mse', 'mse_reduction', -1),
    ('r2', 'r2_difference', 1),
    ('sign_accuracy', 'sign_accuracy_difference', 1),
    ('rank_corr', 'rank_corr_difference', 1),
)


def config():
    return dict(source='q12c', label='route', worlds=list(WORLDS), steps=list(sr.STEPS),
                etas=list(ETAS), sae_steps=256, seed=121706)


def copy_sources(out, u, modules):
    src = out / 'src'
    src.mkdir()
    paths = [Path(__file__).resolve(), *(Path(module.__file__).resolve() for module in modules)]
    hashes = {path.name: u.sha(path) for path in paths}
    assert len(hashes) == len(paths)
    for path in paths:
        shutil.copyfile(path, src / path.name)
    return paths, hashes


def verify_sources(out, u, paths, hashes):
    assert all(u.sha(path) == u.sha(out / 'src' / path.name) == hashes[path.name] for path in paths)


def collect(tag, u):
    import syn_transfer as st
    import util

    cfg = config()
    st.validate_config(cfg)
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    assets = [arg for rel in (SOURCE_REL, DATA_REL) for arg in ('--asset', u.registry_id(rel))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *assets,
                    '--output', str((out / 'access.json').resolve())], cwd=u.REPO, check=True)
    source = st.Archive(u, SOURCE_REL, 'v5_qk_run')
    dataset = st.Archive(u, DATA_REL, 'v5_qk_evidence')
    assert source.manifest['data_asset'] == dataset.manifest['id']
    assert source.manifest['data_manifest_sha256'] == dataset.sha == DATA_SHA256
    source_cfg = u.read(source.file('config.json'))
    assert source_cfg['data'] == 'v5b2' and source_cfg['worlds'] == cfg['worlds']
    data = st.data
    fields = ('span', 'batch', 'warm', 'mix', 'review', 'eval_rows')
    assert tuple(dataset.manifest[name] for name in fields) == (
        45, data.BATCH, data.WARM, data.MIX, data.REVIEW, data.EVAL_ROWS)
    route_records = [row for row in source.manifest['records'] if row['label'] == cfg['label']]
    records = {row['world']: row for row in route_records}
    items = {row['world']: row for row in dataset.manifest['records']}
    assert len(route_records) == len(WORLDS) and records.keys() == set(WORLDS)
    assert len(items) == len(dataset.manifest['records']) and items.keys() == set(dataset.manifest['worlds'])
    st.qr.cpu_setup()
    u.save(out / 'config.json', cfg)
    u.save(out / 'environment.json', dict(command=[sys.executable, *sys.argv], python=sys.version,
           torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads(),
           deterministic=torch.are_deterministic_algorithms_enabled()))
    prefix_bank = sys.modules[st.latent.PrefixRouter.__module__]
    paths, hashes = copy_sources(out, u, (st, st.core, data, st.gain, st.latent, st.prior, st.qr,
                                         prefix_bank, prefix_bank.learn, sys.modules[st.TopKSAE.__module__], u, util))
    with (out / 'progress.txt').open('x', buffering=1) as progress:
        for world in WORLDS:
            st.replay_world(source, dataset, source_cfg, records[world], items[world], cfg, out / f'w{world}')
            message = f'{world} replay and collection verified'
            print(message, flush=True)
            progress.write(message + '\n')
    verify_sources(out, u, paths, hashes)
    inputs = dict(source=source.finish(), dataset=dataset.finish())
    u.save(out / 'inputs.json', inputs)
    u.seal(out, dict(kind='v5_synthetic_transfer', config=cfg, inputs=inputs, sources=hashes))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


def index_models(rows):
    model_index = {}
    expected = set(product(sr.STEPS, sr.SITES, ETAS, sr.DESIGNS))
    for row in rows:
        key = row['step'], row['site'], row['eta'], row['view']
        assert row['fit_worlds'] == list(sr.FIT) and row['n_fit_pairs'] > 0
        assert key not in model_index
        model_index[key] = row
    assert model_index.keys() == expected
    return model_index


def predict(blocks, model):
    columns, matrix = sr.design_matrix(blocks, model['view'])
    assert columns == tuple(model['columns'])
    return model['intercept'] + ((matrix - model['mean']) / model['scale']) @ np.asarray(model['beta'])


def score_views(blocks, actual, sources, targets, models):
    for model in models:
        prediction = predict(blocks, model)
        result = (sr.score(actual, prediction, sources, targets) if len(actual)
                  else dict(n_pairs=0, n_targets=0, **dict.fromkeys(sr.PERFORMANCE)))
        yield model['view'], result


def function_masks(source_e, target_e):
    same = source_e == target_e
    source_rare, target_rare = source_e > 0, target_e > 0
    rare = source_rare & target_rare
    return {
        'all_same_vs_other': (same, ~same),
        'rare_same_vs_other': (rare & same, rare & ~same),
        'public_to_rare_vs_rare_to_public': (~source_rare & target_rare, source_rare & ~target_rare),
    }


def function_rows(base, arrays, site, sources, targets, actual, blocks):
    pair_e = arrays['pair_e']
    masks = function_masks(pair_e[sources], pair_e[targets])
    values = {'gain': actual}
    values.update({name: value for block in ('h', 'pca', 'random', 'sae', 'scores', 'gradient', 'utility')
                   for name, value in blocks[block].items()})
    for subgroup, (left, right) in masks.items():
        keep = left | right
        for metric, value in values.items():
            yield dict(**base, metric=metric, subgroup=subgroup,
                       **sr.function_summary(value[keep], left[keep]))

    # Each raw source-gradient norm contributes once per cue, including zero directions.
    norms = arrays['source_grad_norm_' + site]
    public = pair_e[arrays['source_cue']] == 0
    a, b = float(np.median(norms[public])), float(np.median(norms[~public]))
    yield dict(**base, metric='source_grad_norm_median', subgroup='public_vs_rare',
               n_same=int(public.sum()), n_other=int((~public).sum()), mean_same=a, mean_other=b,
               same_minus_other=a - b)


def evaluate_snapshot(world, step, arrays, models):
    for s, site in enumerate(sr.SITES):
        for e, eta in enumerate(ETAS):
            base = dict(step=step, site=site, eta=eta, world=world)
            i, j, excluded = sr.eligible_pairs(arrays['source_cue'], arrays['target_cue'],
                                                arrays['zero_direction'][s, e], arrays['actual_step_norm'][s, e], eta)
            actual = arrays['gain'][s, e, i, j]
            blocks = sr.features(arrays, site, i, j)
            sources, targets = arrays['source_cue'][i], arrays['target_cue'][j]
            counts = dict(**excluded, n_sources_total=len(arrays['source_cue']),
                          n_targets_total=len(arrays['target_cue']))
            frozen = (models[step, site, eta, view] for view in sr.DESIGNS)
            scores = [dict(**base, view=view, **counts, **result)
                      for view, result in score_views(blocks, actual, sources, targets, frozen)]
            yield scores, list(function_rows(base, arrays, site, sources, targets, actual, blocks))


def bootstrap_indices(n):
    return np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(DRAWS, n))


def interval(values, draws):
    """Match T5's equal-world percentile interval with bounded temporary arrays."""
    values = np.asarray([np.nan if value is None else value for value in values], dtype=np.float64)
    defined = np.isfinite(values)
    if not defined.any():
        return dict(point=None, lower=None, upper=None, n_worlds=0, valid_draws=0)
    means = []
    for start in range(0, len(draws), DRAW_BATCH):
        sampled = values[draws[start:start + DRAW_BATCH]]
        count = np.isfinite(sampled).sum(axis=1)
        valid = count > 0
        means.append(np.nansum(sampled, axis=1)[valid] / count[valid])
    distribution = np.concatenate(means)
    lower, upper = np.percentile(distribution, (2.5, 97.5)).tolist()
    return dict(point=float(values[defined].mean()), lower=lower, upper=upper,
                n_worlds=int(defined.sum()), valid_draws=len(distribution))


def paired_interval(treated, reference, metric, sign, draws):
    values = []
    for a, b in zip(treated, reference, strict=True):
        assert a['world'] == b['world']
        x, y = a[metric], b[metric]
        values.append(sign * (x - y) if x is not None and y is not None else None)
    return interval(values, draws)


def summarize(world_rows, strata, worlds, draws):
    scores = {(r['step'], r['site'], r['eta'], r['view'], r['world']): r for r in world_rows}
    aggregate, paired = [], []
    for step, site, eta in product(sr.STEPS, sr.SITES, ETAS):
        base = dict(step=step, site=site, eta=eta)
        groups = {view: [scores[step, site, eta, view, world] for world in worlds] for view in sr.DESIGNS}
        for view, rows in groups.items():
            for metric in sr.PERFORMANCE:
                aggregate.append(dict(**base, view=view, metric=metric,
                                      **interval([row[metric] for row in rows], draws)))
        for added, reference in CONTRASTS:
            for metric, name, sign in PAIRED_METRICS:
                paired.append(dict(**base, added=added, reference=reference, metric=name,
                                   **paired_interval(groups[added], groups[reference], metric, sign, draws)))

    grouped = {}
    for row in strata:
        key = tuple(row[name] for name in ('step', 'site', 'eta', 'metric', 'subgroup'))
        grouped.setdefault(key, {})[row['world']] = row
    function_intervals = []
    for (step, site, eta, metric, subgroup), rows in grouped.items():
        for statistic in ('mean_same', 'mean_other', 'same_minus_other'):
            values = [rows[world][statistic] for world in worlds]
            function_intervals.append(dict(step=step, site=site, eta=eta, metric=metric, subgroup=subgroup,
                                           statistic=statistic, **interval(values, draws)))
    return aggregate, paired, function_intervals


def decision(paired):
    primary, = (row for row in paired if (row['step'], row['site'], row['eta'], row['added'],
                                          row['reference'], row['metric']) == (
        48, 'gate', .03, 'simple+sae', 'simple', 'selected_gain_improvement'))
    assert primary['n_worlds'] == len(WORLDS) and primary['valid_draws'] == DRAWS
    return dict(accepted=primary['lower'] > 0, rule='Primary lower 95% paired percentile bound > 0.',
                primary=primary)


def read_sealed(root, kind, u):
    path = root / 'manifest.json'
    digest = u.sha(path)
    manifest = u.read(path)
    assert manifest['kind'] == kind
    u.check_files(root, manifest['files'])
    assert u.sha(path) == digest
    return manifest, dict(path=str(path), sha256=digest)


def analyze(tag, input_tag, u):
    root = u.ROOT / 'analysis' / input_tag
    manifest, collection = read_sealed(root, 'v5_synthetic_transfer', u)
    files = manifest['files']
    assert {'config.json', 'inputs.json'} <= files.keys()
    cfg, inputs = u.read(root / 'config.json'), u.read(root / 'inputs.json')
    assert cfg == manifest['config'] == config() and inputs == manifest['inputs']
    for name, digest in manifest['sources'].items():
        assert files['src/' + name] == digest
    source = sr.checked_manifest(u, inputs['source'], u.ROOT / SOURCE_REL / 'manifest.json')
    dataset = sr.checked_manifest(u, inputs['dataset'], u.ROOT / DATA_REL / 'manifest.json')
    assert source['kind'] == 'v5_qk_run' and source['id'] == u.registry_id(SOURCE_REL)
    assert dataset['kind'] == 'v5_qk_evidence' and dataset['id'] == source['data_asset'] == u.registry_id(DATA_REL)
    assert source['data_manifest_sha256'] == inputs['dataset']['sha256'] == DATA_SHA256

    fit_root = u.ROOT / 'analysis' / 't5report'
    fit_manifest, fit_report = read_sealed(fit_root, 'v5_synthetic_transfer_report', u)
    assert fit_manifest['files']['models.json'] == MODELS_SHA256
    fit_path = fit_root / 'models.json'
    models = index_models(u.read(fit_path))

    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    paths, hashes = copy_sources(out, u, (sr, sr.data, u))
    shutil.copyfile(fit_path, out / 'models.json')
    world_rows, strata = [], []
    for world in WORLDS:
        for step, arrays, _ in sr.load_world(u, root, files, cfg, world, inputs, source):
            for scores, functions in evaluate_snapshot(world, step, arrays, models):
                world_rows.extend(scores)
                strata.extend(functions)
        print(world, 'verified and scored', flush=True)
    draws = bootstrap_indices(len(WORLDS))
    aggregate, paired, function_intervals = summarize(world_rows, strata, WORLDS, draws)
    for name, rows in (('world', world_rows), ('aggregate', aggregate), ('paired', paired),
                       ('functions', strata), ('function_intervals', function_intervals)):
        sr.write_csv(out / (name + '.csv'), rows)
    u.save(out / 'decision.json', decision(paired))
    u.save(out / 'config.json', cfg)
    settings = dict(
        command=[sys.executable, *sys.argv], numpy=np.__version__, torch=str(torch.__version__),
        fit_worlds=list(sr.FIT), test_worlds=list(WORLDS), bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=DRAWS,
        interval='Equal-world means and 95% percentile intervals. All statistics use the same draws in ascending world order.',
        eligibility='T5 excludes zero-direction sources and pairs sharing either visible prompt token.',
        selection='Mean over covered targets. Highest frozen prediction, with ties broken by lowest source cue ID.',
        oracle='C+oracle uses function labels and is diagnostic only. The named contrasts use support features without function labels.',
        strata='Public means pair_e=0. Rare means pair_e>0. In functions.csv, same and other denote the first and second groups named by subgroup. For raw source gradient norms these columns hold medians and counts refer to source cues.',
        missing='Undefined secondary metrics are blank. Paired intervals use worlds with both values defined. The primary requires all 40 worlds.',
    )
    u.save(out / 'settings.json', settings)
    verify_sources(out, u, paths, hashes)
    assert u.sha(fit_path) == u.sha(out / 'models.json') == MODELS_SHA256
    for identity in (collection, fit_report, inputs['source'], inputs['dataset']):
        assert u.sha(identity['path']) == identity['sha256']
    u.seal(out, dict(kind='v5_synthetic_transfer_confirmation', collection=collection, fit_report=fit_report,
                     models_sha256=MODELS_SHA256, inputs=inputs, transfer_sources=manifest['sources'],
                     config=cfg, sources=hashes, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    commands.add_parser('collect').add_argument('tag')
    analysis = commands.add_parser('analyze')
    analysis.add_argument('tag')
    analysis.add_argument('transfer_run')
    args = cli.parse_args()
    assert args.tag.isidentifier()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import universal as u

    if args.command == 'collect':
        collect(args.tag, u)
    else:
        assert args.transfer_run.isidentifier() and args.tag != args.transfer_run
        analyze(args.tag, args.transfer_run, u)


if __name__ == '__main__':
    main()
