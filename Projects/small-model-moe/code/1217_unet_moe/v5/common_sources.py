"""Compare source-selection rules on the sealed T5C update-transfer panel."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch

import syn_confirm as sc
import syn_report as sr


ETA = .03
SEED, DRAWS, REPLICATES = 121812, 20000, 8
TIE_ATOL = 1e-12
STRATA = ('all', 'rare_rare', 'rare_target')
EXTRA_PAIRS = (('pca4', 'random4'), ('weighted_top4', 'pca4'), ('weighted_top4', 'random4'),
               ('sae', 'random_dict'), ('sae_highfreq16', 'sae_random16'), ('sae_highfreq16', 'sae'),
               ('scores', 'sae'), ('utility', 'scores'), ('gradient', 'utility'))
METRICS = ('selected_mean_gain', 'gain_vs_uniform', 'conflict_fraction', 'same_function_probability',
           'tie_fraction', 'mean_tie_size', 'zero_pair_fraction', 'selected_zero_fraction',
           'nonzero_target_coverage', 'target_coverage')
SUPPORT = {'utility', 'public_utility_proximity', 'gradient'}
ORACLES = {'oracle_same_function', 'oracle_best_realized'}


def weighted_axes(seen_z, counts):
    """Fit the center and axes on observed cues, weighted by mix exposures."""
    center = np.average(seen_z, axis=0, weights=counts)
    weighted = (seen_z - center) * np.sqrt(counts[:, None])
    _, singular, axes = np.linalg.svd(weighted, full_matrices=False)
    return center, singular, axes.T


def frequency_units(seen_codes, counts):
    frequency = counts @ (seen_codes > 0).astype(np.int64)
    units = np.arange(len(frequency))
    high = np.lexsort((units, -frequency))[:16]
    positive = units[frequency > 0]
    low = positive[np.lexsort((positive, frequency[positive]))[:16]]
    return frequency, high, low


def causal_views(z, seen, train_count, centered, pca4, sae, random_codes, gate_prior, world):
    """Construct cosine representations and scalar proximity inputs without labels or outcomes."""
    z = z.astype(np.float64, copy=False)
    counts = train_count[seen].astype(np.int64, copy=False)
    center, singular, axes = weighted_axes(z[seen], counts)
    zc = z - center
    top = zc @ axes[:, :4]
    bottom = zc @ axes[:, -4:]
    residual = zc - top @ axes[:, :4].T
    frequency, high, low = frequency_units(sae[seen], counts)
    rest = np.setdiff1d(np.arange(sae.shape[1]), high)
    projections = np.random.default_rng([SEED, world, 0])
    subsets = np.random.default_rng([SEED, world, 1])
    random_axes = [np.linalg.qr(projections.standard_normal((z.shape[1], 4)))[0] for _ in range(REPLICATES)]
    random_units = [subsets.choice(sae.shape[1], 16, replace=False) for _ in range(REPLICATES)]
    cosine = dict(hidden=(centered,), pca4=(pca4,), weighted_top4=(top,), weighted_bottom4=(bottom,),
                  weighted_residual=(residual,), random4=tuple(zc @ basis for basis in random_axes),
                  sae=(sae,), random_dict=(random_codes,), sae_highfreq16=(sae[:, high],),
                  sae_residual112=(sae[:, rest],), sae_lowfreq16=(sae[:, low],),
                  sae_random16=tuple(sae[:, units] for units in random_units), scores=(gate_prior,))
    energy = singular**2
    transform = dict(weighted_center=center.tolist(), weighted_singular_values=singular.tolist(),
                     largest_singular_energy_fraction=float(energy[0] / energy.sum()) if energy.sum() else None,
                     sae_positive_unit_count=int(np.count_nonzero(frequency)), sae_support_exposures=frequency.tolist(),
                     high_frequency_units=high.tolist(), low_frequency_units=low.tolist(),
                     random_units=[units.tolist() for units in random_units])
    return cosine, gate_prior[:, 0], transform


def cosine_scores(vectors, source, target):
    vectors = vectors.astype(np.float64, copy=False)
    norms = np.linalg.norm(vectors, axis=1)
    normalized = np.divide(vectors, norms[:, None], out=np.zeros_like(vectors), where=norms[:, None] > 0)
    left, left_index = np.unique(source, return_inverse=True)
    right, right_index = np.unique(target, return_inverse=True)
    similarity = (normalized[left] @ normalized[right].T)[left_index, right_index]
    return similarity, (norms[source] == 0) | (norms[target] == 0)


def choices(scores, targets):
    """Mark every maximum within an absolute tolerance of the best score."""
    cues, groups = np.unique(targets, return_inverse=True)
    maxima = np.full(len(cues), -np.inf)
    np.maximum.at(maxima, groups, scores)
    return groups, maxima[groups] - scores <= TIE_ATOL


def score_selection(scores, actual, same, targets, zero):
    """Evaluate uniform probability over tied winners, with equal target weights."""
    groups, chosen = choices(scores, targets)
    tie_size = np.bincount(groups[chosen])

    def selected_average(values):
        weighted = np.bincount(groups[chosen], weights=values[chosen]) / tie_size
        return float(weighted.mean())

    gain = selected_average(actual)
    uniform = float((np.bincount(groups, weights=actual) / np.bincount(groups)).mean())
    return dict(selected_mean_gain=gain, uniform_mean_gain=uniform, gain_vs_uniform=gain - uniform,
                conflict_fraction=selected_average(actual < 0), same_function_probability=selected_average(same),
                tie_fraction=float((tie_size > 1).mean()), mean_tie_size=float(tie_size.mean()),
                zero_pair_fraction=None if zero is None else float((np.bincount(groups, weights=zero) / np.bincount(groups)).mean()),
                selected_zero_fraction=None if zero is None else selected_average(zero),
                nonzero_target_coverage=None if zero is None else float((np.bincount(groups[~zero], minlength=len(tie_size)) > 0).mean()))


def pool_masks(source_e, target_e):
    return dict(all=np.ones_like(target_e, dtype=bool), rare_rare=(source_e > 0) & (target_e > 0),
                rare_target=target_e > 0)


def score_world(world, step, arrays):
    seen, held = arrays['source_cue'], arrays['target_cue']
    sae, random_codes = (sr.dense_codes(arrays[name + '_idx'], arrays[name + '_values'])
                         for name in ('sae', 'random'))
    cosine, p0, transform = causal_views(arrays['z'], seen, arrays['train_count'], arrays['centered'],
                                        arrays['pca4'], sae, random_codes, arrays['gate_prior'], world)
    function = arrays['pair_e']
    utility = arrays['utilities']
    centered_utility = utility - utility.mean(axis=1, keepdims=True)
    rows, example = [], []
    e, = np.flatnonzero(arrays['eta'] == ETA)
    for s, site in enumerate(sr.SITES):
        i, j, excluded = sr.eligible_pairs(seen, held, arrays['zero_direction'][s, e],
                                           arrays['actual_step_norm'][s, e], ETA)
        source, target = seen[i], held[j]
        actual = arrays['gain'][s, e, i, j]
        same = function[source] == function[target]
        # Score each representation before applying metadata restrictions or reading outcomes.
        vectors = dict(cosine, utility=(centered_utility,), gradient=(arrays['support_grad_' + site],))
        methods = {name: tuple(cosine_scores(rep, source, target) for rep in reps) for name, reps in vectors.items()}
        methods.update(uniform=((np.zeros(len(source)), None),),
                       most_frequent=((arrays['train_count'][source], None),),
                       public_prior_proximity=((-np.abs(p0[source] - p0[target]), None),),
                       public_utility_proximity=((-np.abs(utility[source, 0] - utility[target, 0]), None),),
                       oracle_same_function=((same.astype(np.float64), None),),
                       oracle_best_realized=((actual, None),))
        for stratum, keep in pool_masks(function[source], function[target]).items():
            targets = target[keep]
            covered = np.unique(targets)
            total_targets = len(held) if stratum == 'all' else int(np.count_nonzero(function[held] > 0))
            audit = world == sc.WORLDS[0] and step == sr.STEPS[0] and site == 'gate' and stratum == 'rare_target'
            worked = keep & (target == covered[0]) if audit and len(covered) else None
            for name, reps in methods.items():
                metrics = dict.fromkeys((*METRICS, 'uniform_mean_gain'))
                if len(covered):
                    trials = [score_selection(scores[keep], actual[keep], same[keep], targets,
                                              None if zero is None else zero[keep]) for scores, zero in reps]
                    metrics.update({key: float(np.mean([trial[key] for trial in trials])) if trials[0][key] is not None else None
                                    for key in trials[0]})
                metrics['target_coverage'] = len(covered) / total_targets if total_targets else None
                rows.append(dict(world=world, step=step, site=site, eta=ETA, stratum=stratum, method=name,
                                 uses_support_labels=name in SUPPORT, diagnostic_oracle=name in ORACLES,
                                 replicates=len(reps), n_pairs=int(keep.sum()), n_targets=len(covered),
                                 n_targets_total=total_targets, n_sources=int(np.unique(source[keep]).size),
                                 n_targets_with_same_function=int(np.unique(target[keep & same]).size),
                                 **excluded, **metrics))
                if worked is not None:
                    for repeat, (scores, _) in enumerate(reps):
                        r = np.flatnonzero(worked)
                        _, winners = choices(scores[r], target[r])
                        selected = r[winners]
                        example.append(dict(world=world, step=step, site=site, eta=ETA, stratum=stratum,
                                            target_cue=int(covered[0]), method=name, replicate=repeat,
                                            eligible_source_count=len(r), source_cues=source[selected].tolist(),
                                            scores=scores[selected].tolist(), gains=actual[selected].tolist(),
                                            same_function=same[selected].tolist()))
    return rows, dict(world=world, step=step, **transform), example


def summarize(rows, worlds, draws):
    indexed = {(r['step'], r['site'], r['stratum'], r['method'], r['world']): r for r in rows}
    assert len(indexed) == len(rows)
    methods = tuple(dict.fromkeys(r['method'] for r in rows))
    contrasts = (*((name, 'uniform') for name in methods if name != 'uniform'), *EXTRA_PAIRS)
    aggregate, paired = [], []
    for step, site, stratum in product(sr.STEPS, sr.SITES, STRATA):
        base = dict(step=step, site=site, eta=ETA, stratum=stratum)
        groups = {name: [indexed[step, site, stratum, name, world] for world in worlds] for name in methods}
        for name, records in groups.items():
            means = {}
            for key in METRICS:
                values = [r[key] for r in records if r[key] is not None]
                means[key] = float(np.mean(values)) if values else None
            aggregate.append(dict(**base, method=name, uses_support_labels=name in SUPPORT,
                                  diagnostic_oracle=name in ORACLES, n_worlds=len(worlds),
                                  n_gain_worlds=sum(r['selected_mean_gain'] is not None for r in records), **means))
        for treated, ref in contrasts:
            paired.append(dict(**base, treated=treated, reference=ref, metric='selected_mean_gain_difference',
                               **sc.paired_interval(groups[treated], groups[ref], 'selected_mean_gain', 1, draws)))
    return aggregate, paired


def run(tag, input_tag, u):
    assert tag.isidentifier() and input_tag == 't5c' and tag != input_tag
    root = u.ROOT / 'analysis' / input_tag
    manifest, collection = sc.read_sealed(root, 'v5_synthetic_transfer', u)
    files = manifest['files']
    assert {'config.json', 'inputs.json'} <= files.keys()
    cfg, inputs = u.read(root / 'config.json'), u.read(root / 'inputs.json')
    assert cfg == manifest['config'] == sc.config() and inputs == manifest['inputs']
    assert cfg['etas'] == [ETA]
    for name, digest in manifest['sources'].items():
        assert files['src/' + name] == digest
    source_path = u.ROOT / sc.SOURCE_REL / 'manifest.json'
    dataset_path = u.ROOT / sc.DATA_REL / 'manifest.json'
    source = sr.checked_manifest(u, inputs['source'], source_path)
    dataset = sr.checked_manifest(u, inputs['dataset'], dataset_path)
    assert source['kind'] == 'v5_qk_run' and source['id'] == u.registry_id(sc.SOURCE_REL)
    assert dataset['kind'] == 'v5_qk_evidence' and dataset['id'] == source['data_asset'] == u.registry_id(sc.DATA_REL)
    assert source['data_manifest_sha256'] == inputs['dataset']['sha256'] == sc.DATA_SHA256

    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    paths, hashes = sc.copy_sources(out, u, (sys.modules[__name__], sr, sr.data, u))
    rows, transforms, examples = [], [], []
    for world in sc.WORLDS:
        for step, arrays, sae_path in sr.load_world(u, root, files, cfg, world, inputs, source):
            state = torch.load(sae_path, map_location='cpu', weights_only=True)
            np.testing.assert_array_equal(state['fit_cues'].numpy(), arrays['source_cue'])
            assert state['seed'] == cfg['seed'] + world and state['step'] == cfg['sae_steps']
            scored, transform, example = score_world(world, step, arrays)
            rows.extend(scored)
            transforms.append(transform)
            examples.extend(example)
        print(world, 'verified and scored', flush=True)
    draws = np.random.default_rng(SEED).integers(len(sc.WORLDS), size=(DRAWS, len(sc.WORLDS)))
    aggregate, paired = summarize(rows, sc.WORLDS, draws)
    for name, table in (('world', rows), ('aggregate', aggregate), ('paired', paired)):
        sr.write_csv(out / f'{name}.csv', table)
    u.save(out / 'transforms.json', transforms)
    u.save(out / 'worked_example.json', examples)
    settings = dict(command=[sys.executable, *sys.argv], numpy=np.__version__, torch=str(torch.__version__),
                    worlds=list(sc.WORLDS), steps=list(sr.STEPS), eta=ETA,
                    selection='Within each eligible target, average all maximizing sources within absolute 1e-12. Average targets, then worlds equally. Gain is archived target CE before minus after.',
                    eligibility='Inherited disjoint support, source and target tables. Sources have nonzero direction and step norm 0.03. Neither cue token can match across a source-target pair.',
                    strata='Rare means pair_e>0. rare_rare restricts sources and targets. rare_target restricts only targets. Function labels are also used for same-function diagnostics and the named oracle.',
                    probability='scores is cosine of the exact archived prefix-only gate probability vector. public_prior_proximity is negative absolute distance between route-0 probabilities.',
                    utility='Utilities are mean log p_route(clean answer) on independent support tables. utility uses cosine after subtracting each cue mean across routes. public_utility_proximity uses negative absolute difference in the raw public-route utility. Gradient is cosine of the site-specific marginal clean-NLL gradient on support.',
                    oracle='Same-function oracle scores equality. If there is no same-function source, all eligible sources tie. Best-realized is a posthoc upper diagnostic using actual gain with the same tie tolerance.',
                    projection='hidden uses the archived unique-seen center. pca4 uses the archived unique-seen PCA coordinates. Weighted SVD uses sqrt(train_count) times train-count-centered z. Residual removes weighted top4. Random4 uses the weighted center and eight independent orthonormal Gaussian projections, with selections averaged after scoring.',
                    dictionary='Use dense archived TopK4 activations. Exposure frequency is a train_count-weighted count of strictly positive codes on seen cues. Top 16 includes zero-frequency units if needed. Bottom selects up to 16 positive-frequency units. Frequency ties use unit index. Random16 samples 16 of 128 without replacement independently in each of eight replicates and averages the selection outcomes. Residual retains the other 112 units.',
                    coverage='No eligible source leaves a target uncovered. Zero-vector cosine is zero. Nonzero target coverage is the fraction of covered targets with at least one pair where both norms are positive. Zero-pair rates weight targets equally. Non-cosine zero metrics are blank.',
                    random='Independent streams by world and random control. Reuse the same random bases and subsets across steps and strata in each world.',
                    bootstrap_seed=SEED, bootstrap_draws=DRAWS,
                    interval='Paired 95% percentile intervals with common world draws in ascending world order.')
    u.save(out / 'settings.json', settings)
    sc.verify_sources(out, u, paths, hashes)
    for identity in (collection, inputs['source'], inputs['dataset']):
        assert u.sha(Path(identity['path'])) == identity['sha256']
    u.check_files(root, files)
    sr.checked_manifest(u, inputs['source'], source_path)
    sr.checked_manifest(u, inputs['dataset'], dataset_path)
    assert u.sha(Path(collection['path'])) == collection['sha256']
    u.seal(out, dict(kind='v5_common_sources', collection=collection, inputs=inputs, config=cfg,
                     transfer_sources=manifest['sources'], sources=hashes, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    cli.add_argument('transfer_run')
    args = cli.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import universal as u

    run(args.tag, args.transfer_run, u)
