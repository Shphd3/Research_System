"""Q14b public detection, rare-function retrieval, and frozen QK transfer."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

import common_sources as common
import qk_prior as prior
import qk_run as qr
import syn_confirm as sc
import syn_report as sr


SEED, DRAWS = 121813, 20000
STEPS = (0, *sr.STEPS)
UPDATE_STEP = 48
DATA = sr.data
RETRIEVAL = ('z', 'hidden', 'weighted_top4', 'weighted_residual', 'pca4', 'random4',
             'sae', 'sae_highfreq16', 'sae_random16', 'scores')
GEOMETRY = ('hidden', 'weighted_top4', 'weighted_residual', 'pca4', 'random4')


def public_auc(scores, public):
    """Pairwise AUC with high scores indicating public and exact ties worth half."""
    left, right = scores[public, None], scores[None, ~public]
    return float(((left > right) + .5 * (left == right)).mean())


def exposure(x):
    return np.bincount(DATA.pair_ids(x.numpy()).ravel(), minlength=sr.CUES)


def cue_roles(counts, seen, held, function):
    """Define warm references by exposure and evaluation strata by metadata."""
    warm_seen = np.flatnonzero(counts)
    np.testing.assert_array_equal(warm_seen, seen[function[seen] == 0])
    rare_source = seen[function[seen] > 0]
    public_target = function[held] == 0
    rare_target = held[~public_target]
    assert (len(warm_seen), len(rare_source), int(public_target.sum()), len(rare_target)) == (24, 72, 12, 36)
    return warm_seen, rare_source, public_target, rare_target


def disjoint_token_pairs(source, target):
    words = DATA.PAIR_WORDS
    return np.nonzero((source[:, None] // words != target[None, :] // words)
                      & (source[:, None] % words != target[None, :] % words))


def nearest_function(scores, same, targets):
    """Give each target one vote, splitting that vote among tied sources."""
    groups, selected = common.choices(scores, targets)
    ties = np.bincount(groups[selected])
    correct = np.bincount(groups[selected], weights=same[selected])
    return dict(same_function_probability=float((correct / ties).mean()),
                tie_fraction=float((ties > 1).mean()), mean_tie_size=float(ties.mean()))


def observation(world, step, task, method, metrics, *, replicates, n_sources_pool, n_sources,
                n_targets, n_targets_total, n_pairs, fit_cues, diagnostic_oracle=False,
                uses_support_labels=False):
    return [dict(world=world, step=step, task=task, method=method, metric=metric, value=value,
                 replicates=replicates, n_sources_pool=n_sources_pool, n_sources=n_sources,
                 n_targets=n_targets, n_targets_total=n_targets_total, n_pairs=n_pairs,
                 n_fit_cues=fit_cues, diagnostic_oracle=diagnostic_oracle,
                 uses_support_labels=uses_support_labels) for metric, value in metrics.items()]


def mean_trials(trials):
    return {key: None if value is None else float(np.mean([trial[key] for trial in trials]))
            for key, value in trials[0].items()}


def public_rows(world, step, a, views, sae, transform, warm_seen, held, public, prompt_scores):
    z = a['z'].astype(np.float64)
    centroid = np.broadcast_to(z[warm_seen].mean(axis=0), z[held].shape)
    methods = {
        'highfreq16': ((sae[held][:, transform['high_frequency_units']] > 0).sum(1),),
        'lowfreq16': ((sae[held][:, transform['low_frequency_units']] > 0).sum(1),),
        'random16': tuple((sae[held][:, units] > 0).sum(1) for units in transform['random_units']),
        'prior0': (a['gate_prior'][held, 0],),
        'geometry': (sr.cosine(z[held], centroid),),
        **{name: (values[held],) for name, values in prompt_scores.items()},
    }
    source = np.repeat(warm_seen, len(held))
    target = np.tile(held, len(warm_seen))
    for name in GEOMETRY:
        methods['nearest_warm_' + name] = tuple(
            common.cosine_scores(rep, source, target)[0].reshape(len(warm_seen), len(held)).max(axis=0)
            for rep in views[name])
    rows = []
    for name, scores in methods.items():
        uses_refs = name == 'geometry' or name.startswith('nearest_warm_')
        rows.extend(observation(world, step, 'public', name,
                                dict(auc=float(np.mean([public_auc(score, public) for score in scores]))),
                                replicates=len(scores), n_sources_pool=len(warm_seen) if uses_refs else None,
                                n_sources=len(warm_seen) if uses_refs else None, n_targets=len(held),
                                n_targets_total=len(held), n_pairs=int(public.sum() * (~public).sum()),
                                fit_cues=int(np.count_nonzero(a['train_count']))))
    return rows


def rare_rows(world, step, views, source_pool, target_pool, function, fit_cues):
    i, j = disjoint_token_pairs(source_pool, target_pool)
    source, target = source_pool[i], target_pool[j]
    assert np.array_equal(np.unique(target), target_pool)
    scores = {name: tuple(common.cosine_scores(rep, source, target)[0] for rep in views[name])
              for name in RETRIEVAL}
    same = function[source] == function[target]
    scores.update(uniform=(np.zeros(len(source)),), oracle_same_function=(same.astype(np.float64),))
    rows = []
    for name, replicas in scores.items():
        metrics = mean_trials([nearest_function(rep, same, target) for rep in replicas])
        rows.extend(observation(world, step, 'rare', name, metrics, replicates=len(replicas),
                                n_sources_pool=len(source_pool), n_sources=len(np.unique(source)),
                                n_targets=len(target_pool), n_targets_total=len(target_pool), n_pairs=len(source),
                                fit_cues=fit_cues, diagnostic_oracle=name in common.ORACLES))
    return rows


def transfer_pairs(fixed, rare_target):
    """Return indices and realized CE reduction for the sealed step-48 QK update."""
    site = sr.SITES.index('qk')
    eta, = np.flatnonzero(fixed['eta'] == common.ETA)
    i, j, _ = sr.eligible_pairs(fixed['source_cue'], fixed['target_cue'], fixed['zero_direction'][site, eta],
                                fixed['actual_step_norm'][site, eta], common.ETA)
    keep = np.isin(fixed['target_cue'][j], rare_target)
    i, j = i[keep], j[keep]
    return fixed['source_cue'][i], fixed['target_cue'][j], fixed['gain'][site, eta, i, j]


def transfer_rows(world, step, a, views, fixed, rare_target):
    source, target, gain = transfer_pairs(fixed, rare_target)
    function = fixed['pair_e']
    p0 = a['gate_prior'][:, 0]
    cosine = views
    if step == UPDATE_STEP:
        utility = fixed['utilities']
        cosine = dict(views, utility=(utility - utility.mean(1, keepdims=True),),
                      gradient=(fixed['support_grad_qk'],))
    methods = {name: tuple(common.cosine_scores(rep, source, target) for rep in reps)
               for name, reps in cosine.items()}
    same = function[source] == function[target]
    methods.update(uniform=((np.zeros(len(source)), None),),
                   most_frequent=((a['train_count'][source], None),),
                   public_prior_proximity=((-np.abs(p0[source] - p0[target]), None),),
                   oracle_same_function=((same.astype(np.float64), None),),
                   oracle_best_realized=((gain, None),))
    if step == UPDATE_STEP:
        methods['public_utility_proximity'] = ((-np.abs(utility[source, 0] - utility[target, 0]), None),)
    rows = []
    covered = len(np.unique(target))
    for name, replicas in methods.items():
        metrics = dict.fromkeys((*common.METRICS, 'uniform_mean_gain'))
        if covered:
            metrics.update(mean_trials([common.score_selection(score, gain, same, target, zero)
                                        for score, zero in replicas]))
        metrics['target_coverage'] = covered / len(rare_target)
        rows.extend(observation(world, step, 'qk_transfer', name, metrics, replicates=len(replicas),
                                n_sources_pool=len(fixed['source_cue']), n_sources=len(np.unique(source)),
                                n_targets=covered, n_targets_total=len(rare_target), n_pairs=len(source),
                                fit_cues=int(np.count_nonzero(a['train_count'])),
                                diagnostic_oracle=name in common.ORACLES, uses_support_labels=name in common.SUPPORT))
    return rows


def representations(a, seen, world):
    sae, random_codes = (sr.dense_codes(a[name + '_idx'], a[name + '_values']) for name in ('sae', 'random'))
    views, _, transform = common.causal_views(a['z'], seen, a['train_count'], a['centered'], a['pca4'],
                                               sae, random_codes, a['gate_prior'], world)
    return dict(views, z=(a['z'],)), sae, transform


def verify_transform(actual, sealed):
    numerical = ('weighted_center', 'weighted_singular_values', 'largest_singular_energy_fraction')
    assert actual.keys() == sealed.keys() - {'world', 'step'}
    for key in actual:
        if key in numerical and sealed[key] is not None:
            np.testing.assert_allclose(actual[key], sealed[key], rtol=1e-12, atol=1e-12, err_msg=key)
        else:
            assert actual[key] == sealed[key], key


@torch.no_grad()
def verify_sae(st, arrays, state, cfg, world):
    seen = arrays['source_cue']
    np.testing.assert_array_equal(state['fit_cues'].numpy(), seen)
    assert state['seed'] == cfg['seed'] + world and state['step'] == cfg['sae_steps']
    z = torch.from_numpy(arrays['z'])
    center = z[seen].mean(0)
    centered = z - center
    torch.testing.assert_close(center, torch.from_numpy(arrays['center']), atol=0, rtol=0)
    torch.testing.assert_close(centered, torch.from_numpy(arrays['centered']), atol=0, rtol=0)
    basis = torch.from_numpy(arrays['pca_basis'])
    fit = centered[seen].double()
    eigenvalues = torch.from_numpy(arrays['pca_eigenvalues'])
    torch.testing.assert_close((fit.T @ fit) @ basis, basis * eigenvalues, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close((centered.double() @ basis).float(), torch.from_numpy(arrays['pca4']))
    with torch.random.fork_rng(devices=[]):
        encoder = st.TopKSAE(z.shape[1], sr.WIDTH, 4, center)
    for name, endpoint in (('sae', 'model'), ('random', 'initial')):
        encoder.load_state_dict(state[endpoint], strict=True)
        indices, values = encoder.encode(z)
        np.testing.assert_array_equal(indices.numpy(), arrays[name + '_idx'])
        torch.testing.assert_close(values, torch.from_numpy(arrays[name + '_values']))


def warm_snapshot(st, model, counts, cfg, world):
    """Encode all cue IDs after fitting solely on cues exposed to the warm stream."""
    fit_ids = np.flatnonzero(counts)
    assert len(fit_ids) == 24 and counts.sum() == DATA.WARM * DATA.BATCH
    with torch.no_grad():
        z = (model.A[:, None] * model.B[None, :]).flatten(0, 1)
        gate_prior = model.gate(z).log_softmax(-1).exp()
    arrays, state = st.fit_features(z, fit_ids, cfg['sae_steps'], cfg['seed'] + world)
    np.testing.assert_array_equal(state['fit_cues'].numpy(), fit_ids)
    assert state['seed'] == cfg['seed'] + world and state['step'] == cfg['sae_steps']
    return {name: value.detach().numpy() for name, value in arrays.items()} | {
        'gate_prior': gate_prior.numpy(), 'train_count': counts}


@torch.no_grad()
def prompt_match(u, source, arm_cfg, warm_x, model):
    """Use the original prior's A-to-B fit and its applied warm conditioning tables."""
    recipe = arm_cfg['arm']['prior']
    assert recipe['kind'] == 'causal'
    saved = torch.load(source.file(arm_cfg['prior_checkpoint']), map_location='cpu', weights_only=True)
    warm = torch.load(source.file(arm_cfg['warm_checkpoint']), map_location='cpu', weights_only=True)
    tables = prior.Tables(warm['model']['A'], warm['model']['B'])
    tables.load_state_dict(saved['model'], strict=True)
    applied = prior.condition_tables(warm['model']['A'], warm['model']['B'], tables, recipe,
                                     prompts=warm_x[..., 42:44], seed=arm_cfg['seed'])
    torch.testing.assert_close(applied, (model.A, model.B), atol=0, rtol=0)
    rows = torch.arange(DATA.PAIR_WORDS)
    logp = tables(rows, recipe['temperature']).log_softmax(-1)
    cosine = torch.nn.functional.normalize(model.A, dim=-1) @ torch.nn.functional.normalize(model.B, dim=-1).T
    return dict(prior_prompt_logp=logp.flatten().numpy(), applied_prompt_cosine=cosine.flatten().numpy())


def analyze_world(st, u, root, files, cfg, inputs, source, dataset, world, sealed):
    rel = f'train/w{world}_{cfg["label"]}/config.json'
    arm_cfg = u.read(source.file(rel))
    raw_file = f'w{world}.npz'
    raw_path = dataset.file(raw_file)
    raw_sha = inputs['dataset']['files'][raw_file]
    assert raw_sha == dataset.used[raw_file] == arm_cfg['data_file_sha256']
    training, _, stream = qr.read_world(raw_path, raw_sha, u)
    assert stream == arm_cfg['stream_sha256']
    x = training[0]
    warm_x = x[:DATA.WARM]
    counts = exposure(warm_x)
    model, _ = st.load_fork(source, arm_cfg, training)
    fingerprint = qr.weights_hash(model)
    assert fingerprint == arm_cfg['fork_weight_sha256'] and not model.spec['split']
    prompt_scores = prompt_match(u, source, arm_cfg, warm_x, model)
    warm = warm_snapshot(st, model, counts, cfg, world)
    assert qr.weights_hash(model) == fingerprint
    snapshots = {}
    for step, arrays, sae_path in sr.load_world(u, root, files, cfg, world, inputs, source.manifest):
        np.testing.assert_array_equal(arrays['train_count'], exposure(x[DATA.WARM:DATA.WARM + step]))
        state = torch.load(sae_path, map_location='cpu', weights_only=True)
        verify_sae(st, arrays, state, cfg, world)
        snapshots[step] = arrays
    fixed = snapshots[UPDATE_STEP]
    seen, held, function = (fixed[name] for name in ('source_cue', 'target_cue', 'pair_e'))
    warm_seen, rare_source, public, rare_target = cue_roles(counts, seen, held, function)
    rows, transforms = [], []
    for step in STEPS:
        a = warm if step == 0 else snapshots[step]
        fit_ids = warm_seen if step == 0 else a['source_cue']
        if step:
            np.testing.assert_array_equal(a['source_cue'], seen)
            np.testing.assert_array_equal(a['target_cue'], held)
        views, sae, transform = representations(a, fit_ids, world)
        reference = sealed[world, UPDATE_STEP if step == 0 else step]
        assert transform['random_units'] == reference['random_units']
        if step:
            verify_transform(transform, reference)
        transforms.append(dict(world=world, step=step, fit_cues=fit_ids.tolist(),
                               exposures=a['train_count'].tolist(), **transform))
        rows.extend(public_rows(world, step, a, views, sae, transform, warm_seen, held, public, prompt_scores))
        rows.extend(rare_rows(world, step, views, rare_source, rare_target, function, len(fit_ids)))
        if step in (0, UPDATE_STEP):
            rows.extend(transfer_rows(world, step, a, views, fixed, rare_target))
    receipt = dict(world=world, stream_sha256=stream, fork_sha256=fingerprint,
                   prior_checkpoint=arm_cfg['prior_checkpoint'], prior_sha256=arm_cfg['prior_checkpoint_sha256'],
                   warm_cues=warm_seen.tolist(), warm_count=int(counts.sum()), held_public=held[public].tolist(),
                   held_rare=rare_target.tolist(), rare_retrieval_candidates=rare_source.tolist())
    return rows, transforms, receipt


def summarize(rows, worlds, draws):
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in ('task', 'step', 'method', 'metric'))
        records = groups.setdefault(key, {})
        assert row['world'] not in records
        records[row['world']] = row
    ordered = {key: [records[world] for world in worlds] for key, records in groups.items()}
    aggregate, paired = [], []
    primary = dict(public='auc', rare='same_function_probability', qk_transfer='selected_mean_gain')
    for (task, step, method, metric), records in ordered.items():
        key = task, step, method, metric
        aggregate.append(dict(task=task, step=step, method=method, metric=metric,
                              **sc.interval([row['value'] for row in records], draws)))
        if metric != primary[task]:
            continue
        references = []
        if task == 'public' and method == 'highfreq16':
            references.extend((step, ref) for ref in ('random16', 'prior0'))
        if task != 'public' and method != 'uniform':
            references.append((step, 'uniform'))
        if step == UPDATE_STEP and (task, 0, method, metric) in ordered:
            references.append((0, method))
        for ref_step, ref in references:
            estimate = sc.paired_interval(ordered[key], ordered[task, ref_step, ref, metric], 'value', 1, draws)
            paired.append(dict(task=task, step=step, method=method, reference_step=ref_step,
                               reference=ref, metric=metric, **estimate))
    return aggregate, paired


def run(tag, q14_tag, transfer_tag, u):
    import syn_transfer as st
    import util

    assert tag.isidentifier() and (q14_tag, transfer_tag) == ('q14a', 't5c') and tag not in (q14_tag, transfer_tag)
    q14_root, root = (u.ROOT / 'analysis' / name for name in (q14_tag, transfer_tag))
    q14, q14_identity = sc.read_sealed(q14_root, 'v5_common_sources', u)
    transfer, transfer_identity = sc.read_sealed(root, 'v5_synthetic_transfer', u)
    cfg, inputs = u.read(root / 'config.json'), u.read(root / 'inputs.json')
    assert q14['collection'] == transfer_identity and cfg == q14['config'] == transfer['config'] == sc.config()
    assert inputs == q14['inputs'] == transfer['inputs'] and q14['transfer_sources'] == transfer['sources']
    for manifest in (q14, transfer):
        for name, digest in manifest['sources'].items():
            assert manifest['files']['src/' + name] == digest
    assert q14['sources']['common_sources.py'] == u.sha(Path(common.__file__).resolve())
    archived_transforms = u.read(q14_root / 'transforms.json')
    sealed = {(row['world'], row['step']): row for row in archived_transforms}
    assert len(sealed) == len(archived_transforms) and sealed.keys() == {(w, s) for w in sc.WORLDS for s in sr.STEPS}
    source = st.Archive(u, sc.SOURCE_REL, 'v5_qk_run')
    dataset = st.Archive(u, sc.DATA_REL, 'v5_qk_evidence')
    for archive, name in ((source, 'source'), (dataset, 'dataset')):
        assert archive.manifest == sr.checked_manifest(u, inputs[name], archive.path)
    assert source.manifest['data_asset'] == dataset.manifest['id']
    assert source.manifest['data_manifest_sha256'] == dataset.sha == sc.DATA_SHA256

    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    qr.cpu_setup()
    prefix_bank = sys.modules[st.latent.PrefixRouter.__module__]
    modules = (sys.modules[__name__], common, sr, st, qr, DATA, prior, st.core, st.gain, st.latent,
               prefix_bank, prefix_bank.learn, sys.modules[st.TopKSAE.__module__], u, util)
    paths, hashes = sc.copy_sources(out, u, modules)
    rows, transforms, receipts = [], [], []
    for world in sc.WORLDS:
        scored, fitted, receipt = analyze_world(st, u, root, transfer['files'], cfg, inputs, source, dataset, world, sealed)
        rows.extend(scored)
        transforms.extend(fitted)
        receipts.append(receipt)
    draws = np.random.default_rng(SEED).integers(len(sc.WORLDS), size=(DRAWS, len(sc.WORLDS)))
    aggregate, paired = summarize(rows, sc.WORLDS, draws)
    for name, table in (('world', rows), ('aggregate', aggregate), ('paired', paired)):
        sr.write_csv(out / (name + '.csv'), table)
    u.save(out / 'transforms.json', transforms)
    u.save(out / 'receipts.json', receipts)
    settings = dict(command=[sys.executable, *sys.argv], torch=str(torch.__version__), numpy=np.__version__,
                    worlds=list(sc.WORLDS), steps=STEPS, update_step=UPDATE_STEP, eta=common.ETA,
                    warm='Step 0 is the sealed post-prior fork before mixed training. Fit on unique warm-exposed cues only. Exposure counts weight SVD and positive SAE frequency.',
                    later='Use T5C seen-only SAE and PCA and Q14a weighted SVD and random controls. Warm reference cue IDs stay fixed, and their coordinates come from each scored snapshot.',
                    public='AUC compares 12 public with 36 rare held cues. Exact score ties count half. Random-control AUCs are averaged over the eight separate subsets or projections.',
                    geometry='Raw z cosine to the unweighted warm centroid. Nearest-warm scores are maximum cosine to the 24 warm cues in each named view. Weighted residual removes the four highest-variance axes.',
                    prompt='prior_prompt_logp is log p(B|A) from the sealed, pre-interpolation prior fit using normalized A/B, recipe temperature and row log-softmax. applied_prompt_cosine uses the post-interpolation warm tables. Both are fixed across study steps.',
                    rare='Restrict retrieval to the 72 seen rare candidates and 36 held rare targets with neither token shared. A candidate function label is consulted only to evaluate matches or compute the posthoc same-function ceiling. At step 0 these are evaluation candidates, with zero warm exposure.',
                    transfer='Both selectors use the same archived step-48 QK outcomes, CE before minus CE after. Start from 96 source candidates and 36 held rare targets. Exclude shared tokens and zero directions and verify displacement. Support-label controls use step-48 support only.',
                    ties='Cosine zero-vector behavior and 1e-12 absolute selection ties follow Q14a. Average tied outcomes within target, then weight covered targets equally. Random control outcomes are averaged across replicates.',
                    bootstrap_seed=SEED, bootstrap_draws=DRAWS,
                    paired='Within-world method minus reference, or step 48 minus step 0. Shared percentile draws over equally weighted worlds.')
    u.save(out / 'settings.json', settings)
    sc.verify_sources(out, u, paths, hashes)
    for archive, name in ((source, 'source'), (dataset, 'dataset')):
        used = archive.finish()
        assert used['sha256'] == inputs[name]['sha256']
        assert all(inputs[name]['files'][path] == sha for path, sha in used['files'].items())
        sr.checked_manifest(u, inputs[name], archive.path)
    for folder, manifest, identity in ((q14_root, q14, q14_identity), (root, transfer, transfer_identity)):
        u.check_files(folder, manifest['files'])
        assert u.sha(Path(identity['path'])) == identity['sha256']
    u.seal(out, dict(kind='v5_common_detect', q14=q14_identity, collection=transfer_identity,
                     inputs=inputs, config=cfg, sources=hashes, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    cli.add_argument('q14')
    cli.add_argument('transfer')
    args = cli.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import universal as u

    run(args.tag, args.q14, args.transfer, u)


if __name__ == '__main__':
    main()
