"""Q14c alias holdouts for frozen Q14br retrieval and T5C transfer."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch

import common_detect as detect
from common_detect import common, sc, sr


SEED, DRAWS = 121814, 20000
CLASSES = 4
OVERLAP = ('same_order', 'reverse', 'no_common', 'one_common')
MASKS = ('standard', 'drop_same_order', 'drop_same_and_reverse', 'drop_same_side')
RETRIEVAL = (*detect.RETRIEVAL, 'uniform', 'oracle_same_function')
SUPPORT = ('gradient', 'utility')


def alias_masks(left, right):
    """Compare ordered (A class, B class) pairs whose two classes are distinct."""
    a, b = left.T
    c, d = right.T
    direct_a, direct_b = a == c, b == d
    cross_a, cross_b = a == d, b == c
    same_order = direct_a & direct_b
    reverse = cross_a & cross_b
    no_common = ~(direct_a | direct_b | cross_a | cross_b)
    one_common = ~(same_order | reverse | no_common)
    overlap = dict(zip(OVERLAP, (same_order, reverse, no_common, one_common), strict=True))
    masks = dict(zip(MASKS, (np.ones_like(same_order), ~same_order, ~(same_order | reverse),
                             ~(direct_a | direct_b)), strict=True))
    return overlap, masks


def null_labels(world):
    """Assign a balanced random label to each ordered rare class pair in this world."""
    a, b = np.indices((CLASSES, CLASSES))
    rare = a != b
    labels = np.zeros_like(a)
    rng = np.random.default_rng([SEED, world, 1])
    labels[rare] = rng.permutation(np.repeat(np.arange(1, CLASSES), CLASSES))
    return labels


def null_probability(same_order):
    return np.where(same_order, 1., 3. / 11.)


def candidate_counts(targets, same):
    cues, group = np.unique(targets, return_inverse=True)
    total = np.bincount(group)
    positive = np.bincount(group[same], minlength=len(cues))
    return cues, total, positive


def count_fields(targets, same):
    cues, total, positive = candidate_counts(targets, same)
    n = int(total.sum())
    p = int(positive.sum())
    return dict(n_candidates=n, n_positive=p, n_targets=len(cues),
                n_single_class_targets=int(np.count_nonzero((positive == 0) | (positive == total))),
                single_class=(p == 0 or p == n) if n else None,
                pair_chance=p / n if n else None,
                chance=float((positive / total).mean()) if n else None)


def selection(scores, targets, same, overlap, remapped_same, gain=None):
    """Average tied winners per target. Give covered targets equal weight."""
    groups, keep = common.choices(scores, targets)
    tied = np.bincount(groups[keep])

    def average(value):
        return float((np.bincount(groups[keep], weights=value[keep]) / tied).mean())

    return dict(same_function_probability=average(same), tie_fraction=float((tied > 1).mean()),
                mean_tie_size=float(tied.mean()), null_sample_accuracy=average(remapped_same),
                null_expected_accuracy=average(null_probability(overlap['same_order'])),
                selected_mean_gain=average(gain) if gain is not None else None,
                **{f'chosen_{name}': average(flag) for name, flag in overlap.items()})


def read_original(path):
    result = {}
    with path.open(newline='') as handle:
        for row in csv.DictReader(handle):
            if row['task'] in ('rare', 'qk_transfer'):
                key = int(row['world']), int(row['step']), row['task'], row['method'], row['metric']
                assert key not in result
                result[key] = row
    return result


def verify_original(rows, original):
    for row in rows:
        key = tuple(row[field] for field in ('world', 'step', 'task', 'method', 'metric'))
        saved = original.pop(key)
        expected = float(saved['value']) if saved['value'] else None
        if expected is None:
            assert row['value'] is None, key
        else:
            np.testing.assert_allclose(row['value'], expected, atol=1e-12, rtol=0, err_msg=str(key))
        for field in ('n_sources_pool', 'n_sources', 'n_targets', 'n_targets_total', 'n_pairs', 'n_fit_cues', 'replicates'):
            assert row[field] == int(saved[field]), (key, field)


def score_pool(world, step, task, views, source, target, classes, function, remap, *, gain=None):
    overlap, masks = alias_masks(classes[source], classes[target])
    same = function[source] == function[target]
    np.testing.assert_array_equal(same, ~overlap['one_common'])
    remapped = remap[tuple(classes.T)]
    remapped_same = remapped[source] == remapped[target]
    scores = {name: tuple(common.cosine_scores(rep, source, target)[0] for rep in replicas)
              for name, replicas in views.items()}
    scores.update(uniform=(np.zeros(len(source)),), oracle_same_function=(same.astype(float),))
    rows = []
    for mask, keep in masks.items():
        targets = target[keep]
        counts = count_fields(targets, same[keep])
        local_overlap = {name: flag[keep] for name, flag in overlap.items()}
        fixed = dict(world=world, step=step, task=task, mask=mask, n_targets_total=36,
                     n_sources_pool=72, n_sources=int(np.unique(source[keep]).size), **counts,
                     **{f'candidate_{name}': int(flag.sum()) for name, flag in local_overlap.items()})
        for name, replicas in scores.items():
            if len(targets):
                trials = [selection(rep[keep], targets, same[keep], local_overlap, remapped_same[keep],
                                    None if gain is None else gain[keep]) for rep in replicas]
                metrics = detect.mean_trials(trials)
            else:
                metrics = dict.fromkeys(('same_function_probability', 'tie_fraction', 'mean_tie_size',
                                         'null_sample_accuracy', 'null_expected_accuracy', 'selected_mean_gain',
                                         *(f'chosen_{name}' for name in OVERLAP)))
            rows.append(dict(**fixed, method=name, replicates=len(replicas), uses_support_labels=name in SUPPORT,
                             diagnostic_oracle=name in common.ORACLES, **metrics))
    return rows


def audit_counts(world, task, source, target, classes, function, target_pool):
    overlap, masks = alias_masks(classes[source], classes[target])
    same = function[source] == function[target]
    for name, mask in (*masks.items(), *overlap.items()):
        for cue in target_pool:
            keep = (target == cue) & mask
            n = int(keep.sum())
            p = int((keep & same).sum())
            yield dict(world=world, task=task, mask=name, target=int(cue), n_candidates=n, n_positive=p,
                       chance=p / n if n else None, single_class=(p == 0 or p == n) if n else None,
                       **{f'n_{part}': int((keep & flag).sum()) for part, flag in overlap.items()})


def gain_by_overlap(world, source, target, gain, classes, function):
    overlap, _ = alias_masks(classes[source], classes[target])
    same = function[source] == function[target]
    for name, keep in overlap.items():
        counts = count_fields(target[keep], same[keep])
        yield dict(world=world, overlap=name, **counts,
                   mean_gain=float(gain[keep].mean()) if counts['n_candidates'] else None)


def load_features(st, u, world, root, files, cfg, inputs, source, dataset, receipt, sealed):
    """Reuse Q14br's checked fork, warm dictionary fit and archived PCA/SAE path."""
    rel = f'train/w{world}_{cfg["label"]}/config.json'
    arm_cfg = u.read(source.file(rel))
    filename = f'w{world}.npz'
    raw = dataset.file(filename)
    sha = inputs['dataset']['files'][filename]
    assert sha == dataset.used[filename] == arm_cfg['data_file_sha256']
    training, _, stream = detect.qr.read_world(raw, sha, u)
    assert stream == arm_cfg['stream_sha256'] == receipt['stream_sha256']
    counts = detect.exposure(training[0][:sr.data.WARM])
    model, _ = st.load_fork(source, arm_cfg, training)
    assert detect.qr.weights_hash(model) == receipt['fork_sha256'] == arm_cfg['fork_weight_sha256']
    assert arm_cfg['prior_checkpoint'] == receipt['prior_checkpoint']
    assert arm_cfg['prior_checkpoint_sha256'] == receipt['prior_sha256']
    warm = detect.warm_snapshot(st, model, counts, cfg, world)
    assert detect.qr.weights_hash(model) == receipt['fork_sha256']
    assert int(counts.sum()) == receipt['warm_count']
    snapshots = {0: warm}
    for step, a, state_path in sr.load_world(u, root, files, cfg, world, inputs, source.manifest):
        np.testing.assert_array_equal(a['train_count'], detect.exposure(training[0][sr.data.WARM:sr.data.WARM + step]))
        state = torch.load(state_path, map_location='cpu', weights_only=True)
        detect.verify_sae(st, a, state, cfg, world)
        snapshots[step] = a
    views = {}
    fit_ids = np.flatnonzero(counts)
    np.testing.assert_array_equal(fit_ids, receipt['warm_cues'])
    for step, a in snapshots.items():
        seen = a['source_cue'] if step else fit_ids
        saved = sealed[world, step]
        np.testing.assert_array_equal(saved['fit_cues'], seen)
        np.testing.assert_array_equal(saved['exposures'], a['train_count'])
        views[step], _, transform = detect.representations(a, seen, world)
        detect.verify_transform(transform, {key: value for key, value in saved.items()
                                           if key not in ('fit_cues', 'exposures')})
    with np.load(raw, allow_pickle=False) as archive:
        a, b = archive['class_a'], archive['class_b']
        classes = np.stack((np.repeat(a, len(b)), np.tile(b, len(a))), axis=1)
    return snapshots, views, classes


def analyze_world(st, u, world, root, files, cfg, inputs, source, dataset, receipt, sealed, original):
    snapshots, representations, classes = load_features(st, u, world, root, files, cfg, inputs,
                                                        source, dataset, receipt, sealed)
    fixed = snapshots[detect.UPDATE_STEP]
    seen, held, function = (fixed[name] for name in ('source_cue', 'target_cue', 'pair_e'))
    np.testing.assert_array_equal(function, classes[:, 0] ^ classes[:, 1])
    _, source_pool, public, target_pool = detect.cue_roles(snapshots[0]['train_count'], seen, held, function)
    np.testing.assert_array_equal(source_pool, receipt['rare_retrieval_candidates'])
    np.testing.assert_array_equal(target_pool, receipt['held_rare'])
    np.testing.assert_array_equal(held[public], receipt['held_public'])
    i, j = detect.disjoint_token_pairs(source_pool, target_pool)
    source_cue, target_cue = source_pool[i], target_pool[j]
    tx, ty, gain = detect.transfer_pairs(fixed, target_pool)
    rare = np.isin(tx, source_pool)
    tx, ty, gain = tx[rare], ty[rare], gain[rare]
    remap = null_labels(world)
    rows = []
    for step in detect.STEPS:
        a, views = snapshots[step], representations[step]
        if step:
            np.testing.assert_array_equal(a['source_cue'], seen)
            np.testing.assert_array_equal(a['target_cue'], held)
        verify_original(detect.rare_rows(world, step, views, source_pool, target_pool, function,
                                         int(np.count_nonzero(a['train_count']))), original)
        if step in (0, detect.UPDATE_STEP):
            verify_original(detect.transfer_rows(world, step, a, views, fixed, target_pool), original)
        methods = {name: views[name] for name in detect.RETRIEVAL}
        if step:
            utility = a['utilities']
            methods.update(utility=(utility - utility.mean(1, keepdims=True),), gradient=(a['support_grad_qk'],))
        rare_rows = score_pool(world, step, 'rare', methods, source_cue, target_cue, classes, function, remap)
        rows.extend(rare_rows)
        base = {row['method']: row for row in rare_rows if row['mask'] == 'standard'}
        for metric in ('same_function_probability', 'tie_fraction', 'mean_tie_size'):
            expected = detect.rare_rows(world, step, views, source_pool, target_pool, function,
                                        int(np.count_nonzero(a['train_count']))) if metric == 'same_function_probability' else reference_rows
            reference_rows = expected
            for row in expected:
                if row['metric'] == metric:
                    np.testing.assert_allclose(base[row['method']][metric], row['value'], rtol=0, atol=1e-12)
        if step in (0, detect.UPDATE_STEP):
            rows.extend(score_pool(world, step, 'qk_transfer', methods, tx, ty, classes, function, remap, gain=gain))
    counts = [*audit_counts(world, 'rare', source_cue, target_cue, classes, function, target_pool),
              *audit_counts(world, 'qk_transfer', tx, ty, classes, function, target_pool)]
    return rows, counts, list(gain_by_overlap(world, tx, ty, gain, classes, function)), remap.tolist()


def group_worlds(rows, fields):
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        members = groups.setdefault(key, {})
        assert row['world'] not in members
        members[row['world']] = row
    return {key: [members[world] for world in sc.WORLDS] for key, members in groups.items()}


def difference(left, right, left_metric, right_metric, draws):
    values = []
    for a, b in zip(left, right, strict=True):
        assert a['world'] == b['world']
        x, y = a[left_metric], b[right_metric]
        values.append(x - y if x is not None and y is not None else None)
    return sc.interval(values, draws)


def summarize(rows, gains, draws):
    keys = ('task', 'step', 'mask', 'method')
    groups = group_worlds(rows, keys)
    aggregate, paired = [], []
    for (task, step, mask, method), members in groups.items():
        identity = dict(zip(keys, (task, step, mask, method), strict=True))
        metrics = ('same_function_probability', 'tie_fraction', 'mean_tie_size', 'chance', 'pair_chance',
                   'null_expected_accuracy', 'null_sample_accuracy', *(f'chosen_{name}' for name in OVERLAP))
        if task == 'qk_transfer':
            metrics = (*metrics, 'selected_mean_gain')
        for metric in metrics:
            aggregate.append(dict(**identity, metric=metric, **sc.interval([r[metric] for r in members], draws)))
        primary = 'selected_mean_gain' if task == 'qk_transfer' else 'same_function_probability'
        comparisons = [('above_chance', members, 'same_function_probability', 'chance'),
                       ('above_alias_null', members, 'same_function_probability', 'null_expected_accuracy')]
        if mask != 'standard':
            comparisons.append(('minus_standard', groups[task, step, 'standard', method], primary, primary))
        if method != 'uniform':
            comparisons.append(('minus_uniform', groups[task, step, mask, 'uniform'], primary, primary))
        if step == detect.UPDATE_STEP and method not in SUPPORT:
            comparisons.append(('minus_step0', groups[task, 0, mask, method], primary, primary))
        for contrast, reference, a, b in comparisons:
            paired.append(dict(**identity, contrast=contrast, metric=a, reference_metric=b,
                               **difference(members, reference, a, b, draws)))
    overlap_groups = group_worlds(gains, ('overlap',))
    gain_summary, gain_paired = [], []
    for (name,), members in overlap_groups.items():
        gain_summary.append(dict(overlap=name, n_candidates=sum(r['n_candidates'] for r in members),
                                 n_positive=sum(r['n_positive'] for r in members),
                                 **sc.interval([r['mean_gain'] for r in members], draws)))
        if name != 'same_order':
            gain_paired.append(dict(overlap=name, reference='same_order',
                                    **difference(members, overlap_groups['same_order',], 'mean_gain', 'mean_gain', draws)))
    return aggregate, paired, gain_summary, gain_paired


def run(tag, baseline_tag, transfer_tag, u):
    import syn_transfer as st
    import util

    assert tag.isidentifier() and (baseline_tag, transfer_tag) == ('q14br', 't5c') and tag not in (baseline_tag, transfer_tag)
    baseline_root, root = (u.ROOT / 'analysis' / name for name in (baseline_tag, transfer_tag))
    baseline, baseline_id = sc.read_sealed(baseline_root, 'v5_common_detect', u)
    transfer, transfer_id = sc.read_sealed(root, 'v5_synthetic_transfer', u)
    assert baseline['collection'] == transfer_id
    q14_root = u.ROOT / 'analysis' / 'q14a'
    q14, q14_id = sc.read_sealed(q14_root, 'v5_common_sources', u)
    assert q14_id == baseline['q14'] and q14['collection'] == transfer_id
    cfg, inputs = u.read(root / 'config.json'), u.read(root / 'inputs.json')
    assert cfg == baseline['config'] == q14['config'] == transfer['config'] == sc.config()
    assert inputs == baseline['inputs'] == q14['inputs'] == transfer['inputs']
    for manifest in (baseline, q14, transfer):
        for name, digest in manifest['sources'].items():
            assert manifest['files']['src/' + name] == digest
    source = st.Archive(u, sc.SOURCE_REL, 'v5_qk_run')
    dataset = st.Archive(u, sc.DATA_REL, 'v5_qk_evidence')
    for archive, name in ((source, 'source'), (dataset, 'dataset')):
        assert archive.manifest == sr.checked_manifest(u, inputs[name], archive.path)
    assert source.manifest['data_asset'] == dataset.manifest['id']
    assert source.manifest['data_manifest_sha256'] == dataset.sha == sc.DATA_SHA256
    receipts = u.read(baseline_root / 'receipts.json')
    by_world = {row['world']: row for row in receipts}
    assert len(by_world) == len(receipts) and by_world.keys() == set(sc.WORLDS)
    transforms = u.read(baseline_root / 'transforms.json')
    sealed = {(r['world'], r['step']): r for r in transforms}
    assert len(sealed) == len(transforms) and sealed.keys() == {(w, s) for w in sc.WORLDS for s in detect.STEPS}
    original = read_original(baseline_root / 'world.csv')

    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    detect.qr.cpu_setup()
    prefix_bank = sys.modules[st.latent.PrefixRouter.__module__]
    modules = (sys.modules[__name__], detect, common, sr, st, detect.qr, sr.data, st.core, st.gain,
               st.latent, st.prior, prefix_bank, prefix_bank.learn, sys.modules[st.TopKSAE.__module__], u, util)
    paths, hashes = sc.copy_sources(out, u, modules)
    for name in ('common_detect.py', 'common_sources.py'):
        assert hashes[name] == baseline['sources'][name]
    rows, counts, gains, permutations = [], [], [], []
    for world in sc.WORLDS:
        scores, masks, by_alias, labels = analyze_world(st, u, world, root, transfer['files'], cfg, inputs,
                                                       source, dataset, by_world[world], sealed, original)
        rows.extend(scores)
        counts.extend(masks)
        gains.extend(by_alias)
        permutations.append(dict(world=world, ordered_pair_labels=labels))
    assert not original, 'unreproduced Q14br rows'
    hidden = [row['same_function_probability'] for row in rows if (row['task'], row['step'], row['mask'], row['method'])
              == ('rare', 0, 'standard', 'hidden')]
    assert len(hidden) == len(sc.WORLDS) and round(float(np.mean(hidden)), 5) == .99583
    draws = np.random.default_rng(SEED).integers(len(sc.WORLDS), size=(DRAWS, len(sc.WORLDS)))
    aggregate, paired, gain_summary, gain_paired = summarize(rows, gains, draws)
    for name, table in (('world', rows), ('mask_counts', counts), ('aggregate', aggregate), ('paired', paired),
                        ('gain_world', gains), ('gain_aggregate', gain_summary), ('gain_paired', gain_paired)):
        sr.write_csv(out / f'{name}.csv', table)
    u.save(out / 'null_labels.json', permutations)
    settings = dict(command=[sys.executable, *sys.argv], torch=str(torch.__version__), numpy=np.__version__,
                    seed=SEED, draws=DRAWS, worlds=list(sc.WORLDS), steps=detect.STEPS,
                    q14br_hidden_step0_accuracy=float(np.mean(hidden)),
                    population='72 seen rare sources and 36 held rare targets. Exclude any shared visible token on its respective side. Verify the original wider Q14br transfer pool separately.',
                    masks='Drop same ordered class pair, drop same ordered pair and its reverse, or drop any match on corresponding A or B class sides. Cross-side matches can survive the last mask.',
                    chance='Uniform source within eligible target, then equal targets. Pair chance is positive candidates divided by all candidates. A single-class pool cannot establish discrimination.',
                    selection='Use Q14br cosine and absolute 1e-12 ties. Average tied winners per target, then average covered targets; average random control repetitions after selection. Empty pools have undefined metrics.',
                    null='Evaluation only. Independently per world, permute four copies of each tail label over the 12 ordered rare class pairs. Keep rankings, masks, gradients and realized gains fixed. Expected match is 1 within an ordered pair and 3/11 otherwise.',
                    gain='T5C QK step-48 eta=.03 CE before minus after, excluding zero directions. Overlap gain tables average every eligible pair within a world. Gradient and centered utility are support-label diagnostics from their scored snapshot.',
                    intervals='Shared 20,000 world bootstrap draws. Equal-world means and paired percentile 95% intervals.')
    u.save(out / 'settings.json', settings)
    sc.verify_sources(out, u, paths, hashes)
    for archive, name in ((source, 'source'), (dataset, 'dataset')):
        used = archive.finish()
        assert used['sha256'] == inputs[name]['sha256']
        assert all(inputs[name]['files'][file] == digest for file, digest in used['files'].items())
        sr.checked_manifest(u, inputs[name], archive.path)
    for folder, manifest, identity in ((baseline_root, baseline, baseline_id), (q14_root, q14, q14_id),
                                       (root, transfer, transfer_id)):
        u.check_files(folder, manifest['files'])
        assert u.sha(Path(identity['path'])) == identity['sha256']
    u.seal(out, dict(kind='v5_common_alias', baseline=baseline_id, q14=q14_id, collection=transfer_id,
                     inputs=inputs, sources=hashes, config=cfg, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('baseline')
    parser.add_argument('transfer')
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import universal as u

    run(args.tag, args.baseline, args.transfer, u)


if __name__ == '__main__':
    main()
