"""Evaluate G1 transfer choices on chronologically or externally held episodes."""
import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

import g1_run as g1
import nat_report as nr


BUCKETS = ('all', 'tail_first', 'common', 'tail_seen')
FIT_STAGES = ('immediate', 'fixed', 'late')
ACTIONS = ('none', 'shared', 'private')
SEED, DRAWS = 121819, 4096
RIDGE = .1


def check_csv(actual, expected):
    assert actual == {key: '' if value is None else str(value) for key, value in expected.items()}


def open_source(u, tag):
    root = u.ROOT / 'analysis' / tag
    path = root / 'manifest.json'
    digest = u.sha(path)
    manifest = u.read(path)
    files = manifest['files']
    assert manifest['kind'] == 'v5_g1_trajectories'
    for name in files:
        member = root / name
        assert member.resolve() == root.resolve() / name and member.resolve().is_relative_to(root.resolve())
    u.check_files(root, files)
    binding = files['identity.json']
    assert manifest['identity_sha256'] == binding
    identity = u.read(root / 'identity.json')
    cfg, source = identity['config'], identity['source']
    g1.validate(cfg)
    assert source == manifest['source']
    anchor = u.ROOT / 'analysis' / cfg['arm'] / 'manifest.json'
    assert Path(source['path']) == anchor and u.sha(anchor) == source['sha256']
    arm = u.read(anchor)
    assert arm['kind'] == 'v5_e1_continuation' and arm['files']['mix.pt'] == source['mix_sha256']
    assert arm['references'] == source['references'] and arm['settings']['config'] == source['config']
    assert source['step'] == source['config']['mix']
    assert source['base_steps'] == source['references']['parent_step'] + source['step']
    assert identity['upstream'] == {str(u.ROOT / name): value for name, value in source['references']['inputs'].items()}
    for name, sha in identity['code'].items():
        assert files[f'src/{Path(name).name}'] == sha
    for name, sha in manifest['access'].items():
        assert files[name] == sha
    settings = u.read(root / 'settings.json')
    assert settings == manifest['settings']
    rows, experts = g1.assignments(cfg)
    assert u.digest(rows, experts) == identity['assignment_sha256']
    audit = identity['deduplication']['g1']
    assert audit['input'] == audit['retained'] == rows.size and audit['excluded'] == 0
    costs = nr.csv_rows(root / 'episode_costs.csv')
    history = nr.csv_rows(root / 'contrasts.csv')
    paths = {name for name in files if name.startswith('episodes/')}
    assert len(costs) == len(rows) == len(paths) and len(history) == 2 * len(rows)
    records, totals = [], []
    for i, (block, expert, cost) in enumerate(zip(rows, experts, costs, strict=True)):
        name = f"episodes/{i:06d}-{cost['sha256']}.npz"
        paths.remove(name)
        assert files[name] == cost['sha256']
        with np.load(root / name, allow_pickle=False) as raw:
            record = dict(raw.items())
        positions = (cfg['batch'], g1.data.SPAN)
        for side in ('a', 'b'):
            assert record[f'{side}_tokens'].shape == (positions[0], positions[1] + 1)
            assert record[f'{side}_index'].shape == (positions[0],)
        masks = {key: record[f'b_mask_{key}'] for key in nr.BUCKETS}
        assert all(mask.dtype == np.bool_ and mask.shape == positions for mask in masks.values())
        assert masks['all'].all()
        for parent, left, right in (('all', 'common', 'tail'), ('tail', 'tail_first', 'tail_seen'),
                                    ('tail_seen', 'tail_linked', 'tail_separate')):
            assert not (masks[left] & masks[right]).any()
            np.testing.assert_array_equal(masks[parent], masks[left] | masks[right])
        np.testing.assert_array_equal(record['c_answers'], np.full(cfg['k'], np.prod(positions)))
        tails = record['c_tails']
        assert tails.shape == (cfg['k'],) and tails.dtype.kind in 'iu'
        assert ((tails >= 0) & (tails <= record['c_answers'])).all()
        archived = ('a_tokens', 'b_tokens', 'a_index', 'b_index', 'c_answers', 'c_tails',
                    *(f'b_mask_{key}' for key in nr.BUCKETS))
        expected = dict(episode=np.asarray(i), expert=np.asarray(expert), rows=block,
                        **{key: record[key] for key in archived})
        width = record['a_hidden'].size if not bool(record['empty_a']) else 0
        g1.audit_episode(record, expected, binding, width)
        observed = g1.cost_row(record, files[name], source['base_steps'])
        check_csv(cost, observed)
        totals.append(observed)
        for offset, bucket in enumerate(('all', 'tail_first')):
            mask = masks[bucket]
            check_csv(history[2 * i + offset], dict(episode=i, expert=int(expert), bucket=bucket,
                      n=int(mask.sum()), empty_a=bool(record['empty_a']), **g1.contrasts(record, mask)))
        records.append(record)
    assert not paths
    for key, value in settings['costs'].items():
        assert value == sum(row[key] for row in totals), key
    assert settings['empty_episodes'] == sum(row['empty_a'] for row in totals)
    assert settings['events'] == dict(updates=sum(row['c_updates_all_branches'] for row in totals),
                                      tokens=sum(row['c_answers_all_branches'] for row in totals))
    widths = {row['a_hidden'].size for row in records if not bool(row['empty_a'])}
    assert len(widths) <= 1
    assert u.sha(path) == digest and u.sha(anchor) == source['sha256']
    return dict(tag=tag, records=records, cfg=cfg, source=source, manifest=str(path), sha256=digest,
                identity_sha256=binding, corpus=source['references']['inputs'][g1.sae.EXTRA_CORPUS]['manifest_sha256'])


def split_records(source, external=None):
    records = source['records']
    assert len(records) > 0 and len(records) % 2 == 0
    half = len(records) // 2
    fit, test = records[:half], records[half:] if external is None else external['records']
    if external is not None:
        assert source['source']['mix_sha256'] == external['source']['mix_sha256']
        assert all(source['cfg'][key] == external['cfg'][key] for key in ('layer', 'lr', 'k'))
    fit_rows = np.concatenate([row['rows'].ravel() for row in fit])
    test_rows = np.concatenate([row['rows'].ravel() for row in test])
    assert np.unique(fit_rows).size == fit_rows.size and np.unique(test_rows).size == test_rows.size
    assert not np.intersect1d(fit_rows, test_rows).size, 'fit and test row IDs overlap'
    if external is None or source['corpus'] == external['corpus']:
        def document_keys(entries):
            return {key for row in entries for side in ('a', 'b') for word, index in zip(
                    row[f'{side}_tokens'], row[f'{side}_index'], strict=True) for key in g1.sae.identity(word, index)}
        assert document_keys(fit).isdisjoint(document_keys(test)), 'fit and test A/B document identities overlap'
    return fit, test


def features(record, full):
    small = np.r_[np.eye(3)[int(record['expert']) - 1], record['a_share'], record['a_probs'],
                  record['a_relative_position'], record['a_logit_norm']]
    return np.r_[small, record['a_hidden']] if full else small


def ridge(train_x, train_y, test_x):
    """Fit only on train. SVD evaluates the closed-form ridge filter."""
    center, scale = train_x.mean(0), train_x.std(0)
    active = scale > 0.
    x = (train_x[:, active] - center[active]) / scale[active]
    test = (test_x[:, active] - center[active]) / scale[active]
    intercept = train_y.mean(0)
    left, singular, right = np.linalg.svd(x, full_matrices=False)
    shrink = singular / (singular ** 2 + RIDGE * len(train_x))
    coefficients = right.T @ (shrink[:, None] * (left.T @ (train_y - intercept)))
    return intercept + test @ coefficients


def choose(prediction, *, forced=False):
    """Actions are 0 none, 1 shared and 2 private, in tie priority order."""
    if forced:
        return 1 + prediction.argmax(axis=1)
    return np.column_stack((np.zeros(len(prediction)), prediction)).argmax(axis=1)


def gains(record, bucket, stage, route=None):
    mask = record[f'b_mask_{bucket}']
    if route is not None:
        mask = mask & record[route]
    n = int(mask.sum())
    if not n or bool(record['empty_a']):
        return n, np.full(3, np.nan)
    none, shared, private = (record[key][mask].sum(dtype=np.float64) / n for key in g1.STAGES[stage])
    return n, np.array([0., none - shared, none - private])


def fit_policies(fit, test):
    assert all(not bool(row['empty_a']) for row in fit)
    usable = np.array([not bool(row['empty_a']) for row in test])
    assert usable.any()
    train_expert = np.array([int(row['expert']) for row in fit])
    test_expert = np.array([int(row['expert']) for row in test])
    predictions, actions = {}, {}
    for stage in FIT_STAGES:
        y = np.stack([gains(row, 'all', stage)[1][1:] for row in fit])
        for kind in ('small', 'full'):
            train_x = np.stack([features(row, kind == 'full') for row in fit])
            test_x = np.stack([features(row, kind == 'full') for row, keep in zip(test, usable, strict=True) if keep])
            prediction = np.full((len(test), 2), np.nan)
            prediction[usable] = ridge(train_x, y, test_x)
            predictions[f'{kind}_{stage}'] = prediction
        by_expert = {}
        for expert in np.unique(test_expert[usable]):
            matched = y[train_expert == expert]
            assert len(matched), ('unseen donor expert', expert)
            by_expert[expert] = matched.mean(0)
        prediction = np.full((len(test), 2), np.nan)
        prediction[usable] = [by_expert[expert] for expert in test_expert[usable]]
        predictions[f'expert_mean_{stage}'] = prediction
    for name, prediction in predictions.items():
        for forced in (False, True):
            action = np.full(len(test), -1, dtype=np.int64)
            action[usable] = choose(prediction[usable], forced=forced)
            actions[name + ('_forced' if forced else '')] = action
    target = np.array([float(row['b_predicted_improvement']) for row in fit])[:, None]
    projected = np.full(len(test), np.nan)
    projected[usable] = ridge(np.stack([features(row, True) for row in fit]), target,
                              np.stack([features(row, True) for row, keep in zip(test, usable, strict=True) if keep]))[:, 0]
    actions['projected_private'] = np.where(usable, np.where(projected > 0., 2, 0), -1)
    for i, name in enumerate(('never', 'always_shared', 'always_private')):
        actions[name] = np.where(usable, i, -1)
    return predictions, actions, projected, usable, test_expert


def select_gain(values, actions):
    selected = np.full(len(values), np.nan)
    valid = actions >= 0
    selected[valid] = values[np.flatnonzero(valid), actions[valid]]
    return selected


def load_match(values, actions, experts, *, draws=DRAWS):
    """Reassign action labels within each donor expert, preserving exact loads."""
    rng = np.random.default_rng(SEED)
    eligible = np.flatnonzero(actions >= 0)
    groups = [eligible[experts[eligible] == expert] for expert in np.unique(experts[eligible])]
    expected = np.full(len(values), np.nan)
    for group in groups:
        used, counts = np.unique(actions[group], return_counts=True)
        expected[group] = values[np.ix_(group, used)] @ (counts / len(group))
    observed = np.isfinite(expected)
    samples = np.full(draws, np.nan)
    if observed.any():
        shuffled = actions.copy()
        for i in range(draws):
            for group in groups:
                shuffled[group] = rng.permutation(actions[group])
            samples[i] = values[np.flatnonzero(observed), shuffled[observed]].mean()
    return expected, samples


def interval(values, *, draws=DRAWS):
    values = np.asarray(values)
    valid = values[np.isfinite(values)]
    n = len(valid)
    if not n:
        return dict(n=0, mean=None, lower=None, upper=None, wins=0, ties=0, losses=0)
    rng = np.random.default_rng(SEED)
    boot = valid[rng.integers(n, size=(draws, n))].mean(1)
    low, high = np.percentile(boot, (2.5, 97.5))
    return dict(n=n, mean=float(valid.mean()), lower=float(low), upper=float(high),
                wins=int((valid > 0.).sum()), ties=int((valid == 0.).sum()), losses=int((valid < 0.).sum()))


def rho(x, y, *, rank=False):
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if rank:
        def ranks(values):
            _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
            return (counts.cumsum() - (counts - 1) / 2.)[inverse]
        x, y = ranks(x), ranks(y)
    if len(x) < 2 or np.ptp(x) == 0. or np.ptp(y) == 0.:
        return None, len(x)
    return float(np.corrcoef(x, y)[0, 1]), len(x)


def diagnostics(panels):
    effects, agreement = [], []
    for split, records in panels.items():
        for bucket in BUCKETS:
            values = {stage: np.stack([gains(row, bucket, stage)[1] for row in records]) for stage in g1.STAGES}
            gap = {stage: block[:, 2] - block[:, 1] for stage, block in values.items()}
            measures = {f'{stage}_{action}_improvement': values[stage][:, i]
                        for stage in values for i, action in enumerate(ACTIONS[1:], 1)}
            measures.update({f'{stage}_G': delta for stage, delta in gap.items()})
            measures.update(fixed_G_minus_immediate_G=gap['fixed'] - gap['immediate'],
                            fixed_G_minus_late_G=gap['fixed'] - gap['late'])
            effects.extend(dict(split=split, bucket=bucket, metric=name, **interval(value))
                           for name, value in measures.items())
            for other in ('fixed', 'late'):
                left, right = gap['immediate'], gap[other]
                valid = np.isfinite(left) & np.isfinite(right)
                rank, n = rho(left, right, rank=True)
                agreement.append(dict(split=split, bucket=bucket, comparison=f'immediate_G_vs_{other}_G',
                                      n=n, pearson=None, spearman=rank,
                                      sign_flips=int(((np.sign(left) * np.sign(right) < 0.) & valid).sum())))
            if bucket == 'all':
                signals = {key: np.array([np.nan if bool(row['empty_a']) else float(row[key]) for row in records])
                           for key in ('b_grad_cosine', 'b_predicted_improvement')}
                pairs = [('cosine_vs_projected', signals['b_grad_cosine'], signals['b_predicted_improvement'])]
                for stage in ('immediate', 'fixed'):
                    pairs.extend((f'{key}_vs_{stage}_private', signal, values[stage][:, 2])
                                 for key, signal in signals.items())
                for name, x, y in pairs:
                    pearson, n = rho(x, y)
                    spearman, _ = rho(x, y, rank=True)
                    agreement.append(dict(split=split, bucket=bucket, comparison=name, n=n,
                                          pearson=pearson, spearman=spearman, sign_flips=None))
    return effects, agreement


def optional(value):
    return float(value) if np.isfinite(value) else None


def evidence(tag, split, record):
    if bool(record['empty_a']):
        return
    for bucket in BUCKETS:
        for stage, keys in g1.STAGES.items():
            row = dict(source=tag, split=split, episode=int(record['episode']), expert=int(record['expert']),
                       bucket=bucket, stage=stage)
            for label, route in (('match', 'b_selected'), ('mismatch', 'b_mismatch')):
                n, values = gains(record, bucket, stage, route)
                mask = record[f'b_mask_{bucket}'] & record[route]
                row[label + '_n'] = n
                for action, key, value in zip(ACTIONS, keys, values, strict=True):
                    row[f'{label}_{action}_nll'] = float(record[key][mask].mean(dtype=np.float64)) if n else None
                    row[f'{label}_{action}_improvement'] = optional(value)
                row[label + '_G'] = optional(values[2] - values[1])
            assert row['match_n'] + row['mismatch_n'] == int(record[f'b_mask_{bucket}'].sum())
            paired = row['match_n'] > 0 and row['mismatch_n'] > 0
            for key in ('shared_improvement', 'private_improvement', 'G'):
                row['match_minus_mismatch_' + key] = row['match_' + key] - row['mismatch_' + key] if paired else None
            yield row


def evaluate_policies(tag, fit, test):
    predictions, actions, projected, _, experts = fit_policies(fit, test)
    labels, choices, metrics, shuffle_rows = [], [], [], []
    for i, row in enumerate(test):
        for name, action in actions.items():
            base = name.removesuffix('_forced')
            predicted = predictions[base][i] if base in predictions else (np.nan, np.nan)
            if base == 'projected_private':
                predicted = (np.nan, projected[i])
            choices.append(dict(source=tag, episode=int(row['episode']), expert=int(experts[i]), rule=name,
                                action=ACTIONS[action[i]] if action[i] >= 0 else None,
                                predicted_shared=optional(predicted[0]), predicted_private=optional(predicted[1])))
    for bucket in BUCKETS:
        for stage, keys in g1.STAGES.items():
            pairs = [gains(row, bucket, stage) for row in test]
            values = np.stack([value for _, value in pairs])
            for i, (row, (n, value)) in enumerate(zip(test, pairs, strict=True)):
                mask = row[f'b_mask_{bucket}']
                available = n > 0 and not bool(row['empty_a'])
                labels.append(dict(source=tag, episode=int(row['episode']), expert=int(experts[i]), bucket=bucket,
                                   stage=stage, n=n, available=available,
                                   **{f'{action}_nll_sum': float(row[key][mask].sum(dtype=np.float64)) if available else None
                                      for action, key in zip(ACTIONS, keys, strict=True)},
                                   shared_gain=optional(value[1]), private_gain=optional(value[2]),
                                   projected_private_target=(float(row['b_predicted_improvement'])
                                                             if bucket == 'all' and not bool(row['empty_a']) else None)))
            if stage not in ('fixed', 'free'):
                continue
            realized = {name: select_gain(values, action) for name, action in actions.items()}
            realized['hindsight_best'] = values.max(1)
            expected, shuffles = load_match(values, actions['full_fixed'], experts)
            realized['load_matched'] = expected
            for i, value in enumerate(shuffles):
                shuffle_rows.append(dict(bucket=bucket, stage=stage, draw=i, mean_gain=optional(value)))
            for name, value in realized.items():
                metrics.append(dict(bucket=bucket, stage=stage, rule=name, reference='zero_gain', **interval(value)))
            for name in ('full_immediate', 'always_shared', 'always_private', 'load_matched', 'never'):
                metrics.append(dict(bucket=bucket, stage=stage, rule='full_fixed', reference=name,
                                    **interval(realized['full_fixed'] - realized[name])))
            metrics.append(dict(bucket=bucket, stage=stage, rule='full_fixed_forced', reference='full_immediate_forced',
                                **interval(realized['full_fixed_forced'] - realized['full_immediate_forced'])))
    return labels, choices, metrics, shuffle_rows


def run(tag, source_tag, external_tag=None):
    import universal as u

    tags = (tag, source_tag) if external_tag is None else (tag, source_tag, external_tag)
    assert all(name.isidentifier() for name in tags) and len(set(tags)) == len(tags)
    source = open_source(u, source_tag)
    external = None if external_tag is None else open_source(u, external_tag)
    fit, test = split_records(source, external)
    test_tag = source_tag if external is None else external_tag
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    labels, choices, metrics, shuffles = evaluate_policies(test_tag, fit, test)
    effects, agreement = diagnostics(dict(all=fit + test, fit=fit, test=test))
    matched = [row for name, split, records in ((source_tag, 'fit', fit), (test_tag, 'test', test))
               for record in records for row in evidence(name, split, record)]
    for name, rows in (('test_labels', labels), ('test_predictions', choices), ('policy_metrics', metrics),
                       ('load_shuffles', shuffles), ('trajectory_effects', effects), ('agreement', agreement),
                       ('matched_routes', matched)):
        nr.write_csv(out / f'{name}.csv', rows)
    script = Path(__file__).resolve()
    sources = (script, script.with_name('test_g1_report.py'), Path(g1.__file__).resolve(),
               Path(nr.__file__).resolve(), Path(u.__file__).resolve(), Path(g1.g1_fork.__file__).resolve())
    src = out / 'src'
    src.mkdir()
    code = {str(path): u.sha(path) for path in sources}
    for path in sources:
        shutil.copyfile(path, src / path.name)
        assert u.sha(src / path.name) == u.sha(path) == code[str(path)]
    bindings = {item['tag']: {key: item[key] for key in ('manifest', 'sha256', 'identity_sha256', 'source', 'corpus')}
                for item in ((source,) if external is None else (source, external))}
    for item in bindings.values():
        assert u.sha(Path(item['manifest'])) == item['sha256']
        assert u.sha(Path(item['source']['path'])) == item['source']['sha256']
    settings = dict(command=[sys.executable, *sys.argv], numpy=np.__version__, seed=SEED, draws=DRAWS,
                    ridge_per_fit_episode=RIDGE, fit_source=source_tag, test_source=test_tag,
                    fit_episodes=[int(row['episode']) for row in fit], test_episodes=[int(row['episode']) for row in test],
                    buckets=BUCKETS, continuation_updates=source['cfg']['k'], action_tie_order=ACTIONS,
                    split='Fit uses the first half of the original run. Test uses its second half or all episodes of the external run. The all diagnostics use fit plus test.',
                    features='Small uses donor expert one-hot, A share, A gate probabilities, A mean relative position and A mean gate logit norm. Full appends A mean hidden state. Center and population SD come from fit only. Constant fit features contribute zero. The intercept is unpenalized.',
                    primary='Compare full_fixed with full_immediate on realized fixed all-B gain. Reuse the same predicted actions for other buckets and free evaluation.',
                    denominators='Average token loss within each episode and bucket first. Give every episode with an available paired value equal weight. Empty buckets and empty A episodes have blank effects. Intervals are paired episode percentile bootstraps of fixed policies.',
                    shuffle='Permute full_fixed action labels within donor expert on eligible test episodes, preserving all three loads. Expected gain averages over that exact reassignment distribution. Each bucket uses the same action permutations and scores its available episodes.',
                    contrasts='Gain is none NLL minus action NLL. G is shared minus private NLL. Late uses the fixed no-write endpoint before reinsertion. Sign flips require opposite nonzero signs.',
                    diagnostics='Projected private uses an A-only fit to a first-order target from the fit episodes. Hindsight best uses realized test outcomes and is an upper benchmark. Route effects use original B membership and report within-episode differences only when both groups have tokens.',
                    inference='Held episodes evaluate policies fitted offline to saved trajectories. Uncertainty conditions on the fitted policies and checkpoint.')
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_g1_report', settings=settings, sources=bindings, code=code))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('source')
    parser.add_argument('--test')
    args = parser.parse_args(argv)
    return run(args.out, args.source, args.test)


if __name__ == '__main__':
    main()
