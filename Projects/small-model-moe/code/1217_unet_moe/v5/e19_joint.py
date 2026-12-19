"""Audit sustained quality milestones and paired losses for sealed continuations."""
import argparse
from pathlib import Path
import shutil

import numpy as np

import e1_report as report


BUCKETS = ('all', 'common', 'tail_first', 'tail_seen')
JOINT_FIXED = {'common': .03, 'all': .04, 'tail_seen': .06}
DEFAULT_MARGINS = (.04, .05, .06)
COSTS = ('answers', 'update_wall_seconds', 'wall_seconds')
EFFECTS = ('last_three_mix', 'mix_endpoint', 'review_increment', 'post_review_nll')
SEED, DRAWS, BLOCK = 121819, 2048, 32


def same_design(base, arm):
    assert arm['refs'] == base['refs'] and arm['stream'] == base['stream'], arm['tag']
    for key in ('lm', 'batch', 'mix', 'review', 'eval_steps'):
        assert arm['cfg'][key] == base['cfg'][key], (arm['tag'], key)


def read_measurements(arm):
    root, cfg = arm['root'], arm['cfg']
    with np.load(root / 'document_sums.npz', allow_pickle=False) as archive:
        support = {key: archive[key] for key in ('steps', 'buckets', 'counts', 'line', 'index')}
        sums = archive['sums']
    steps = support['steps']
    counts = support['counts']
    buckets = tuple(report.nr.BUCKETS)
    np.testing.assert_array_equal(steps, cfg['eval_steps'])
    np.testing.assert_array_equal(support['buckets'], buckets)
    docs = len(support['line'])
    assert len(support['index']) == docs and counts.shape == (docs, len(buckets))
    assert np.issubdtype(counts.dtype, np.integer) and (counts >= 0).all()
    assert sums.dtype == np.float64 and sums.shape == (len(steps), *counts.shape)
    assert np.isfinite(sums).all() and (sums >= 0).all() and not sums[:, counts == 0].any()
    for whole, left, right in (('all', 'common', 'tail'), ('tail', 'tail_first', 'tail_seen'),
                               ('tail_seen', 'tail_linked', 'tail_separate')):
        w, a, b = map(buckets.index, (whole, left, right))
        np.testing.assert_array_equal(counts[:, w], counts[:, a] + counts[:, b])
        report.close(sums[..., w], sums[..., a] + sums[..., b])
    totals, denominators = sums.sum(axis=1), counts.sum(axis=0)
    saved_rows = iter(report.nr.csv_rows(root / 'curves.csv'))
    levels, costs = [], {}
    for i, raw_step in enumerate(steps):
        step = int(raw_step)
        for j, bucket in enumerate(buckets):
            saved = next(saved_rows)
            n = int(denominators[j])
            assert int(saved['step']) == step and saved['bucket'] == bucket and int(saved['n']) == n
            report.close(float(saved['nll_sum']), totals[i, j])
            mean = float(totals[i, j] / n) if n else None
            if n:
                report.close(float(saved['nll']), mean)
            else:
                assert saved['nll'] == ''
            cost = dict(answers=int(saved['answers']), update_wall_seconds=float(saved['update_wall_seconds']),
                        wall_seconds=float(saved['wall_seconds']))
            assert all(0 <= value < np.inf for value in cost.values())
            if bucket == 'all':
                costs[step] = cost
            else:
                assert cost['answers'] == costs[step]['answers']
                assert cost['update_wall_seconds'] == costs[step]['update_wall_seconds']
                assert cost['wall_seconds'] >= costs[step]['wall_seconds']
            if bucket in BUCKETS:
                levels.append(dict(run=arm['tag'], step=step, bucket=bucket, n=n, nll=mean,
                                   reduction_nats=float((totals[0, j] - totals[i, j]) / n) if n else None,
                                   **costs[step]))
    assert next(saved_rows, None) is None
    return support, sums, levels, costs


def confirmation(steps, mix, nll, thresholds):
    """Return the second checkpoint of the final uninterrupted passing streak."""
    first = second = None
    for step in steps:
        if not 0 < step <= mix:
            continue
        passes = all(nll[bucket][0] is not None and nll[bucket][step] is not None
                     and nll[bucket][step] <= nll[bucket][0] - target
                     for bucket, target in thresholds.items())
        if not passes:
            first = second = None
        elif first is None:
            first = step
        elif second is None:
            second = step
    return second


def milestones(arm, levels, costs, margins, reference, reference_hits):
    cfg = arm['cfg']
    nll = {bucket: {row['step']: row['nll'] for row in levels if row['bucket'] == bucket}
           for bucket in BUCKETS}
    hits = {}
    rows = []
    for margin in margins:
        first_only = {'tail_first': margin}
        for criterion, thresholds in (('joint', {**JOINT_FIXED, **first_only}), ('first_only', first_only)):
            step = confirmation(cfg['eval_steps'], cfg['mix'], nll, thresholds)
            cost = costs[step] if step is not None else dict.fromkeys(COSTS)
            key = (margin, criterion)
            baseline = reference_hits[key] if reference_hits is not None else cost
            savings = {f'{field}_savings_fraction': (1. - cost[field] / baseline[field]
                       if cost[field] is not None and baseline[field] not in (None, 0) else None)
                       for field in COSTS}
            rows.append(dict(run=arm['tag'], reference=reference, criterion=criterion,
                             tail_first_margin=margin, confirm_step=step, **cost, **savings))
            hits[key] = cost
    return rows, hits


def document_effects(sums, mix_index):
    mix, final = sums[mix_index], sums[-1]
    return np.stack((sums[mix_index - 2:mix_index + 1].mean(axis=0), mix, final - mix, final), axis=1)


def paired_statistics(actual, baseline, counts, *, draws=DRAWS, seed=SEED):
    """Pair document sums before dividing by the resampled target counts."""
    docs, effects, buckets = actual.shape
    delta = actual - baseline
    denominator = counts.sum(axis=0)
    draws_delta = np.full((draws, effects, buckets), np.nan)
    flat = delta.reshape(docs, -1)
    generator = np.random.default_rng(seed)
    for start in range(0, draws, BLOCK):
        stop = min(start + BLOCK, draws)
        sampled = generator.integers(docs, size=(stop - start, docs))
        weights = np.stack([np.bincount(sample, minlength=docs) for sample in sampled]).astype(np.float64)
        n = (weights @ counts)[:, None, :]
        numerator = (weights @ flat).reshape(stop - start, effects, buckets)
        np.divide(numerator, n, out=draws_delta[start:stop], where=n > 0)
    actual_total, baseline_total, delta_total = (sums.sum(axis=0) for sums in (actual, baseline, delta))
    for i, effect in enumerate(EFFECTS):
        for j, bucket in enumerate(BUCKETS):
            n = int(denominator[j])
            samples = draws_delta[:, i, j]
            valid = samples[~np.isnan(samples)]
            lower, upper = np.percentile(valid, (2.5, 97.5)).tolist() if len(valid) else (None, None)
            yield dict(effect=effect, bucket=bucket, n=n, n_documents=docs,
                       run_nll=float(actual_total[i, j] / n) if n else None,
                       reference_nll=float(baseline_total[i, j] / n) if n else None,
                       delta_nats=float(delta_total[i, j] / n) if n else None,
                       lower_95=lower, upper_95=upper, draws=draws, valid_draws=len(valid),
                       zero_denominator_draws=draws - len(valid))


def run(out_tag, base_tag, tags, margins):
    import universal as u

    names = (base_tag, *tags)
    assert out_tag.isidentifier() and all(name.isidentifier() for name in names)
    assert out_tag not in names and len(set(names)) == len(names)
    assert len(set(margins)) == len(margins) and all(0 < margin < np.inf for margin in margins)
    out = u.ROOT / 'analysis' / out_tag
    base = report.open_arm(u, base_tag)
    cfg = base['cfg']
    mix_index = cfg['eval_steps'].index(cfg['mix'])
    assert mix_index >= 3, 'last_three_mix requires three positive mixed checkpoints'
    columns = [report.nr.BUCKETS.index(bucket) for bucket in BUCKETS]
    inputs = {}

    def load(arm):
        path = arm['root'] / 'manifest.json'
        manifest = u.read(path)
        measured = read_measurements(arm)
        files = {name: manifest['files'][name] for name in ('curves.csv', 'document_sums.npz')}
        u.check_files(arm['root'], files)
        assert u.sha(path) == arm['manifest_sha256']
        inputs[arm['tag']] = dict(path=str(path), manifest_sha256=arm['manifest_sha256'], files=files)
        return measured

    support, start, levels, base_costs = load(base)
    paired_base = document_effects(start[..., columns], mix_index)
    initial = start[0].copy()
    del start
    limits, reference_hits = milestones(base, levels, base_costs, margins, base_tag, None)
    paired = []
    for tag in tags:
        arm = report.open_arm(u, tag)
        same_design(base, arm)
        other, sums, rows, costs = load(arm)
        for key, expected in support.items():
            assert other[key].dtype == expected.dtype, (tag, key)
            np.testing.assert_array_equal(other[key], expected, err_msg=f'{tag} {key}')
        np.testing.assert_array_equal(sums[0], initial, err_msg=f'{tag} step zero')
        assert all(costs[step]['answers'] == row['answers'] for step, row in base_costs.items())
        levels.extend(rows)
        records, _ = milestones(arm, rows, costs, margins, base_tag, reference_hits)
        limits.extend(records)
        effects = document_effects(sums[..., columns], mix_index)
        paired.extend(dict(run=tag, reference=base_tag, **row)
                      for row in paired_statistics(effects, paired_base, support['counts'][:, columns]))
        del sums, effects

    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (('learning', levels), ('milestones', limits), ('paired', paired)):
        report.nr.write_csv(out / f'{name}.csv', rows)
    src = out / 'src'
    src.mkdir()
    script = Path(__file__).resolve()
    paths = (script, script.with_name('test_e19_joint.py'), Path(report.__file__).resolve(),
             Path(report.nr.__file__).resolve())
    code = {}
    for path in paths:
        saved = src / path.name
        shutil.copyfile(path, saved)
        code[str(saved.relative_to(out))] = u.sha(saved)
    u.save(out / 'source_hashes.json', dict(inputs=inputs, code=code))
    u.save(out / 'settings.json', dict(
        baseline=base_tag, runs=list(tags), lm=cfg['lm'], base_fingerprint=base['refs']['base_fingerprint'],
        margins=list(margins), joint_fixed=JOINT_FIXED, eval_steps=cfg['eval_steps'], mix_step=cfg['mix'],
        last_three_mix_steps=cfg['eval_steps'][mix_index - 2:mix_index + 1],
        confirmation='Compare NLL with step zero in nats per target. Joint requires all four reductions at '
                     'once. First_only requires only the first-mention reduction. Confirm on the second '
                     'of two consecutive positive mix observations in the streak that holds through mix end.',
        savings='One minus run divided by baseline for each cost at its own confirmation. Blank when either '
                'arm misses or the baseline cost is zero. Training costs are cumulative from the sealed ledgers.',
        cost_source='Learning and milestones use wall_seconds from the all bucket at each checkpoint. Other '
                    'bucket wall times must be finite, nonnegative, and at least the all bucket wall time. '
                    'Answers and update_wall_seconds must match exactly across buckets at each checkpoint.',
        effects=dict(last_three_mix='Equal mean over the last three positive mix checkpoints',
                     mix_endpoint='NLL at the mix endpoint', review_increment='Final NLL minus mix NLL',
                     post_review_nll='Absolute final NLL in each arm'),
        pairing='Run minus baseline. Sum paired document loss differences and divide by the bucket target '
                'count. All comparisons reuse the same ordered whole-document draws. Point estimates use all '
                'original documents. Intervals use the 2.5th and 97.5th percentiles of valid draws. Each row '
                'reports the excluded zero-denominator draws. Undefined estimates and intervals are blank.',
        draws=DRAWS, seed=SEED, interval=.95))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('base')
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--margins', nargs='+', type=float, default=DEFAULT_MARGINS)
    args = parser.parse_args(argv)
    return run(args.out, args.base, args.runs, args.margins)


if __name__ == '__main__':
    main()
