"""Audit absolute-loss matching and conditional choice on sealed E21 runs."""
import argparse
from collections import defaultdict
from pathlib import Path
import shutil

import numpy as np

import e19_joint as joint
import e1_retention as retention


nr = joint.report.nr
BUCKETS = joint.BUCKETS
TARGET_STEPS = (512, 768, 1024)
MIX = TARGET_STEPS[-1]
TOLERANCES = (0., .005)
METRICS = ('group_nll', 'status_nll', 'choice_nll', 'nll')
EFFECTS = ('mix', 'final', 'final_minus_mix')


def index_learning(rows):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        points = groups[row['lm']][int(row['arm'])]
        key = int(row['step']), row['bucket']
        assert key not in points, (row['run'], key)
        points[key] = row
    return groups


def loss(points, step):
    return np.asarray([float(points[step, bucket]['nll']) for bucket in BUCKETS])


def check_pair(run, reference):
    assert run.keys() == reference.keys(), 'different evaluation checkpoints or buckets'
    steps = sorted({step for step, _ in run})
    assert steps[0] == 0 and set(TARGET_STEPS) <= set(steps)
    for points in (run, reference):
        assert len(points) == len(steps) * len(BUCKETS)
        tag = points[0, 'all']['run']
        for step in steps:
            for bucket in BUCKETS:
                row = points[step, bucket]
                assert row['run'] == tag and int(row['answers']) == int(points[step, 'all']['answers'])
                assert int(row['n']) == int(points[0, bucket]['n'])
    for key in run:
        assert all(int(run[key][field]) == int(reference[key][field]) for field in ('n', 'answers')), key
    np.testing.assert_array_equal(loss(run, 0), loss(reference, 0))
    return steps


def sustained_matches(steps, losses, target, at_step, tol):
    """Report the first two observations of the final passing streak by the deadline."""
    passing = np.all(losses <= target + tol, axis=1)
    streak = []
    for step, passes in zip(reversed(steps), reversed(passing), strict=True):
        if not passes:
            break
        if 0 < step <= at_step:
            streak.append(step)
    first_two = list(reversed(streak))[:2]
    return tuple(first_two + [None] * (2 - len(first_two)))


def pair_identity(lm, arm, base, run, reference):
    return dict(lm=lm, run_arm=arm, reference_arm=base, run=run[0, 'all']['run'],
                reference=reference[0, 'all']['run'])


def match_rows(identity, run, reference, steps):
    mixed = [step for step in steps if 0 < step <= MIX]
    losses = np.stack([loss(run, step) for step in mixed])
    for at_step in TARGET_STEPS:
        target = loss(reference, at_step)
        origin = reference[at_step, 'all']
        base_answers = int(origin['answers'])
        base_seconds = float(origin['update_wall_seconds'])
        for tol in TOLERANCES:
            row = dict(**identity, at_step=at_step, tol=tol, reference_answers=base_answers,
                       reference_update_wall_seconds=base_seconds)
            row.update({f'reference_{bucket}_nll': value for bucket, value in zip(BUCKETS, target, strict=True)})
            hits = sustained_matches(mixed, losses, target, at_step, tol)
            for name, step in zip(('early', 'confirm'), hits, strict=True):
                answers = seconds = None
                differences = [None] * len(BUCKETS)
                if step is not None:
                    actual = run[step, 'all']
                    answers = int(actual['answers'])
                    seconds = float(actual['update_wall_seconds'])
                    differences = loss(run, step) - target
                row.update({f'{name}_step': step, f'{name}_answers': answers,
                            f'{name}_update_wall_seconds': seconds,
                            f'{name}_answers_savings_fraction': 1. - answers / base_answers if answers is not None else None,
                            f'{name}_update_wall_seconds_savings_fraction':
                                1. - seconds / base_seconds if seconds is not None and base_seconds else None})
                row.update({f'{name}_{bucket}_delta_nats': value
                            for bucket, value in zip(BUCKETS, differences, strict=True)})
            yield row


def confirmed_steps(rows):
    result = {}
    for row in rows:
        if row['criterion'] == 'joint' and float(row['tail_first_margin']) == .05:
            key = row['lm'], int(row['arm']), row['run']
            assert key not in result, key
            result[key] = int(row['confirm_step']) if row['confirm_step'] else None
    return result


def gap_row(identity, run, reference, steps, confirmed):
    values = []
    thresholds = {**joint.JOINT_FIXED, 'tail_first': .05}
    for arm_key, tag_key, points in (('run_arm', 'run', run), ('reference_arm', 'reference', reference)):
        step = confirmed[identity['lm'], identity[arm_key], identity[tag_key]]
        nll = {bucket: {s: float(points[s, bucket]['nll']) for s in steps} for bucket in BUCKETS}
        assert step == joint.confirmation(steps, MIX, nll, thresholds), identity[tag_key]
        values.append((step, loss(points, step) if step is not None else [None] * len(BUCKETS)))
    (run_step, observed), (ref_step, baseline) = values
    row = dict(**identity, criterion='joint_floor', tail_first_margin=.05,
               run_confirm_step=run_step, reference_confirm_step=ref_step)
    for bucket, actual, target in zip(BUCKETS, observed, baseline, strict=True):
        row.update({f'run_{bucket}_nll': actual, f'reference_{bucket}_nll': target,
                    f'{bucket}_delta_nats': actual - target if actual is not None and target is not None else None})
    return row


def choice_statistics(actual, reference, counts):
    """Input axes are fixed start, endpoint, document, and NLL component."""
    actual, reference = actual.mean(axis=0), reference.mean(axis=0)
    actual = np.concatenate((actual, actual[1:2] - actual[:1]), axis=0)
    reference = np.concatenate((reference, reference[1:2] - reference[:1]), axis=0)
    delta = actual - reference
    n = int(counts.sum())
    docs = len(counts)
    generator = np.random.default_rng(joint.SEED)
    draws = np.full((joint.DRAWS, len(EFFECTS), len(METRICS)), np.nan)
    flat = delta.transpose(1, 0, 2).reshape(docs, -1)
    for start in range(0, joint.DRAWS, joint.BLOCK):
        stop = min(start + joint.BLOCK, joint.DRAWS)
        sampled = generator.integers(docs, size=(stop - start, docs))
        weights = np.stack([np.bincount(indices, minlength=docs) for indices in sampled]).astype(np.float64)
        denominator = (weights @ counts)[:, None, None]
        numerator = (weights @ flat).reshape(stop - start, len(EFFECTS), len(METRICS))
        np.divide(numerator, denominator, out=draws[start:stop], where=denominator > 0)
    totals = [array.sum(axis=1) for array in (actual, reference, delta)]
    for i, effect in enumerate(EFFECTS):
        for j, metric in enumerate(METRICS):
            samples = draws[:, i, j]
            valid = samples[~np.isnan(samples)]
            lower, upper = np.percentile(valid, (2.5, 97.5)).tolist() if len(valid) else (None, None)
            run_mean, ref_mean, difference = (float(array[i, j] / n) if n else None for array in totals)
            yield dict(effect=effect, metric=metric, bucket='tail_first', n=n, n_documents=docs,
                       run_nll=run_mean, reference_nll=ref_mean, delta_nats=difference, lower_95=lower,
                       upper_95=upper, draws=joint.DRAWS, valid_draws=len(valid),
                       zero_denominator_draws=joint.DRAWS - len(valid))


def read_support(archive):
    return {key: archive[key] for key in ('line', 'index', 'counts', 'buckets')}


def check_support(actual, expected):
    for key, value in expected.items():
        assert actual[key].dtype == value.dtype, key
        np.testing.assert_array_equal(actual[key], value, err_msg=key)


def choice_document_sums(raw, archived, support, steps, points):
    buckets = tuple(nr.BUCKETS)
    np.testing.assert_array_equal(support['buckets'], buckets)
    np.testing.assert_array_equal(raw['stages'], retention.STAGES)
    np.testing.assert_array_equal(raw['metrics'], retention.METRICS)
    np.testing.assert_array_equal(raw['novelty_metrics'], retention.NOVELTY_METRICS)
    np.testing.assert_array_equal(raw['steps'], [0, MIX, steps[-1]])
    counts = support['counts']
    j = buckets.index('tail_first')
    sums, novelty = raw['sums'], raw['novelty_sums']
    assert sums.shape == (3, len(retention.METRICS), *counts.shape)
    assert novelty.shape == (3, len(retention.NOVELTY_METRICS), *counts.shape)
    parts = np.stack((sums[1:, 1, :, j], novelty[1:, 0, :, j], novelty[1:, 1, :, j]), axis=-1)
    total = parts.sum(axis=-1)
    native = sums[1:, 0, :, j]
    n = counts[:, j]
    assert np.isfinite(parts).all() and (parts >= 0.).all() and not parts[:, n == 0].any()
    for i, step in enumerate((MIX, steps[-1])):
        reference = archived[steps.index(step), :, j]
        for observed, expected in ((native[i], reference), (total[i], native[i]), (total[i], reference)):
            assert (np.abs(observed - expected) <= retention.CE_ATOL * n + retention.CE_RTOL * np.abs(expected)).all(), step
        row = points[step, 'tail_first']
        assert int(row['n']) == n.sum()
        if n.sum():
            np.testing.assert_allclose(total[i].sum() / n.sum(), float(row['nll']),
                                       atol=retention.CE_ATOL, rtol=retention.CE_RTOL)
    return np.concatenate((parts, total[..., None]), axis=-1)


def read_choice(u, analysis, ret_tags, groups, arm, base, panel_inputs, evidence):
    archives = defaultdict(list)
    for tag in ret_tags:
        root = analysis / tag
        path = root / 'manifest.json'
        digest = u.sha(path)
        manifest = u.read(path)
        assert manifest['kind'] == 'v5_e1_retention'
        u.check_files(root, manifest['files'])
        assert u.sha(path) == digest
        evidence[str(path)] = digest
        for run, binding in manifest['sources'].items():
            archives[run].append((root, manifest['files'], binding))
    outputs = []
    shared = None
    for group in groups.values():
        pair = []
        for column in (arm, base):
            points = group[column]
            tag = points[0, 'all']['run']
            (root, files, binding), = archives[tag]
            upstream = panel_inputs[tag]
            archived_root = analysis / tag
            manifest_path = archived_root / 'manifest.json'
            assert u.sha(manifest_path) == binding['sha256'] == upstream['manifest_sha256']
            saved_files = {name: upstream['files'][name] for name in ('document_sums.npz', 'curves.csv')}
            assert saved_files == {name: u.read(manifest_path)['files'][name] for name in saved_files}
            assert saved_files['document_sums.npz'] == binding['archived_documents_sha256']
            assert saved_files['curves.csv'] == binding['archived_curves_sha256']
            u.check_files(archived_root, saved_files)
            evidence[str(manifest_path)] = binding['sha256']
            evidence.update({str(archived_root / name): sha for name, sha in saved_files.items()})
            array_name = f'{tag}_document_sums.npz'
            with (np.load(root / 'documents.npz', allow_pickle=False) as docs,
                  np.load(archived_root / 'document_sums.npz', allow_pickle=False) as archived,
                  np.load(root / array_name, allow_pickle=False) as raw):
                support = read_support(docs)
                check_support(support, read_support(archived))
                if shared is None:
                    shared = support
                else:
                    check_support(support, shared)
                steps = sorted({step for step, _ in points})
                np.testing.assert_array_equal(archived['steps'], steps)
                pair.append(choice_document_sums(raw, archived['sums'], support, steps, points))
            for name in ('documents.npz', array_name):
                evidence[str(root / name)] = files[name]
        outputs.append(pair)
    actual, reference = map(np.stack, zip(*outputs, strict=True))
    counts = shared['counts'][:, tuple(nr.BUCKETS).index('tail_first')]
    return [dict(run_arm=arm, reference_arm=base, n_models=len(groups), **row)
            for row in choice_statistics(actual, reference, counts)]


def run(out_tag, panel, arm, *, base=None, ret_tags=()):
    import universal as u

    assert all(tag.isidentifier() for tag in (out_tag, panel, *ret_tags))
    assert out_tag not in (panel, *ret_tags) and len(set(ret_tags)) == len(ret_tags)
    assert arm > 1 and (base is None) == (not ret_tags)
    assert base is None or 0 < base < arm
    analysis = u.ROOT / 'analysis'
    root = analysis / panel
    evidence = {str(root / name): u.sha(root / name)
                for name in ('learning.csv', 'milestones.csv', 'settings.json', 'source_hashes.json')}
    settings = u.read(root / 'settings.json')
    assert settings['mix'] == MIX
    groups = index_learning(nr.csv_rows(root / 'learning.csv'))
    expected = {item['lm']: tags for item, tags in zip(settings['starts'], settings['groups'], strict=True)}
    assert groups.keys() == expected.keys()
    confirmed = confirmed_steps(nr.csv_rows(root / 'milestones.csv'))
    matches, gaps = [], []
    for lm, group in groups.items():
        assert group.keys() == set(range(1, len(expected[lm]) + 1))
        assert [group[i][0, 'all']['run'] for i in range(1, len(group) + 1)] == expected[lm]
        candidate = group[arm]
        for i in range(1, arm):
            reference = group[i]
            steps = check_pair(candidate, reference)
            identity = pair_identity(lm, arm, i, candidate, reference)
            matches.extend(match_rows(identity, candidate, reference, steps))
            gaps.append(gap_row(identity, candidate, reference, steps, confirmed))
    tables = {'match': matches, 'gaps': gaps}
    if ret_tags:
        panel_inputs = u.read(root / 'source_hashes.json')['inputs']
        tables['choice'] = read_choice(u, analysis, ret_tags, groups, arm, base, panel_inputs, evidence)
    for path, digest in evidence.items():
        assert u.sha(Path(path)) == digest, path
    out = analysis / out_tag
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        nr.write_csv(out / f'{name}.csv', rows)
    src = out / 'src'
    src.mkdir()
    script = Path(__file__).resolve()
    code = {}
    for path in (script, script.with_name('test_e21_match.py'), Path(joint.__file__), Path(retention.__file__)):
        saved = src / path.name
        shutil.copyfile(path, saved)
        code[str(saved.relative_to(out))] = u.sha(saved)
    u.save(out / 'source_hashes.json', dict(inputs=evidence, code=code))
    u.save(out / 'settings.json', dict(
        panel=panel, arm=arm, retention_base=base, retention=list(ret_tags), groups=settings['groups'],
        mix=MIX, reference_steps=TARGET_STEPS, tolerances=TOLERANCES,
        match='All four absolute losses must meet the reference checkpoint losses plus tolerance. '
              'Report the first two positive observed checkpoints by the deadline in the streak that holds to mix end.',
        gaps='Compare each arm at its own joint 0.05 floor confirmation. This compares minimum improvement '
             'thresholds. All differences are candidate minus reference.',
        savings='One minus candidate cost divided by reference cost at the specified reference checkpoint.',
        choice='Tail-first only. Total NLL is group plus status plus choice. Final minus mix is computed within '
               'each arm before subtraction. Average fixed starts per document, then resample shared documents '
               'and divide by their resampled target count. Percentile intervals use valid draws and report '
               'zero-denominator draws explicitly.', seed=joint.SEED, draws=joint.DRAWS, interval=.95))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('panel')
    parser.add_argument('--arm', type=int, required=True)
    parser.add_argument('--base', type=int)
    parser.add_argument('--retention', nargs='+', default=())
    args = parser.parse_args(argv)
    return run(args.out, args.panel, args.arm, base=args.base, ret_tags=args.retention)


if __name__ == '__main__':
    main()
