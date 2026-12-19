"""Paired confirmation and logical budget accounting for the two C1 world sets."""
import argparse
import csv
from pathlib import Path
import shutil
import sys

import numpy as np


BATCH, WARM, MIX, END = 64, 384, 384, 896
SEED, DRAWS = 12171215, 20000
WARM_MAC = 5312
A_LABELS = tuple('shared tied tiedEqual fast fullOracle fullPerm ideal route guard single full random isomorphic permuted shuffle'.split())
B_LABELS = ('rows08', 'raw_pair24', 'bal_pair24')
ROUTE_CONTROLS = ('guard', 'ideal', 'full', 'single', 'random', 'isomorphic', 'permuted', 'shuffle')
FLAGS = ('warm_ok', 'gate_mix', 'hit', 'joint', 'strict', 'gate_post', 'tail_post_ok')
REVIEW_COUNTS = ('tail_review_correct_to_wrong', 'tail_review_wrong_to_correct')
DIFFERENCES = {
    'restricted_k': -1, 'strict': 1, 'review_dr': -1, 'tail_joint_risk': -1,
    'tail_post_risk': -1, 'e0_mix_peak_risk_over_warm': -1, 'e0_post_risk': -1,
    'tail_held_joint_accuracy': 1, 'step_seconds_at_k': -1, 'forward_mac_at_k': -1,
}
SCORE_MEANS = (
    *(f'e0_{mark}_risk' for mark in ('warm', 'mix_peak', 'joint', 'post')),
    'e0_mix_peak_risk_over_warm', 'review_dr',
    *(f'{panel}_{mark}_{metric}' for panel in ('tail', 'tail_held')
      for mark in ('joint', 'post') for metric in ('risk', 'accuracy')),
    *(f'tail_{mark}_worst_{metric}' for mark in ('joint', 'post') for metric in ('risk', 'accuracy')),
)
BUDGET_MEANS = ('answer_count_at_k', 'tail_count_at_k', 'prior_targets', 'eff', 'stored', 'nominal_active',
                'train_forward_mac_per_example', 'nominal_infer_mac', 'forward_mac_at_k', 'forward_mac_full',
                'step_seconds_at_k', 'step_seconds_full', 'prior_forward_mac', 'prior_step_seconds')
DESIGNS = {
    'first': ('v5q1r', ('q9a', 'q9b'), range(82403, 82413)),
    'fresh': ('v5fresh', ('q10a', 'q10b'), range(172901, 172931)),
}
BOOL = {'True': True, 'False': False}


def read_row(row):
    result = dict(row)
    for key in ('warm_ok', 'gate_mix', 'hit', 'gate_post', 'tail_post_ok', 'warm_reused'):
        result[key] = BOOL[row[key]]
    for key in ('world', 'd', 'c', 'params', 'stored_params', 'forward_mac', 'restricted_k',
                'tail_review_n', *REVIEW_COUNTS):
        result[key] = int(row[key])
    for key in ('first_k', 'confirm_k', 'confirm_tokens', 'tail_only_confirm_k'):
        result[key] = int(row[key]) if row[key] else None
    for key in ('e0_warm_accuracy', 'main_tokens_per_second', *SCORE_MEANS):
        result[key] = float(row[key])
        assert np.isfinite(result[key]), key
    assert result['tail_review_n'] == 1152
    return result


def confirmation(row):
    """Keep censoring and observed confirmation distinct at the final mix step."""
    k = row['restricted_k']
    if row['hit']:
        assert k == row['confirm_k'] and k in range(36, MIX + 1, 12)
        assert row['first_k'] == k - 24 and row['confirm_tokens'] == BATCH * k
    else:
        assert k == MIX and row['first_k'] is row['confirm_k'] is row['confirm_tokens'] is None
    joint = row['tail_joint_worst_risk'] <= .10 and row['tail_joint_worst_accuracy'] >= .95
    strict = joint and all(row[key] for key in ('warm_ok', 'hit', 'gate_mix', 'gate_post', 'tail_post_ok'))
    return dict(joint=joint, strict=strict, answer_count_at_k=BATCH * (WARM + k), tail_count_at_k=12 * k)


def paired_start(route, shared):
    risk_delta = route['e0_warm_risk'] - shared['e0_warm_risk']
    accuracy_delta = route['e0_warm_accuracy'] - shared['e0_warm_accuracy']
    same_sha = route['warm_sha'] == shared['warm_sha']
    return dict(start_pass=same_sha and abs(risk_delta) <= 1e-4 and accuracy_delta == 0,
                start_warm_sha_equal=same_sha, start_risk_delta=risk_delta, start_accuracy_delta=accuracy_delta)


def nominal_active(row, effective):
    inactive = {'shared': 0, 'tied': 0, 'gain': 0 if row['label'] == 'single' else 3 * 56,
                'gain_oracle': 3 * 56, 'learned': 3 * 1792, 'oracle': 3 * 1792,
                'permuted': 3 * 1792, 'standard': 3 * 2 * 2 * 64 * 64}
    return effective - inactive[row['mode']]


def costs(row, budget, prior, seconds):
    standard = row['mode'] == 'standard'
    infer = budget['theoretical_top2_mac_per_example'] if standard else budget['forward_mac_per_example']
    # Core shared/tied/oracle/permuted budgets specify one forward cost for both paths.
    train = budget['forward_mac_per_example'] if row['mode'] in ('shared', 'tied', 'oracle', 'permuted') \
        else budget['train_forward_mac_per_example']
    warm = train if standard else WARM_MAC
    effective, stored = budget['effective_parameters'], budget['stored_parameters']
    active = nominal_active(row, effective)
    assert (effective, stored, budget['forward_mac_per_example']) == (row['params'], row['stored_params'], row['forward_mac'])
    assert 0 < active <= effective <= stored and warm > 0 and train > 0 and infer > 0
    if prior is None:
        prior_targets = prior_mac = prior_seconds = 0
    else:
        prior_targets, prior_mac, prior_seconds = (prior[key] for key in ('auxiliary_targets', 'auxiliary_forward_mac', 'step_seconds'))
        assert prior_targets == budget['auxiliary_targets'] and prior_mac == budget['auxiliary_forward_mac']
        assert prior_targets > 0 and prior_mac > 0 and np.isfinite(prior_seconds) and prior_seconds >= 0
    k = row['restricted_k']
    assert seconds.shape == (END,) and np.isfinite(seconds).all() and (seconds >= 0).all()
    return dict(eff=effective, stored=stored, nominal_active=active, nominal_infer_mac=infer,
                train_forward_mac_per_example=train, warm_forward_mac_per_example=warm,
                prior_targets=prior_targets, prior_forward_mac=prior_mac, prior_step_seconds=prior_seconds,
                forward_mac_at_k=BATCH * (WARM * warm + k * train) + prior_mac,
                forward_mac_full=BATCH * (WARM * warm + (END - WARM) * train) + prior_mac,
                step_seconds_at_k=float(seconds[:WARM + k].sum(dtype=np.float64) + prior_seconds),
                step_seconds_full=float(seconds.sum(dtype=np.float64) + prior_seconds),
                timing_device='gpu' if standard else 'cpu')


def checked_manifest(path, expected, u):
    assert u.sha(path) == expected, path
    manifest = u.read(path)
    assert u.sha(path) == expected, path
    return manifest


def read_report(name, expected_source, u):
    root = u.ROOT / 'v5_reports' / name
    path = root / 'manifest.json'
    sha = u.sha(path)
    report = u.read(path)
    assert report['kind'] == 'v5_qk_report' and report['sources'].keys() == {expected_source}
    assert {'runs.csv', 'parameters.json'} <= report['files'].keys()
    u.check_files(root, report['files'])
    parameters = u.read(root / 'parameters.json')
    expected = dict(panel='old_seen', stages=dict(warm=WARM, joint=WARM + MIX, post=END),
                    mix_grid=list(range(12, MIX + 1, 12)), review_grid=[WARM + MIX + k for k in (1, 4, 12, 32, 64, 128)],
                    warm_min_accuracy=.98, warm_max_risk=.08, protection_risk_margin=.02,
                    tail_min_accuracy=.95, tail_max_risk=.10, consecutive_points=3, tokens_per_step=BATCH)
    assert {key: parameters[key] for key in expected} == expected
    with (root / 'runs.csv').open(newline='') as handle:
        rows = [read_row(row) for row in csv.DictReader(handle)]
    assert len(rows) == report['runs'] and all(row['source'] == expected_source for row in rows)
    assert u.sha(path) == sha
    return rows, report['sources'][expected_source]['sha256'], dict(path=str(path), sha256=sha)


def exact_index(rows, worlds, labels):
    result = {}
    for row in rows:
        key = row['world'], row['label']
        assert key not in result, ('duplicate arm/world', key)
        result[key] = row
    expected = {(world, label) for world in worlds for label in labels}
    assert result.keys() == expected, ('arm/world mismatch', expected - result.keys(), result.keys() - expected)
    return result


def read_source(source, expected_sha, data, data_sha, data_records, rows, worlds, labels, u):
    root = u.ROOT / 'v5' / source
    path = root / 'manifest.json'
    manifest = checked_manifest(path, expected_sha, u)
    assert manifest['id'] == u.registry_id('v5/' + source) and manifest['kind'] == 'v5_qk_run'
    assert manifest['data_asset'] == u.registry_id('inputs/' + data) and manifest['data_manifest_sha256'] == data_sha
    assert manifest['steps'] == END and manifest['tokens_per_arm'] == END * BATCH
    records = exact_index(manifest['records'], worlds, labels)
    by_key = exact_index(rows, worlds, labels)
    for key, row in by_key.items():
        world, label = key
        record = records[key]
        name = f'w{world}_{label}'
        assert record['dir'] == name and row['data'] == data
        assert (row['mode'] == 'standard') == (label in B_LABELS)
        assert row['stream'] == record['stream_sha256'] and row['warm_sha'] == record['warm_sha256']
        assert row['joint_sha'] == record['joint']['weights_sha256']
        assert row['joint_canonical_sha'] == record['joint']['canonical_sha256']
        folder = f'train/{name}'
        files = {f'{folder}/{file}': manifest['files'][f'{folder}/{file}'] for file in ('metrics.json', 'updates.npz')}
        u.check_files(root, files)
        metrics = u.read(root / folder / 'metrics.json')
        cfg = metrics['config']
        arm = cfg['arm']
        assert (cfg['world'], arm['label'], arm['mode'], arm['d'], arm['c']) == (world, label, row['mode'], row['d'], row['c'])
        assert cfg['data'] == data and cfg['data_manifest_sha256'] == data_sha
        assert cfg['data_file_sha256'] == data_records[world]
        assert cfg['stream_sha256'] == row['stream'] and cfg['warm_sha256'] == row['warm_sha'] == metrics['warm']['warm_sha256']
        assert metrics['checkpoints']['joint'] == record['joint'] and metrics['checkpoints']['final'] == record['final']
        assert metrics['step'] == END and metrics['tokens'] == END * BATCH
        assert metrics['warm_steps'] == WARM and metrics['main_steps'] == END - WARM
        assert metrics['warm_reused'] == row['warm_reused'] and metrics['main_tokens_per_second'] == row['main_tokens_per_second']
        numbers = np.arange(1, END + 1)
        clock = 'gpu_step_seconds' if label in B_LABELS else 'step_seconds'
        with np.load(root / folder / 'updates.npz', allow_pickle=False) as updates:
            np.testing.assert_array_equal(updates['step'], numbers)
            np.testing.assert_array_equal(updates['tokens'], BATCH * numbers)
            seconds = updates[clock]
        row.update(confirmation(row))
        row.update(costs(row, metrics['budget'], metrics.get('prior'), seconds))
        row.update(metrics_sha256=files[f'{folder}/metrics.json'], updates_sha256=files[f'{folder}/updates.npz'],
                   data_file_sha256=cfg['data_file_sha256'], data_manifest_sha256=data_sha)
    assert u.sha(path) == expected_sha
    return by_key, dict(path=str(path), sha256=expected_sha)


def ordered_arms(index, worlds):
    labels = (*A_LABELS, *B_LABELS)
    for world in worlds:
        assert len({index[world, label]['stream'] for label in labels}) == 1, ('unpaired stream', world)
        start = paired_start(index[world, 'route'], index[world, 'shared'])
        for label in labels:
            index[world, label].update(start)
    return {label: [index[world, label] for world in sorted(worlds)] for label in labels}


def arm_summary(rows):
    first = rows[0]
    return dict(label=first['label'], source=first['source'], data=first['data'], mode=first['mode'],
                timing_device=first['timing_device'], worlds=len(rows), start_pair_n=sum(r['start_pass'] for r in rows),
                **{key + '_n': sum(r[key] for r in rows) for key in FLAGS},
                **{key + '_sum': sum(r[key] for r in rows) for key in REVIEW_COUNTS},
                restricted_k_mean=float(np.mean([r['restricted_k'] for r in rows])),
                restricted_k_median=float(np.median([r['restricted_k'] for r in rows])),
                **{key + '_mean': float(np.mean([r[key] for r in rows])) for key in (*SCORE_MEANS, *BUDGET_MEANS)})


def bootstrap_indices(n):
    return np.random.default_rng(SEED).integers(0, n, size=(DRAWS, n))


def paired_stat(treated, base, draws, *, favor, ratio=False):
    treated, base = np.asarray(treated, dtype=np.float64), np.asarray(base, dtype=np.float64)
    assert treated.shape == base.shape
    if not len(treated):
        return dict(estimate=None, lo=None, hi=None, n=0, wins=0, losses=0, ties=0)
    delta = treated - base
    if ratio:
        estimate = treated.mean() / base.mean()
        samples = treated[draws].mean(1) / base[draws].mean(1)
    else:
        estimate, samples = delta.mean(), delta[draws].mean(1)
    lo, hi = np.percentile(samples, (2.5, 97.5))
    return dict(estimate=float(estimate), lo=float(lo), hi=float(hi), n=len(delta),
                wins=int((favor * delta > 0).sum()), losses=int((favor * delta < 0).sum()), ties=int((delta == 0).sum()))


def pair_rows(treated, base, draws):
    def keyed(rows):
        index = {row['world']: row for row in rows}
        assert len(index) == len(rows)
        return index

    left, right = keyed(treated), keyed(base)
    assert left.keys() == right.keys() and left
    worlds = sorted(left)
    pairs = [(left[world], right[world]) for world in worlds]
    assert all(a['stream'] == b['stream'] for a, b in pairs)
    a, b = pairs[0]
    meta = dict(treated=a['label'], base=b['label'], treated_clock=a['timing_device'], base_clock=b['timing_device'])
    for metric, favor in DIFFERENCES.items():
        comparable = metric != 'step_seconds_at_k' or a['timing_device'] == b['timing_device']
        yield dict(meta, metric=metric, statistic='difference', subset='all', comparable=comparable,
                   **paired_stat([a[metric] for a, _ in pairs], [b[metric] for _, b in pairs], draws, favor=favor))
    for subset, flag in (('all', None), ('both_hit', 'hit'), ('both_strict', 'strict')):
        chosen = pairs if flag is None else [(a, b) for a, b in pairs if a[flag] and b[flag]]
        indexes = draws if flag is None else bootstrap_indices(len(chosen)) if chosen else None
        yield dict(meta, metric='answer_count_at_k', statistic='ratio_of_means', subset=subset, comparable=True,
                   **paired_stat([a['answer_count_at_k'] for a, _ in chosen], [b['answer_count_at_k'] for _, b in chosen],
                                 indexes, favor=-1, ratio=True))


def decide(cohort, route, shared, k_difference):
    n = len(route)
    assert n == len(shared) == k_difference['n']
    starts = sum(row['start_pass'] for row in route)
    route_strict = sum(row['strict'] for row in route)
    shared_strict = sum(row['strict'] for row in shared)
    checks = dict(fresh=cohort == 'fresh', faster=k_difference['hi'] < 0,
                  strict_at_least_24=route_strict >= 24, strict_at_least_shared=route_strict >= shared_strict,
                  all_start_pairs_pass=starts == n)
    return dict(cohort=cohort, accepted=all(checks.values()), checks=checks, worlds=n,
                start_pass_n=starts, route_strict_n=route_strict, shared_strict_n=shared_strict,
                restricted_k_route_minus_shared={key: k_difference[key] for key in ('estimate', 'lo', 'hi', 'n')})


def write_csv(path, rows):
    with path.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(tag, report_a, report_b):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import universal as u

    assert all(name.isidentifier() for name in (tag, report_a, report_b)) and report_a != report_b
    # The source manifests identify the cohort independently of the output tag.
    source_keys = u.read(u.ROOT / 'v5_reports' / report_a / 'manifest.json')['sources'].keys()
    cohort, = [name for name, design in DESIGNS.items() if source_keys == {design[1][0]}]
    data, (source_a, source_b), worlds = DESIGNS[cohort]
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    data_root = u.ROOT / 'inputs' / data
    data_path = data_root / 'manifest.json'
    data_sha = u.sha(data_path)
    dataset = checked_manifest(data_path, data_sha, u)
    assert dataset['id'] == u.registry_id('inputs/' + data) and dataset['kind'] == 'v5_qk_evidence'
    assert (dataset['batch'], dataset['warm'], dataset['mix'], dataset['review'], dataset['eval_rows']) == (64, 384, 384, 128, 384)
    records = {item['world']: item for item in dataset['records']}
    assert len(records) == len(dataset['records']) and records.keys() == set(dataset['worlds'])
    files, data_records = {}, {}
    for world in worlds:
        name = f'w{world}.npz'
        item = records[world]
        assert item['file'] == name and item['sha'] == dataset['files'][name]
        files[name] = data_records[world] = item['sha']
    u.check_files(data_root, files)
    index, reports, sources = {}, {}, {}
    for name, source, labels in ((report_a, source_a, A_LABELS), (report_b, source_b, B_LABELS)):
        rows, expected_sha, reports[name] = read_report(name, source, u)
        part, sources[source] = read_source(source, expected_sha, data, data_sha, data_records, rows, worlds, labels, u)
        assert not index.keys() & part.keys()
        index.update(part)
    arms = ordered_arms(index, worlds)
    write_csv(out / 'world.csv', [index[world, label] for world in worlds for label in arms])
    write_csv(out / 'by_arm.csv', [arm_summary(rows) for rows in arms.values()])
    draws = bootstrap_indices(len(worlds))
    comparisons = [(label, 'shared') for label in arms if label != 'shared']
    comparisons.extend((label, 'route') for label in ROUTE_CONTROLS)
    pairs = [row for label, base in comparisons for row in pair_rows(arms[label], arms[base], draws)]
    write_csv(out / 'paired.csv', pairs)
    k_difference, = [r for r in pairs if (r['treated'], r['base'], r['metric']) == ('route', 'shared', 'restricted_k')]
    u.save(out / 'decision.json', decide(cohort, arms['route'], arms['shared'], k_difference))
    script = Path(__file__).resolve()
    code_sha = u.sha(script)
    shutil.copyfile(script, out / script.name)
    assert u.sha(script) == u.sha(out / script.name) == code_sha
    for item in (*reports.values(), *sources.values()):
        assert u.sha(item['path']) == item['sha256']
    assert u.sha(data_path) == data_sha
    settings = dict(command=[sys.executable, *sys.argv], numpy=np.__version__, cohort=cohort,
                    bootstrap_seed=SEED, bootstrap_draws=DRAWS, interval='95% percentile, paired worlds in ascending order',
                    k='Restricted to 384 on failure. Hit and confirm_k distinguish observed confirmation at 384.',
                    wins='Lower is better except strict and tail_held_joint_accuracy. Exact ties.',
                    start='Route versus shared warm-start result for the world, repeated on every arm row.',
                    timing='Logical sum of recorded update times and any prior step time, charging reused warmup and prior to each arm. CPU host step and GPU event time are incomparable.',
                    mac='Nominal forward MAC for each supervised answer, including warm, post-warm stages reached, and any auxiliary prior forward MAC. Full includes review. Excludes backward and optimizer MAC. Standard inference assumes theoretical Top2.',
                    active='Nominal effective parameters after the specified inactive expert deduction. Counts whole embeddings.',
                    prior='Auxiliary targets are separate from supervised-answer and tail denominators.')
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_qk_confirmation', reports=reports, sources=sources,
                    data=dict(path=str(data_path), sha256=data_sha, files=files), code_sha256=code_sha, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    cli.add_argument('report_a')
    cli.add_argument('report_b')
    args = cli.parse_args()
    run(args.tag, args.report_a, args.report_b)
