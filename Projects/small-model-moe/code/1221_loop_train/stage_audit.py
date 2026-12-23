"""Audit frozen E170R–E172R comparisons without loading checkpoints."""

import argparse
from datetime import datetime, timedelta
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

import compare


RUNS = {'e170r': ('native', 'common', 'current'),
        'e171r': ('native', 'tilt', 'shift'),
        'e172r': ('native', 'gain', 'pick', 'view', 'coupled')}
OFFSETS = (0, 100, 200, 300)
FINAL = OFFSETS[-1]
DRAWS, BLOCK_ROWS, SEED = 4000, 8, 20261221
SHARED_CONFIG = ('parent_sha256', 'parent_step', 'model', 'data_sha256', 'validation',
                 'train_rows', 'autocast', 'accum', 'effective_tokens_per_update', 'raw_tokens_per_update')
SOURCES = ('joint.py', 'panels.py', 'route.py', 'v7_arch.py', 'train_qwen3_vs_loop.py')
DATA = ('train.bin', 'val.npy', 'tok_bucket.npy')
require = compare.require


def verify_frozen_sources(directory, digests):
    source = directory.resolve() / 'src'
    require(source.is_dir() and not source.is_symlink(), f'{source}: expected a local frozen source directory')
    for name, expected in digests.items():
        require(name not in ('', '.', '..') and Path(name).name == name, f'{source}: invalid source filename {name!r}')
        path = (source / name).resolve(strict=True)
        require(path.parent == source and path.is_file(), f'{source}: source is not a local file: {name}')
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f'{source}: source SHA256 differs for {name}')


def load_run(base, name):
    directory = base / name
    marker = (directory / 'success').read_text(encoding='utf-8').strip()
    require(marker[10:11] == 'T', f'{name}: success must contain an ISO UTC timestamp')
    timestamp = datetime.fromisoformat(marker[:-1] + '+00:00' if marker.endswith('Z') else marker)
    require(timestamp.utcoffset() == timedelta(0), f'{name}: success timestamp must be UTC')
    root = directory / 'run'
    config = compare.read_json(root / 'config.json')
    modes = config['modes']
    require(len(modes) == len(RUNS[name]) and set(modes) == set(RUNS[name]), f'{name}: incorrect mode set')
    require(config['parent_step'] == 26200 and compare.HASH.fullmatch(config['parent_sha256'])
            and (config['model']['seq'], config['model']['n_loops'], config['accum']) == (1024, 10, 16)
            and (config['effective_tokens_per_update'], config['raw_tokens_per_update']) == (130944, 131072),
            f'{name}: incorrect parent or update scope')
    validation = config['validation']
    require((validation['start'], validation['rows'], validation['batch'], validation['eot']) == (0, 1024, 16, 50256)
            and tuple(validation['groups']) == compare.GROUPS, f'{name}: incorrect validation scope or group order')
    require(all(compare.HASH.fullmatch(config['data_sha256'][key]) for key in DATA)
            and all(compare.HASH.fullmatch(config['source_sha256'][key]) for key in SOURCES)
            and all(compare.HASH.fullmatch(value) for value in config['source_sha256'].values()),
            f'{name}: invalid source or data digest')
    verify_frozen_sources(directory, config['source_sha256'])
    paired = compare.read_json(directory / 'paired.json')
    require((paired['parent_sha256'], paired['parent_step'], paired['reference'], paired['through'],
             tuple(paired['offsets'])) == (config['parent_sha256'], 26200, 'native', FINAL, OFFSETS),
            f'{name}: paired receipt has a different parent or scope')
    bootstrap = paired['bootstrap']
    require((bootstrap['draws'], bootstrap['block_rows'], bootstrap['seed']) == (DRAWS, BLOCK_ROWS, SEED),
            f'{name}: paired receipt uses a different bootstrap')
    arms = {}
    for mode in modes:
        require(compare.read_json(root / mode / 'config.json') == dict(config, mode=mode),
                f'{name}/{mode}: arm configuration differs')
        arms[mode] = compare.load_arm(root, mode, config, FINAL)
    compare.check_pair(arms, 'native')
    require(tuple(arms['native']['checkpoints']) == OFFSETS, f'{name}: incorrect committed checkpoints')
    return config, paired, arms


def check_cross_run(runs):
    first = next(iter(runs))
    base, _, arms = runs[first]
    anchor = arms['native']
    for name, (config, _, other) in runs.items():
        for key in SHARED_CONFIG:
            require(config[key] == base[key], f'{name}: {key} differs from {first}')
        # Each run has already been paired to its own native arm.
        compare.check_pair({first: anchor, **({name: other['native']} if name != first else {})}, first)


def estimate_trajectory(point, sampled):
    return dict(checkpoints={str(offset): compare.estimate(point[i], sampled[:, i])
                             for i, offset in enumerate(OFFSETS)},
                last_two_nonzero_mean=dict(offsets=list(OFFSETS[-2:]), groups=compare.estimate(
                    point[-2:].mean(axis=0), sampled[:, -2:].mean(axis=1))))


def interaction(coupled, pick, view, native):
    return (coupled - pick) - (view - native)


def screening(groups):
    all_ce, common, rare_first = (groups[name]['delta'] for name in compare.QUALITY)
    return dict(rare_first_le_minus_0_002_all_and_common_le_0_0005=(
                    rare_first <= -.002 and all_ce <= .0005 and common <= .0005),
                all_le_minus_0_001_rare_first_and_common_le_zero=(
                    all_ce <= -.001 and rare_first <= 0. and common <= 0.))


def steady_median(arm):
    first = {event['offset'] + 1 for event in arm['starts'].values()}
    return float(np.median([event['seconds'] for offset, event in arm['trains'].items() if offset not in first]))


def cost_ratios(seconds, native_seconds, steady, native_steady):
    total_ratio, steady_ratio = seconds / native_seconds, steady / native_steady
    return dict(train_seconds_ratio=total_ratio, steady_median_update_seconds_ratio=steady_ratio,
                break_even_data_fraction_total=1. / total_ratio, break_even_data_fraction_steady=1. / steady_ratio)


def audit_run(name, config, paired, arms, points, samples):
    metrics = {mode: compare.checkpoint_metrics(arm, config) for mode, arm in arms.items()}
    require(metrics == paired['arms'], f'{name}: paired arm statistics disagree with committed data')
    matching = compare.matched_quality(metrics, 'native', list(OFFSETS[1:]))
    require(matching == paired['matching'], f'{name}: paired quality matching differs from recomputation')
    originals = {}
    for entry in paired['contrasts']:
        if entry['rhs'] == 'native':
            mode = entry['lhs']
            require(mode not in originals and entry['direction'] == 'lhs minus rhs', f'{name}: duplicate or misdirected contrast')
            originals[mode] = entry
    require(set(originals) == arms.keys() - {'native'}, f'{name}: missing or unexpected native contrast')
    native_steady = steady_median(arms['native'])
    native_time = metrics['native'][str(FINAL)]['train_seconds']
    result = {}
    for mode in arms:
        row = matching['arms'][mode]
        stats = dict(matched_quality=row if row['first_confirmed'] is not None else None,
                     terminal_train_seconds=metrics[mode][str(FINAL)]['train_seconds'],
                     steady_median_update_seconds=steady_median(arms[mode]))
        stats.update(cost_ratios(stats['terminal_train_seconds'], native_time,
                                 stats['steady_median_update_seconds'], native_steady))
        if mode != 'native':
            observed = estimate_trajectory(points[mode] - points['native'], samples[mode] - samples['native'])
            original = originals[mode]
            for key in ('checkpoints', 'last_two_nonzero_mean'):
                require(observed[key] == original[key], f'{name}/{mode}: paired {key} differs from recomputation')
            last = observed['last_two_nonzero_mean']
            stats.update(last_two_vs_native=last, screening=screening(last['groups']))
        result[mode] = stats
    return dict(source_sha256=config['source_sha256'], modes=config['modes'],
                quality_threshold_offset=matching['threshold_offset'], quality_thresholds=matching['thresholds'], arms=result)


def audit(base, names):
    require(len(set(names)) == len(names), 'Duplicate run names')
    ordered = [name for name in RUNS if name in names]
    runs = {name: load_run(base, name) for name in ordered}
    check_cross_run(runs)
    keys = [(name, mode) for name, (_, _, arms) in runs.items() for mode in arms]
    panels = [list(runs[name][2][mode]['checkpoints'].values()) for name, mode in keys]
    sums, counts, points = (np.stack([np.stack([row[i] for row in panel]) for panel in panels]) for i in range(3))
    sampled = compare.sample_blocks(sums, counts, DRAWS, BLOCK_ROWS, SEED)
    point = dict(zip(keys, points, strict=True))
    draws = dict(zip(keys, sampled.swapaxes(0, 1), strict=True))
    report = {}
    for name, (config, paired, arms) in runs.items():
        report[name] = audit_run(name, config, paired, arms,
                                 {mode: point[name, mode] for mode in arms},
                                 {mode: draws[name, mode] for mode in arms})
    delta_interaction = None
    if 'e172r' in runs:
        terms = ('coupled', 'pick', 'view', 'native')
        delta_interaction = dict(sign='coupled - pick - view + native', **estimate_trajectory(
            interaction(*(point['e172r', mode] for mode in terms)),
            interaction(*(draws['e172r', mode] for mode in terms))))
    repeats = []
    for older, newer in combinations(ordered, 2):
        a, b = (older, 'native'), (newer, 'native')
        difference = estimate_trajectory(point[b] - point[a], draws[b] - draws[a])
        del difference['checkpoints']['0']
        repeats.append(dict(newer=newer, older=older, direction='newer native minus older native', **difference))
    common = runs[ordered[0]][0]
    return dict(parent_sha256=common['parent_sha256'], parent_step=common['parent_step'],
                data_sha256=common['data_sha256'], validation=common['validation'], offsets=OFFSETS,
                units=dict(loss='nat per target', time='seconds', ratios='dimensionless fraction'),
                bootstrap=dict(draws=DRAWS, block_rows=BLOCK_ROWS, seed=SEED, paired_across_arms_and_offsets=True),
                timing_scope='Committed training updates only; steady median omits the first update of each segment',
                screening_scope='Point-estimate flags against native within each run',
                runs=report, e172r_interaction=delta_interaction, native_repeats=repeats)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--runs', nargs='+', choices=tuple(RUNS), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    report = audit(args.base, args.runs)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
