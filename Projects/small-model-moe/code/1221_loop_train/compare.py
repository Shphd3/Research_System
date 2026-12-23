"""Audit committed E170 trajectories and compare quality at paired training cost."""

import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import re

import numpy as np


GROUPS = ('all', 'common', 'rare_first', 'rare_repeat')
QUALITY = GROUPS[:3]
PAIR_FIELDS = ('sampler_cursor', 'row_indices_sha256', 'input_sha256', 'lr',
               'effective_tokens', 'raw_tokens')
HASH = re.compile(r'[0-9a-f]{64}')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_float(text):
    value = float(text)
    require(math.isfinite(value), f'Non-finite JSON number: {text}')
    return value


def decode(text):
    return json.loads(text, parse_float=finite_float, parse_constant=finite_float)


def read_json(path):
    return decode(path.read_text(encoding='utf-8'))


def coordinates(record, config, mode, segment):
    offset = record['offset']
    require(type(offset) is int and offset >= 0, f'{segment}: invalid offset')
    require((record['arm'], record['segment'], record['step']) ==
            (mode, segment, config['parent_step'] + offset), f'{segment}: inconsistent coordinates')
    return offset


def check_tokens(record, config, raw=True):
    step = record['step']
    require(record['tokens_seen'] == step * config['effective_tokens_per_update'], 'Incorrect effective token clock')
    if raw:
        require(record['raw_tokens_seen'] == step * config['raw_tokens_per_update'], 'Incorrect raw token clock')


def load_eval(directory, record, config):
    offset, segment = record['offset'], record['segment']
    name = f'eval_{offset:06d}_{segment}.npz'
    require(record['file'] == name and read_json(directory / name.replace('.npz', '.json')) == record,
            f'{directory.name}: evaluation event and sidecar disagree at {offset}')
    check_tokens(record, config)
    require(record['eval_seconds'] >= 0 and record['cuda_peak_allocated_bytes'] > 0, 'Invalid evaluation timing or peak')
    val = config['validation']
    row_ids = np.arange(val['start'], val['start'] + val['rows'])
    with np.load(directory / name, allow_pickle=False) as data:
        require(tuple(data['groups']) == GROUPS and data['row_indices'].dtype.kind in 'iu'
                and np.array_equal(data['row_indices'], row_ids), f'{name}: wrong groups or row order')
        sums, counts = data['nll_sum'], data['count']
    shape = (len(row_ids), len(GROUPS))
    require(sums.shape == counts.shape == shape and sums.dtype == np.float64 and counts.dtype.kind in 'iu',
            f'{name}: invalid evaluation array layout')
    require(np.isfinite(sums).all() and (sums >= 0).all() and (counts >= 0).all(), f'{name}: invalid losses or counts')
    require((counts[:, 0] == config['model']['seq'] - 1).all()
            and (counts[:, 1:].sum(axis=1) <= counts[:, 0]).all()
            and (sums[counts == 0] == 0).all(), f'{name}: inconsistent row denominators')
    totals = sums.sum(axis=0, dtype=np.float64)
    n = counts.sum(axis=0, dtype=np.int64)
    require((n > 0).all(), f'{name}: missing group denominator')
    for i, group in enumerate(GROUPS):
        expected = dict(nll_sum=float(totals[i]), count=int(n[i]), mean=float(totals[i] / n[i]))
        require(record['groups'][group] == expected, f'{name}: cannot reconstruct {group} from rows')
    require(record['eval_targets'] == n[0] and record['loss'] == totals[0] / n[0], f'{name}: wrong all-token summary')
    return sums, counts, totals / n


def read_segment(path, config, mode):
    with path.open(encoding='utf-8') as stream:
        records = [decode(line) for line in stream]
    start, *events = records
    segment = path.stem
    origin = coordinates(start, config, mode, segment)
    require(start['event'] == 'start' and start['parent_sha256'] == config['parent_sha256']
            and start['train_rows'] == config['train_rows']
            and start['val_rows'] == config['validation']['rows']
            and start['params_total'] > 0 and start['startup_seconds'] >= 0,
            f'{segment}: inconsistent start')
    commits = [i for i, event in enumerate(events) if event['event'] == 'commit']
    if not commits:
        return None
    return origin, start, events[:commits[-1] + 1]


def load_arm(root, mode, config, through):
    directory = root / mode
    done = read_json(directory / f'done_{through:06d}.json')
    require(done['parent_sha256'] == config['parent_sha256'] and done['checkpoint'] == 'checkpoint.pt'
            and coordinates(done, config, mode, done['segment']) == through, f'{mode}: incorrect done receipt')
    check_tokens(done, config, raw=False)
    segments = [read_segment(path, config, mode) for path in sorted(directory.glob('from_*.jsonl'))]
    segments = sorted((item for item in segments if item is not None and item[0] < through), key=lambda item: item[0])
    trains, evals, commits, starts = {}, {}, {}, {}
    cursor = 0
    for origin, start, events in segments:
        segment = start['segment']
        require(origin == cursor, f'{mode}: committed segments overlap or leave a gap at {origin}')
        starts[segment] = start
        next_offset = origin + 1
        last = origin
        for event in events:
            kind = event['event']
            offset = coordinates(event, config, mode, segment)
            require(offset <= through, f'{segment}: committed past requested receipt')
            if kind == 'train':
                require(offset == next_offset and offset <= start['stop_offset'], f'{segment}: noncontiguous train')
                check_tokens(event, config)
                require((event['effective_tokens'], event['raw_tokens']) ==
                        (config['effective_tokens_per_update'], config['raw_tokens_per_update']), f'{segment}: update token counts')
                require(event['seconds'] > 0 and event['cuda_peak_allocated_bytes'] > 0
                        and event['lr'] > 0 and event['grad_norm'] >= 0 and event['loss'] >= 0
                        and type(event['sampler_cursor']) is int and 0 < event['sampler_cursor'] <= config['train_rows'],
                        f'{segment}: invalid update measurements')
                require(all(HASH.fullmatch(event[key]) for key in PAIR_FIELDS[1:3]), f'{segment}: invalid input hash')
                trains[offset] = event
                last = offset
                next_offset += 1
            elif kind == 'eval':
                require(offset == last and offset not in evals and offset not in commits,
                        f'{segment}: duplicate or out-of-order evaluation at {offset}')
                evals[offset] = event
            elif kind == 'commit':
                require(offset == last and offset > origin and offset not in commits
                        and (offset == 1 or offset == start['stop_offset']), f'{segment}: unexpected commit at {offset}')
                check_tokens(event, config, raw=False)
                require(event['checkpoint'] == 'checkpoint.pt' and event['sampler_cursor'] == trains[offset]['sampler_cursor']
                        and event['save_seconds'] >= 0 and event['segment_seconds'] >= event['save_seconds']
                        and event['verified_roundtrip'] is (offset == 1), f'{segment}: invalid commit at {offset}')
                commits[offset] = event
            else:
                raise ValueError(f'{segment}: unexpected committed event {kind}')
        cursor = events[-1]['offset']
        require(cursor == last, f'{segment}: segment ends without committing its trajectory')
        if cursor == start['stop_offset']:
            require(cursor in evals, f'{segment}: missing block-end evaluation')
    require(cursor == through and list(trains) == list(range(1, through + 1)), f'{mode}: incomplete committed trajectory')
    expected_evals = {0, through, *range(config['check_every'], through + 1, config['check_every'])}
    expected_evals.update(offset for offset, rec in commits.items() if starts[rec['segment']]['stop_offset'] == offset)
    require(set(evals) == expected_evals, f'{mode}: incorrect evaluation schedule')
    require(done['segment'] == commits[through]['segment'] == evals[through]['segment']
            and done['final_eval'] == evals[through], f'{mode}: done disagrees with final commit or evaluation')
    smoke = done['smoke']
    require(smoke['train'] == trains[1] and coordinates(smoke, config, mode, trains[1]['segment']) == 1
            and smoke['passed'] is True and smoke['tensorboard_verified'] is True
            and smoke['checkpoint_roundtrip'] is True and 1 in commits, f'{mode}: first update is not certified')
    require(len({event['params_total'] for event in starts.values()}) == 1, f'{mode}: parameter count changed')
    checkpoints = {offset: load_eval(directory, event, config) for offset, event in sorted(evals.items())}
    return dict(trains=trains, evals=evals, commits=commits, starts=starts, checkpoints=checkpoints)


def check_pair(arms, reference):
    anchor = arms[reference]
    for mode, arm in arms.items():
        require(tuple(arm['checkpoints']) == tuple(anchor['checkpoints']), f'{mode}: different checkpoint offsets')
        for offset, update in arm['trains'].items():
            paired = anchor['trains'][offset]
            for key in PAIR_FIELDS:
                require(update[key] == paired[key], f'{mode}: paired {key} differs at offset {offset}')
        origin_sum, origin_count, _ = anchor['checkpoints'][0]
        for offset, (sums, counts, _) in arm['checkpoints'].items():
            require(np.array_equal(counts, origin_count), f'{mode}: evaluation counts changed at offset {offset}')
            if offset == 0:
                require(np.array_equal(sums, origin_sum), f'{mode}: initial per-row losses differ')


def sample_blocks(sums, counts, draws, block_rows, seed):
    """Resample the row blocks once and use their multiplicities at every arm and offset."""
    starts = np.arange(0, sums.shape[-2], block_rows)
    n = len(starts)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1. / n), size=draws)
    sum_blocks = np.add.reduceat(sums, starts, axis=-2)
    count_blocks = np.add.reduceat(counts, starts, axis=-2)
    numerator = np.einsum('db,apbg->dapg', weights, sum_blocks)
    denominator = np.einsum('db,apbg->dapg', weights, count_blocks)
    require((denominator > 0).all(), 'Bootstrap draw has an empty group denominator')
    return numerator / denominator


def estimate(points, replicates):
    bands = np.quantile(replicates, (.025, .975), axis=0)
    return {group: dict(delta=float(points[i]), lo=float(bands[0, i]), hi=float(bands[1, i]))
            for i, group in enumerate(GROUPS)}


def checkpoint_metrics(arm, config):
    result = {}
    for offset, (_, counts, ce) in arm['checkpoints'].items():
        trains = [record for step, record in arm['trains'].items() if step <= offset]
        evals = [record for step, record in arm['evals'].items() if step <= offset]
        commits = [record for step, record in arm['commits'].items() if step <= offset]
        firsts = {start['offset'] + 1 for start in arm['starts'].values()}
        trimmed = [record for record in trains if record['offset'] not in firsts]
        seconds = math.fsum(record['seconds'] for record in trains)
        trimmed_seconds = math.fsum(record['seconds'] for record in trimmed)
        effective = config['effective_tokens_per_update']
        raw = config['raw_tokens_per_update']
        result[str(offset)] = dict(
            step=config['parent_step'] + offset, offset=offset,
            groups={group: dict(ce=float(ce[i]), count=int(counts[:, i].sum())) for i, group in enumerate(GROUPS)},
            effective_targets=offset * effective, raw_tokens=offset * raw, train_seconds=seconds,
            params_total=next(iter(arm['starts'].values()))['params_total'],
            train_peak_allocated_bytes=max(record['cuda_peak_allocated_bytes'] for record in trains) if trains else None,
            eval_peak_allocated_bytes=max(record['cuda_peak_allocated_bytes'] for record in evals),
            effective_targets_per_second=offset * effective / seconds if trains else None,
            raw_tokens_per_second=offset * raw / seconds if trains else None,
            median_update_seconds=float(np.median([record['seconds'] for record in trains])) if trains else None,
            trimmed_updates=len(trimmed), trimmed_train_seconds=trimmed_seconds,
            trimmed_effective_targets_per_second=len(trimmed) * effective / trimmed_seconds if trimmed else None,
            trimmed_raw_tokens_per_second=len(trimmed) * raw / trimmed_seconds if trimmed else None,
            eval_seconds=math.fsum(record['eval_seconds'] for record in evals),
            checkpoint_save_seconds=math.fsum(record['save_seconds'] for record in commits))
    return result


def first_confirmed(points, threshold):
    offsets = [int(key) for key in points if int(key) > 0]
    def passes(offset):
        groups = points[str(offset)]['groups']
        return all(groups[name]['ce'] <= threshold[name] for name in QUALITY)
    for start, end in zip(offsets, offsets[1:]):
        if passes(start) and passes(end):
            row, confirm = points[str(start)], points[str(end)]
            return dict(offset=start, step=row['step'], effective_targets=row['effective_targets'],
                        train_seconds=row['train_seconds'], confirmation_offset=end, confirmation_step=confirm['step'],
                        confirmation_effective_targets=confirm['effective_targets'],
                        confirmation_train_seconds=confirm['train_seconds'])
    return None


def matched_quality(metrics, reference, offsets):
    if len(offsets) < 2:
        return dict(threshold_offset=None, thresholds=None, arms={mode: None for mode in metrics})
    offset = offsets[-2]
    threshold = {group: metrics[reference][str(offset)]['groups'][group]['ce'] for group in QUALITY}
    matches = {mode: first_confirmed(points, threshold) for mode, points in metrics.items()}
    base = matches[reference]
    comparisons = {}
    for mode, match in matches.items():
        ratios = None
        if match is not None and base is not None:
            ratios = dict(effective_targets=match['effective_targets'] / base['effective_targets'],
                          train_seconds=match['train_seconds'] / base['train_seconds'])
        comparisons[mode] = dict(first_confirmed=match, ratio_to_reference=ratios)
    return dict(threshold_offset=offset, thresholds=threshold, arms=comparisons)


def compare(root, through, reference, draws, block_rows, seed):
    config = read_json(root / 'config.json')
    modes = config['modes']
    require(reference in modes and len(set(modes)) == len(modes) and len(modes) >= 2, 'Invalid set of paired arms')
    require(tuple(config['validation']['groups']) == GROUPS, 'Unexpected evaluation group order')
    arms = {mode: load_arm(root, mode, config, through) for mode in modes}
    check_pair(arms, reference)
    offsets = list(arms[reference]['checkpoints'])
    positive = [offset for offset in offsets if offset > 0]
    panels = [list(arms[mode]['checkpoints'].values()) for mode in modes]
    sums = np.array([[panel[0] for panel in items] for items in panels])
    counts = np.array([[panel[1] for panel in items] for items in panels])
    point = np.array([[panel[2] for panel in items] for items in panels])
    sampled = sample_blocks(sums, counts, draws, block_rows, seed)
    nonreference = [mode for mode in modes if mode != reference]
    pairs = [(mode, reference) for mode in nonreference]
    pairs.extend((right, left) for left, right in combinations(nonreference, 2))
    contrasts = []
    for lhs, rhs in pairs:
        i, j = modes.index(lhs), modes.index(rhs)
        delta = point[i] - point[j]
        bootstrap_delta = sampled[:, i] - sampled[:, j]
        last_two = None
        if len(positive) >= 2:
            indices = [offsets.index(offset) for offset in positive[-2:]]
            last_two = dict(offsets=positive[-2:], groups=estimate(delta[indices].mean(axis=0),
                            bootstrap_delta[:, indices].mean(axis=1)))
        contrasts.append(dict(lhs=lhs, rhs=rhs, direction='lhs minus rhs',
                              checkpoints={str(offset): estimate(delta[k], bootstrap_delta[:, k])
                                           for k, offset in enumerate(offsets)},
                              last_two_nonzero_mean=last_two))
    metrics = {mode: checkpoint_metrics(arm, config) for mode, arm in arms.items()}
    return dict(parent_sha256=config['parent_sha256'], parent_step=config['parent_step'], reference=reference,
                through=through, offsets=offsets, arms=metrics, contrasts=contrasts,
                matching=matched_quality(metrics, reference, positive),
                bootstrap=dict(draws=draws, block_rows=block_rows, seed=seed,
                               method='Paired contiguous row blocks with replacement; retain any short final block'),
                timing_scope=dict(train='Sum of committed update seconds, including first updates',
                                  trimmed='Omit the first update of each segment',
                                  eval='Logged evaluation seconds include NPZ write',
                                  commit='Logged checkpoint save and roundtrip verification when enabled',
                                  excluded='Unlogged startup and other I/O are outside these components; no end-to-end time inferred'),
                match_scope='Nonzero evaluation offsets only; report cost at first passing point after next point confirms; no interpolation')


def positive(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--through', type=positive, default=300)
    parser.add_argument('--reference', default='native')
    parser.add_argument('--draws', type=positive, default=4000)
    parser.add_argument('--block-rows', type=positive, default=8)
    parser.add_argument('--seed', type=int, default=20261221)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    report = compare(args.root, args.through, args.reference, args.draws, args.block_rows, args.seed)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
