"""Audit frozen routing coefficients and decay-adjusted expert net displacement."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

import compare


MODES = ('native', 'tilt', 'shift')
PAIRS = ((1, 2), (1, 0), (2, 0))
WEIGHTS = ('ffn.w1', 'ffn.w3', 'ffn.w2')
EXPERTS, PARENT_STEP = 224, 26200
BATCH, TARGETS, FIT_BATCHES, TOTAL_BATCHES = 8, 1023, 16, 32
MICRO, ROWS_PER_UPDATE, WD = 8, 128, .1
MIN_HITS, MIN_ELIGIBLE, MIN_GAP = 128, 12, .03
MASS_FIELDS = ('weight_sum', 'weight_times_tilt_sum', 'weight_times_shift_sum')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def divide(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def batch_coefficients(ids, scores, experts):
    """One layer of one microbatch. Each row contributes three expert assignments."""
    counts = np.bincount(ids.ravel(), minlength=experts)
    n = ids.shape[0] * ids.shape[1]
    weight = scores / (scores.sum(axis=-1, keepdims=True) + np.float32(1.e-9))
    inclusion = counts.astype(np.float32) / np.float32(n)
    affinity = (weight * inclusion[ids]).sum(axis=-1, keepdims=True)
    tilt = np.float32(1.) + np.float32(.75) * (affinity.mean() - affinity)
    shift = np.roll(tilt, ids.shape[0] // 2, axis=0)
    mass = np.stack([np.bincount(ids.ravel(), weights=values.ravel(), minlength=experts)
                     for values in (weight, weight * tilt, weight * shift)], axis=1)
    return counts, mass


def load_probe(directory):
    counts = np.zeros((2, EXPERTS), dtype=np.int64)
    mass = np.zeros((2, EXPERTS, 3), dtype=np.float64)
    for i in range(TOTAL_BATCHES):
        path = directory / f'batch_{i:03d}.npz'
        with np.load(path, allow_pickle=False) as archive:
            ids, diag = archive['selected'], archive['diag']
        shape = (3, BATCH, TARGETS)
        require(ids.shape == (*shape, 3) and ids.dtype == np.int16
                and diag.shape == (*shape, 10) and diag.dtype == np.float32, f'{path}: unexpected probe layout')
        require(((0 <= ids) & (ids < EXPERTS)).all() and np.isfinite(diag).all()
                and ((0. <= diag[..., :3]) & (diag[..., :3] <= 1.)).all(), f'{path}: invalid IDs or scores')
        require((np.diff(np.sort(ids, axis=-1), axis=-1) != 0).all(), f'{path}: repeated expert at one position')
        split = int(i >= FIT_BATCHES)
        for layer in (1, 2):
            cnt, amounts = batch_coefficients(ids[layer], diag[layer, ..., :3], EXPERTS)
            counts[split] += cnt
            mass[split] += amounts
    return counts, mass


def select_groups(fit_counts, fit_mass):
    eligible = np.flatnonzero((fit_counts >= MIN_HITS) & (fit_mass[:, 0] > 0.))
    mean = fit_mass[eligible, 1] / fit_mass[eligible, 0]
    ranked = eligible[np.lexsort((eligible, mean))]
    size = len(ranked) // 4
    return dict(eligible=eligible, low=ranked[:size], high=ranked[len(ranked) - size:])


def coefficient_report(counts, mass, groups):
    rows, summary = {}, {}
    for j, split in enumerate(('fit', 'check')):
        values = mass[j]
        rows[split] = [dict(expert=e, selections=int(count),
                            **{key: float(value) for key, value in zip(MASS_FIELDS, totals, strict=True)},
                            tilt_mean=divide(totals[1], totals[0]), shift_mean=divide(totals[2], totals[0]))
                       for e, (count, totals) in enumerate(zip(counts[j], values, strict=True))]
        summary[split] = {}
        for group, ids in groups.items():
            block = values[ids]
            n_defined = int((block[:, 0] > 0.).sum())
            tilt, shift = (block[:, 1:] / block[:, :1]).mean(axis=0).tolist() if len(ids) == n_defined and n_defined else (None, None)
            summary[split][group] = dict(experts=len(ids), experts_with_weight=n_defined, tilt_mean=tilt, shift_mean=shift)
        lo, hi = (summary[split][name] for name in ('low', 'high'))
        summary[split]['high_minus_low'] = {key: hi[key] - lo[key] if hi[key] is not None and lo[key] is not None else None
                                           for key in ('tilt_mean', 'shift_mean')}
    fit_gap, check_gap = (summary[name]['high_minus_low']['tilt_mean'] for name in ('fit', 'check'))
    valid = (len(groups['eligible']) >= MIN_ELIGIBLE and fit_gap is not None and fit_gap >= MIN_GAP
             and check_gap is not None and check_gap > 0.)
    return dict(experts=rows, summaries=summary, separation_pass=valid)


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(16 * 1024 * 1024):
            sha.update(chunk)
    return sha.hexdigest()


def load_checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)


def arm_directory(base, steps, mode):
    if steps == 300:
        return base / 'e171r' / 'run' / mode
    return base / 'local' / ('p1' if mode == 'native' else 'p2') / mode


def training_records(directory, config, mode, steps):
    segments = [compare.read_segment(path, config, mode) for path in sorted(directory.glob('from_*.jsonl'))]
    segments = sorted((item for item in segments if item is not None), key=lambda item: item[0])
    records, commits, cursor = {}, {}, 0
    for origin, start, events in segments:
        segment = start['segment']
        require(origin == cursor, f'{directory}: gap or overlap in committed segments')
        for record in events:
            kind = record['event']
            if kind not in ('train', 'commit'):
                continue
            offset = compare.coordinates(record, config, mode, segment)
            if kind == 'train':
                require(offset == len(records) + 1 and offset <= min(steps, start['stop_offset']),
                        f'{directory}: missing, duplicated or out-of-scope training step')
                compare.check_tokens(record, config)
                require((record['effective_tokens'], record['raw_tokens']) == (130944, 131072)
                        and record['lr'] > 0. and all(compare.HASH.fullmatch(record[key])
                        for key in ('row_indices_sha256', 'input_sha256')), f'{directory}: invalid update record')
                records[offset] = record
            else:
                require(offset == len(records) and offset > origin and offset not in commits
                        and (offset == 1 or offset == start['stop_offset'])
                        and record['checkpoint'] == 'checkpoint.pt' and record['verified_roundtrip'] is (offset == 1)
                        and record['sampler_cursor'] == records[offset]['sampler_cursor'], f'{directory}: invalid commit')
                compare.check_tokens(record, config, raw=False)
                commits[offset] = record
        cursor = events[-1]['offset']
    require(cursor == len(records) == steps and 1 in commits and steps in commits, f'{directory}: incomplete trajectory')
    return records, commits[steps]


def canonical_model(config):
    return json.loads(json.dumps(config['model'], allow_nan=False))


def load_arm(base, steps, mode, parent, parent_sha):
    directory = arm_directory(base, steps, mode)
    path = directory / 'checkpoint.pt'
    saved = load_checkpoint(path)
    config = compare.read_json(directory / 'config.json')
    require(config == saved['config'] and config['mode'] == mode and mode in config['modes']
            and list(saved['arms']) == [mode] and config['parent_sha256'] == parent_sha
            and config['parent_step'] == PARENT_STEP and saved['offset'] == steps and saved['step'] == PARENT_STEP + steps,
            f'{directory}: checkpoint, configuration or parent mismatch')
    require(canonical_model(config) == canonical_model(parent['config'])
            and config['data_sha256'] == parent['config']['data_sha256']
            and (config['accum'], config['autocast'], config['effective_tokens_per_update'],
                 config['raw_tokens_per_update']) == (16, 'bfloat16', 130944, 131072),
            f'{directory}: model, data or update geometry differs from the parent')
    records, final_commit = training_records(directory, config, mode, steps)
    done = compare.read_json(directory / f'done_{steps:06d}.json')
    require((done['arm'], done['step'], done['offset'], done['segment'], done['checkpoint'], done['parent_sha256'])
            == (mode, saved['step'], steps, saved['segment'], path.name, parent_sha)
            and done['segment'] == final_commit['segment'], f'{directory}: done and rolling checkpoint disagree')
    compare.check_tokens(done, config, raw=False)
    smoke = saved['smoke']
    require(smoke == done['smoke'] and smoke['passed'] is True and smoke['tensorboard_verified'] is True
            and smoke['checkpoint_roundtrip'] is True and smoke['train'] == records[1]
            and compare.coordinates(smoke, config, mode, records[1]['segment']) == 1, f'{directory}: missing first-step smoke evidence')
    n = config['train_rows']
    cursor = parent['sampler']['cursor']
    require(parent['sampler']['permutation'].shape == saved['sampler']['permutation'].shape == (n,),
            f'{directory}: incompatible sampler population')
    require(0 <= cursor <= (n // MICRO) * MICRO and cursor % MICRO == 0, f'{directory}: invalid parent cursor')
    for offset, record in records.items():
        expected = ((cursor // MICRO + 16 * offset - 1) % (n // MICRO) + 1) * MICRO
        require(record['sampler_cursor'] == expected, f'{directory}: wrong sampler cursor at offset {offset}')
    require(saved['sampler']['cursor'] == records[steps]['sampler_cursor'], f'{directory}: rolling sampler cursor differs')
    return saved['arms'][mode]['model'], records, str(path)


def check_pair(records):
    for mode in MODES[1:]:
        for offset, baseline in records['native'].items():
            for field in ('offset', 'lr', 'row_indices_sha256', 'input_sha256', 'sampler_cursor'):
                require(records[mode][offset][field] == baseline[field], f'{mode}: {field} differs at offset {offset}')


def decay_product(rates, wd):
    return math.prod(1. - lr * wd for lr in rates)


def displacement_moments(parent, endings, decay, chunk=65536):
    """Per expert squared norms, pair dot products and squared pair differences."""
    result = np.zeros((parent.shape[0], 3, len(MODES)), dtype=np.float64)
    for expert in range(parent.shape[0]):
        origin = parent[expert].reshape(-1)
        terminal = [value[expert].reshape(-1) for value in endings]
        for start in range(0, origin.size, chunk):
            segment = slice(start, start + chunk)
            baseline = origin[segment].astype(np.float64) * decay
            delta = [value[segment].astype(np.float64) - baseline for value in terminal]
            row = result[expert]
            for i, vector in enumerate(delta):
                row[0, i] += np.dot(vector, vector)
            for j, (a, b) in enumerate(PAIRS):
                row[1, j] += np.dot(delta[a], delta[b])
                gap = delta[a] - delta[b]
                row[2, j] += np.dot(gap, gap)
    require(np.isfinite(result).all(), 'Non-finite displacement moments')
    return result


def movement_metrics(moment):
    norm = np.sqrt(moment[0])
    result = {f'{mode}_l2': float(norm[i]) for i, mode in enumerate(MODES)}
    for j, (a, b) in enumerate(PAIRS):
        pair = f'{MODES[a]}_vs_{MODES[b]}'
        result[f'{pair}_norm_ratio'] = divide(norm[a], norm[b])
        result[f'{pair}_cosine'] = divide(moment[1, j], norm[a] * norm[b])
        result[f'{pair}_relative_vector_difference'] = divide(np.sqrt(moment[2, j]), norm[b])
    return result


def summarize_movement(moment, groups):
    experts = [movement_metrics(row) for row in moment]
    summaries = {}
    for name, ids in groups.items():
        fields = {}
        for key in experts[0]:
            defined = [experts[i][key] for i in ids if experts[i][key] is not None]
            fields[key] = dict(median=float(np.median(defined)) if defined else None, defined=len(defined))
        summaries[name] = dict(experts=len(ids), equal_expert_medians=fields)
    low, high = (summaries[group]['equal_expert_medians'] for group in ('low', 'high'))
    gap = {}
    for key in low:
        if key.endswith('_norm_ratio'):
            a, b = high[key]['median'], low[key]['median']
            gap[key] = dict(high_minus_low=a - b if a is not None and b is not None else None,
                            high_over_low=divide(a, b) if a is not None and b is not None else None)
    return dict(per_expert=[dict(expert=i, **item) for i, item in enumerate(experts)],
                pooled=movement_metrics(moment.sum(axis=0)), groups=summaries, high_vs_low_norm_ratios=gap)


def analyze(base, steps):
    if steps == 300:
        require((base / 'e171r' / 'success').is_file(), 'E171R success marker is missing')
    probe = base / 'e170d' / 'panel1'
    counts, mass = load_probe(probe)
    groups = select_groups(counts[0], mass[0])
    coefficients = coefficient_report(counts, mass, groups)
    parent_path = base / 'inputs' / 'base.pt'
    parent_sha = digest(parent_path)
    parent = load_checkpoint(parent_path)
    require(parent['step'] == PARENT_STEP and parent['config']['arms'] == ['base'] and list(parent['arms']) == ['base'],
            'Unexpected parent checkpoint')
    cfg = parent['config']['model']
    require((cfg['d_model'], cfg['seq'], cfg['micro_batch'], cfg['global_batch'], cfg['wd'])
            == (384, 1024, MICRO, ROWS_PER_UPDATE, WD), 'Unexpected parent model or decay configuration')
    arms, records, sources = {}, {}, {}
    for mode in MODES:
        arms[mode], records[mode], sources[mode] = load_arm(base, steps, mode, parent, parent_sha)
    check_pair(records)
    rates = [record['lr'] for record in records['native'].values()]
    decay = decay_product(rates, WD)
    origin = parent['arms']['base']['model']
    moments = {}
    for key in WEIGHTS:
        tensors = [origin[key], *(arms[mode][key] for mode in MODES)]
        shape = (EXPERTS, 1024, 384) if key == 'ffn.w2' else (EXPERTS, 384, 1024)
        require(all(tuple(tensor.shape) == shape and tensor.dtype == torch.float32 for tensor in tensors),
                f'{key}: unexpected stored expert weight layout')
        first, *endings = (tensor.numpy() for tensor in tensors)
        moments[key] = displacement_moments(first, endings, decay)
    moments['joint_w1_w3_w2'] = sum(moments.values())
    return dict(parent_step=PARENT_STEP, parent_sha256=parent_sha, offset=steps, terminal_step=PARENT_STEP + steps,
                sources=dict(parent=str(parent_path), arms=sources, probe=str(probe)),
                wd=WD, logged_base_learning_rates=rates, decay_product=decay,
                measurement='Endpoint weights minus parent weights times the product of logged Muon decay factors',
                relative_vector_difference='L2 of the difference divided by L2 of the second named arm',
                coefficient_scope=dict(layers=[8, 9], fit_batches=[0, FIT_BATCHES], check_batches=[FIT_BATCHES, TOTAL_BATCHES],
                                       positions_per_batch_layer=BATCH * TARGETS, min_fit_selections=MIN_HITS,
                                       min_fit_eligible_experts=MIN_ELIGIBLE, min_fit_mean_gap=MIN_GAP,
                                       extremes='Floor of the eligible count divided by four at each end of fit tilt mean rank'),
                groups={key: ids.tolist() for key, ids in groups.items()}, coefficients=coefficients,
                displacement={name: summarize_movement(value, groups) for name, value in moments.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--steps', type=int, choices=(2, 300), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    report = analyze(args.base, args.steps)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
