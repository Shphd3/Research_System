"""Validate matched K1 endpoints and compute paired CE contrasts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ARMS = ('A0', 'A1', 'A2')
PAIRS = (('A1', 'A0'), ('A1', 'A2'), ('A2', 'A0'))
WINDOWS = (16, 32, 128, 512)
METRICS = ('all', 0, 1, 2, 3, 4)
HISTORICAL_CE = (3.6225584071209753, 7.7466092)
CONTROLLED = ('cfg', 'initial_sha256', 'data', 'lineage', 'validation_rows',
              'params_total', 'params_nonemb', 'torch', 'cuda', 'expert_dispatch')
RESAMPLES = 4000


def bootstrap(delta, counts, block, seed):
    targets = int(counts.sum())
    if targets == 0:
        return None
    delta = delta.reshape(-1, block).sum(1)
    counts = counts.reshape(-1, block).sum(1)
    rng = np.random.default_rng(seed + block)
    samples = []
    for first in range(0, RESAMPLES, 256):
        draws = rng.integers(len(delta), size=(min(256, RESAMPLES-first), len(delta)))
        denominator = counts[draws].sum(1)
        nonempty = denominator > 0
        samples.append(delta[draws].sum(1)[nonempty] / denominator[nonempty])
    lo, hi = np.quantile(np.concatenate(samples), [.025, .975])
    return dict(delta=float(delta.sum()/targets), lo=float(lo), hi=float(hi),
                targets=targets, block=block, blocks=len(delta))


def paired(panels, signs, metrics, batch, seed):
    # Panel loading verifies the target denominators by row against the same
    # frozen token and frequency arrays. This contrast always pairs rows.
    counts = panels[0]['counts']
    if len(counts) % batch:
        raise ValueError('Eval rows must form complete donor batches')
    result = dict(sequence_bootstrap={}, donor_batch_bootstrap={})
    for metric in metrics:
        if metric == 'all':
            delta = sum(sign * panel['sums'] for sign, panel in zip(signs, panels))
            denominator = counts
        else:
            delta = sum(sign * panel['bucket_sums'][:, metric]
                        for sign, panel in zip(signs, panels))
            denominator = panels[0]['bucket_counts'][:, metric]
        result['sequence_bootstrap'][str(metric)] = bootstrap(delta, denominator, 1, seed)
        result['donor_batch_bootstrap'][str(metric)] = bootstrap(delta, denominator, batch, seed)
    return result


def expected_counts(record):
    lineage = record['lineage']
    data = Path(record['data'])
    val_path = data/'val.npy'
    bucket_path = data/'bucket.npy'
    if not bucket_path.is_file():
        bucket_path = data/'tok_bucket.npy'
    for path in (val_path, bucket_path):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != lineage['payload_sha256'][path.name]:
            raise ValueError(f'Frozen validation or frequency asset changed: {path}')
    val = np.load(val_path, mmap_mode='r')
    bucket = np.load(bucket_path)
    if (val.shape != (record['validation_rows'], record['cfg']['seq'])
            or val.shape != (lineage['val_seqs'], lineage['seq'])
            or bucket.shape != (lineage['vocab'],)
            or not np.issubdtype(val.dtype, np.integer)
            or not np.issubdtype(bucket.dtype, np.integer)
            or val.min() < 0 or val.max() >= len(bucket)
            or bucket.min() < 0 or bucket.max() >= 5):
        raise ValueError('Frozen validation tokens or frequency buckets differ from the run config')
    by_row = bucket[val[:, 1:]]
    counts = np.stack([(by_row == index).sum(1) for index in range(5)], axis=1)
    if counts.sum(0).tolist() != lineage['val_targets_by_bucket']:
        raise ValueError('Validation target frequencies differ from the recorded lineage')
    return counts


def load_panel(path, expected, ce, buckets=None):
    with np.load(path, allow_pickle=False) as source:
        panel = {key: source[key] for key in ('sums', 'counts', 'bucket_sums', 'bucket_counts')}
    sums, counts = panel['sums'], panel['counts']
    bucket_sums, bucket_counts = panel['bucket_sums'], panel['bucket_counts']
    if (sums.shape != (len(expected),) or bucket_sums.shape != expected.shape
            or not np.array_equal(counts, expected.sum(1))
            or not np.array_equal(bucket_counts, expected)
            or not np.isfinite(bucket_sums).all() or (bucket_sums < 0).any()
            or not np.array_equal(sums, bucket_sums.sum(1))
            or np.any(bucket_sums[bucket_counts == 0] != 0)):
        raise ValueError(f'Invalid eval aggregates or target denominators in {path}')
    if not np.isclose(sums.sum()/counts.sum(), ce, rtol=0, atol=1e-10):
        raise ValueError(f'Aggregate CE differs from metrics in {path}')
    if buckets is not None:
        for total, count, value in zip(bucket_sums.sum(0), expected.sum(0), buckets):
            if (count and (value is None or not np.isclose(total/count, value, rtol=0, atol=1e-10))
                    or not count and value is not None):
                raise ValueError(f'Bucket CE differs from metrics in {path}')
    return panel


def audit_arm(path, seed, record, counts):
    config = record['cfg']
    steps = config['steps']
    arm = path.name
    last = record['last']
    runtime_config = json.loads((path/'run_config.json').read_text())
    if (record['arm'] != arm or runtime_config['arm'] != arm or config['seed'] != seed
            or steps < 1 or record['step'] != steps or last['step'] != steps
            or any(runtime_config[key] != record[key] for key in CONTROLLED)):
        raise ValueError(f'Run configuration and terminal state disagree for {arm}')

    curve_path = path/'curve.jsonl'
    curve = [json.loads(line) for line in curve_path.read_text().splitlines() if line.strip()]
    expected_steps = sorted({step for step in (500, 1000, 2000, steps) if step <= steps})
    if [row['step'] for row in curve] != expected_steps or curve[-1] != last:
        raise ValueError(f'Invalid or duplicate milestone records in {curve_path}')
    monitor = counts[:512]
    per_update = config['batch'] * config['accum'] * config['seq']
    valid_per_update = config['batch'] * config['accum'] * (config['seq'] - 1)
    monitor_by_step = {}
    for row in curve:
        step = row['step']
        checkpoint = path/f'step_{step:05d}.pt'
        if (row['valid_tokens'] != step * valid_per_update
                or row['input_tokens'] != step * per_update
                or Path(row['checkpoint']).name != checkpoint.name
                or not checkpoint.is_file() or checkpoint.stat().st_size == 0
                or row['counts'] != monitor.sum(0).tolist() or len(row['buckets']) != 5):
            raise ValueError(f'Token counts or checkpoint disagree at {arm} step {step}')
        monitor_by_step[step] = load_panel(path/f'eval_{step:05d}.npz', monitor,
                                           row['val_ce'], row['buckets'])

    if record['final_counts'] != counts.sum(0).tolist() or len(record['final_buckets']) != 5:
        raise ValueError(f'Full validation target counts disagree for {arm}')
    full = load_panel(path/'eval_full.npz', counts, record['final_val'], record['final_buckets'])
    windows = {}
    for window in WINDOWS:
        windows[window] = load_panel(path/f'ctx{window:03d}.npz', monitor,
                                    record['ctx_windows'][str(window)])
    gain = record['ctx_windows']['16'] - record['ctx_windows']['512']
    if not np.isclose(gain, record['ctx_gain'], rtol=0, atol=1e-10):
        raise ValueError(f'Short-to-long window gain disagrees for {arm}')
    return curve, full, windows, monitor_by_step


def observed_crossing(curve, thresholds):
    overall, tail = thresholds
    first = next((row for row in curve if row['val_ce'] <= overall
                  and row['buckets'][-1] is not None and row['buckets'][-1] <= tail), None)
    return dict(reached=first is not None,
                first_observed_step=first['step'] if first else None,
                first_observed_valid_tokens=first['valid_tokens'] if first else None,
                first_observed_input_tokens=first['input_tokens'] if first else None,
                last_observed_valid_tokens=curve[-1]['valid_tokens'])


def locked_target(run, seed, record, monitor):
    path = run/f'threshold_seed{seed}.json'
    if not path.exists():
        return None
    target = json.loads(path.read_text())
    source = Path(target['source_file'])
    if (target['target_seed'] != seed or target['reference_seed'] == seed
            or target['panel_first_rows'] != len(monitor)
            or target['panel_total_targets'] != monitor.sum()
            or target['panel_tail_targets'] != monitor[:, -1].sum()
            or target['val_sha256'] != record['lineage']['payload_sha256']['val.npy']
            or target['source_sha256'] != hashlib.sha256(source.read_bytes()).hexdigest()):
        raise ValueError(f'Locked independent target does not match {path}')
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    reference = next(row for row in rows if row['step'] == target['reference_step'])
    if target['overall_ce'] != reference['val_ce'] or target['tail_ce'] != reference['buckets'][-1]:
        raise ValueError(f'Locked target differs from the declared A0 reference {path}')
    return target


def training_times(path, record):
    """Audit the complete update trace and time steps outside the eval pauses."""
    config = record['cfg']
    steps = config['steps']
    rows = [json.loads(line) for line in (path/'train.jsonl').read_text().splitlines()
            if line.strip()]
    if [row['step'] for row in rows] != list(range(1, steps + 1)):
        raise ValueError(f'Incomplete or duplicate training steps in {path}')
    batch = config['batch'] * config['accum']
    seq = config['seq']
    fields = ('objective', 'ntp', 'aux', 'mtp2', 'mtp3', 'mtp4', 'grad_norm', 'seconds')
    for row in rows:
        step = row['step']
        if (row['valid_tokens'] != step * batch * (seq - 1)
                or row['input_tokens'] != step * batch * seq
                or not all(np.isfinite(row[key]) for key in fields)):
            raise ValueError(f'Invalid training trace in {path} at step {step}')
    elapsed = np.asarray([row['seconds'] for row in rows])
    durations = np.diff(elapsed)
    if (durations <= 0).any() or record['seconds'] < elapsed[-1]:
        raise ValueError(f'Invalid training timestamps in {path}')
    step_ids = np.arange(2, steps + 1)
    training = durations[(step_ids > config['warmup']) &
                         ~np.isin(step_ids, [501, 1001, 2001])]
    median = float(np.median(training)) if len(training) else None
    return dict(
        device=record['gpu'], first_update_seconds=float(elapsed[0]),
        last_update_seconds=float(elapsed[-1]), end_to_end_seconds=record['seconds'],
        timed_regular_steps=len(training), median_regular_step_seconds=median,
        valid_targets_per_second=(batch * (seq - 1)) / median if median else None,
        full_eval_seconds=record['full_eval_seconds'], ctx_eval_seconds=record['ctx_eval_seconds'],
    )


def compare(run, seed):
    root = run / f'seed{seed}'
    completed = {}
    for arm in ARMS:
        path = root/arm/'metrics.json'
        if path.is_file():
            record = json.loads(path.read_text())
            if 'final_val' in record:
                completed[arm] = record
    result = dict(
        seed=seed, completed=list(completed), pending=[arm for arm in ARMS if arm not in completed],
        bootstrap=dict(replicates=RESAMPLES, confidence=.95, conditioning='within training seed'),
        historical_reference=dict(thresholds=dict(overall_ce=HISTORICAL_CE[0], tail_ce=HISTORICAL_CE[1]),
                                  source='upstream K1 on different data', arms={}),
        data_efficiency=dict(status='not_estimated', token_ratio=None,
                             reason='No independent threshold fixed on the reconstructed data'),
        comparisons={}, within_arm_windows={}, runtime={},
    )
    if not completed:
        return result
    base = next(iter(completed.values()))
    for arm, record in completed.items():
        for key in CONTROLLED:
            if record[key] != base[key]:
                raise ValueError(f'{arm} differs in controlled field {key}')
    counts = expected_counts(base)
    monitor = counts[:512]
    target = locked_target(run, seed, base, monitor)
    if target is not None:
        result['data_efficiency'] = dict(status='fixed_milestones', locked_target=target,
                                         arms={}, observed_token_ratios={})
    batch = base['cfg']['batch']
    bootstrap_seed = 1211 + seed
    result['panel'] = dict(full_rows=len(counts), full_targets=int(counts.sum()),
                           full_bucket_targets=counts.sum(0).tolist(), monitor_rows=len(monitor),
                           monitor_targets=int(monitor.sum()),
                           monitor_bucket_targets=monitor.sum(0).tolist(), donor_block_rows=batch)
    result['end_state'] = dict(step=base['step'], valid_tokens=base['last']['valid_tokens'],
                               input_tokens=base['last']['input_tokens'],
                               initial_sha256=base['initial_sha256'])
    full, windows, monitored = {}, {}, {}
    for arm, record in completed.items():
        curve, full[arm], windows[arm], monitored[arm] = audit_arm(root/arm, seed, record, counts)
        result['runtime'][arm] = training_times(root/arm, record)
        result['historical_reference']['arms'][arm] = observed_crossing(curve, HISTORICAL_CE)
        if target is not None:
            if [row['step'] for row in curve] != target['milestones']:
                raise ValueError(f'Observed milestones differ from the locked target for {arm}')
            result['data_efficiency']['arms'][arm] = observed_crossing(
                curve, (target['overall_ce'], target['tail_ce']))
        result['within_arm_windows'][arm] = {
            f'ctx{window}-ctx512': paired(
                [windows[arm][window], windows[arm][512]], [1, -1], ('all',), batch, bootstrap_seed)
            for window in WINDOWS[:-1]
        }
    for left, right in PAIRS:
        if left not in completed or right not in completed:
            continue
        contrast = paired([full[left], full[right]], [1, -1], METRICS, batch, bootstrap_seed)
        contrast['context_windows'] = {
            str(window): paired([windows[left][window], windows[right][window]],
                                [1, -1], ('all',), batch, bootstrap_seed)
            for window in WINDOWS
        }
        contrast['ctx16-ctx512_gain_difference'] = paired(
            [windows[left][16], windows[left][512], windows[right][16], windows[right][512]],
            [1, -1, -1, 1], ('all',), batch, bootstrap_seed)
        contrast['monitoring_milestones'] = {
            str(step): paired([monitored[left][step], monitored[right][step]],
                              [1, -1], ('all', 4), batch, bootstrap_seed)
            for step in monitored[left]
        }
        result['comparisons'][f'{left}-{right}'] = contrast
        if target is not None:
            reached = result['data_efficiency']['arms']
            left_tokens = reached[left]['first_observed_valid_tokens']
            right_tokens = reached[right]['first_observed_valid_tokens']
            result['data_efficiency']['observed_token_ratios'][f'{right}/{left}'] = (
                right_tokens/left_tokens if left_tokens is not None and right_tokens is not None else None)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    value = compare(args.run, args.seed)
    destination = args.run/f'paired_seed{args.seed}.json'
    temporary = destination.with_suffix('.json.tmp')
    content = json.dumps(value, indent=2, allow_nan=False)
    temporary.write_text(content+'\n')
    temporary.replace(destination)
    print(content)
