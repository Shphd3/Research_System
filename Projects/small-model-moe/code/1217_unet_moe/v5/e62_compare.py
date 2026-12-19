"""Audit sealed, same-start E62 segments and compare their held-out losses."""
import argparse
from copy import deepcopy
import csv
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np


BUCKETS = ('all', 'common', 'middle', 'tail', 'tail_first', 'tail_seen')
QUALITY = ('all', 'common', 'middle', 'tail_first', 'tail_seen')
ORDER = ('standard', 'rec_match_half', 'soft_detach')
SEED, DRAWS = 121962, 2048


def json_digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check_start(reference, actual, tag):
    assert actual.shape == reference.shape, tag
    error = float(np.max(np.abs(actual.astype(np.float64) - reference)))
    assert error == 0., (tag, 'step-zero max absolute position NLL error', error)


def check_schedule(first, stop, steps):
    assert len(steps) >= 4 and steps[0] == first and steps[-1] == stop
    assert all(a < b for a, b in zip(steps, steps[1:])), steps


def update_coordinates(rows, history, first, start_tokens, stop, full_batch, last_step):
    assert first < stop <= last_step and len(rows) == stop - first
    assert history[first - 1][2] == start_tokens
    tokens, elapsed = start_tokens, 0.
    costs = {first: (tokens, elapsed)}
    for step, row in enumerate(rows, first + 1):
        assert row['optimizer_step'] == step, (step, row['optimizer_step'])
        mask, n, cumulative, lr, reference_loss, ids_hash = history[step - 1]
        assert row['global_sample_mask_sha256'] == mask and row['global_sample_id_sha256'] == ids_hash, step
        assert json_digest(row['global_sample_ids']) == ids_hash, step
        assert row['effective_tokens_per_update'] == row['global_eligible_tokens'] == n, step
        assert 0 < n <= full_batch and (step == last_step or n == full_batch), step
        assert row['tokens_seen'] == cumulative == tokens + n, step
        assert math.isclose(row['learning_rate'], lr, rel_tol=0., abs_tol=1e-12), step
        if step < last_step:
            assert math.isclose(row['learning_rate_next'], history[step][3], rel_tol=0., abs_tol=1e-12), step
        assert row['original_a0'] == reference_loss
        seconds = row['step_seconds']
        assert math.isfinite(seconds) and seconds > 0., step
        assert math.isfinite(row['lm_loss']) and row['lm_loss'] == row['total_loss'], step
        assert row['auxiliary_loss'] == 'NOT_APPLICABLE'
        tokens, elapsed = cumulative, elapsed + seconds
        costs[step] = tokens, elapsed
    return costs


def check_training(rows, contract, layers, experts, top_k):
    gate_lr = contract['optimizer']['gate_learning_rate']
    gated = contract['rule'] != 'standard'
    assert (gate_lr is not None) == gated
    assert rows[0]['zero_gate_start'] is gated
    for row in rows:
        assert row['gate_learning_rate'] == gate_lr and len(row['layers']) == layers
        for key in ('query', 'key', 'value', 'router', 'gate'):
            norms = row[f'{key}_gradient_norms']
            assert len(norms) == (0 if key == 'gate' and not gated else layers)
            assert all(math.isfinite(norm) and norm > 0. for norm in norms)
        for key in ('gradient_norm', 'learning_rate_next', 'valid_tokens_per_second',
                    'peak_allocated_gib', 'peak_reserved_gib'):
            assert math.isfinite(row[key]) and row[key] >= 0., key
        for key in ('gate_gradient_norm', 'gate_parameter_max_change'):
            value = row[key]
            assert (math.isfinite(value) and value > 0.) if gated else value is None, key
        n = row['effective_tokens_per_update']
        for layer in row['layers']:
            assert layer['valid_tokens'] == n and layer['assignments'] == top_k * n
            assert layer['bias_updates'] == row['optimizer_step'] and layer['dropped_assignments'] == 0
            assert len(layer['expert_counts']) == experts and sum(layer['expert_counts']) == top_k * n
            for field, value in layer.items():
                assert np.isfinite(value).all(), field


def contract_diff(base, actual):
    left, right = deepcopy(base), deepcopy(actual)
    source_left, source_right = left.pop('code'), right.pop('code')
    for contract in (left, right):
        contract.pop('rule')
        for key in ('gate_learning_rate', 'gate_clip', 'gate_weight_decay'):
            contract['optimizer'].pop(key)
    assert left == right, 'Different scientific contracts'
    return {name: dict(reference=source_left.get(name), actual=source_right.get(name))
            for name in sorted(source_left.keys() | source_right.keys())
            if source_left.get(name) != source_right.get(name)}


def sequence_sums(loss, masks):
    return np.stack([np.where(masks[bucket], loss, 0.).sum(axis=1, dtype=np.float64)
                     for bucket in BUCKETS], axis=-1)


def load_arm(u, root, panel_masks, history, reference, source, kernel, runner):
    path = root / 'manifest.json'
    manifest_sha = u.sha(path)
    manifest = u.read(path)
    files = manifest['files']
    u.check_files(root, files)
    assert manifest['kind'] == 'v5_e62_run'
    assert manifest['final_sha256'] == files['final.pt'] == (root / 'final.pt.sha256').read_text().strip()
    complete = u.read(root / 'complete.json')
    config = u.read(root / 'config.json')
    receipt = u.read(root / 'contract.json')
    contract = receipt['contract']
    contract_sha = receipt['sha256']
    assert complete == {key: value for key, value in manifest.items() if key != 'files'}
    assert contract_sha == json_digest(contract) == complete['contract_sha256'] == config['contract_sha256']
    assert complete['tensorboard_verified'] is True and complete['resume'] is config['resume'] is None
    assert config['tag'] == root.name
    first, start_tokens = kernel.START_STEP, kernel.START_TOKENS
    assert (contract['start_step'], contract['start_tokens']) == (first, start_tokens)
    assert (config['start_step'], config['start_tokens']) == (first, start_tokens)
    assert (complete['start_step'], complete['start_tokens']) == (first, start_tokens)
    assert contract['original_contract'] == reference['contract_sha256']
    assert contract['inputs']['a0_manifest_sha256'] == source['manifest_sha256']
    assert contract['inputs']['files'] == source['files']
    assert contract['inputs']['milestone_state_sha256'] == runner.MILESTONE_SHA
    assert contract['batch']['full_valid_targets'] == kernel.GLOBAL_BATCH
    for filename, digest in contract['code'].items():
        assert files[f'src/{filename}'] == digest
    stop, steps = config['stop_step'], config['evaluate_steps']
    assert stop == complete['step'] and steps == complete['evaluated_steps']
    check_schedule(first, stop, steps)
    with (root / 'metrics.jsonl').open() as handle:
        rows = [json.loads(line) for line in handle]
    costs = update_coordinates(rows, history, first, start_tokens, stop, kernel.GLOBAL_BATCH, kernel.LAST_STEP)
    assert costs[stop][0] == complete['tokens']
    model = reference['config']['model']
    check_training(rows, contract, model['num_hidden_layers'], model['num_experts'], model['num_experts_per_tok'])
    ids = np.asarray(contract['evaluation']['seq_ids'])
    np.testing.assert_array_equal(ids, runner.evaluation_ids(len(ids)))
    masks = {bucket: panel_masks[bucket][ids] for bucket in BUCKETS}
    counts = np.stack([masks[bucket].sum(axis=1) for bucket in BUCKETS], axis=-1)
    denominators = {bucket: int(n) for bucket, n in zip(BUCKETS, counts.sum(axis=0), strict=True)}
    assert denominators == contract['evaluation']['denominators']
    assert denominators['all'] == len(ids) * kernel.SPAN == contract['evaluation']['full_targets']
    stems = {f'heldout_{step:09d}' for step in steps}
    for suffix in ('npz', 'json'):
        assert {name for name in files if name.startswith('heldout_') and name.endswith(f'.{suffix}')} == {
            f'{stem}.{suffix}' for stem in stems}
    sums = []
    for step in steps:
        stem = f'heldout_{step:09d}'
        name = stem + '.npz'
        with np.load(root / name, allow_pickle=False) as payload:
            assert (payload['step'].item(), payload['tokens'].item()) == (step, costs[step][0])
            np.testing.assert_array_equal(payload['seq_ids'], ids)
            loss = payload['loss']
        assert loss.dtype == np.float32 and loss.shape == (len(ids), kernel.SPAN)
        measured = runner.panel_metrics(loss, masks)
        saved = u.read(root / (stem + '.json'))
        assert (saved['step'], saved['tokens']) == (step, costs[step][0])
        assert saved['sha'] == files[name] and saved['source'] == source['files']['eval.npy']
        assert saved['metrics'] == measured and saved['bias_unchanged'] is True
        assert math.isfinite(saved['seconds']) and saved['seconds'] > 0.
        if step == first:
            initial = loss
        sums.append(sequence_sums(loss, masks))
    assert u.sha(path) == manifest_sha
    return dict(tag=root.name, contract=contract, steps=steps, costs=costs, counts=counts,
                sums=np.stack(sums), initial=initial, updates=rows,
                metadata=dict(manifest=str(path), manifest_sha256=manifest_sha, files=files, config=config,
                              completion=complete, contract=receipt, launch=u.read(root / 'launch.json'),
                              device=u.read(root / 'device.json')))


def check_arms(arms):
    base = arms[0]
    rules = [arm['contract']['rule'] for arm in arms]
    original = [rule for rule in rules if rule in ORDER]
    assert rules[0] == 'standard' and rules[:len(original)] == original
    assert original == [rule for rule in ORDER if rule in original]
    differences = {}
    for arm in arms[1:]:
        tag = arm['tag']
        diff = contract_diff(base['contract'], arm['contract'])
        if arm['contract']['rule'] in ORDER:
            assert not diff, (tag, diff)
        differences[tag] = diff
        assert arm['steps'] == base['steps'], tag
        np.testing.assert_array_equal(arm['counts'], base['counts'], err_msg=tag)
        check_start(base['initial'], arm['initial'], tag)
        assert arm['updates'][0]['lm_loss'] == base['updates'][0]['lm_loss'], (tag, 'first-update pre-step CE')
        for left, right in zip(base['updates'], arm['updates'], strict=True):
            for key in ('optimizer_step', 'tokens_seen', 'effective_tokens_per_update', 'global_sample_ids',
                        'global_sample_id_sha256', 'global_sample_mask_sha256', 'learning_rate', 'learning_rate_next'):
                assert left[key] == right[key], (tag, right['optimizer_step'], key)
    return differences


def ratio(total, n):
    return float(total / n) if n else None


def curve_rows(arm):
    steps, costs = arm['steps'], arm['costs']
    start = steps[0]
    start_tokens, _ = costs[start]
    warm_tokens, warm_seconds = costs[start + 1]
    previous_tokens, previous_seconds = costs[start]
    counts = arm['counts'].sum(axis=0)
    for step, totals in zip(steps, arm['sums'].sum(axis=1), strict=True):
        tokens, seconds = costs[step]
        steady = (tokens - warm_tokens) / (seconds - warm_seconds) if step > start + 1 else None
        for bucket, n, total in zip(BUCKETS, counts, totals, strict=True):
            yield dict(run=arm['tag'], rule=arm['contract']['rule'], step=step, step_delta=step - start,
                       bucket=bucket, n=int(n), nll_sum=float(total), nll=ratio(total, n), tokens_seen=tokens,
                       tokens_since_start=tokens - start_tokens, tokens_since_previous_eval=tokens - previous_tokens,
                       update_seconds=seconds, update_seconds_since_previous_eval=seconds - previous_seconds,
                       steady_valid_targets_per_second=steady)
        previous_tokens, previous_seconds = tokens, seconds


def bootstrap_weights(n, draws=DRAWS):
    rng = np.random.default_rng(SEED)
    return np.stack([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(draws)]).astype(np.float64)


def paired_statistics(actual, reference, counts, weights):
    """Axes are time, sequence and bucket. Each draw uses one common sequence multiplicity vector."""
    denominators = weights @ counts
    total_counts = counts.sum(axis=0)
    draws = []
    for values in (actual, reference, actual - reference):
        time, sequences, buckets = values.shape
        flat = values.transpose(1, 0, 2).reshape(sequences, -1)
        numerator = (weights @ flat).reshape(len(weights), time, buckets)
        draw = np.full_like(numerator, np.nan)
        np.divide(numerator, denominators[:, None, :], out=draw, where=denominators[:, None, :] > 0)
        draws.append((values.sum(axis=1), draw))
    for i in range(len(actual)):
        for j, bucket in enumerate(BUCKETS):
            n = int(total_counts[j])
            valid = denominators[:, j] > 0
            row = dict(bucket=bucket, n=n, n_sequences=len(counts), draws=len(weights),
                       valid_draws=int(valid.sum()), zero_denominator_draws=int((~valid).sum()))
            for name, (totals, draw) in zip(('run_nll', 'reference_nll', 'delta_nats'), draws, strict=True):
                lo, hi = np.percentile(draw[valid, i, j], [2.5, 97.5]).tolist() if valid.any() else (None, None)
                row.update({name: ratio(totals[i, j], n), f'{name}_lower_95': lo, f'{name}_upper_95': hi})
            yield i, row


def paired_rows(base, arm, weights):
    def effects(sums):
        return np.concatenate((sums, sums[-3:].mean(axis=0, keepdims=True)))

    steps = arm['steps']
    for i, record in paired_statistics(effects(arm['sums']), effects(base['sums']), arm['counts'], weights):
        averaged = i == len(steps)
        yield dict(run=arm['tag'], reference=base['tag'], effect='last_three_mean' if averaged else 'checkpoint',
                   step=None if averaged else steps[i], effect_steps=' '.join(map(str, steps[-3:])) if averaged else steps[i],
                   **record)


def sustained_matches(steps, losses, target):
    """Find the first two points of the passing suffix among positive checkpoints."""
    failures = np.flatnonzero(~np.all(losses <= target, axis=1))
    streak = steps[int(failures[-1]) + 1:] if len(failures) else steps
    first_two = list(streak[:2])
    return tuple(first_two + [None] * (2 - len(first_two)))


def quality_rows(base, arm):
    steps = base['steps'][1:]
    columns = [BUCKETS.index(bucket) for bucket in QUALITY]
    n = base['counts'].sum(axis=0)[columns]
    levels = []
    for run in (base, arm):
        sums = run['sums'][1:].sum(axis=1)[:, columns]
        levels.append(np.divide(sums, n, out=np.full_like(sums, np.nan), where=n > 0))
    starting_tokens = base['costs'][base['steps'][0]][0]
    for step, target in zip(steps, levels[0], strict=True):
        base_tokens, base_seconds = base['costs'][step]
        base_tokens -= starting_tokens
        row = dict(run=arm['tag'], reference=base['tag'], reference_step=step,
                   reference_targets=base_tokens, reference_update_seconds=base_seconds)
        row.update({f'reference_{bucket}_nll': float(value) if np.isfinite(value) else None
                    for bucket, value in zip(QUALITY, target, strict=True)})
        for name, match in zip(('first', 'confirm'), sustained_matches(steps, levels[1], target), strict=True):
            tokens, seconds = (None, None) if match is None else arm['costs'][match]
            targets = tokens - starting_tokens if match is not None else None
            row.update({f'{name}_step': match, f'{name}_targets': targets, f'{name}_update_seconds': seconds,
                        f'{name}_targets_savings_fraction': 1. - targets / base_tokens if match is not None else None,
                        f'{name}_seconds_savings_fraction': 1. - seconds / base_seconds if match is not None else None})
        yield row


def static_budget(reference, arms, sequence_length, model_module):
    import torch

    result = {}
    for arm in arms:
        rule = arm['contract']['rule']
        with torch.device('meta'):
            model = model_module.RecallMoE(reference['config']['model'])
            model.enable_recall(rule)
        parameters = model_module.parameter_budget(model)
        assert parameters['base'] == reference['parameters']['total']
        result[arm['tag']] = dict(rule=rule, parameters=parameters,
                                  forward_matrix_macs=model_module.matrix_mac_budget(model, sequence_length))
    return result


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def run(tag, tags):
    import universal as u
    import a0_eval
    import e62_core as kernel
    import e62_model
    import e62_run as runner

    assert len(tags) >= 2 and len(set((tag, *tags))) == len(tags) + 1
    assert all(name.isidentifier() for name in (tag, *tags))
    analysis = u.ROOT / 'analysis'
    out = analysis / tag
    out.mkdir(exist_ok=False)
    base = u.ROOT / 'inputs' / 'a0'
    path = base / 'manifest.json'
    manifest_sha = u.sha(path)
    files = u.read(path)['files']
    u.check_files(base, {name: files[name] for name in ('reference.json', 'batches.json', 'eval.npy', 'words.npy')})
    assert a0_eval.BASE == base
    masks = a0_eval.panels()
    reference, history = (u.read(base / name) for name in ('reference.json', 'batches.json'))
    source = dict(manifest=str(path), manifest_sha256=manifest_sha, files=files)
    arms = [load_arm(u, analysis / name, masks, history, reference, source, kernel, runner) for name in tags]
    differences = check_arms(arms)
    weights = bootstrap_weights(len(arms[0]['counts']))
    pairs = list(combinations(arms, 2))
    write_csv(out / 'curve.csv', (row for arm in arms for row in curve_rows(arm)))
    write_csv(out / 'paired.csv', (row for left, right in pairs for row in paired_rows(left, right, weights)))
    write_csv(out / 'quality.csv', (row for left, right in pairs for row in quality_rows(left, right)))
    u.save(out / 'budget.json', dict(kind='static_estimate', sequence_length=kernel.SPAN,
                                     arms=static_budget(reference, arms, kernel.SPAN, e62_model)))
    src = out / 'src'
    src.mkdir()
    script = Path(__file__).resolve()
    code = {}
    for filename in (script, script.with_name('test_e62_compare.py'),
                     *(Path(m.__file__).resolve() for m in (kernel, runner, e62_model, a0_eval, u))):
        dest = src / filename.name
        shutil.copyfile(filename, dest)
        digest = u.sha(filename)
        assert u.sha(dest) == digest
        code[str(dest.relative_to(out))] = digest
    assert u.sha(path) == manifest_sha
    for arm in arms:
        meta = arm['metadata']
        assert u.sha(Path(meta['manifest'])) == meta['manifest_sha256']
    contract = arms[0]['contract']
    settings = dict(command=[sys.executable, *sys.argv], python=sys.version, numpy=np.__version__, device='cpu',
                    source=source, arms={arm['tag']: arm['metadata'] for arm in arms}, code=code,
                    code_differences_from_first=differences, steps=arms[0]['steps'], order=tags,
                    evaluation=contract['evaluation'], full_update_targets=contract['batch']['full_valid_targets'],
                    seed=SEED, draws=DRAWS, interval=.95,
                    pairing='Later arm minus earlier arm. Draw ordered sequences with replacement and use the same draws '
                            'for every arm and time point. Sum position losses inside sequences and divide by the '
                            'resampled position count. Average the last three checkpoints inside each sequence first.',
                    quality='Compare five absolute bucket means against each positive reference checkpoint. Find the '
                            'first two positive observations of the passing suffix through the final checkpoint. '
                            'Use exact comparisons, with missing bucket means ineligible. Savings are one minus '
                            'candidate cost divided by the reference cost at the specified checkpoint.',
                    costs='Sum measured step_seconds. Steady throughput excludes the first update. Parameter counts '
                          'and forward matrix MACs are static estimates.')
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_e62_compare', settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('arms', nargs='+')
    args = parser.parse_args(argv)
    return run(args.out, args.arms)


if __name__ == '__main__':
    main()
