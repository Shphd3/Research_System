"""Run paired CPU V5 arms from one shared warmup per world and width."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import qk_core as core
import qk_data as data

PANELS = ('old_seen', 'old_held', 'tail_seen', 'tail_held')
JOINT = data.WARM + data.MIX
BOUNDARIES = (data.WARM, JOINT, data.STEPS)
OLD_STEPS = (data.WARM, *(data.WARM + k for k in (1, 2, 4, 8)),
             *range(data.WARM + 12, JOINT + 1, 12),
             *(JOINT + k for k in (1, 4, 12, 32, 64, data.REVIEW)))
EVENT_STEPS = frozenset((1, *BOUNDARIES, *range(12, data.STEPS + 1, 12)))
REVIEW_FREEZE = {'normal': (), 'freeze_q': ('q',), 'freeze_v': ('v',),
                 'freeze_c': ('a',), 'freeze_all': ('q', 'v', 'a')}
METRIC_FIELDS = ('step', 'tokens', 'panel', 'e', 'n', 'accuracy', 'attn_acc', 'attn_mass', 'nll', 'risk')
ARM_FIELDS = {'label', 'mode', 'd', 'c', 'q', 'v', 'a', 'ramp', 'review'}
GAIN_MODES = ('gain_oracle', 'gain')
PREFIX_MODES = ('learned', 'gain')
SPEC_MODES = ('learned', *GAIN_MODES)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def backend_for(mode):
    if mode in GAIN_MODES:
        import qk_gain
        return qk_gain
    if mode == 'learned':
        import qk_latent
        return qk_latent
    return core


def validate_config(config):
    assert config.keys() == {'data', 'worlds', 'seed_offset', 'warm', 'arms'}
    assert config['data'].isidentifier()
    worlds, arms = config['worlds'], config['arms']
    assert worlds and len(set(worlds)) == len(worlds)
    assert config['warm'].keys() == {'q', 'v'}
    assert all(isinstance(config['warm'][key], (int, float)) for key in ('q', 'v'))
    labels = []
    for arm in arms:
        uses_spec = arm['mode'] in SPEC_MODES
        fields = ARM_FIELDS | {'spec'} if uses_spec else ARM_FIELDS
        if 'prior' in arm:
            import qk_prior
            assert arm['mode'] in qk_prior.MODES
            qk_prior.validate_spec(arm['prior'])
            fields = fields | {'prior'}
        assert arm.keys() == fields
        assert arm['label'].isidentifier() and (uses_spec or arm['mode'] in core.QK_GROUPS)
        if uses_spec:
            backend_for(arm['mode']).validate_spec(arm['spec'])
        assert arm['review'] in REVIEW_FREEZE
        q = arm['q']
        assert isinstance(q, (int, float)) or (
            arm['mode'] != 'shared' and isinstance(q, list) and len(q) == 4
            and all(isinstance(rate, (int, float)) for rate in q))
        labels.append(arm['label'])
    assert labels and len(set(labels)) == len(labels)


def learning_rates(step_number, warm, arm):
    """Return core.step keyword arguments for a one-based completed step."""
    if step_number <= data.WARM:
        return dict(lr_q=warm['q'], lr_c=0., lr_v=warm['v'])
    q, a, v = arm['q'], arm['a'], arm['v']
    if step_number <= min(data.WARM + 96, JOINT):
        factor = arm['ramp']
        q = tuple(value * factor for value in q) if isinstance(q, list) else q * factor
    elif step_number > JOINT:
        frozen = REVIEW_FREEZE[arm['review']]
        q = 0. if 'q' in frozen else q
        a = 0. if 'a' in frozen else a
        v = 0. if 'v' in frozen else v
    return dict(lr_q=q, lr_c=a, lr_v=v)


def weights_hash(model, *, canonical=False):
    """Hash named weights in order. Canonical hashes use four logical QK slots."""
    digest = hashlib.sha256()
    weights = model.state_dict().items() if model.mode in GAIN_MODES else model.named_parameters()
    for name, parameter in sorted(weights):
        weight = parameter.detach().cpu()
        if canonical and name in ('Q', 'K') and weight.shape[0] == 1:
            weight = weight.expand(4, -1, -1)
        array = weight.contiguous().numpy()
        digest.update(json.dumps((name, array.shape, array.dtype.str)).encode() + b'\n')
        digest.update(array.tobytes())
    return digest.hexdigest()


def update_batch(model, state, x, y, e, shuffled, rates, *, step_fn=None):
    """Pass only observed targets and the arm's permitted group to the update."""
    mode = model.mode
    if step_fn is None:
        step_fn = backend_for(mode).step
    group = e if mode in ('tied', 'oracle', 'gain_oracle') else shuffled if mode == 'permuted' else None
    before = perf_counter()
    report = step_fn(model, state, x, y, group, **rates)
    return report, perf_counter() - before


def record_update(report, elapsed, rates, *, parameters=core.PARAMETERS):
    groups = report['loads'].numel()
    assert int(report['loads'].sum()) == data.BATCH
    lr_q = np.zeros(4, dtype=np.float64)
    lr_q[:groups] = rates['lr_q']
    loads = np.zeros(4, dtype=np.int64)
    loads[:groups] = report['loads'].numpy()
    qk_steps = np.zeros(4, dtype=np.int64)
    qk_steps[:groups] = report['qk_steps'].numpy()
    norms = {}
    for key in ('grad_norm', 'delta_norm'):
        values = np.zeros((len(parameters), 4), dtype=np.float64)
        for i, name in enumerate(parameters):
            tensor = report[key][name].reshape(-1)
            values[i, :tensor.numel()] = tensor.numpy()
        norms[key] = values
    row = dict(loss=float(report['loss']), step_seconds=elapsed, qk_groups=groups,
               lr_q=lr_q, lr_c=rates['lr_c'], lr_v=rates['lr_v'], loads=loads, qk_steps=qk_steps,
               condition_steps=int(report['condition_steps'].item()), value_steps=int(report['value_steps'].item()), **norms)
    assert all(np.isfinite(value).all() for value in row.values())
    return row


@torch.no_grad()
def score_group(model, x, clean, position, e, shuffled, *, evaluate_fn=None):
    """Read visible inputs first, then score colors, record hits and expected CE."""
    if evaluate_fn is None:
        evaluate_fn = backend_for(model.mode).evaluate
    group = e if model.mode in ('oracle', 'gain_oracle') else shuffled if model.mode == 'permuted' else None
    logits, attention = evaluate_fn(model, x, group)
    scores, weights = logits.double().numpy(), attention.double().numpy()
    assert np.isfinite(scores).all() and np.isfinite(weights).all()
    pred = scores.argmax(1).astype(np.uint8)
    attn_pred = weights.argmax(1).astype(np.uint8)
    nll = data.expected_nll(scores, clean)
    mass = weights[np.arange(len(position)), position]
    if model.mode == 'learned' and model.spec['read'] == 'mix':
        tolerance = 8 * torch.finfo(attention.dtype).eps
        assert ((-tolerance <= weights) & (weights <= 1. + tolerance)).all()
        np.testing.assert_allclose(weights.sum(1), 1., atol=tolerance, rtol=0)
        mass = np.clip(mass, 0., 1.)
    hit = (attn_pred == position).astype(np.uint8)
    p_gold = 1. - data.NOISE + data.NOISE / data.COLORS
    p_other = data.NOISE / data.COLORS
    entropy = -p_gold * math.log(p_gold) - (data.COLORS - 1) * p_other * math.log(p_other)
    metrics = dict(n=len(clean), accuracy=float((pred == clean).mean()), attn_acc=float(hit.mean()),
                   attn_mass=float(mass.mean()), nll=float(nll.mean()), risk=float(nll.mean() - entropy))
    return metrics, dict(pred=pred, attn_pred=attn_pred, attn_hit=hit, nll=nll, attn_mass=mass)


def score_panel(model, panel, *, evaluate_fn=None):
    metrics, records = [], []
    for e in range(4):
        row, scored = score_group(model, panel['x'][e], panel['y'][e], panel['pos'][e],
                                  panel['e'][e], panel['perm'][e], evaluate_fn=evaluate_fn)
        metrics.append(dict(e=e, **row))
        records.append(scored)
    return metrics, {key: np.stack([row[key] for row in records]) for key in records[0]}


def read_world(path, expected_sha, u):
    assert u.sha(path) == expected_sha
    with np.load(path, allow_pickle=False) as archive:
        training = tuple(archive['train_' + key] for key in ('x', 'y', 'e', 'perm'))
        train_idx = archive['train_idx']
        assert training[0].shape == (data.STEPS, data.BATCH, 45)
        assert all(x.shape == (data.STEPS, data.BATCH) for x in (*training[1:], train_idx))
        assert (training[2][:data.WARM] == 0).all() and (training[3][:data.WARM] == 0).all()
        stream = u.digest(*training, train_idx)
        train = tuple(torch.from_numpy(array).long() for array in training)
        panels = {}
        for name in PANELS:
            panel = {key: archive[name + '_' + key] for key in ('x', 'y', 'pos', 'e', 'perm')}
            assert panel['x'].shape == (4, data.EVAL_ROWS, 45)
            assert all(panel[key].shape == (4, data.EVAL_ROWS) for key in ('y', 'pos', 'e', 'perm'))
            assert (panel['e'] == np.arange(4)[:, None]).all()
            for key in ('x', 'e', 'perm'):
                panel[key] = torch.from_numpy(panel[key]).long()
            panels[name] = panel
    return train, panels, stream


@torch.no_grad()
def start_arm(warmed, cfg, *, prior_tables=None):
    """Fork from common warm weights and install the optional A/B initial state."""
    model, state = _start_arm(warmed, cfg)
    if 'prior' in cfg['arm']:
        import qk_prior
        A, B = prior_tables
        model.A.copy_(A)
        model.B.copy_(B)
        assert qk_prior.condition_hash(model.A, model.B) == cfg['condition_init_sha256']
    return model, state


def _start_arm(warmed, cfg):
    """Construct the original branch with fresh main-task Adam state."""
    arm = cfg['arm']
    if arm['mode'] in GAIN_MODES:
        gain = backend_for(arm['mode'])
        model = gain.Gain(warmed, arm['spec'], seed=cfg['seed'] + 700000, mode=arm['mode'])
        model.verify_base(warmed)
        torch.testing.assert_close(model.Q[0], torch.ones_like(model.Q[0]), atol=0, rtol=0)
        torch.testing.assert_close(model.K, torch.ones_like(model.K), atol=0, rtol=0)
        torch.testing.assert_close(model.V, warmed.V, atol=0, rtol=0)
        return model, gain.AdamState(model)
    if arm['mode'] != 'learned':
        return core.fork(warmed, arm['mode'])
    latent = backend_for('learned')
    model = latent.Latent(warmed, arm['spec'], seed=cfg['seed'] + 700000)
    torch.testing.assert_close(model.Q[:1], warmed.Q, atol=0, rtol=0)
    torch.testing.assert_close(model.K, warmed.K.expand_as(model.K), atol=0, rtol=0)
    for name in ('V', 'A', 'B'):
        torch.testing.assert_close(getattr(model, name), getattr(warmed, name), atol=0, rtol=0)
    return model, latent.AdamState(model)


@torch.no_grad()
def gate_grid(model):
    """Read only the gate for every visible pair, with the second token varying fastest."""
    count = data.PAIR_WORDS
    context = (model.A[:, None] * model.B[None]).flatten(0, 1)
    scores = model.gate(context)
    probabilities = scores.exp() if model.spec['split'] else scores.softmax(-1)
    probabilities = probabilities.reshape(count, count, 4)
    assert torch.isfinite(probabilities).all()
    torch.testing.assert_close(probabilities.sum(-1), torch.ones_like(probabilities[..., 0]))
    return probabilities.numpy()


def checkpoint(path, model, state, number, cfg, save_state):
    save_state(path, dict(model=model.state_dict(), optimizer=state.state_dict(), step=number,
                          data_cursor=number, tokens=number * data.BATCH, config=cfg,
                          weights_sha256=weights_hash(model), canonical_sha256=weights_hash(model, canonical=True)))


def verify_checkpoint(path, model, state, number, cfg, panels, snapshots, *, warmed=None, evaluate_fn=None,
                      prior_tables=None):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    arm = cfg['arm']
    if arm['mode'] in SPEC_MODES or 'prior' in arm:
        assert weights_hash(warmed, canonical=True) == cfg['warm_sha256']
        restored, restored_state = start_arm(warmed, cfg, prior_tables=prior_tables)
        assert weights_hash(restored) == cfg['fork_weight_sha256']
    else:
        restored = core.Head(arm['d'], arm['c'], mode=arm['mode'], dtype=torch.float32, device='cpu')
        restored_state = core.AdamState(restored)
    restored.load_state_dict(saved['model'], strict=True)
    restored_state.load_state_dict(saved['optimizer'], strict=True)
    assert saved['config'] == cfg and saved['step'] == saved['data_cursor'] == number
    assert saved['tokens'] == number * data.BATCH
    assert weights_hash(restored) == saved['weights_sha256'] == weights_hash(model)
    assert weights_hash(restored, canonical=True) == saved['canonical_sha256']
    torch.testing.assert_close(restored_state.state_dict(), state.state_dict(), rtol=0, atol=0)
    if arm['mode'] in GAIN_MODES:
        restored.verify_base(warmed)
    if arm['mode'] in PREFIX_MODES:
        np.testing.assert_array_equal(gate_grid(restored), gate_grid(model))
    for name in PANELS:
        _, scored = score_panel(restored, panels[name], evaluate_fn=evaluate_fn)
        for key, values in scored.items():
            np.testing.assert_array_equal(values, snapshots[name][-1][1][key])
    return saved['weights_sha256'], saved['canonical_sha256']


def write_snapshots(path, panels, snapshots):
    arrays = dict(panels=np.asarray(PANELS), functions=np.arange(4, dtype=np.uint8))
    for panel in PANELS:
        points = snapshots[panel]
        arrays[panel + '_steps'] = np.asarray([step for step, _ in points], dtype=np.int64)
        for key in points[0][1]:
            arrays[panel + '_' + key] = np.stack([entry[key] for _, entry in points])
        for key in ('y', 'pos'):
            arrays[panel + '_' + key] = panels[panel][key]
    np.savez_compressed(path, **arrays)


def write_events(dest, updates, telemetry):
    events = telemetry.Events(dest)
    try:
        for number in sorted(EVENT_STEPS):
            row = updates[number - 1]
            tokens = number * data.BATCH
            events.log(number, tokens, data.BATCH, row['loss'], float(row['lr_q'][0]))
            rates = dict(lr_c=row['lr_c'], lr_v=row['lr_v'],
                         **{f'lr_q{i}': value for i, value in enumerate(row['lr_q'][:row['qk_groups']])})
            for axis, tick in (('updates', number), ('tokens', tokens)):
                events.tb.add_scalar(axis + '/objective_ce', row['loss'], tick)
                for key, value in rates.items():
                    events.tb.add_scalar(axis + '/' + key, value, tick)
    finally:
        events.close()
    checked = telemetry.check_events(dest, data.STEPS, data.STEPS * data.BATCH)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    logged = EventAccumulator(str(dest / 'tensorboard'), size_guidance={'scalars': 0}).Reload()
    marks = sorted(EVENT_STEPS)
    for axis, scale in (('updates', 1), ('tokens', data.BATCH)):
        columns = {'objective_ce': [(k, updates[k - 1]['loss']) for k in marks]}
        for key in ('lr_c', 'lr_v'):
            columns[key] = [(k, updates[k - 1][key]) for k in marks]
        for i in range(max(row['qk_groups'] for row in updates)):
            columns[f'lr_q{i}'] = [(k, updates[k - 1]['lr_q'][i]) for k in marks
                                    if i < updates[k - 1]['qk_groups']]
        for key, expected in columns.items():
            actual = logged.Scalars(axis + '/' + key)
            np.testing.assert_array_equal([event.step for event in actual], [k * scale for k, _ in expected])
            np.testing.assert_array_equal([event.value for event in actual], np.asarray([v for _, v in expected], dtype=np.float32))
    return checked


def train_warm(out, world, seed, arm, warm, train, stream, telemetry, *, step_fn=core.step):
    started = perf_counter()
    torch.manual_seed(seed)
    model = core.Head(arm['d'], arm['c'], dtype=torch.float32, device='cpu')
    state = core.AdamState(model)
    initial = weights_hash(model, canonical=True)
    rates = learning_rates(1, warm, arm)
    updates = []
    for i in range(data.WARM):
        report, elapsed = update_batch(model, state, *(field[i] for field in train), rates, step_fn=step_fn)
        updates.append(record_update(report, elapsed, rates))
    path = out / 'warm' / f"w{world}_d{arm['d']}_c{arm['c']}.pt"
    cfg = dict(world=world, seed=seed, mode='shared', d=arm['d'], c=arm['c'], warm=warm, stream_sha256=stream)
    checkpoint(path, model, state, data.WARM, cfg, telemetry.save_state)
    return model, updates, dict(file=str(path.relative_to(out)), initial_sha256=initial,
                                warm_sha256=weights_hash(model, canonical=True),
                                warm_weight_file_sha256=weights_hash(model), elapsed_seconds=perf_counter() - started)


def write_updates(path, updates, parameters, gate_updates):
    arrays = {key: np.stack([row[key] for row in updates]) for key in updates[0]}
    if gate_updates is not None:
        assert len(gate_updates) == data.STEPS - data.WARM
        warm_slot = core.PARAMETERS.index('U')
        for key in ('grad_norm', 'delta_norm'):
            arrays[key][:data.WARM, warm_slot] = 0
        for key in ('gate_loads', 'responsibility_mass', 'gate_entropy'):
            main = np.stack([row[key] for row in gate_updates])
            warm = np.zeros((data.WARM, *main.shape[1:]), dtype=main.dtype)
            arrays[key] = np.concatenate((warm, main), axis=0)
        arrays['warm_parameters'] = np.asarray(core.PARAMETERS)
        arrays['gate_diagnostics_start_step'] = data.WARM + 1
    steps = np.arange(1, data.STEPS + 1)
    np.savez_compressed(path, step=steps, tokens=steps * data.BATCH, parameters=parameters, **arrays)


def train_arm(dest, cfg, warm, warmed, warm_updates, warm_record, reused, train, panels, telemetry, u,
              *, step_fn=None, evaluate_fn=None, prior_tables=None, prior_record=None, prior_reused=False):
    started = perf_counter()
    dest.mkdir()
    arm = cfg['arm']
    learned = arm['mode'] in PREFIX_MODES
    backend = backend_for(arm['mode'])
    parameters = backend.ORACLE_PARAMETERS if arm['mode'] == 'gain_oracle' else backend.PARAMETERS
    step_fn = backend.step if step_fn is None else step_fn
    evaluate_fn = backend.evaluate if evaluate_fn is None else evaluate_fn
    assert weights_hash(warmed, canonical=True) == warm_record['warm_sha256'] == cfg['warm_sha256']
    fork_record = {}
    if 'prior' in arm:
        assert prior_record['prior'] == arm['prior']
        cfg = dict(cfg, condition_init_sha256=prior_record['condition_init_sha256'],
                   prior_checkpoint=prior_record['file'], prior_checkpoint_sha256=prior_record['file_sha256'])
        fork_record['condition_init_sha256'] = cfg['condition_init_sha256']
    model, state = start_arm(warmed, cfg, prior_tables=prior_tables)
    if arm['mode'] in SPEC_MODES or 'prior' in arm:
        fork_record['fork_weight_sha256'] = weights_hash(model)
        cfg = dict(cfg, **fork_record)
    else:
        assert weights_hash(model, canonical=True) == warm_record['warm_sha256']
    u.save(dest / 'config.json', cfg)
    gate_updates = [] if learned else None
    updates = list(warm_updates)
    if arm['mode'] == 'gain_oracle':
        columns = [core.PARAMETERS.index(name) for name in parameters]
        updates = [dict(row, grad_norm=row['grad_norm'][columns], delta_norm=row['delta_norm'][columns])
                   for row in warm_updates]
    snapshots = {panel: [] for panel in PANELS}
    rows = []
    milestone_hashes = {}

    def measure(number):
        chosen = PANELS if number in BOUNDARIES else PANELS[:1]
        for panel in chosen:
            metrics, scored = score_panel(model, panels[panel], evaluate_fn=evaluate_fn)
            snapshots[panel].append((number, scored))
            rows.extend(dict(step=number, tokens=number * data.BATCH, panel=panel, **entry) for entry in metrics)

    measure(data.WARM)
    for number in range(data.WARM + 1, data.STEPS + 1):
        rates = learning_rates(number, warm, arm)
        report, elapsed = update_batch(model, state, *(field[number - 1] for field in train), rates, step_fn=step_fn)
        updates.append(record_update(report, elapsed, rates, parameters=parameters))
        if learned:
            diagnostics = {key: report[key].numpy() for key in ('gate_loads', 'responsibility_mass', 'gate_entropy')}
            assert int(diagnostics['gate_loads'].sum()) == data.BATCH
            assert all(np.isfinite(value).all() for value in diagnostics.values())
            gate_updates.append(diagnostics)
        if number in OLD_STEPS:
            measure(number)
        if number in (JOINT, data.STEPS):
            name = 'joint' if number == JOINT else 'final'
            path = dest / (name + '.pt')
            checkpoint(path, model, state, number, cfg, telemetry.save_state)
            plain, canonical = verify_checkpoint(path, model, state, number, cfg, panels, snapshots,
                                                  warmed=warmed, evaluate_fn=evaluate_fn, prior_tables=prior_tables)
            milestone = dict(weights_sha256=plain, canonical_sha256=canonical, file_sha256=u.sha(path))
            if learned:
                gate_path = dest / (name + '_gate.npz')
                tokens = np.arange(data.PAIR_WORDS, dtype=np.uint8)
                np.savez_compressed(gate_path, probabilities=gate_grid(model),
                                    a_tokens=tokens + 71, b_tokens=tokens + 83)
                milestone['gate_file_sha256'] = u.sha(gate_path)
            milestone_hashes[name] = milestone
    assert len(updates) == data.STEPS
    write_snapshots(dest / 'snapshots.npz', panels, snapshots)
    with (dest / 'metrics.csv').open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    write_updates(dest / 'updates.npz', updates, parameters, gate_updates)
    u.save(dest / 'events.json', write_events(dest, updates, telemetry))
    warm_seconds = sum(row['step_seconds'] for row in warm_updates)
    main_seconds = sum(row['step_seconds'] for row in updates[data.WARM:])
    retention = []
    for panel in PANELS:
        clean = panels[panel]['y']
        marks = dict(snapshots[panel])
        for first, last in ((data.WARM, JOINT), (JOINT, data.STEPS)):
            before = marks[first]['pred'] == clean
            after = marks[last]['pred'] == clean
            for e in range(4):
                retention.append(dict(panel=panel, e=e, first_step=first, last_step=last,
                                      n=len(clean[e]), before_correct=int(before[e].sum()),
                                      correct_to_wrong=int((before[e] & ~after[e]).sum())))
    result = dict(config=cfg, budget=model.budget(), step=data.STEPS, tokens=data.STEPS * data.BATCH,
                  warm_steps=data.WARM, main_steps=data.STEPS - data.WARM, warm_reused=reused,
                  warm=warm_record, checkpoints=milestone_hashes, retention=retention,
                  warm_step_seconds=warm_seconds, main_step_seconds=main_seconds,
                  logical_step_seconds=warm_seconds + main_seconds,
                  arm_elapsed_seconds=perf_counter() - started,
                  main_tokens_per_second=(data.STEPS - data.WARM) * data.BATCH / main_seconds,
                  logical_tokens_per_second=data.STEPS * data.BATCH / (warm_seconds + main_seconds), **fork_record)
    if learned:
        result['gate_diagnostics'] = dict(start_step=data.WARM + 1, warm_values='zero padding',
                                          warm_u_norms='zeroed in the learned gate slot')
    if 'prior' in arm:
        result['prior'] = dict(prior_record, reused=prior_reused,
                               logical_seconds_with_prior=warm_seconds + main_seconds + prior_record['step_seconds'])
        result['budget'].update({key: prior_record[key] for key in
                                 ('auxiliary_targets', 'auxiliary_forward_mac', 'auxiliary_train_matmul_mac')})
    u.save(dest / 'metrics.json', result)
    key = next(row for row in rows if row['step'] == data.STEPS and row['panel'] == 'old_seen' and row['e'] == 0)
    print(cfg['world'], arm['label'], 'old_seen/e0', key['accuracy'], 'expected_nll', key['nll'], flush=True)
    return dict(world=cfg['world'], label=arm['label'], dir=dest.name,
                stream_sha256=cfg['stream_sha256'], warm_sha256=warm_record['warm_sha256'],
                **fork_record, **milestone_hashes)


def cpu_setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def run_world(out, path, expected_sha, manifest_sha, world, config):
    import universal as u
    import telemetry

    train, panels, stream = read_world(path, expected_sha, u)
    seed = world + config['seed_offset']
    cache, prior_cache, records = {}, {}, []
    for arm in config['arms']:
        key = (arm['d'], arm['c'])
        reused = key in cache
        if not reused:
            cache[key] = train_warm(out, world, seed, arm, config['warm'], train, stream, telemetry)
        warmed, updates, warm_record = cache[key]
        name = f"w{world}_{arm['label']}"
        cfg = dict(world=world, seed=seed, data=config['data'], data_manifest_sha256=manifest_sha,
                   data_file_sha256=expected_sha, stream_sha256=stream, arm=arm,
                   warm=config['warm'], warm_checkpoint=warm_record['file'], warm_sha256=warm_record['warm_sha256'])
        prior_args = {}
        if 'prior' in arm:
            import qk_prior
            recipe = qk_prior.recipe_id(arm['prior'])
            prior_key = (*key, recipe)
            prior_reused = prior_key in prior_cache
            if not prior_reused:
                directory = out / 'prior' / f'w{world}_d{key[0]}_c{key[1]}_{recipe}'
                replay_cfg = dict(world=world, seed=seed, d=key[0], c=key[1], prior=arm['prior'],
                                  warm_sha256=cfg['warm_sha256'], stream_sha256=stream)
                tables, report = qk_prior.save_replay(directory, replay_cfg, train[0][:data.WARM, :, 42:44],
                                                     warmed.A, warmed.B, telemetry, u)
                prior_cache[prior_key] = tables, dict(report, file=str((directory / 'prior_v1.pt').relative_to(out)))
            tables, report = prior_cache[prior_key]
            prior_args = dict(prior_tables=tables, prior_record=report, prior_reused=prior_reused)
        records.append(train_arm(out / 'train' / name, cfg, config['warm'], warmed, updates,
                                 warm_record, reused, train, panels, telemetry, u, **prior_args))
    assert u.sha(path) == expected_sha
    return records


def run(tag, config_path, workers):
    import universal as u
    import registry
    import telemetry

    assert tag.isidentifier() and workers > 0
    config_path = config_path.resolve()
    config = u.read(config_path)
    validate_config(config)
    rel = 'v5/' + tag
    out = u.ROOT / rel
    out.mkdir(parents=True)
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asset = u.registry_id('inputs/' + config['data'])
        subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', '--asset', asset,
                        '--output', str((out / 'access.json').resolve())], cwd=u.REPO, check=True)
        source = u.ROOT / 'inputs' / config['data']
        manifest_path = source / 'manifest.json'
        manifest_sha = u.sha(manifest_path)
        manifest = u.read(manifest_path)
        assert manifest['id'] == asset and manifest['kind'] == 'v5_qk_evidence'
        assert (manifest['span'], manifest['batch'], manifest['warm'], manifest['mix'], manifest['review'],
                manifest['eval_rows'], manifest['noise']) == (45, data.BATCH, data.WARM, data.MIX,
                                                            data.REVIEW, data.EVAL_ROWS, data.NOISE)
        u.check_files(source, manifest['files'])
        index = {row['world']: row for row in manifest['records']}
        assert len(index) == len(manifest['records']) and index.keys() == set(manifest['worlds'])
        study = u.REPO / 'research/small-model-moe/main/explore/1217_unet_moe/qk_interference.md'
        src = out / 'src'
        src.mkdir()
        modules = [core, data, u, registry, telemetry]
        if any('prior' in arm for arm in config['arms']):
            import qk_prior
            modules.append(qk_prior)
            (out / 'prior').mkdir()
        modes = {arm['mode'] for arm in config['arms']}
        if modes.intersection(GAIN_MODES):
            modules.append(backend_for('gain'))
        if modes.intersection(SPEC_MODES):
            latent = backend_for('learned')
            prefix_bank = sys.modules[latent.PrefixRouter.__module__]
            modules.extend((latent, prefix_bank, prefix_bank.learn))
        paths = [Path(__file__).resolve(), *(Path(module.__file__).resolve() for module in modules)]
        source_shas = {str(path): u.sha(path) for path in paths}
        for path in paths:
            shutil.copyfile(path, src / path.name)
            assert u.sha(src / path.name) == source_shas[str(path)]
        frozen_study = src / study.name
        shutil.copyfile(study, frozen_study)
        study_sha = u.sha(frozen_study)
        shutil.copyfile(config_path, out / 'config.json')
        assert u.read(out / 'config.json') == config
        count = min(workers, len(config['worlds']))
        u.save(out / 'environment.json', dict(started=utc_now(), command=[sys.executable, *sys.argv],
               cwd=str(Path.cwd()), input_config=str(config_path), config_sha256=u.sha(out / 'config.json'),
               platform=platform.platform(), python=platform.python_version(), torch=str(torch.__version__),
               numpy=np.__version__, device='cpu', dtype='float32', workers=count, threads_per_worker=1,
               interop_threads_per_worker=1, deterministic_algorithms=True))
        (out / 'warm').mkdir()
        (out / 'train').mkdir()
        completed = {}
        with (out / 'progress.jsonl').open('x', buffering=1) as progress, ProcessPoolExecutor(
                max_workers=count, mp_context=mp.get_context('spawn'), initializer=cpu_setup) as pool:
            running = {}
            for world in config['worlds']:
                record = index[world]
                filename = f'w{world}.npz'
                assert record['file'] == filename and record['sha'] == manifest['files'][filename]
                future = pool.submit(run_world, out, source / filename, record['sha'], manifest_sha, world, config)
                running[future] = world
            for future in as_completed(running):
                world = running[future]
                finished = future.result()
                completed[world] = finished
                progress.write(json.dumps(dict(utc=utc_now(), world=world, records=finished), allow_nan=False) + '\n')
        assert u.sha(manifest_path) == manifest_sha
        assert all(u.sha(path) == u.sha(src / path.name) == source_shas[str(path)] for path in paths)
        assert u.sha(frozen_study) == study_sha
        records = [record for world in config['worlds'] for record in completed[world]]
        assert len(records) == len(config['worlds']) * len(config['arms'])
        u.seal(out, dict(id=u.registry_id(rel), kind='v5_qk_run', finished=utc_now(), data_asset=asset,
                         data_manifest_sha256=manifest_sha, sources={**source_shas, str(study): study_sha},
                         records=records,
                         steps=data.STEPS, tokens_per_arm=data.STEPS * data.BATCH, panel_order=PANELS,
                         old_seen_steps=OLD_STEPS, other_panel_steps=BOUNDARIES))
        u.check_files(out, u.read(out / 'manifest.json')['files'])
        registry.register(rel)
    finally:
        os.close(fd)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    cli.add_argument('config', type=Path)
    cli.add_argument('--workers', type=int, default=1)
    args = cli.parse_args()
    run(args.tag, args.config, args.workers)
