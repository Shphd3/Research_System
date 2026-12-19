"""Run the native per-layer Transformer MoE on the paired V5 stream."""
import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

import qk_data as data
import qk_rows
import qk_run as qr
from per_layer import PerLayer

SPAN = 45
COLORS = slice(55, 71)
COLOR_POSITIONS = (7, 15, 23, 31)
RAMP = 24
BALANCE_COEF = {'raw': 0., 'aux': .01, 'bal': 0.}
ARM_FIELDS = {'label', 'balance', 'd', 'h', 'depth', 'hidden', 'experts', 'warm', 'main', 'q', 'v'}


def validate_config(config):
    assert config.keys() == {'data', 'worlds', 'seed_offset', 'graph', 'bf16', 'arms'}
    assert config['data'].isidentifier()
    assert config['worlds'] and len(set(config['worlds'])) == len(config['worlds'])
    assert type(config['graph']) is type(config['bf16']) is bool
    labels = []
    for arm in config['arms']:
        assert arm.keys() in (ARM_FIELDS, ARM_FIELDS | {'layout'}) and arm['balance'] in BALANCE_COEF
        assert arm.get('layout', 'raw') in qk_rows.LAYOUT_SPANS
        assert arm['label'].isidentifier()
        labels.append(arm['label'])
    assert labels and len(set(labels)) == len(labels)


def architecture(arm):
    span = qk_rows.LAYOUT_SPANS[arm.get('layout', 'raw')]
    return dict(vocab=data.VOCAB, span=span, dim=arm['d'], heads=arm['h'], depth=arm['depth'],
                experts=arm['experts'], hidden=arm['hidden'], balance=arm['balance'], topk=2,
                lexical=False, rotary=False, first_window=None, match='gg', route='flat')


def warm_cache_key(arm):
    return arm.get('layout', 'raw'), tuple(architecture(arm).items()), arm['warm']


def make_model(arm, seed, device):
    torch.manual_seed(seed)
    layout = arm.get('layout', 'raw')
    arch = architecture(arm)
    model = PerLayer(**arch) if layout == 'raw' else qk_rows.RowsPerLayer(layout=layout, **arch)
    model.layout = layout
    model.mode = 'standard'
    return model.to(device=device, dtype=torch.float32)


def learning_rate(number, arm):
    """Base LR at a one-based step over warmup, mixed training and review."""
    if number <= RAMP:
        return arm['warm'] * number / RAMP
    if number <= data.WARM:
        fraction = (number - RAMP) / (data.WARM - RAMP)
        return arm['warm'] * (.35 + .325 * (1. + math.cos(math.pi * fraction)))
    return arm['main']


def make_optimizer(model, arm, *, warm):
    """Fresh AdamW with native parameter groups and matrix-only decay."""
    device = next(model.parameters()).device
    multipliers = {} if warm else {'qk': arm['q'], 'vo': arm['v']}
    base = arm['warm'] if warm else arm['main']
    groups = []
    for name, parameters in model.groups().items():
        scale = multipliers[name] if name in multipliers else 1.
        for matrix in (False, True):
            block = [parameter for parameter in parameters if (parameter.ndim >= 2) == matrix]
            if block:
                groups.append(dict(params=block, name=name, scale=scale,
                                   lr=torch.tensor(base * scale, device=device),
                                   weight_decay=.01 if matrix else 0.))
    ids = [id(parameter) for group in groups for parameter in group['params']]
    assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in model.parameters()}
    gpu = device.type == 'cuda'
    return torch.optim.AdamW(groups, lr=base, betas=(.9, .95), eps=1e-8,
                             fused=gpu, capturable=gpu)


def objective(model, x, y, bf16):
    """The native model receives x alone. Only CE receives the observed y."""
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=bf16):
        out = model(x, last=True)
    ce = F.cross_entropy(out['logits'][:, COLORS].float(), y)
    aux = out['aux']
    return ce, aux, ce + BALANCE_COEF[model.balance] * aux, out['loads']


def iteration(model, optimizer, x, y, rate, bf16):
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group['lr'].copy_(rate * group['scale'])
    ce, aux, total, loads = objective(model, x, y, bf16)
    total.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=True)
    optimizer.step()
    if model.balance == 'bal':
        model.update_balance(loads)
    return torch.cat((torch.stack((ce, aux, total, norm)).detach(), loads.detach().flatten()))


def position_attention(model, trace):
    """Mean last-query attention at four evidence positions, over all heads."""
    layer = model.layers[-1]
    q = layer.attn.q_proj(layer.norm1(trace['q_input'][:, -1:]))
    k = layer.attn.k_proj(layer.norm1(trace['k_input']))
    batch, length, _ = k.shape
    heads, width = layer.heads, layer.head_dim
    q = q.reshape(batch, 1, heads, width).transpose(1, 2)
    k = k.reshape(batch, length, heads, width).transpose(1, 2)
    with torch.autocast(q.device.type, enabled=False):
        scores = (q.float() @ k.float().transpose(-1, -2)).squeeze(-2) / math.sqrt(width)
        positions = list(COLOR_POSITIONS) if model.layout == 'raw' else slice(4)
        return scores.softmax(-1)[..., positions].mean(1)


@torch.no_grad()
def evaluate(model, x, group=None, *, bf16=False):
    """Adapter for qk_run.score_panel. Returns CPU color scores and diagnostic mass."""
    assert group is None
    device = next(model.parameters()).device
    logits, weights = [], []
    for block in x.split(192):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            trace = model(block.to(device), last=True, trace=True)
            mass = position_attention(model, trace)
        logits.append(trace['logits'][:, COLORS].float().cpu())
        weights.append(mass.cpu())
    return torch.cat(logits), torch.cat(weights)


def budget(model):
    """Report linear MACs and two SDPA accounting conventions per scored answer."""
    d, t, depth, experts = model.dim, model.span, model.depth, model.experts
    projection = d * model.vocab
    common = depth * t * (4 * d * d + d * experts) + projection
    expert_path = 2 * d * model.hidden + d  # Two MLP matmuls and weighted aggregation.
    causal = depth * d * t * (t + 1)  # QK and AV on the causal triangle.
    full = depth * 2 * d * t * t  # Full-square accounting, not an SDPA kernel counter.
    top2 = common + depth * t * 2 * expert_path
    dense = common + depth * t * experts * expert_path
    parameters = sum(p.numel() for p in model.parameters())
    return dict(effective_parameters=parameters, stored_parameters=parameters,
                forward_mac_per_example=dense + causal, train_forward_mac_per_example=dense + causal,
                theoretical_top2_mac_per_example=top2 + causal,
                theoretical_top2_full_attention_mac_per_example=top2 + full,
                dense_full_attention_mac_per_example=dense + full,
                attention_causal_mac=causal, attention_full_matrix_mac=full, output_projection_mac=projection,
                experts_executed_per_position=experts, experts_selected_per_position=2,
                context_tokens_per_example=t, supervised_targets_per_example=1,
                input_prefix_tokens_per_example=SPAN, transformer_positions_per_example=t,
                input_layout=model.layout,
                input_non_mac={
                    'raw': 'Token embedding lookup.',
                    'rows': 'Integer field packing and unpacking, embedding lookups, sums and scaling.',
                    'seven': 'Integer field packing and unpacking, embedding lookups, sums and scaling.',
                    'pair': 'Integer field packing and unpacking, embedding lookups, sums, scaling and elementwise prompt product.',
                }[model.layout])


def train_segment(model, optimizer, x, y, rates, *, graph, bf16, start, observe=None):
    """Train one Adam segment. Capture the fourth update and execute it once."""
    started = perf_counter()
    model.train()
    rates = torch.as_tensor(rates, dtype=torch.float32, device=x.device)
    history = torch.empty((len(x), 4 + model.depth * model.experts), device=x.device)
    cpu_seconds = np.empty(len(x))
    timers = []
    captured, static, watch = None, None, None
    for i in range(len(x)):
        if graph and i == 3:
            static = tuple(torch.empty_like(value) for value in (x[i], y[i], rates[i]))
            for slot, value in zip(static, (x[i], y[i], rates[i]), strict=True):
                slot.copy_(value)
            captured = torch.cuda.CUDAGraph()
            with torch.cuda.graph(captured, stream=torch.cuda.current_stream()):
                watch = iteration(model, optimizer, *static, bf16)
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        clock = perf_counter()
        begin.record()
        if captured is None:
            result = iteration(model, optimizer, x[i], y[i], rates[i], bf16)
        else:
            for slot, value in zip(static, (x[i], y[i], rates[i]), strict=True):
                slot.copy_(value)
            captured.replay()
            result = watch
        end.record()
        cpu_seconds[i] = perf_counter() - clock
        timers.append((begin, end))
        history[i].copy_(result)
        if observe is not None:
            observe(start + i + 1)
    torch.cuda.current_stream().synchronize()
    synchronised = history.cpu().numpy()
    assert np.isfinite(synchronised).all()
    np.testing.assert_allclose(synchronised[:, 2], synchronised[:, 0] + BALANCE_COEF[model.balance] * synchronised[:, 1],
                               atol=2e-6, rtol=0)
    assert all(int(entry['step'].item()) == len(x) for entry in optimizer.state.values())
    return dict(ce=synchronised[:, 0], aux=synchronised[:, 1], total=synchronised[:, 2],
                grad_norm=synchronised[:, 3], loads=synchronised[:, 4:].reshape(-1, model.depth, model.experts),
                base_lr=rates.cpu().numpy(), host_step_seconds=cpu_seconds,
                gpu_step_seconds=np.array([a.elapsed_time(b) / 1000 for a, b in timers])), perf_counter() - started


def write_events(dest, updates, coefficient):
    from events import ObjectiveEvents
    from telemetry import check_events
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    writer = ObjectiveEvents(dest)
    try:
        for number in sorted(qr.EVENT_STEPS):
            i = number - 1
            writer.log(number, number * data.BATCH, data.BATCH, float(updates['ce'][i]),
                       float(updates['base_lr'][i]), guide={'balance': (float(updates['aux'][i]), coefficient)},
                       extra={key: float(updates[key][i]) for key in ('qk_lr', 'vo_lr', 'grad_norm')})
    finally:
        writer.close()
    tokens = data.STEPS * data.BATCH
    checked = check_events(dest, data.STEPS, tokens)
    events = EventAccumulator(str(dest / 'tensorboard'), size_guidance={'scalars': 0}).Reload()
    for tag, key, coordinate in [('tokens/train_lm_loss', 'ce', tokens),
                                 ('tokens/loss_component/balance_raw', 'aux', tokens),
                                 ('updates/loss_component/balance_raw', 'aux', data.STEPS),
                                 ('tokens/train_total_loss', 'total', tokens)]:
        event = events.Scalars(tag)[-1]
        assert event.step == coordinate
        np.testing.assert_allclose(event.value, updates[key][-1], atol=2e-6, rtol=0)
    return checked


def state_hash(state, u):
    return u.digest(*(state[key].numpy() for key in sorted(state)))


def pack(model, optimizer, number, cfg, engine, u):
    payload = engine.snapshot(engine.pack_rng(model, optimizer, cfg, number, number * data.BATCH))
    payload['weights_sha256'] = qr.weights_hash(model)
    payload['canonical_sha256'] = payload['weights_sha256']
    payload['state_sha256'] = state_hash(payload['model'], u)
    return payload


def save_checkpoint(path, model, optimizer, number, cfg, engine, u, telemetry):
    payload = pack(model, optimizer, number, cfg, engine, u)
    telemetry.save_state(path, payload)
    return dict(weights_sha256=payload['weights_sha256'], canonical_sha256=payload['canonical_sha256'],
                state_sha256=payload['state_sha256'], file_sha256=u.sha(path))


def assert_state_equal(actual, expected, path='state'):
    """Compare checkpoint tensors and Python metadata exactly."""
    assert type(actual) is type(expected), (path, type(actual), type(expected))
    if torch.is_tensor(actual):
        assert (actual.dtype, actual.device, actual.shape) == (expected.dtype, expected.device, expected.shape), path
        assert torch.equal(actual, expected), (path, 'tensor values differ')
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys(), (path, 'dictionary keys differ')
        for key in actual:
            assert_state_equal(actual[key], expected[key], f'{path}[{key!r}]')
    elif isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected), (path, len(actual), len(expected))
        for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
            assert_state_equal(left, right, f'{path}[{index}]')
    else:
        assert actual == expected, (path, actual, expected)


def verify_final(path, model, optimizer, cfg, panels, snapshots, engine, u, *, from_weights_check=None):
    device = next(model.parameters()).device
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert saved['config'] == cfg and saved['step'] == saved['data_cursor'] == data.STEPS
    assert saved['tokens'] == data.STEPS * data.BATCH
    restored = make_model(cfg['arm'], cfg['seed'], device)
    restored.load_state_dict(saved['model'], strict=True)
    restored_optimizer = make_optimizer(restored, cfg['arm'], warm=False)
    restored_optimizer.load_state_dict(saved['optimizer'])
    model_state = engine.snapshot(model.state_dict())
    torch.testing.assert_close(engine.snapshot(restored.state_dict()), model_state, atol=0, rtol=0)
    assert_state_equal(engine.snapshot(restored_optimizer.state_dict()),
                       engine.snapshot(optimizer.state_dict()), 'optimizer')
    assert qr.weights_hash(restored) == saved['weights_sha256']
    assert state_hash(model_state, u) == saved['state_sha256']
    restored.eval()
    for panel in qr.PANELS:
        _, scored = qr.score_panel(restored, panels[panel], evaluate_fn=lambda m, x, g: evaluate(m, x, g, bf16=cfg['bf16']))
        for key, value in scored.items():
            np.testing.assert_array_equal(value, snapshots[panel][-1][1][key])
    if from_weights_check is not None:
        old_sha = u.sha(from_weights_check)
        old = torch.load(from_weights_check, map_location='cpu', weights_only=True)
        assert u.sha(from_weights_check) == old_sha
        for key in ('config', 'step', 'data_cursor', 'tokens', 'model', 'optimizer'):
            assert_state_equal(saved[key], old[key], key)
        u.save(path.parent / 'weights_check.json', dict(old_path=str(from_weights_check),
                                                       old_sha256=old_sha, passed=True))


def run_arm(dest, cfg, x, y, panels, cached, engine, u, telemetry, *, from_weights_check=None):
    arm = cfg['arm']
    seed = cfg['seed']
    bf16, graph = cfg['bf16'], cfg['graph']
    started = perf_counter()
    dest.mkdir()
    model = make_model(arm, seed, x.device)
    initial = qr.weights_hash(model)
    reused = cached is not None
    if not reused:
        opt = make_optimizer(model, arm, warm=True)
        rates = [learning_rate(k, arm) for k in range(1, data.WARM + 1)]
        warm_updates, warm_wall = train_segment(model, opt, x[:data.WARM], y[:data.WARM], rates,
                                                graph=graph, bf16=bf16, start=0)
        warm_state = pack(model, opt, data.WARM, cfg, engine, u)
        cached = warm_state, warm_updates, warm_wall, initial
        del opt
    warm_state, warm_updates, warm_wall, warm_initial = cached
    assert initial == warm_initial
    model.load_state_dict(warm_state['model'], strict=True)
    assert qr.weights_hash(model) == warm_state['weights_sha256']
    cfg = dict(cfg, warm_sha256=warm_state['weights_sha256'])
    telemetry.save_state(dest / 'warm.pt', dict(warm_state, config=cfg))
    u.save(dest / 'config.json', cfg)
    optimizer = make_optimizer(model, arm, warm=False)
    assert not optimizer.state
    snapshots = {panel: [] for panel in qr.PANELS}
    rows, checkpoints = [], {}
    eval_seconds = 0.

    def score(model_, prefix, group):
        return evaluate(model_, prefix, group, bf16=bf16)

    def observe(number):
        nonlocal eval_seconds
        if number in qr.OLD_STEPS:
            clock = perf_counter()
            model.eval()
            for panel in qr.PANELS if number in qr.BOUNDARIES else qr.PANELS[:1]:
                metrics, raw = qr.score_panel(model, panels[panel], evaluate_fn=score)
                snapshots[panel].append((number, raw))
                rows.extend(dict(step=number, tokens=number * data.BATCH, panel=panel, **row) for row in metrics)
            model.train()
            eval_seconds += perf_counter() - clock
        if number in (qr.JOINT, data.STEPS):
            name = 'joint' if number == qr.JOINT else 'final'
            checkpoints[name] = save_checkpoint(dest / (name + '.pt'), model, optimizer, number, cfg, engine, u, telemetry)

    observe(data.WARM)
    rates = [learning_rate(k, arm) for k in range(data.WARM + 1, data.STEPS + 1)]
    main_updates, main_wall = train_segment(model, optimizer, x[data.WARM:], y[data.WARM:], rates,
                                            graph=graph, bf16=bf16, start=data.WARM, observe=observe)
    verify_clock = perf_counter()
    verify_final(dest / 'final.pt', model, optimizer, cfg, panels, snapshots, engine, u,
                 from_weights_check=from_weights_check)
    verification_seconds = perf_counter() - verify_clock
    qr.write_snapshots(dest / 'snapshots.npz', panels, snapshots)
    with (dest / 'metrics.csv').open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=qr.METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    updates = {key: np.concatenate((warm_updates[key], main_updates[key])) for key in warm_updates}
    updates['qk_lr'] = np.concatenate((warm_updates['base_lr'], main_updates['base_lr'] * np.float32(arm['q'])))
    updates['vo_lr'] = np.concatenate((warm_updates['base_lr'], main_updates['base_lr'] * np.float32(arm['v'])))
    numbers = np.arange(1, data.STEPS + 1)
    np.savez_compressed(dest / 'updates.npz', step=numbers, tokens=numbers * data.BATCH, **updates)
    u.save(dest / 'events.json', write_events(dest, updates, BALANCE_COEF[arm['balance']]))
    warm_gpu = float(warm_updates['gpu_step_seconds'].sum())
    main_gpu = float(main_updates['gpu_step_seconds'].sum())
    speed = (data.STEPS - data.WARM) * data.BATCH / main_gpu
    warm = dict(warm_sha256=cfg['warm_sha256'], initial_sha256=initial,
                state_sha256=warm_state['state_sha256'], file_sha256=u.sha(dest / 'warm.pt'))
    evidence_positions = 'color positions' if model.layout == 'raw' else 'record positions'
    u.save(dest / 'metrics.json', dict(config=cfg, budget=budget(model), step=data.STEPS,
           tokens=data.STEPS * data.BATCH, warm_reused=reused, warm=warm, checkpoints=checkpoints,
           warm_steps=data.WARM, main_steps=data.STEPS - data.WARM, warm_step_seconds=warm_gpu,
           main_step_seconds=main_gpu, warm_wall_seconds=warm_wall, main_wall_seconds=main_wall,
           evaluation_seconds=eval_seconds, verification_seconds=verification_seconds,
           arm_elapsed_seconds=perf_counter() - started, main_tokens_per_second=speed,
           attention_metric=f'Mean last-query attention at the four {evidence_positions} over all heads, without renormalization.'))
    marks = [next(row['accuracy'] for row in rows if row['step'] == k and row['panel'] == 'old_seen' and row['e'] == 0)
             for k in qr.BOUNDARIES]
    print(cfg['world'], arm['label'], 'old_seen e0 warm/joint/post', *marks, 'main targets/s', speed, flush=True)
    record = dict(world=cfg['world'], label=arm['label'], dir=dest.name, stream_sha256=cfg['stream_sha256'],
                  warm_sha256=cfg['warm_sha256'], **checkpoints)
    return record, cached


def run(tag, config_path, *, from_weights_check=None):
    import universal as u
    import registry
    import telemetry
    import engine
    import events
    import per_layer
    import pyramid

    assert tag.isidentifier()
    config = u.read(config_path)
    validate_config(config)
    if from_weights_check is not None:
        from_weights_check = from_weights_check.resolve(strict=True)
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
        assert (manifest['span'], manifest['vocab'], manifest['batch'], manifest['warm'], manifest['mix'],
                manifest['review'], manifest['eval_rows'], manifest['noise']) == (
                    SPAN, data.VOCAB, data.BATCH, data.WARM, data.MIX, data.REVIEW, data.EVAL_ROWS, data.NOISE)
        u.check_files(source, manifest['files'])
        index = {entry['world']: entry for entry in manifest['records']}
        assert len(index) == len(manifest['records']) and index.keys() == set(manifest['worlds'])
        src = out / 'src'
        src.mkdir()
        modules = (u, registry, telemetry, engine, events, per_layer, pyramid, qr, qr.core, data, qk_rows)
        paths = [Path(__file__).resolve(), *(Path(module.__file__).resolve() for module in modules)]
        source_shas = {str(path): u.sha(path) for path in paths}
        for path in paths:
            shutil.copyfile(path, src / path.name)
            assert u.sha(src / path.name) == source_shas[str(path)]
        study = u.REPO / 'research/small-model-moe/main/explore/1217_unet_moe/qk_interference.md'
        frozen_study = src / study.name
        shutil.copyfile(study, frozen_study)
        study_sha = u.sha(frozen_study)
        shutil.copyfile(config_path, out / 'config.json')
        assert u.read(out / 'config.json') == config
        cpus = sorted(os.sched_getaffinity(0))[:8]
        os.sched_setaffinity(0, cpus)
        torch.set_num_threads(len(cpus))
        torch.set_num_interop_threads(1)
        torch.set_float32_matmul_precision('highest')
        device = torch.device('cuda', 0)
        props = torch.cuda.get_device_properties(device)
        u.save(out / 'environment.json', dict(started=qr.utc_now(), command=[sys.executable, *sys.argv],
               cwd=str(Path.cwd()), python=platform.python_version(), platform=platform.platform(), numpy=np.__version__,
               torch=str(torch.__version__), cuda=torch.version.cuda, gpu=props.name, gpu_memory=props.total_memory,
               device=str(device), cpu_affinity=cpus, graph=config['graph'], bf16=config['bf16'],
               config_sha256=u.sha(out / 'config.json')))
        train = out / 'train'
        train.mkdir()
        completed = []
        with (out / 'progress.jsonl').open('x', buffering=1) as progress, torch.cuda.device(device), \
                torch.cuda.stream(torch.cuda.Stream(device=device)):
            for world in config['worlds']:
                item = index[world]
                filename = f'w{world}.npz'
                assert item['file'] == filename and item['sha'] == manifest['files'][filename]
                training, panels, stream = qr.read_world(source / filename, item['sha'], u)
                x, y = (tensor.to(device) for tensor in training[:2])
                del training
                cache = {}
                for arm in config['arms']:
                    warm_key = warm_cache_key(arm)
                    cfg = dict(world=world, seed=world + config['seed_offset'], data=config['data'],
                               data_manifest_sha256=manifest_sha, data_file_sha256=item['sha'], stream_sha256=stream,
                               arm=dict(arm, mode='standard', c=arm['hidden']), graph=config['graph'], bf16=config['bf16'])
                    dest = train / f"w{world}_{arm['label']}"
                    record, cache[warm_key] = run_arm(
                        dest, cfg, x, y, panels, cache.get(warm_key), engine, u, telemetry,
                        from_weights_check=from_weights_check if not completed else None,
                    )
                    completed.append(record)
                    progress.write(json.dumps(dict(utc=qr.utc_now(), **record), allow_nan=False) + '\n')
                assert u.sha(source / filename) == item['sha']
        assert u.sha(manifest_path) == manifest_sha
        assert all(u.sha(path) == u.sha(src / path.name) == source_shas[str(path)] for path in paths)
        assert u.sha(frozen_study) == study_sha
        assert len(completed) == len(config['worlds']) * len(config['arms'])
        u.seal(out, dict(id=u.registry_id(rel), kind='v5_qk_run', finished=qr.utc_now(), data_asset=asset,
                         data_manifest_sha256=manifest_sha, sources={**source_shas, str(study): study_sha},
                         records=completed, steps=data.STEPS, tokens_per_arm=data.STEPS * data.BATCH,
                         panel_order=qr.PANELS, old_seen_steps=qr.OLD_STEPS, other_panel_steps=qr.BOUNDARIES))
        u.check_files(out, u.read(out / 'manifest.json')['files'])
        registry.register(rel)
    finally:
        os.close(fd)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('config', type=Path)
    parser.add_argument('--from-weights-check', type=Path,
                        help='Compare the first arm final checkpoint with this earlier final.pt.')
    args = parser.parse_args()
    run(args.tag, args.config, from_weights_check=args.from_weights_check)
