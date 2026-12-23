"""Train native and staged Query models on the sealed E70 stream."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter
from unittest.mock import patch

import universal as u
import numpy as np
import torch

import e101_train as base
import e103_query as query
from telemetry import store_rng


e99, engine, e70 = base.base, base.engine, base.e70
END, BLOCK, TOKENS = base.END, base.BLOCK, base.TOKENS_PER_STEP
STOPS, WIDTHS = (512, 1536, END), (256, 512)
POLICIES = ('native', *query.POLICIES)


def options(parent, policy, rule, *, layer=5, trigger=1536, pilot=False, stop=END, width=256):
    assert parent in e99.PARENTS and policy in POLICIES and rule in query.RULES
    assert 1 <= layer <= 6 and width in WIDTHS and stop in STOPS
    block = 4 if pilot else BLOCK
    assert 0 <= trigger <= END and trigger % block == 0
    if pilot:
        assert (policy, rule, trigger, stop) == ('fixed', 'learned', 4, END)
        stop = 8
    return dict(parent=parent, start=0, layer=layer - 1, policy=policy, rule=rule, trigger=trigger,
                block=block, seed=10311, pilot=pilot, stop=stop, width=width)


def schedule(spec):
    stop = spec['stop']
    if spec['pilot']:
        return (0, 8), (8,)
    return tuple(step for step in base.EVALUATIONS if step <= stop), ((1536, stop) if stop > 1536 else (stop,))


def model_config(cfg, width):
    if width == 256:
        return cfg
    return dict(cfg, arch=dict(cfg['arch'], dim=width, hidden=width, heads=width // 64))


def attach(model, opt, spec, tail):
    if spec['policy'] == 'native':
        return None
    return query.attach_stage(model, opt, spec['layer'], tail, spec['policy'], spec['rule'],
                              start=spec['trigger'], block=spec['block'], seed=spec['seed'])


def predict(model, x, spec):
    return model(x) if spec['policy'] == 'native' else query.stage_forward(model, x)


def evaluate(model, words, groups, tail, spec, *, batch=e70.BATCH, bf16=True):
    def predict_dev(active, x, _tail, _spec, _perm):
        return predict(active, x, spec)

    with patch.object(e99, 'predict', predict_dev):
        return e99.evaluate(model, words, groups, tail, spec, batch=batch, bf16=bf16)


@torch.no_grad()
def close_window(model, step, tokens, never_split, override=None):
    stage = model.stage
    receipt = stage.advance(step, override=override)
    assert receipt['steps'] == stage.block
    assert receipt['even_steps'] == step // 2 - receipt['start_step'] // 2
    assert receipt['odd_steps'] == stage.block - receipt['even_steps']
    outcomes = receipt['outcomes']
    assert outcomes['all']['tokens'] == tokens == receipt['routes']['q']['tokens']
    assert sum(outcomes[key]['tokens'] for key in ('A', 'C')) <= tokens
    for field in ('even', 'odd'):
        assert outcomes['all'][field] == receipt[f'{field}_steps'] * (tokens // stage.block)
    for bucket in outcomes.values():
        assert all(value is None or 0. <= value <= 1. for value in bucket['gate_mean'])
    q = model.layers[stage.layer].attn.q_proj.weight
    scale = q.float().reshape(stage.heads, -1).norm(dim=1).tolist()
    delta = stage.delta.float().reshape(stage.heads, -1).norm(dim=1).tolist()
    receipt['weight_differences'] = {'q': []}
    for i, (head, d, n) in enumerate(zip(receipt['heads'], delta, scale, strict=True)):
        never_split[i] &= head['alpha_used'] == 0.
        if never_split[i]:
            assert d == 0.
        receipt['weight_differences']['q'].append(dict(norm=d, left_norm=n, relative=d / n if n else None,
                                                      exact_equal=d == 0.))
    return receipt


def save_checkpoint(path, model, opt, cfg, spec, step):
    base.save_checkpoint(path, model, opt, cfg, spec, step)


def load_checkpoint(path, *, sha256):
    """Restore the recorded architecture, optimizer groups and RNG."""
    assert u.sha(path) == sha256
    saved = torch.load(path, map_location='cpu', weights_only=False)
    cfg, spec = saved['config'], saved['stage_config']
    step = saved['step']
    assert saved['data_cursor'] == step and saved['tokens'] == step * TOKENS
    assert saved['coordinate'] == e70.COORDINATE
    model, opt = engine.make_model(cfg)
    if spec['policy'] != 'native':
        tail = saved['model']['stage.tail']
        assert tail.dtype == torch.bool and tail.shape == (cfg['arch']['vocab'],)
        stage = attach(model, opt, spec, tail)
        assert saved['model']['stage._extra_state'] == stage.get_extra_state()
    model.load_state_dict(saved['model'], strict=True)
    opt.load_state_dict(saved['optimizer'])
    for group in opt.param_groups:
        group['lr'] = group['lr'].to(group['params'][0].device)
    if spec['policy'] != 'native':
        assert stage.steps.item() == stage.window_start.item() == step
    engine.load_rng(saved['rng'])
    assert u.sha(path) == sha256
    return model, opt, saved


@torch.no_grad()
def audit_reload(path, digest, model, opt, x, cfg, spec, stop):
    device = x.device.type
    expected = engine.snapshot((model.state_dict(), opt.state_dict(), store_rng(device)))
    restored, restored_opt, saved = load_checkpoint(path, sha256=digest)
    assert saved['config'] == cfg and saved['stage_config'] == spec and saved['step'] == stop
    e99.exact_tree(engine.snapshot((restored.state_dict(), restored_opt.state_dict(), store_rng(device))), expected)
    params = [p for group in restored_opt.param_groups for p in group['params']]
    assert len(params) == len(set(params)) and set(params) == set(restored_opt.state) == set(restored.parameters())
    for group in restored_opt.param_groups:
        e99.exact_tree(group['lr'], group['lr'].new_tensor(engine.rate(cfg, stop, END)).mul_(group['scale']))
        for param in group['params']:
            slot = restored_opt.state[param]
            assert slot['step'].item() == stop and torch.isfinite(param).all()
            assert all(torch.isfinite(value).all() for value in slot.values())
    training = model.training
    model.eval()
    restored.eval()
    try:
        with torch.autocast(device, dtype=torch.bfloat16, enabled=cfg['bf16']):
            e99.exact_tree(predict(restored, x, spec), predict(model, x, spec))
    finally:
        model.train(training)
    alpha = None if spec['policy'] == 'native' else restored.stage.alpha.tolist()
    return dict(step=stop, data_cursor=stop, tokens=stop * TOKENS, exact=True, alpha=alpha,
                logits_batch='next_train' if stop < END else 'first_dev')


def native_snapshot(model, opt):
    params = {name: param for name, param in model.named_parameters() if not name.startswith('stage.')}
    return engine.snapshot(({key: p.detach().clone() for key, p in params.items()},
                            {key: {name: value.detach().clone() for name, value in opt.state[p].items()}
                             for key, p in params.items()}))


def pilot_difference(staged, native, stage_rows, native_rows):
    def max_difference(pairs):
        return max((a.double() - b.double()).abs().max().item() for a, b in pairs)

    weights, slots = staged
    other_weights, other_slots = native
    assert weights.keys() == other_weights.keys() and slots.keys() == other_slots.keys()
    assert all(slots[name].keys() == other_slots[name].keys() for name in slots)
    clocks = all(torch.equal(slot['step'], other_slots[name]['step']) and slot['step'].item() == 4
                 for name, slot in slots.items())
    ce = max_difference([(stage_rows[:, 0], native_rows[:, 0])])
    update_row = max_difference([(stage_rows, native_rows)])
    parameter = max_difference((weight, other_weights[name]) for name, weight in weights.items())
    moments = max_difference((value, other_slots[name][key]) for name, slot in slots.items()
                             for key, value in slot.items() if key != 'step')
    return dict(exact=clocks and update_row == parameter == moments == 0., clocks_exact=clocks,
                ce_max_abs=ce, update_row_max_abs=update_row, parameter_max_abs=parameter, adam_moment_max_abs=moments)


def native_pilot(cfg, bundle, fingerprint, staged_snapshot, staged_rows):
    model, opt = engine.make_model(cfg)
    assert engine.fingerprint(model) == fingerprint
    model.train()
    device = bundle['x'].device
    torch.cuda.synchronize(device)
    tick = perf_counter()
    stepper = engine.Steps(cfg, model, opt, bundle, END)
    rows = torch.stack([stepper(row) for row in range(4)]).cpu()
    torch.cuda.synchronize(device)
    seconds = perf_counter() - tick
    assert stepper.count == 4 and stepper.g is not None
    engine.check_steps(cfg, rows.numpy())
    compare = pilot_difference(staged_snapshot, native_snapshot(model, opt), staged_rows, rows)
    return dict(compare, updates=4, targets=4 * TOKENS, update_wall_seconds=seconds,
                total_parameters=sum(p.numel() for p in model.parameters()))


def train_run(out, cfg, spec, e70_fingerprint, bundle, held, groups, tail, replay):
    stop, block = spec['stop'], spec['block']
    eval_steps, checkpoint_steps = schedule(spec)
    model, opt = engine.make_model(cfg)
    fingerprint = engine.fingerprint(model)
    if spec['width'] == 256:
        assert fingerprint == e70_fingerprint
    model.train()
    stage = attach(model, opt, spec, tail)
    copied = None
    if stage is not None:
        model.eval()
        with torch.no_grad(), torch.autocast(tail.device.type, dtype=torch.bfloat16, enabled=cfg['bf16']):
            e99.exact_tree(predict(model, bundle['x'][0], spec), model(bundle['x'][0]))
        model.train()
        assert stage.steps.item() == 0 and not stage.sample_counts.any() and not stage.route_tokens.any()
        copied = dict(exact_logits=True, exact_aux_and_loads=True)
    stepper = engine.Steps(cfg, model, opt, bundle, END)
    events = engine.tensorboard(out)
    device = tail.device
    torch.cuda.reset_peak_memory_stats(device)
    history, blocks, curve, dynamics, pending = [], [], [], [], []
    paths = {}
    never_split = [True] * model.heads
    names = [f'layer{i}_load{j}' for i in range(model.depth) for j in range(model.experts)]

    def assess(step):
        arrays, summary = evaluate(model, held, groups, tail, spec, bf16=cfg['bf16'])
        np.savez_compressed(out / f'dev_{step}.npz', step=step, **arrays)
        tokens = step * TOKENS
        curve.append(dict(step=step, tokens=tokens, buckets=summary))
        for bucket, fields in summary.items():
            for key in e99.METRICS:
                if fields[key] is not None:
                    events.tb.add_scalar(f'validation/{bucket}/{key}', fields[key], tokens)
        u.save(out / 'curve.json', curve)
        print(out.name, 'DEV', step, summary['overall']['ce'], flush=True)

    iteration = engine.iteration if stage is None else query.iteration
    try:
        assess(0)
        torch.cuda.synchronize(device)
        tick = perf_counter()
        with patch.object(engine, 'iteration', iteration):
            for step in range(1, stop + 1):
                pending.append(stepper(step - 1))
                if step <= 4:
                    assert (stepper.g is not None) == (step == 4)
                audit, controller_seconds = None, 0.
                if stage is not None and step % block == 0:
                    torch.cuda.synchronize(device)
                    control_tick = perf_counter()
                    override = None if replay is None else replay[step // block - 1]
                    audit = close_window(model, step, block * TOKENS, never_split, override)
                    torch.cuda.synchronize(device)
                    controller_seconds = perf_counter() - control_tick
                if step == 1 or step % 32 == 0 or audit is not None or step in eval_steps:
                    torch.cuda.synchronize(device)
                    elapsed = perf_counter() - tick
                    records = torch.stack(pending).cpu().numpy().astype(np.float64)
                    engine.check_steps(cfg, records)
                    counts = bundle['counts'][step - len(records):step]
                    ce, aux, grad, total, *loads = np.average(records, axis=0, weights=counts)
                    tokens, increment = step * TOKENS, int(counts.sum())
                    lr = stepper.rates[step - 1]
                    extra = dict(grad_norm=float(grad), objective=float(total),
                                 **dict(zip(names, map(float, loads), strict=True)))
                    events.log(step, tokens, increment, float(ce), lr, extra=extra,
                               guide={'balance': (float(aux), cfg['lb'])})
                    blocks.append(dict(step=step, tokens=tokens, increment=increment, ce=float(ce), aux=float(aux),
                                       lr=lr, update_wall_seconds=elapsed, train_step_seconds=elapsed / len(records),
                                       controller_seconds=controller_seconds, **extra))
                    history.extend(records.tolist())
                    pending.clear()
                    events.tb.flush()
                    print(out.name, step, tokens, float(ce), elapsed, flush=True)
                if audit is not None:
                    audit['controller_seconds'] = controller_seconds
                    dynamics.append(audit)
                    u.save(out / 'dynamics.json', dynamics)
                if spec['pilot'] and step == 4:
                    staged_snapshot = native_snapshot(model, opt)
                if step in eval_steps:
                    assess(step)
                if step in checkpoint_steps:
                    name = 'final.pt' if step == stop else f'step{step}.pt'
                    save_checkpoint(out / name, model, opt, cfg, spec, step)
                    paths[name] = dict(step=step, tokens=step * TOKENS, sha256=u.sha(out / name))
                if not pending:
                    torch.cuda.synchronize(device)
                    tick = perf_counter()
    finally:
        events.close()
    assert not pending and len(history) == stepper.count == stop and stepper.g is not None
    assert sum(row['increment'] for row in blocks) == stop * TOKENS
    assert len(dynamics) == (0 if stage is None else stop // block)
    if stage is None:
        u.save(out / 'dynamics.json', dynamics)
    if spec['pilot']:
        first, second = dynamics
        assert all(h['alpha_used'] == 0. and h['alpha_next'] == 1. for h in first['heads'])
        assert all(h['alpha_used'] == 1. for h in second['heads'])
        assert any(row['norm'] > 0. for row in second['weight_differences']['q'])
    columns = ['ce', 'balance', 'grad_norm', 'loss', *names]
    np.savez_compressed(out / 'updates.npz', rows=np.asarray(history), columns=columns,
                        steps=np.arange(1, stop + 1), count=bundle['counts'][:stop], lr=stepper.rates[:stop])
    u.save(out / 'blocks.json', blocks)
    event_check = engine.verify_events(out, stop, stop * TOKENS, cfg['lb'], initial=0)
    peak = dict(allocated=torch.cuda.max_memory_allocated(device), reserved=torch.cuda.max_memory_reserved(device))
    del stepper
    x = (bundle['x'][stop] if stop < END else
         torch.as_tensor(held[:e70.BATCH, :-1].astype(np.int64), device=device))
    verified = audit_reload(out / 'final.pt', paths['final.pt']['sha256'], model, opt, x, cfg, spec, stop)
    total_parameters = sum(p.numel() for p in model.parameters())
    work = dict(shared_layer_positions=model.depth * TOKENS, forked_layer_positions=0, lm_head_positions=TOKENS,
                extra_projection_positions=0 if stage is None else TOKENS)
    del model, opt, stage
    comparison = None
    if spec['pilot']:
        comparison = native_pilot(cfg, bundle, fingerprint, staged_snapshot, torch.as_tensor(history[:4]))
        u.save(out / 'pilot_native.json', comparison)
        print(out.name, 'native comparison', comparison, flush=True)
    return dict(start=0, end=stop, updates=stop, targets=stop * TOKENS, initial_fingerprint=fingerprint,
                fork_copy=copied, checkpoints=paths, events=event_check, reload=verified, peak_bytes=peak,
                total_parameters=total_parameters, work_per_update=work, cuda_graph_capture_call=4,
                work_total={key: value * stop for key, value in work.items()}, pilot_native=comparison,
                dynamics=dict(file='dynamics.json', sha256=u.sha(out / 'dynamics.json'), windows=len(dynamics)))


def run(tag, spec, replay_path=None):
    import datasets_plus
    import events
    import nat_data
    import per_layer
    import pyramid
    import real_data
    import telemetry
    import terms
    import transfer_data
    import util

    assert tag.isidentifier() and (replay_path is not None) == (spec['policy'] == 'replay')
    out = u.ROOT / 'analysis' / tag
    assert not out.exists(), out
    parent_cfg, _, fingerprint, stream, sources = e99.parent_inputs(dict(parent=spec['parent'], start=0))
    cfg = model_config(parent_cfg, spec['width'])
    eval_steps, _ = schedule(spec)
    replay, replay_source = None, None
    if replay_path is not None:
        path = Path(replay_path).resolve()
        digest = u.sha(path)
        replay_bytes = path.read_bytes()
        replay = base.validate_replay(json.loads(replay_bytes), spec['stop'] // spec['block'], cfg['arch']['heads'])
        assert u.sha(path) == digest
        replay_source = dict(path=str(path), sha256=digest, file='replay.json')
    corpus = Path(sources['corpus']['path'])
    parent = Path(sources['parent']['path'])
    train, dev, groups = (np.load(corpus / name, allow_pickle=False, mmap_mode='r')
                          for name in ('train.npy', 'dev.npy', 'groups.npy'))
    order = np.load(parent / 'row_order.npy', allow_pickle=False)
    np.testing.assert_array_equal(order, e70.row_order(e70.ROWS))
    assert groups.shape == (cfg['arch']['vocab'],)
    words, held = e99.ordered_documents(train, dev, groups, order, stream)
    out.mkdir(exist_ok=False)
    if replay_source is not None:
        artifact = out / replay_source['file']
        artifact.write_bytes(replay_bytes)
        assert u.sha(artifact) == replay_source['sha256']
    code = e70.snapshot(out, u, (u, util, engine, datasets_plus, events, nat_data, per_layer, pyramid,
                                real_data, telemetry, terms, transfer_data, e99, e99.fork, base, query, query.e101))
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e103_train.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    u.save(out / 'config.json', cfg)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    stream_ctx = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    with torch.cuda.stream(stream_ctx):
        bundle = e99.batches(words, device)
        tail = torch.as_tensor(groups >= 2, device=device)
        result = train_run(out, cfg, spec, fingerprint, bundle, held, groups, tail, replay)
    torch.cuda.synchronize(device)
    for binding in sources.values():
        e99.check_binding(binding)
    if replay_source is not None:
        assert u.sha(Path(replay_source['path'])) == u.sha(out / replay_source['file']) == replay_source['sha256']
    for name, digest in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    settings = dict(command=sys.orig_argv, stage=spec, replay=replay_source, stream=stream,
                    initial_fingerprint=result['initial_fingerprint'], e70_initial_fingerprint=fingerprint,
                    evaluation_batch=e70.BATCH, evaluation_coordinates=eval_steps, lr_horizon=END,
                    model_precision='BF16 autocast and native engine CE. DEV uses the E99 FP32 decomposition.',
                    accounting='One attention per layer and one vocabulary projection per input position. Controller time is included in the update blocks. Pilot native work is separate.',
                    torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda)
    u.save(out / 'settings.json', settings)
    u.save(out / 'finish.json', result)
    kind = 'pilot' if spec['pilot'] else 'train' if spec['stop'] == END else 'short'
    u.seal(out, dict(kind=f'v5_e103_query_{kind}', settings=settings, sources=sources, code=code, finish=result))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', required=True, choices=e99.PARENTS)
    parser.add_argument('--policy', required=True, choices=POLICIES)
    parser.add_argument('--rule', default='learned', choices=query.RULES)
    parser.add_argument('--layer', type=int, default=5, choices=range(1, 7))
    parser.add_argument('--trigger', type=int, default=1536)
    parser.add_argument('--width', type=int, default=256, choices=WIDTHS)
    parser.add_argument('--stop', type=int, default=END, choices=STOPS)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--replay', type=Path)
    args = parser.parse_args(argv)
    spec = options(args.parent, args.policy, args.rule, layer=args.layer, trigger=args.trigger,
                   pilot=args.pilot, stop=args.stop, width=args.width)
    return run(args.tag, spec, args.replay)


if __name__ == '__main__':
    main()
