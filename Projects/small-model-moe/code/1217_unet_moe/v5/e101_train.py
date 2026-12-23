"""Train a single-read E101 Q/K fork from a sealed E70 initialization."""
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
from torch.nn import functional as F

import e99_train as base
import e101_stage as stage
from telemetry import save_state, store_rng


engine, e70 = base.engine, base.e70
END, BLOCK = base.END, 128
TOKENS_PER_STEP = base.TOKENS_PER_STEP
EVALUATIONS = tuple(sorted({0, *base.EVALUATIONS, 256, 384, 640, 768, 896, 1152, 1408}))


def schedule(pilot):
    """Return stop, controller window size, DEV coordinates and checkpoint coordinates."""
    return (8, 4, (0, 8), (8,)) if pilot else (END, BLOCK, EVALUATIONS, (1536, END))


def options(parent, policy, rule, layer=5, part='qk', trigger=1536, pilot=False):
    stop, block, _, _ = schedule(pilot)
    assert parent in base.PARENTS and 1 <= layer <= 6 and part in base.fork.PARTS
    assert policy in stage.POLICIES and rule in stage.RULES
    assert 0 <= trigger <= stop and trigger % block == 0
    if pilot:
        assert (policy, trigger, rule) == ('fixed', 4, 'learned')
    return dict(parent=parent, start=0, layer=layer - 1, part=part, policy=policy,
                rule=rule, trigger=trigger, block=block, seed=10117, pilot=pilot)


def validate_replay(values, windows, heads):
    assert isinstance(values, list) and len(values) == windows
    for row in values:
        assert isinstance(row, list) and len(row) == heads
        assert all(type(value) in (int, float) and 0 <= value <= 1 for value in row)
    return values


def attach(model, opt, spec, tail):
    return stage.attach_stage(model, opt, spec['layer'], tail, spec['policy'], spec['rule'],
                              start=spec['trigger'], block=spec['block'], part=spec['part'], seed=spec['seed'])


@torch.no_grad()
def forward_audit(model, x, bf16):
    training = model.training
    model.eval()
    try:
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=bf16):
            native = model(x)
            routed = stage.stage_forward(model, x)
        base.exact_tree(routed, native)
    finally:
        model.train(training)
    return dict(exact_logits=True, exact_aux_and_loads=True)


def evaluate(model, words, groups, tail, spec, *, batch=e70.BATCH, bf16=True):
    def predict(active, x, _tail, _spec, _perm):
        return stage.stage_forward(active, x)

    with patch.object(base, 'predict', predict):
        return base.evaluate(model, words, groups, tail, spec, batch=batch, bf16=bf16)


def iteration(cfg, model, opt, x, y, lr, guard=None):
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group['lr'].copy_(lr * group['scale'])
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=cfg['bf16']):
        result = stage.stage_forward(model, x)
        ce = F.cross_entropy(result['logits'].float().flatten(0, 1), y.flatten(), ignore_index=-100)
        aux = result['aux']
        total = ce + cfg['lb'] * aux
    total.backward()
    norm = stage.stage_clip(model)
    opt.step()
    return torch.cat((torch.stack((ce.detach(), aux.detach(), norm, total.detach())),
                      result['loads'].detach().flatten()))


@torch.no_grad()
def close_window(model, step, tokens, never_split, override=None):
    control = model.stage
    result = control.advance(step, override=override)
    start = result['start_step']
    assert result['steps'] == control.block
    assert result['even_steps'] == step // 2 - start // 2
    assert result['odd_steps'] == result['steps'] - result['even_steps']
    assert all(route['tokens'] == tokens for route in result['routes'].values())
    for h, row in enumerate(result['heads']):
        never_split[h] &= row['alpha_used'] == 0.
    attn = model.layers[control.layer].attn
    result['weight_differences'] = {}
    for name, right in model.fork_qk.items():
        left = getattr(attn, f'{name}_proj').weight
        a, b = (weight.float().reshape(control.heads, -1) for weight in (left, right))
        equal = (a == b).all(dim=1).tolist()
        assert all(same for same, tied in zip(equal, never_split, strict=True) if tied)
        delta = (a - b).norm(dim=1).tolist()
        scale = a.norm(dim=1).tolist()
        result['weight_differences'][name] = [
            dict(norm=d, left_norm=n, relative=d / n if n else None, exact_equal=same)
            for d, n, same in zip(delta, scale, equal, strict=True)]
    return result


def save_checkpoint(path, model, opt, cfg, spec, step):
    payload = engine.pack_rng(model, opt, cfg, step, step * TOKENS_PER_STEP)
    payload['stage_config'] = spec
    save_state(path, engine.snapshot(payload))


def load_checkpoint(path, *, sha256):
    """Restore a sealed E101 checkpoint and RNG on the engine's current device."""
    assert u.sha(path) == sha256
    saved = torch.load(path, map_location='cpu', weights_only=False)
    cfg, spec = saved['config'], saved['stage_config']
    assert saved['step'] == saved['data_cursor'] and saved['tokens'] == saved['step'] * TOKENS_PER_STEP
    assert saved['coordinate'] == e70.COORDINATE
    model, opt = engine.make_model(cfg)
    # Load the stored effective membership after attach, including for permute.
    tail = torch.zeros_like(saved['model']['stage.tail'])
    assert tail.shape == (cfg['arch']['vocab'],) and tail.dtype == torch.bool
    control = attach(model, opt, spec, tail)
    assert saved['model']['stage._extra_state'] == control.get_extra_state()
    model.load_state_dict(saved['model'], strict=True)
    opt.load_state_dict(saved['optimizer'])
    for group in opt.param_groups:
        group['lr'] = group['lr'].to(group['params'][0].device)
    assert control.steps.item() == control.window_start.item() == saved['step']
    engine.load_rng(saved['rng'])
    assert u.sha(path) == sha256
    return model, opt, saved


@torch.no_grad()
def audit_reload(path, digest, model, opt, x, cfg, spec, stop):
    device = x.device.type
    expected = engine.snapshot((model.state_dict(), opt.state_dict(), store_rng(device)))
    restored, restored_opt, saved = load_checkpoint(path, sha256=digest)
    assert saved['config'] == cfg and saved['stage_config'] == spec and saved['step'] == stop
    actual = engine.snapshot((restored.state_dict(), restored_opt.state_dict(), store_rng(device)))
    base.exact_tree(actual, expected)
    assert set(restored_opt.state) == set(restored.parameters())
    for group in restored_opt.param_groups:
        lr = group['lr'].new_tensor(engine.rate(cfg, stop, END)).mul_(group['scale'])
        base.exact_tree(group['lr'], lr)
        for param in group['params']:
            assert restored_opt.state[param]['step'].item() == stop
            assert torch.isfinite(param).all()
            assert all(torch.isfinite(slot).all() for slot in restored_opt.state[param].values())
    training = model.training
    model.eval()
    restored.eval()
    try:
        with torch.autocast(device, dtype=torch.bfloat16, enabled=cfg['bf16']):
            base.exact_tree(stage.stage_forward(restored, x), stage.stage_forward(model, x))
    finally:
        model.train(training)
    return dict(step=stop, tokens=saved['tokens'], data_cursor=saved['data_cursor'], exact=True,
                alpha=restored.stage.alpha.tolist(), logits_batch='next_train' if stop < END else 'first_dev')


def train_run(out, cfg, spec, fingerprint, bundle, held, groups, tail, replay):
    stop, block, eval_steps, checkpoint_steps = schedule(spec['pilot'])
    model, opt = engine.make_model(cfg)
    assert engine.fingerprint(model) == fingerprint
    model.train()
    control = attach(model, opt, spec, tail)
    copied = forward_audit(model, bundle['x'][0], cfg['bf16'])
    stepper = engine.Steps(cfg, model, opt, bundle, END)
    events = engine.tensorboard(out)
    device = tail.device
    torch.cuda.reset_peak_memory_stats(device)
    history, blocks, curve, dynamics, pending = [], [], [], [], []
    paths = {}
    never_split = [True] * control.heads
    load_names = [f'layer{i}_load{e}' for i in range(model.depth) for e in range(model.experts)]

    def assess(step):
        arrays, summary = evaluate(model, held, groups, tail, spec, bf16=cfg['bf16'])
        np.savez_compressed(out / f'dev_{step}.npz', step=step, **arrays)
        tokens = step * TOKENS_PER_STEP
        curve.append(dict(step=step, tokens=tokens, buckets=summary))
        for bucket, fields in summary.items():
            for key in base.METRICS:
                if fields[key] is not None:
                    events.tb.add_scalar(f'validation/{bucket}/{key}', fields[key], tokens)
        u.save(out / 'curve.json', curve)
        print(out.name, 'DEV', step, summary['overall']['ce'], flush=True)

    try:
        assess(0)
        torch.cuda.synchronize(device)
        tick = perf_counter()
        with patch.object(engine, 'iteration', iteration):
            for row in range(stop):
                step = row + 1
                pending.append(stepper(row))
                audit = None
                controller_seconds = 0.
                if step % block == 0:
                    torch.cuda.synchronize(device)
                    controller_tick = perf_counter()
                    override = replay[step // block - 1] if replay is not None else None
                    audit = close_window(model, step, block * TOKENS_PER_STEP, never_split, override)
                    torch.cuda.synchronize(device)
                    controller_seconds = perf_counter() - controller_tick
                if step == 1 or step % 32 == 0 or step % block == 0 or step in eval_steps:
                    torch.cuda.synchronize(device)
                    elapsed = perf_counter() - tick
                    records = torch.stack(pending).cpu().numpy().astype(np.float64)
                    engine.check_steps(cfg, records)
                    counts = bundle['counts'][step - len(records):step]
                    ce, aux, grad, total, *loads = np.average(records, axis=0, weights=counts)
                    tokens, increment = step * TOKENS_PER_STEP, int(counts.sum())
                    lr = stepper.rates[row]
                    extra = dict(grad_norm=float(grad), objective=float(total),
                                 **dict(zip(load_names, map(float, loads), strict=True)))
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
                if step in eval_steps:
                    assess(step)
                if step in checkpoint_steps:
                    name = 'final.pt' if step == stop else f'step{step}.pt'
                    save_checkpoint(out / name, model, opt, cfg, spec, step)
                    paths[name] = dict(step=step, tokens=step * TOKENS_PER_STEP, sha256=u.sha(out / name))
                if not pending:
                    torch.cuda.synchronize(device)
                    tick = perf_counter()
    finally:
        events.close()
    assert not pending and len(history) == stepper.count == stop and stepper.g is not None
    assert len(dynamics) == stop // block and sum(row['increment'] for row in blocks) == stop * TOKENS_PER_STEP
    if spec['pilot']:
        first, second = dynamics
        assert all(h['alpha_used'] == 0. and h['alpha_next'] == 1. for h in first['heads'])
        assert all(h['alpha_used'] == 1. for h in second['heads'])
        assert all(any(not head['exact_equal'] for head in rows) for rows in second['weight_differences'].values())
    columns = ['ce', 'balance', 'grad_norm', 'loss', *load_names]
    np.savez_compressed(out / 'updates.npz', rows=np.asarray(history), columns=columns,
                        steps=np.arange(1, stop + 1), count=bundle['counts'][:stop], lr=stepper.rates[:stop])
    u.save(out / 'blocks.json', blocks)
    event_check = engine.verify_events(out, stop, stop * TOKENS_PER_STEP, cfg['lb'], initial=0)
    peak = dict(allocated=torch.cuda.max_memory_allocated(device), reserved=torch.cuda.max_memory_reserved(device))
    del stepper
    audit_x = (bundle['x'][stop] if stop < END else
               torch.as_tensor(held[:e70.BATCH, :-1].astype(np.int64), device=device))
    verified = audit_reload(out / 'final.pt', paths['final.pt']['sha256'], model, opt, audit_x, cfg, spec, stop)
    work = dict(shared_layer_positions=model.depth * TOKENS_PER_STEP, forked_layer_positions=0,
                lm_head_positions=TOKENS_PER_STEP, extra_projection_positions=len(spec['part']) * TOKENS_PER_STEP)
    return dict(start=0, end=stop, updates=stop, targets=stop * TOKENS_PER_STEP, fork_copy=copied,
                checkpoints=paths, events=event_check, reload=verified, peak_bytes=peak,
                total_parameters=sum(p.numel() for p in model.parameters()), work_per_update=work,
                work_total={key: value * stop for key, value in work.items()}, cuda_graph_capture_call=4,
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
    cfg, _, fingerprint, stream, sources = base.parent_inputs(spec)
    stop, block, eval_steps, _ = schedule(spec['pilot'])
    replay, replay_source = None, None
    if replay_path is not None:
        replay_path = Path(replay_path).resolve()
        digest = u.sha(replay_path)
        replay_bytes = replay_path.read_bytes()
        replay = validate_replay(json.loads(replay_bytes), stop // block, cfg['arch']['heads'])
        assert u.sha(replay_path) == digest
        replay_source = dict(path=str(replay_path), sha256=digest, file='replay.json')
    corpus = Path(sources['corpus']['path'])
    parent = Path(sources['parent']['path'])
    train, dev, groups = (np.load(corpus / name, allow_pickle=False, mmap_mode='r')
                          for name in ('train.npy', 'dev.npy', 'groups.npy'))
    order = np.load(parent / 'row_order.npy', allow_pickle=False)
    np.testing.assert_array_equal(order, e70.row_order(e70.ROWS))
    assert groups.shape == (cfg['arch']['vocab'],)
    words, held = base.ordered_documents(train, dev, groups, order, stream)
    out.mkdir(exist_ok=False)
    if replay_source is not None:
        path = out / replay_source['file']
        path.write_bytes(replay_bytes)
        assert u.sha(path) == replay_source['sha256']
    code = e70.snapshot(out, u, (u, util, engine, datasets_plus, events, nat_data, per_layer, pyramid,
                                real_data, telemetry, terms, transfer_data, base, base.fork, stage))
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e101_train.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    settings = dict(command=sys.orig_argv, stage=spec, replay=replay_source, stream=stream,
                    initial_fingerprint=fingerprint, evaluation_batch=e70.BATCH, evaluation_coordinates=eval_steps,
                    model_precision='BF16 autocast, FP32 CE and soft projection mixing',
                    accounting='One attention per layer and one vocabulary projection per input position. Controller time includes window advancement and weight difference checks. Relative weight difference uses the left head norm.',
                    torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda)
    u.save(out / 'config.json', cfg)
    u.save(out / 'settings.json', settings)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    side_stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    with torch.cuda.stream(side_stream):
        bundle = base.batches(words, device)
        tail = torch.as_tensor(groups >= 2, device=device)
        result = train_run(out, cfg, spec, fingerprint, bundle, held, groups, tail, replay)
    torch.cuda.synchronize(device)
    for binding in sources.values():
        base.check_binding(binding)
    for name, digest in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    u.save(out / 'finish.json', result)
    u.seal(out, dict(kind='v5_e101_stage_pilot' if spec['pilot'] else 'v5_e101_stage_train',
                     settings=settings, sources=sources, code=code, finish=result))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', required=True, choices=base.PARENTS)
    parser.add_argument('--policy', required=True, choices=stage.POLICIES)
    parser.add_argument('--rule', required=True, choices=stage.RULES)
    parser.add_argument('--layer', type=int, default=5, choices=range(1, 7))
    parser.add_argument('--part', default='qk', choices=base.fork.PARTS)
    parser.add_argument('--trigger', type=int, default=1536)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--replay', type=Path)
    args = parser.parse_args(argv)
    spec = options(args.parent, args.policy, args.rule, args.layer, args.part, args.trigger, args.pilot)
    return run(args.tag, spec, args.replay)


if __name__ == '__main__':
    main()
