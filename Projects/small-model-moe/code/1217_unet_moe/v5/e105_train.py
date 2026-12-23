"""Train native and E105 post-AdamW writers on the sealed E70 stream."""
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

import e103_train as base
import e105_write as write
from telemetry import store_rng


engine, e99, e70 = base.engine, base.e99, base.e70
END, BLOCK, TOKENS = base.END, base.BLOCK, base.TOKENS
POLICIES = ('native', 'fixed', 'always', 'tied', 'replay')


def options(parent, mode, *, part='q', layer=5, policy='fixed', trigger=1536, head=0,
            strength=.5, adjustment='rotate', width=256, pilot=False, stop=END):
    assert parent in e99.PARENTS and policy in POLICIES and mode in write.MODES
    assert part in write.PARTS and adjustment in write.ADJUSTMENTS and 0. <= strength <= .9
    assert 1 <= layer <= 6 and width in base.WIDTHS and stop in base.STOPS
    assert 0 <= head <= width // 64
    block = 4 if pilot else BLOCK
    assert 0 <= trigger <= END and trigger % block == 0
    if policy == 'replay':
        assert head == 0 and trigger == 1536
    if pilot:
        assert (policy, trigger, stop) == ('fixed', 4, END) and strength > 0.
        stop = 8
    return dict(parent=parent, start=0, mode=mode, part=part, layer=layer - 1, policy=policy,
                trigger=trigger, head=head, strength=strength, adjustment=adjustment, width=width,
                pilot=pilot, block=block, stop=stop)


def set_alpha(writer, spec, completed, override=None):
    policy = spec['policy']
    if policy == 'replay' and completed:
        writer.alpha.copy_(writer.alpha.new_tensor(override))
    else:
        level = float(policy == 'always' or (policy == 'fixed' and completed >= spec['trigger']))
        writer.alpha.fill_(level if spec['head'] == 0 else 0.)
        if spec['head']:
            writer.alpha[spec['head'] - 1].fill_(level)


def attach(model, opt, cfg, spec):
    if spec['policy'] == 'native':
        return None
    writer = write.attach(model, opt, spec['layer'], spec['part'], cfg['arch']['vocab'], spec['mode'],
                          spec['strength'], adjustment=spec['adjustment'])
    set_alpha(writer, spec, 0)
    return writer


class WindowAudit:
    """Device-side maxima over actual stored parameter displacements."""

    def __init__(self, writer):
        self.maximum = writer.alpha.new_zeros((4, writer.heads))
        self.inactive_change = torch.zeros_like(writer.alpha, dtype=torch.long)

    def wrap(self, rewrite):
        @torch.no_grad()
        def audited(writer, weight, before, *args):
            origin = before.float().reshape(writer.heads, -1)
            native_weight = weight.detach().clone()
            native = native_weight.float().reshape_as(origin) - origin
            native_norm = native.norm(dim=1)
            rewrite(writer, weight, before, *args)
            actual = weight.float().reshape_as(origin) - origin
            error = (actual.norm(dim=1) - native_norm).abs()
            positive = native_norm > 0
            relative = error / torch.where(positive, native_norm, 1.)
            bound = 32 * torch.finfo(weight.dtype).eps * (origin.norm(dim=1) + native_norm)
            inactive = ((weight != native_weight).reshape_as(origin).any(dim=1) & (writer.alpha == 0))
            self.inactive_change.add_(inactive)
            values = torch.stack((error, relative, (error - bound).clamp_min(0), (actual - native).norm(dim=1)))
            self.maximum.copy_(self.maximum.maximum(values))
        return audited

    @torch.no_grad()
    def close(self, writer, spec, step, tokens, override=None):
        report = writer.close_window()
        assert report['completed_steps'] == step and report['steps'] == spec['block']
        assert report['tokens'] == tokens and 0 <= report['covered_tokens'] <= tokens
        assert 0 <= report['repeated_tokens'] <= tokens
        assert not self.inactive_change.any()
        errors = self.maximum.T.tolist()
        set_alpha(writer, spec, step, override)
        for row, (absolute, relative, excess, change), next_alpha, active in zip(
                report['heads'], errors, writer.alpha.tolist(), writer.active_steps.tolist(), strict=True):
            used = row.pop('alpha_next')
            assert 0 <= row['active_steps'] <= report['steps'] and row['cumulative_active_steps'] == active
            if used == 0.:
                assert row['active_steps'] == 0 and change == 0.
            if spec['adjustment'] == 'rotate':
                assert excess == 0., (step, absolute, relative, excess)
            row.update(alpha_used=used, alpha_next=next_alpha, step_norm_error_max_abs=absolute,
                       step_norm_error_max_relative=relative, write_change_max=change)
        self.maximum.zero_()
        self.inactive_change.zero_()
        return report


def load_checkpoint(path, *, sha256):
    """Reconstruct the native model and optional writer before restoring state."""
    assert u.sha(path) == sha256
    saved = torch.load(path, map_location='cpu', weights_only=False)
    cfg, spec, step = saved['config'], saved['stage_config'], saved['step']
    assert saved['coordinate'] == e70.COORDINATE
    assert (saved['data_cursor'], saved['tokens']) == (step, step * TOKENS)
    model, opt = engine.make_model(cfg)
    writer = attach(model, opt, cfg, spec)
    model.load_state_dict(saved['model'], strict=True)
    opt.load_state_dict(saved['optimizer'])
    for group in opt.param_groups:
        group['lr'] = group['lr'].to(group['params'][0].device)
    if writer is not None:
        assert writer.steps.item() == step and writer.window_steps.item() == 0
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
    assert set(restored_opt.state) == set(restored.parameters())
    for group in restored_opt.param_groups:
        e99.exact_tree(group['lr'], group['lr'].new_tensor(engine.rate(cfg, stop, END)).mul_(group['scale']))
        for param in group['params']:
            slot = restored_opt.state[param]
            assert slot['step'].item() == stop and torch.isfinite(param).all()
            assert all(torch.isfinite(value).all() for value in slot.values())
    restored.eval()
    training = model.training
    model.eval()
    try:
        with torch.autocast(device, dtype=torch.bfloat16, enabled=cfg['bf16']):
            e99.exact_tree(restored(x), model(x))
    finally:
        model.train(training)
    alpha = None if spec['policy'] == 'native' else restored.writer.alpha.tolist()
    return dict(step=stop, data_cursor=stop, tokens=stop * TOKENS, exact=True, alpha=alpha,
                logits_batch='next_train' if stop < END else 'first_dev')


def train_run(out, cfg, spec, e70_fingerprint, bundle, held, groups, tail, replay):
    stop, block = spec['stop'], spec['block']
    eval_steps, checkpoints = base.schedule(spec)
    model, opt = engine.make_model(cfg)
    fingerprint = engine.fingerprint(model)
    if spec['width'] == 256:
        assert fingerprint == e70_fingerprint
    model.train()
    writer = attach(model, opt, cfg, spec)
    assert engine.fingerprint(model) == fingerprint
    monitor = WindowAudit(writer) if writer is not None else None
    rewrite = write.Writer.rewrite if monitor is None else monitor.wrap(write.Writer.rewrite)
    iteration = engine.iteration if writer is None else write.iteration
    stepper = engine.Steps(cfg, model, opt, bundle, END)
    events = engine.tensorboard(out)
    device = tail.device
    torch.cuda.reset_peak_memory_stats(device)
    rows, blocks, curve, dynamics, pending = [], [], [], [], []
    paths = {}
    names = [f'layer{i}_load{j}' for i in range(model.depth) for j in range(model.experts)]

    def assess(step):
        arrays, summary = e99.evaluate(model, held, groups, tail, {'rule': 'shared'}, bf16=cfg['bf16'])
        np.savez_compressed(out / f'dev_{step}.npz', step=step, **arrays)
        tokens = step * TOKENS
        curve.append(dict(step=step, tokens=tokens, buckets=summary))
        for bucket, fields in summary.items():
            for key in e99.METRICS:
                if fields[key] is not None:
                    events.tb.add_scalar(f'validation/{bucket}/{key}', fields[key], tokens)
        u.save(out / 'curve.json', curve)
        print(out.name, 'DEV', step, summary['overall']['ce'], flush=True)

    try:
        assess(0)
        torch.cuda.synchronize(device)
        tick = perf_counter()
        with patch.object(engine, 'iteration', iteration), patch.object(write.Writer, 'rewrite', rewrite):
            for step in range(1, stop + 1):
                pending.append(stepper(step - 1))
                if step <= 4:
                    assert (stepper.g is not None) == (step == 4)
                report, controller_seconds = None, 0.
                if writer is not None and step % block == 0:
                    torch.cuda.synchronize(device)
                    control_tick = perf_counter()
                    override = None if replay is None else replay[step // block - 1]
                    report = monitor.close(writer, spec, step, block * TOKENS, override)
                    assert all(slot['step'].item() == step for slot in opt.state.values())
                    torch.cuda.synchronize(device)
                    controller_seconds = perf_counter() - control_tick
                if step == 1 or step % 32 == 0 or report is not None or step in eval_steps:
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
                    rows.extend(records.tolist())
                    pending.clear()
                    events.tb.flush()
                    print(out.name, step, tokens, float(ce), elapsed, flush=True)
                if report is not None:
                    averaged = np.average(np.asarray(rows[step - block:step])[:, :4], axis=0,
                                          weights=bundle['counts'][step - block:step])
                    report.update(controller_seconds=controller_seconds,
                                  **dict(zip(('ce', 'aux', 'grad_norm', 'objective'), map(float, averaged), strict=True)))
                    dynamics.append(report)
                    u.save(out / 'dynamics.json', dynamics)
                if spec['pilot'] and step == 4:
                    staged_snapshot = base.native_snapshot(model, opt)
                if step in eval_steps:
                    assess(step)
                if step in checkpoints:
                    name = 'final.pt' if step == stop else f'step{step}.pt'
                    base.save_checkpoint(out / name, model, opt, cfg, spec, step)
                    paths[name] = dict(step=step, tokens=step * TOKENS, sha256=u.sha(out / name))
                if not pending:
                    torch.cuda.synchronize(device)
                    tick = perf_counter()
    finally:
        events.close()
    assert not pending and len(rows) == stepper.count == stop and stepper.g is not None
    assert sum(row['increment'] for row in blocks) == stop * TOKENS
    assert len(dynamics) == (0 if writer is None else stop // block)
    if writer is None:
        u.save(out / 'dynamics.json', dynamics)
    if spec['pilot']:
        first, second = dynamics
        assert all(row['alpha_used'] == 0. and row['write_change_max'] == 0. for row in first['heads'])
        selected = [row for row in second['heads'] if row['alpha_used'] == 1.]
        assert len(selected) == (model.heads if spec['head'] == 0 else 1)
        assert all(row['active_steps'] > 0 and row['write_change_max'] > 0. for row in selected)
    columns = ['ce', 'balance', 'grad_norm', 'loss', *names]
    np.savez_compressed(out / 'updates.npz', rows=np.asarray(rows), columns=columns,
                        steps=np.arange(1, stop + 1), count=bundle['counts'][:stop], lr=stepper.rates[:stop])
    u.save(out / 'blocks.json', blocks)
    event_check = engine.verify_events(out, stop, stop * TOKENS, cfg['lb'], initial=0)
    peak = dict(allocated=torch.cuda.max_memory_allocated(device), reserved=torch.cuda.max_memory_reserved(device))
    del stepper
    x = bundle['x'][stop] if stop < END else torch.as_tensor(held[:e70.BATCH, :-1].astype(np.int64), device=device)
    verified = audit_reload(out / 'final.pt', paths['final.pt']['sha256'], model, opt, x, cfg, spec, stop)
    total_parameters = sum(p.numel() for p in model.parameters())
    work = dict(shared_layer_positions=model.depth * TOKENS, forked_layer_positions=0, lm_head_positions=TOKENS,
                extra_projection_positions=0, contrast_backward_projection_calls=int(writer is not None),
                contrast_backward_projection_positions=TOKENS if writer is not None else 0)
    del model, opt, writer
    comparison = None
    if spec['pilot']:
        comparison = base.native_pilot(cfg, bundle, fingerprint, staged_snapshot, torch.as_tensor(rows[:4]))
        u.save(out / 'pilot_native.json', comparison)
        print(out.name, 'native comparison', comparison, flush=True)
        assert comparison['exact'], comparison
    return dict(start=0, end=stop, updates=stop, targets=stop * TOKENS, initial_fingerprint=fingerprint,
                fork_copy=None, checkpoints=paths, events=event_check, reload=verified, peak_bytes=peak,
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
    import sae_collect
    import telemetry
    import terms
    import transfer_data
    import util

    assert tag.isidentifier() and (replay_path is not None) == (spec['policy'] == 'replay')
    out = u.ROOT / 'analysis' / tag
    assert not out.exists(), out
    parent_cfg, _, fingerprint, stream, sources = e99.parent_inputs(dict(parent=spec['parent'], start=0))
    cfg = base.model_config(parent_cfg, spec['width'])
    replay, replay_source = None, None
    if replay_path is not None:
        path = Path(replay_path).resolve()
        digest = u.sha(path)
        replay_bytes = path.read_bytes()
        replay = base.base.validate_replay(json.loads(replay_bytes), spec['stop'] // spec['block'], cfg['arch']['heads'])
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
                                real_data, sae_collect, telemetry, terms, transfer_data, e99, e99.fork,
                                base, base.base, base.query, base.query.e101, write))
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e105_train.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    u.save(out / 'config.json', cfg)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    side = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    with torch.cuda.stream(side):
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
                    evaluation_batch=e70.BATCH, evaluation_coordinates=base.schedule(spec)[0], lr_horizon=END,
                    model_precision='BF16 autocast and native CE. FP32 contrast contraction and shadow moments.',
                    accounting='Update time includes contrast extraction, accounting and controller time. Controller wall time is also reported separately. Pilot native updates are separate.',
                    rotate_tolerance='Per-step absolute norm error at most 32 times weight dtype epsilon times the sum of pre-update weight norm and native displacement norm.',
                    torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda)
    u.save(out / 'settings.json', settings)
    u.save(out / 'finish.json', result)
    kind = 'pilot' if spec['pilot'] else 'train' if spec['stop'] == END else 'short'
    u.seal(out, dict(kind=f'v5_e105_write_{kind}', settings=settings, sources=sources, code=code, finish=result))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', required=True, choices=e99.PARENTS)
    parser.add_argument('--mode', required=True, choices=write.MODES)
    parser.add_argument('--part', default='q', choices=write.PARTS)
    parser.add_argument('--layer', type=int, default=5)
    parser.add_argument('--policy', default='fixed', choices=POLICIES)
    parser.add_argument('--trigger', type=int, default=1536)
    parser.add_argument('--head', type=int, default=0)
    parser.add_argument('--strength', type=float, default=.5)
    parser.add_argument('--adjustment', default='rotate', choices=write.ADJUSTMENTS)
    parser.add_argument('--width', type=int, default=256, choices=base.WIDTHS)
    parser.add_argument('--stop', type=int, default=END, choices=base.STOPS)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--replay', type=Path)
    args = vars(parser.parse_args(argv))
    tag, replay = args.pop('tag'), args.pop('replay')
    return run(tag, options(**args), replay)


if __name__ == '__main__':
    main()
