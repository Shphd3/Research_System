"""Replay a sealed E110 mixed trajectory and latch its one-sided AdamW residue."""
import argparse
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import e111_keep as keep
import e111_measure as measure
import e112_residue as residue


review, start, u = keep.review, keep.start, keep.u
engine, e99, pulse = start.engine, start.e99, start.pulse
WORLDS = review.review.WORLDS


def lock_point(context, pilot):
    assert context['pilot'] == pilot and context['settings']['mode'] == 'mixed'
    return 1 if pilot else 32


def read_batch(binding, arm):
    path = Path(binding['path']) / 'pulse_batch.npz'
    assert u.sha(path) == binding['files']['pulse_batch.npz']
    with np.load(path, allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw['candidate_order'], WORLDS)
        x, labels = raw['x'], raw['labels']
        assert x.shape == (start.SLOTS, start.e70.SPAN - 1)
        assert labels.shape == (start.SLOTS, len(WORLDS))
        return dict(x=x, y=labels[:, WORLDS.index(arm)].copy())


def marginal_step(model, opt, batch, device):
    model.train()
    result = residue.compute_marginal(model, {'x': batch['x'], 'y': batch['y']}, device,
                                      micro=start.MICRO, lb=start.LB)
    return pulse.apply_pulse(model, opt, result, lr=start.LR)


def load_factual_and_tracker(context, pulse_settings, arm, device):
    bindings = context['bindings']
    cfg, at = context['cfg'], context['at']
    origin = pulse_settings['origin_checkpoint']
    fingerprint = None
    if at != e99.END:
        stages = u.read(Path(bindings['stage']['path']) / 'stages.json')
        fingerprint = next(stage['fingerprint'] for stage in stages if stage['step'] == at)
    q, opt_q = start.load_origin(Path(origin['path']), origin['sha256'], cfg, context['spec'], at, fingerprint)
    receipt = marginal_step(q, opt_q, read_batch(bindings['pulse'], arm), device)

    # Loading T last restores the factual RNG at the continuation boundary.
    point = context['points'][arm][0]
    checkpoint = {key: value for key, value in point.items() if key not in ('path', 'file')}
    path = Path(point['path'])
    model, opt = review.load_arm(path, checkpoint, cfg)
    factual = u.read(path.with_name('finish.json'))
    assert receipt['count'] == receipt['active_count'] == factual['active_count'] == start.SLOTS
    assert receipt['lr'] == factual['lr'] == start.LR and receipt['aux'] == factual['aux']
    assert [group['scale'] for group in opt_q.param_groups] == [group['scale'] for group in opt.param_groups]
    start.check_optimizer(q, opt_q, checkpoint['step'])
    atoms, unions = keep.delta._group_definitions(model)
    tracker = residue.Tracker((model, opt), (q, opt_q), dict(atoms, **unions))
    del q, opt_q
    receipt['loads'] = receipt['loads'].cpu().tolist()
    return model, opt, tracker, checkpoint, receipt, dict(atomic=atoms, unions=unions)


def check_updates(context, arm, k, actual):
    root = Path(context['bindings']['review']['path'])
    archived = review.review.train.read_npz(root / arm / 'updates.npz')
    first, _ = start.coordinate(context['at'])
    np.testing.assert_array_equal(actual['steps'], np.arange(first + 1, first + k + 1))
    expected = {key: archived[key][:k] for key in ('rows', 'steps', 'count', 'active_count', 'lr')}
    expected['columns'] = archived['columns']
    result = start.restore.compare_eval(actual, expected)
    assert result['exact'], (arm, k, result)
    return result


def check_weights(context, arm, k, actual):
    expected, receipt = keep.load_weights(context, arm, k)
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        other = expected[name]
        assert (value.shape, value.dtype) == (other.shape, other.dtype), name
        assert keep.same_bits(value, other).item(), (arm, k, name)
    return receipt


def reconstruction_audit(native, displacement):
    different, max_abs, elements = 0, 0., 0
    for name, delta in displacement.items():
        value = native[name]
        reconstructed = (value - delta) + delta
        different += int((reconstructed.contiguous().view(torch.int32) !=
                          value.contiguous().view(torch.int32)).sum())
        max_abs = max(max_abs, float((reconstructed.double() - value.double()).abs().max()))
        elements += value.numel()
    return dict(different_elements=different, max_abs=max_abs, elements=elements)


def replay(out, context, arm, model, opt, tracker, bundle, active, k):
    cfg, at = context['cfg'], context['at']
    device = bundle['x'].device
    first, initial = start.coordinate(at)
    last, tokens = start.coordinate(at, k)
    counts = bundle['counts']
    names = [f'layer{i}_load{j}' for i in range(model.depth) for j in range(model.experts)]
    events = engine.tensorboard(out)
    events.prev = initial
    history, blocks, timings = [], [], []
    previous = 0
    try:
        with patch.object(engine, 'iteration', review.common.iteration_for('mixed')), \
                patch.object(engine, 'rate', lambda *_: start.LR):
            stepper = engine.Steps(cfg, model, opt, bundle, bundle['steps'])
            for local in (1,) if k == 1 else (1, 8, k):
                markers = [tuple(torch.cuda.Event(enable_timing=True) for _ in range(3))
                           for _ in range(previous, local)]
                torch.cuda.synchronize(device)
                tick = perf_counter()
                pending = []
                for row, (begin, updated, tracked) in zip(range(previous, local), markers, strict=True):
                    begin.record()
                    pending.append(stepper(row))
                    updated.record()
                    tracker.update(model, opt)
                    tracked.record()
                torch.cuda.synchronize(device)
                seconds = perf_counter() - tick
                timings.extend((begin.elapsed_time(updated) / 1e3, updated.elapsed_time(tracked) / 1e3)
                               for begin, updated, tracked in markers)
                rows = torch.stack(pending).cpu().numpy().astype(np.float64)
                block = review.log_block(events, cfg, names, rows, counts[previous:local], active[previous:local],
                                         at, local, seconds)
                blocks.append(block)
                history.append(rows)
                events.tb.flush()
                print(out.parent.name, arm, local, block['step'], block['tokens'], block['ce'], seconds, flush=True)
                previous = local
    finally:
        events.close()
    assert previous == stepper.count == k and (stepper.g is not None) == (k >= 4)
    del stepper
    assert sum(block['increment'] for block in blocks) == tokens - initial
    assert sum(block['active_count'] for block in blocks) == int(active[:k].sum()) == tokens - initial
    updates = dict(rows=np.concatenate(history), columns=np.asarray(['ce', 'balance', 'grad_norm', 'loss', *names]),
                   steps=np.arange(first + 1, last + 1), count=counts[:k], active_count=active[:k],
                   lr=np.full(k, start.LR))
    comparisons = check_updates(context, arm, k, updates)
    np.savez_compressed(out / 'updates.npz', **updates)
    u.save(out / 'blocks.json', blocks)
    durations = [dict(step=first + i, native_cuda_seconds=native, tracking_cuda_seconds=tracking)
                 for i, (native, tracking) in enumerate(timings, 1)]
    timing = dict(update_wall_seconds=sum(block['update_wall_seconds'] for block in blocks),
                  native_cuda_seconds=sum(row['native_cuda_seconds'] for row in durations),
                  tracking_cuda_seconds=sum(row['tracking_cuda_seconds'] for row in durations),
                  steps=durations)
    u.save(out / 'timing.json', timing)
    event = engine.verify_events(out, last, tokens, cfg['lb'], initial=initial)
    return dict(updates=comparisons, events=event, timing='timing.json',
                update_wall_seconds=timing['update_wall_seconds'], native_cuda_seconds=timing['native_cuda_seconds'],
                tracking_cuda_seconds=timing['tracking_cuda_seconds'], cuda_graph_capture_call=4 if k >= 4 else None)


def save_increment(out, filename, values):
    path = out / filename
    start.save_state(path, values)
    return dict(file=str(path.relative_to(out.parent)), sha256=u.sha(path),
                tensors=len(values), elements=sum(value.numel() for value in values.values()))


def lock_arm(out, context, settings, arm, bundle, active, k):
    cfg, at = context['cfg'], context['at']
    out.mkdir()
    u.save(out / 'config.json', cfg)
    model, opt, tracker, parent, marginal, definitions = load_factual_and_tracker(
        context, settings, arm, bundle['x'].device)
    result = replay(out, context, arm, model, opt, tracker, bundle, active, k)
    native = engine.snapshot(model.state_dict())
    archived = check_weights(context, arm, k, native)
    displacement = {name: value.cpu() for name, value in tracker.freeze().items()}
    initial = {name: value.cpu() for name, value in tracker.D0.items()}
    metrics = tracker.metrics()
    for fields in metrics.values():
        squared = fields['d0_norm'] ** 2
        fields['projection_coefficient'] = fields['dot'] / squared if squared else None
        fields['signed_projection'] = fields['dot'] / fields['d0_norm'] if squared else None
    u.save(out / 'metrics.json', metrics)
    rebuild = reconstruction_audit(native, displacement)
    del native, tracker
    increments = dict(D0=save_increment(out, 'D0.pt', initial), D=save_increment(out, 'D.pt', displacement))
    path = out / 'final.pt'
    final = start.save_pulse(path, model, opt, cfg, origin_step=at, arm=arm, review_steps=k,
                             active_count=parent['active_count'])
    reload = start.verify_reload(path, final, model, opt, cfg, bundle['x'][0])
    assert (reload['step'], reload['tokens']) == (archived['step'], archived['tokens'])
    result.update(arm=arm, local=k, checkpoint=final, checkpoint_file=str(path.relative_to(out.parent)),
                  parent_checkpoint=parent, archived_weights=archived, weights_exact=True, reload=reload,
                  marginal=marginal, increments=increments, metrics='metrics.json', reconstruction=rebuild)
    u.save(out / 'finish.json', result)
    return result, definitions


def snapshot_code(out):
    code = measure.snapshot_code(out)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e112_lock.py'), Path(residue.__file__).resolve(),
                 script.with_name('test_e112_residue.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return code


def run(tag, parent, pilot):
    assert tag.isidentifier() and parent.isidentifier()
    home = u.ROOT / 'analysis'
    out = home / tag
    assert not out.exists(), out
    context = keep.open_review(home / parent)
    k = lock_point(context, pilot)
    bindings = context['bindings']
    pulse_settings = u.read(Path(bindings['pulse']['path']) / 'settings.json')
    cfg, at = context['cfg'], context['at']
    step, tokens = start.coordinate(at, k)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    settings = dict(command=sys.orig_argv, parent=parent, pilot=pilot, mode='mixed', arms=WORLDS,
                    origin_step=at, origin_checkpoint=pulse_settings['origin_checkpoint'], round_index=pulse_settings['round_index'],
                    local=k, step=step, tokens=tokens, coordinate=start.COORDINATE,
                    lr=start.LR, lb=start.LB, pulse_micro=start.MICRO,
                    stream_sha256=context['settings']['stream_sha256'],
                    recipe=dict(reference='Per-arm empirical label marginal on the same pulse inputs.',
                                trajectory='Native E110 mixed BF16 continuation of the factual pulse.',
                                residue='AdamW moment difference under common subsequent gradients. FP64 recurrence, FP32 latch.',
                                reconstruction='FP32 (T - D) + D compared bitwise and by absolute error with T.'),
                    timing='Synchronized update wall time includes tracking and graph capture. CUDA event intervals bracket each native update and tracker call.',
                    environment=dict(torch=str(torch.__version__), numpy=np.__version__, python=sys.version,
                                     cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                                     gpu=torch.cuda.get_device_name(device),
                                     pulse_torch=pulse_settings['environment']['torch'],
                                     review_torch=context['settings']['environment']['torch']))
    out.mkdir(exist_ok=False)
    code = snapshot_code(out)
    u.save(out / 'config.json', cfg)
    u.save(out / 'settings.json', settings)
    side_stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    arms = {}
    with torch.cuda.stream(side_stream):
        bundle, active = review.review.pack_stream(context['rows'], context['groups'], 'mixed', device,
                                                   context['settings']['random_seed'], context['labels'])
        for arm in WORLDS:
            arms[arm], definitions = lock_arm(out / arm, context, pulse_settings, arm, bundle, active, k)
            u.save(out / arm / 'groups.json', definitions)
    torch.cuda.synchronize(device)
    os.link(out / 'Y' / 'final.pt', out / 'final.pt')
    checkpoint = arms['Y']['checkpoint']
    assert u.sha(out / 'final.pt') == checkpoint['sha256']
    for binding in bindings.values():
        e99.check_binding(binding)
    for name, expected in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == expected
    finish = dict(arms=arms, registration_arm='Y', checkpoint=checkpoint)
    u.save(out / 'finish.json', finish)
    u.seal(out, dict(kind='v5_e112_lock_pilot' if pilot else 'v5_e112_lock', settings=settings,
                     sources=bindings, finish=finish, code=code))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', required=True)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args(argv)
    return run(args.tag, args.parent, args.pilot)


if __name__ == '__main__':
    main()
