"""Continue the E112 factual trajectories with a co-decayed evaluation residue."""
import argparse
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import e112_guard as guard


lock, start, u = guard.lock, guard.start, guard.u
review, engine, e99 = lock.review, start.engine, start.e99
measure = lock.measure
GROUPS = ('VO_FFN', 'QK', 'VO', 'FFN', 'V', 'O', 'all', 'lm_head', 'body')


def schedule(pilot):
    return (1, 8, (1, 8)) if pilot else (32, 2048, (32, 128, 256, 1024, 2048))


def intervals(plan):
    k, stop, points = plan
    reports = review.review.report_points((stop, points, points, ()))
    bounds = (k, *(local for local in reports if local > k))
    return tuple(zip(bounds[:-1], bounds[1:], strict=True))


def jobs(policy, group):
    assert policy in guard.POLICIES and group in GROUPS
    return tuple(dict(arm=arm, policy=policy, group=group) for arm in lock.WORLDS)


@torch.no_grad()
def forward(model, x, cfg):
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=cfg['bf16']):
        return model(x)


def readouts(model, context, tail):
    training = model.training
    with review.swap.full_precision():
        facts = review.swap.measure(model, context['arrays'], batch=start.e70.BATCH, last=True, bf16=False)
    dev, buckets = e99.evaluate(model, context['held'], context['groups'], tail, context['spec'],
                                batch=start.e70.BATCH, bf16=context['cfg']['bf16'])
    assert model.training == training
    return facts, {key: np.asarray(dev[key]) for key in review.DEV_FIELDS}, buckets


def compare_lock(context, arm, local, facts, dev):
    archived = measure.read_archive(context, arm, local, 'facts')
    report = dict(facts=start.restore.compare_eval(facts, archived))
    if local in context['settings']['natural_dev_local_steps']:
        archived = measure.read_archive(context, arm, local, 'dev')
        for key in review.DEV_FIELDS[1:]:
            assert dev[key].dtype == archived[key].dtype, key
            np.testing.assert_array_equal(dev[key], archived[key])
        report['dev'] = start.restore.compare_eval(dev, archived)
    return report


def save_readouts(out, context, local, facts, dev, *, base=False):
    step, tokens = start.coordinate(context['at'], local)
    clock = dict(local=local, step=step, tokens=tokens)
    fact_file = 'base_facts.npz' if base else f'facts_{local}.npz'
    dev_file = 'base_dev.npz' if base else f'dev_{local}.npz'
    arrays = context['arrays']
    np.savez_compressed(out / fact_file, **clock, candidate_order=lock.WORLDS,
                        **{key: arrays[key] for key in review.review.FACT_KEYS}, **facts)
    np.savez_compressed(out / dev_file, **clock, **dev)


def assess(out, context, tail, isolate, local, events):
    device = tail.device
    torch.cuda.synchronize(device)
    tick = perf_counter()
    with isolate.effective(local - context['k']) as model:
        torch.cuda.synchronize(device)
        enter_seconds = perf_counter() - tick
        facts, dev, buckets = readouts(model, context, tail)
        torch.cuda.synchronize(device)
        tick = perf_counter()
    torch.cuda.synchronize(device)
    exit_seconds = perf_counter() - tick
    save_readouts(out, context, local, facts, dev)
    step, tokens = start.coordinate(context['at'], local)
    for bucket, values in buckets.items():
        for key in e99.METRICS:
            if values[key] is not None:
                events.tb.add_scalar(f'validation/{bucket}/{key}', values[key], tokens)
    return facts, dev, dict(local=local, step=step, tokens=tokens, buckets=buckets,
                            merge_wall_seconds=enter_seconds, restore_wall_seconds=exit_seconds)


def save_artifact(root, path, state):
    start.save_state(path, state)
    return dict(file=str(path.relative_to(root)), sha256=u.sha(path))


def restore_guard(root, receipt, model, opt, *, arm, checkpoint):
    path = root / receipt['file']
    assert u.sha(path) == receipt['sha256']
    state = torch.load(path, map_location='cpu', weights_only=True)
    return guard.Guard.from_state_dict(model, opt, state, arm=arm, checkpoint=checkpoint)


def save_final(out, context, arm, isolate, stop, x, probe):
    model, opt = isolate.model, isolate.opt
    cfg, at = context['cfg'], context['at']
    origin = context['arms'][arm]['checkpoint']
    h = stop - context['k']
    root = out.parent
    guard_receipt = save_artifact(root, out / 'guard.pt', isolate.state_dict(h))
    device = x.device
    torch.cuda.synchronize(device)
    tick = perf_counter()
    with isolate.effective(h):
        weights = engine.snapshot(model.state_dict())
    torch.cuda.synchronize(device)
    premerge = perf_counter() - tick
    effective = save_artifact(root, out / 'effective.pt', weights)
    del weights
    with isolate.effective(h):
        expected = forward(model, x, cfg)
    path = out / 'final.pt'
    checkpoint = start.save_pulse(path, model, opt, cfg, origin_step=at, arm=arm, review_steps=stop,
                                  active_count=origin['active_count'])
    reload = start.verify_reload(path, checkpoint, model, opt, cfg, x)
    reload['logits_batch'] = probe
    restored, restored_opt, saved = start.load_pulse(path, sha256=checkpoint['sha256'])
    restored.train(model.training)
    restored_guard = restore_guard(root, guard_receipt, restored, restored_opt, arm=arm, checkpoint=origin)
    with restored_guard.effective(h):
        guard._exact(forward(restored, x, cfg), expected)
        effective_path = root / effective['file']
        assert u.sha(effective_path) == effective['sha256']
        guard._exact(engine.snapshot(restored.state_dict()),
                     torch.load(effective_path, map_location='cpu', weights_only=True))
    guard._exact(engine.snapshot(restored.state_dict()), saved['model'])
    return dict(checkpoint=checkpoint, checkpoint_file=str(path.relative_to(root)), guard=guard_receipt,
                effective=effective, reload=reload, effective_reload=dict(exact=True, logits_batch=probe),
                premerge_snapshot_wall_seconds=premerge)


def train_arm(out, context, bundle, active, tail, plan, job):
    k, stop, _ = plan
    arm, policy, group = (job[key] for key in ('arm', 'policy', 'group'))
    cfg, at = context['cfg'], context['at']
    device = tail.device
    _, initial = start.coordinate(at, k)
    first, _ = start.coordinate(at, k)
    step, tokens = start.coordinate(at, stop)
    out.mkdir()
    u.save(out / 'config.json', cfg)
    model, opt, increment, lock_reload = guard.load_arm(context, arm, policy=policy)
    checkpoint = lock_reload['checkpoint']
    assert guard.group_definitions(model) == context['definitions']
    before_model, before_opt, before_rng = start.live_state(model, opt)
    expected = forward(model, bundle['x'][k], cfg)
    torch.cuda.synchronize(device)
    tick = perf_counter()
    isolate = guard.Guard(model, opt, arm=arm, checkpoint=checkpoint, policy=policy, group=group,
                          increment=increment, lr=start.LR)
    torch.cuda.synchronize(device)
    split_seconds = perf_counter() - tick
    del increment
    initial_forward = isolate.audit_initial(bundle['x'][k], expected, bf16=cfg['bf16'])
    with isolate.effective(0):
        guard._exact(engine.snapshot(model.state_dict()), before_model)
    _, current_opt, current_rng = start.live_state(model, opt)
    guard._exact(current_opt, before_opt)
    guard._exact(current_rng, before_rng)
    assert model.training
    del before_model, before_opt, before_rng, current_opt, current_rng, expected
    events = engine.tensorboard(out)
    events.prev = initial
    names = [f'layer{i}_load{j}' for i in range(model.depth) for j in range(model.experts)]
    counts = bundle['counts']
    history, blocks, curve = [], [], []
    peak_allocated, peak_reserved = 0, 0
    try:
        facts, dev, row = assess(out, context, tail, isolate, k, events)
        curve.append(row)
        parent_comparison = compare_lock(context, arm, k, facts, dev)
        del facts, dev
        u.save(out / 'parent_comparison.json', parent_comparison)
        with patch.object(engine, 'iteration', review.common.iteration_for('mixed')), \
                patch.object(engine, 'rate', lambda *_: start.LR):
            stepper = engine.Steps(cfg, model, opt, bundle, bundle['steps'])
            for lo, hi in intervals(plan):
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                tick = perf_counter()
                pending = [stepper(index) for index in range(lo, hi)]
                torch.cuda.synchronize(device)
                seconds = perf_counter() - tick
                peak_allocated = max(peak_allocated, torch.cuda.max_memory_allocated(device))
                peak_reserved = max(peak_reserved, torch.cuda.max_memory_reserved(device))
                rows = torch.stack(pending).cpu().numpy().astype(np.float64)
                del pending
                block = review.log_block(events, cfg, names, rows, counts[lo:hi], active[lo:hi], at, hi, seconds)
                blocks.append(block)
                history.append(rows)
                print(out.parent.name, arm, policy, group, hi, block['step'], block['tokens'], block['ce'],
                      seconds, flush=True)
                if hi in plan[2]:
                    _, _, row = assess(out, context, tail, isolate, hi, events)
                    curve.append(row)
                events.tb.flush()
    finally:
        events.close()
    assert stepper.count == stop - k and stepper.g is not None and model.training
    del stepper
    assert [row['local'] for row in curve] == list(plan[2])
    assert sum(block['increment'] for block in blocks) == tokens - initial
    assert sum(block['active_count'] for block in blocks) == int(active[k:stop].sum()) == tokens - initial
    np.savez_compressed(out / 'updates.npz', rows=np.concatenate(history), steps=np.arange(first + 1, step + 1),
                        columns=['ce', 'balance', 'grad_norm', 'loss', *names], count=counts[k:stop],
                        active_count=active[k:stop], lr=np.full(stop - k, start.LR))
    u.save(out / 'blocks.json', blocks)
    u.save(out / 'curve.json', curve)
    event = engine.verify_events(out, step, tokens, cfg['lb'], initial=initial)
    facts, dev, _ = readouts(model, context, tail)
    save_readouts(out, context, stop, facts, dev, base=True)
    del facts, dev
    if stop < bundle['steps']:
        x, probe = bundle['x'][stop], 'next_review'
    else:
        x = torch.as_tensor(context['held'][:start.e70.BATCH, :-1].astype(np.int64), device=device)
        probe = 'first_dev'
    artifacts = save_final(out, context, arm, isolate, stop, x, probe)
    result = dict(**job, **artifacts, start_local=k, end_local=stop, start_step=first, step=step,
                  start_tokens=initial, tokens=tokens, updates=stop - k, target_slots=tokens - initial,
                  events=event, lock_reload=lock_reload, initial_forward=initial_forward,
                  initial_state_audit=dict(effective_weights_exact=True, adamw_exact=True, rng_exact=True),
                  parent_comparison='parent_comparison.json', guard_metrics=isolate.metrics(),
                  split_wall_seconds=split_seconds, update_wall_seconds=sum(block['update_wall_seconds'] for block in blocks),
                  peak_training_bytes=dict(allocated=peak_allocated, reserved=peak_reserved),
                  cuda_graph_capture_call=4, cuda_graph_capture_local=k + 4,
                  base_facts='base_facts.npz', base_dev='base_dev.npz')
    u.save(out / 'finish.json', result)
    return result


def snapshot_code(out):
    code = lock.snapshot_code(out)
    script = Path(__file__).resolve()
    guard_path = Path(guard.__file__).resolve()
    for path in (script, script.with_name('test_e112_train.py'), guard_path, guard_path.with_name('test_e112_guard.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return code


def run(tag, parent, policy, group, pilot):
    assert tag.isidentifier() and parent.isidentifier()
    home = u.ROOT / 'analysis'
    out = home / tag
    assert not out.exists(), out
    context = guard.open_lock(home / parent)
    plan, work = schedule(pilot), jobs(policy, group)
    k, stop, points = plan
    assert context['pilot'] == pilot and context['k'] == k
    cfg, at = context['cfg'], context['at']
    seed = context['settings']['random_seed']
    first, initial = start.coordinate(at, k)
    step, tokens = start.coordinate(at, stop)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    settings = dict(command=sys.orig_argv, parent=parent, policy=policy, group=group, pilot=pilot, mode='mixed',
                    jobs=work, origin_step=at, coordinate=start.COORDINATE, start_local=k, end_local=stop,
                    start_step=first, step=step, start_tokens=initial, tokens=tokens, target_slots=tokens - initial,
                    evaluation_local_steps=points, candidate_order=lock.WORLDS, lr=start.LR, lb=start.LB,
                    random_seed=seed, residue_seed=111, stream_sha256=context['settings']['stream_sha256'],
                    dev_sha256=context['settings']['dev_sha256'], group_members=context['definitions'][group],
                    precision=dict(train='Native BF16 autocast and FP32 CE', facts='FP32 with TF32 disabled',
                                   dev='Native E99 BF16'),
                    timing='Synchronized update wall time includes graph capture. Evaluation and persistence are outside training intervals.',
                    deployment='effective.pt contains premerged model weights. Resume from final.pt with guard.pt.',
                    environment=dict(torch=str(torch.__version__), numpy=np.__version__, python=sys.version,
                                     cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                                     gpu=torch.cuda.get_device_name(device),
                                     lock_torch=context['lock_settings']['environment']['torch'],
                                     review_torch=context['settings']['environment']['torch'],
                                     matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                                     cudnn_tf32=torch.backends.cudnn.allow_tf32))
    out.mkdir(exist_ok=False)
    code = snapshot_code(out)
    u.save(out / 'config.json', cfg)
    u.save(out / 'settings.json', settings)
    side_stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    with torch.cuda.stream(side_stream):
        bundle, active = review.review.pack_stream(context['rows'], context['groups'], 'mixed', device, seed,
                                                   context['labels'])
        tail = torch.as_tensor(context['groups'] >= 2, device=device)
        arms = {job['arm']: train_arm(out / job['arm'], context, bundle, active, tail, plan, job) for job in work}
    torch.cuda.synchronize(device)
    registered = arms['Y']
    os.link(out / registered['checkpoint_file'], out / 'final.pt')
    assert u.sha(out / 'final.pt') == registered['checkpoint']['sha256']
    for binding in context['bindings'].values():
        e99.check_binding(binding)
    for name, digest in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    finish = dict(arms=arms, registration_arm='Y', checkpoint=registered['checkpoint'],
                  checkpoint_file='final.pt', guard=registered['guard'], effective=registered['effective'])
    u.save(out / 'finish.json', finish)
    u.seal(out, dict(kind='v5_e112_train_pilot' if pilot else 'v5_e112_train', settings=settings,
                     sources=context['bindings'], finish=finish, code=code))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', required=True)
    parser.add_argument('--policy', required=True, choices=guard.POLICIES)
    parser.add_argument('--group', required=True, choices=GROUPS)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args(argv)
    return run(args.tag, args.parent, args.policy, args.group, args.pilot)


if __name__ == '__main__':
    main()
