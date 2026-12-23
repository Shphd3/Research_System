"""Continue all four sealed E110 pulse arms on the same E108 stream."""
import argparse
import os
from pathlib import Path
import platform
import shutil
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import e110_start as start


u, e99, e70, engine = start.u, start.e99, start.e70, start.engine
pulse, common, review, swap = start.pulse, start.common, start.review, start.swap
ARMS = pulse.ARMS
LR, LB = start.LR, start.LB
FACT_FIELDS = ('candidate_logits', 'nll', 'log_z', 'margin', 'accuracy_x')
DEV_FIELDS = ('values', 'gold_class', 'metric_names', 'class_names', 'mask_names', 'masks')


def schedule(pilot):
    if pilot:
        return 8, (0, 1, 8), (0, 8), (1,)
    return (common.STEPS, (0, 1, 8, 32, 128, 256, 1024, 2048),
            (0, 32, 256, 1024, 2048), (1, 32, 1024))


def open_parent(root):
    meta, binding = swap.open_complete(root)
    assert meta['kind'] == 'v5_e110_start'
    settings, finish = (u.read(root / f'{name}.json') for name in ('settings', 'finish'))
    assert settings == meta['settings'] and finish == meta['finish']
    at = settings['origin_step']
    assert settings['arms'] == list(ARMS) and settings['target_slots'] == start.SLOTS
    assert (settings['lr'], settings['lb']) == (LR, LB)
    tags = [settings[key] for key in ('parent', 'facts', 'stream')]
    assert all(tag.isidentifier() for tag in tags)
    step, tokens = start.coordinate(at)
    cfg, spec, origin, digest, _, rows, groups, held, arrays, stream, assets = start.open_inputs(
        *(root.parent / tag for tag in tags), at)
    for name, source in meta['sources'].items():
        review.check_reference(assets[name], source)
    assert settings['origin_checkpoint'] == dict(path=str(origin), sha256=digest)
    assert settings['fork_config'] == spec and spec['rule'] == 'shared'
    assert cfg == u.read(root / 'config.json') and cfg['bf16'] and cfg['graph'] and cfg['lb'] == LB
    assert settings['stream_sha256'] == stream['stream_sha256'] and settings['dev_sha256'] == u.digest(held)
    assert settings['first_review_sha256'] == u.digest(rows[:e70.BATCH])
    labels = review.train.read_npz(Path(assets['stream']['path']) / 'labels.npz')
    np.testing.assert_array_equal(labels['counts'], np.full(common.STEPS, e99.TOKENS_PER_STEP))
    assert finish['registration_arm'] == 'Y' and finish['checkpoint'] == finish['arms']['Y']['checkpoint']
    assert set(finish['arms']) == set(ARMS)
    for arm in ARMS:
        record = u.read(root / arm / 'finish.json')
        assert record == finish['arms'][arm] and record['arm'] == arm and record['count'] == start.SLOTS
        assert u.read(root / arm / 'config.json') == cfg
        assert (record['step'], record['tokens']) == (step, tokens)
        expected = start.checkpoint_clock(origin_step=at, arm=arm, review_steps=0,
                                          active_count=record['active_count'])
        assert record['checkpoint'] == dict(expected, sha256=binding['files'][f'{arm}/final.pt'])
        assert record['reload']['exact'] and (record['reload']['step'], record['reload']['tokens']) == (step, tokens)
        for name in (f'facts_{step}.npz', f'dev_{step}.npz'):
            assert f'{arm}/{name}' in binding['files']
    assert binding['files']['final.pt'] == binding['files']['Y/final.pt']
    return cfg, spec, at, rows, groups, held, arrays, stream, labels, finish['arms'], dict(pulse=binding, **assets)


def load_arm(path, checkpoint, cfg):
    model, opt, saved = start.load_pulse(path, sha256=checkpoint['sha256'])
    assert saved['config'] == cfg
    assert start.check_clock(saved) == {key: value for key, value in checkpoint.items() if key != 'sha256'}
    e99.exact_tree(start.live_state(model, opt), (saved['model'], saved['optimizer'], saved['rng']))
    model.train()
    return model, opt


def compare_parent(root, actual_facts, actual_dev, arrays, at):
    step, tokens = start.coordinate(at)
    facts = review.train.read_npz(root / f'facts_{step}.npz')
    dev = review.train.read_npz(root / f'dev_{step}.npz')
    for raw in (facts, dev):
        assert (raw['step'], raw['tokens']) == (step, tokens)
    np.testing.assert_array_equal(facts['candidate_order'], review.WORLDS)
    for key in review.FACT_KEYS:
        np.testing.assert_array_equal(facts[key], arrays[key])
    for key in DEV_FIELDS[1:]:
        np.testing.assert_array_equal(dev[key], actual_dev[key])
    return dict(facts=start.restore.compare_eval(actual_facts, {key: facts[key] for key in FACT_FIELDS}),
                dev=start.restore.compare_eval(actual_dev, {key: dev[key] for key in DEV_FIELDS}))


def log_block(events, cfg, names, records, count, active, at, local, seconds):
    engine.check_steps(cfg, records)
    ce, aux, norm, total, *loads = map(float, np.average(records, axis=0, weights=count))
    step, tokens = start.coordinate(at, local)
    increment = int(count.sum())
    extra = dict(grad_norm=norm, objective=total, active_count=int(active.sum()),
                 **dict(zip(names, loads, strict=True)))
    events.log(step, tokens, increment, ce, LR, extra=extra, guide={'balance': (aux, cfg['lb'])})
    return dict(local=local, step=step, tokens=tokens, increment=increment, ce=ce, aux=aux, lr=LR,
                update_wall_seconds=seconds, train_step_seconds=seconds / len(records), **extra)


def train_arm(out, parent, checkpoint, cfg, spec, at, bundle, active, held, groups, tail, arrays, plan, mode):
    stop, fact_points, dev_points, weight_points = plan
    model, opt = load_arm(parent / 'final.pt', checkpoint, cfg)
    device = tail.device
    out.mkdir()
    u.save(out / 'config.json', cfg)
    events = engine.tensorboard(out)
    events.prev = start.coordinate(at)[1]
    names = [f'layer{i}_load{j}' for i in range(model.depth) for j in range(model.experts)]
    curve, weights, blocks, history = [], {}, [], []

    def assess(local):
        step, tokens = start.coordinate(at, local)
        if local in fact_points:
            with swap.full_precision():
                measured = swap.measure(model, arrays, batch=e70.BATCH, last=True, bf16=False)
            np.savez_compressed(out / f'facts_{local}.npz', local=local, step=step, tokens=tokens,
                                candidate_order=review.WORLDS, **{key: arrays[key] for key in review.FACT_KEYS},
                                **measured)
        if local in dev_points:
            dev, summary = e99.evaluate(model, held, groups, tail, spec, batch=e70.BATCH, bf16=cfg['bf16'])
            np.savez_compressed(out / f'dev_{local}.npz', local=local, step=step, tokens=tokens, **dev)
            curve.append(dict(local=local, step=step, tokens=tokens, buckets=summary))
            for bucket, values in summary.items():
                for key in e99.METRICS:
                    if values[key] is not None:
                        events.tb.add_scalar(f'validation/{bucket}/{key}', values[key], tokens)
        if local == 0:
            u.save(out / 'parent_comparison.json', compare_parent(parent, measured, dev, arrays, at))
        if local in weight_points:
            path = out / f'weights_{local}.pt'
            start.save_state(path, engine.snapshot(model.state_dict()))
            weights[path.name] = dict(local=local, step=step, tokens=tokens, sha256=u.sha(path))

    counts = bundle['counts']
    peak_allocated, peak_reserved = 0, 0
    try:
        assess(0)
        with patch.object(engine, 'iteration', common.iteration_for(mode)), patch.object(engine, 'rate', lambda *_: LR):
            stepper = engine.Steps(cfg, model, opt, bundle, bundle['steps'])
            previous = 0
            for local in review.report_points(plan):
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                tick = perf_counter()
                pending = [stepper(row) for row in range(previous, local)]
                torch.cuda.synchronize(device)
                seconds = perf_counter() - tick
                peak_allocated = max(peak_allocated, torch.cuda.max_memory_allocated(device))
                peak_reserved = max(peak_reserved, torch.cuda.max_memory_reserved(device))
                records = torch.stack(pending).cpu().numpy().astype(np.float64)
                del pending
                if mode == 'zero':
                    assert (records[:, 0] == 0.).all()
                block = log_block(events, cfg, names, records, counts[previous:local], active[previous:local],
                                  at, local, seconds)
                blocks.append(block)
                history.append(records)
                events.tb.flush()
                print(out.name, mode, local, block['step'], block['tokens'], block['ce'], seconds, flush=True)
                assess(local)
                previous = local
    finally:
        events.close()
    assert previous == stepper.count == stop and stepper.g is not None
    del stepper
    first, initial = start.coordinate(at)
    step, tokens = start.coordinate(at, stop)
    assert sum(block['increment'] for block in blocks) == tokens - initial
    assert sum(block['active_count'] for block in blocks) == int(active[:stop].sum())
    np.savez_compressed(out / 'updates.npz', rows=np.concatenate(history),
                        columns=['ce', 'balance', 'grad_norm', 'loss', *names], steps=np.arange(first + 1, step + 1),
                        count=counts[:stop], active_count=active[:stop], lr=np.full(stop, LR))
    u.save(out / 'blocks.json', blocks)
    u.save(out / 'curve.json', curve)
    event = engine.verify_events(out, step, tokens, cfg['lb'], initial=initial)
    path = out / 'final.pt'
    final = start.save_pulse(path, model, opt, cfg, origin_step=at, arm=checkpoint['arm'], review_steps=stop,
                             active_count=checkpoint['active_count'])
    reload = start.verify_reload(path, final, model, opt, cfg, bundle['x'][0])
    elapsed = sum(block['update_wall_seconds'] for block in blocks)
    result = dict(arm=checkpoint['arm'], mode=mode, parent_checkpoint=checkpoint, checkpoint=final, reload=reload,
                  origin_step=at, step=step, tokens=tokens, review_steps=stop, targets=tokens - initial,
                  active_targets=int(active[:stop].sum()), events=event, weights=weights,
                  parent_comparison='parent_comparison.json', total_parameters=sum(p.numel() for p in model.parameters()),
                  peak_bytes=dict(allocated=peak_allocated, reserved=peak_reserved), cuda_graph_capture_call=4,
                  update_wall_seconds=elapsed, target_slots_per_second=(tokens - initial) / elapsed)
    u.save(out / 'finish.json', result)
    return result


def pair_curve(out, at, fact_points, arrays):
    curve = []
    for local in fact_points:
        step, tokens = start.coordinate(at, local)
        sides = []
        for world in review.WORLDS:
            raw = review.train.read_npz(out / world / f'facts_{local}.npz')
            assert (raw['local'], raw['step'], raw['tokens']) == (local, step, tokens)
            np.testing.assert_array_equal(raw['candidate_order'], review.WORLDS)
            for key in review.FACT_KEYS:
                np.testing.assert_array_equal(raw[key], arrays[key])
            sides.append(review.train.signed_scores(raw, world))
        curve.append(dict(local=local, step=step, tokens=tokens,
                          templates=review.train.pair_summary(*sides, arrays['template_names'].tolist())))
    u.save(out / 'curve.json', curve)
    return curve


def snapshot_code(out):
    code = review.snapshot_code(out)
    script = Path(__file__).resolve()
    for file in (script, script.with_name('test_e110_review.py'), Path(start.__file__).resolve(),
                 Path(pulse.__file__).resolve(), Path(start.delta.__file__).resolve()):
        code[str(file)] = u.sha(file)
        shutil.copyfile(file, out / 'src' / file.name)
    return code


def run(tag, parent_tag, mode, pilot):
    assert tag.isidentifier() and parent_tag.isidentifier()
    home = u.ROOT / 'analysis'
    out, parent = home / tag, home / parent_tag
    assert not out.exists(), out
    cfg, spec, at, rows, groups, held, arrays, stream, labels, arms, sources = open_parent(parent)
    plan = schedule(pilot)
    stop, fact_points, dev_points, weight_points = plan
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    start_step, start_tokens = start.coordinate(at)
    settings = dict(command=sys.orig_argv, parent=parent_tag, mode=mode, pilot=pilot, arms=ARMS,
                    origin_step=at, start=start_step, start_tokens=start_tokens, review_steps=stop,
                    coordinate=start.COORDINATE, tokens_per_review_step=e99.TOKENS_PER_STEP, lr=LR, lb=LB,
                    binding_local_steps=fact_points, natural_dev_local_steps=dev_points, weight_local_steps=weight_points,
                    candidate_order=review.WORLDS, fact_axes=['template', 'pair', 'subject', 'carrier'],
                    stream_sha256=stream['stream_sha256'], dev_sha256=u.digest(held), random_seed=stream['random_seed'],
                    precision=dict(train='BF16 autocast, FP32 CE', facts='FP32, TF32 disabled', dev='native BF16'),
                    timing='Synchronized update wall time includes graph capture. Evaluations and saves are outside the timed intervals.',
                    environment=dict(python=sys.version, platform=platform.platform(), torch=str(torch.__version__),
                                     numpy=np.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                                     cudnn=torch.backends.cudnn.version(), matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                                     cudnn_tf32=torch.backends.cudnn.allow_tf32))
    out.mkdir(exist_ok=False)
    code = snapshot_code(out)
    u.save(out / 'config.json', cfg)
    u.save(out / 'settings.json', settings)
    side_stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    results = {}
    with torch.cuda.stream(side_stream):
        bundle, active = review.pack_stream(rows, groups, mode, device, stream['random_seed'], labels)
        tail = torch.as_tensor(groups >= 2, device=device)
        for arm in ARMS:
            results[arm] = train_arm(out / arm, parent / arm, arms[arm]['checkpoint'], cfg, spec, at,
                                     bundle, active, held, groups, tail, arrays, plan, mode)
    torch.cuda.synchronize(device)
    pair_curve(out, at, fact_points, arrays)
    os.link(out / 'Y' / 'final.pt', out / 'final.pt')
    assert u.sha(out / 'final.pt') == results['Y']['checkpoint']['sha256']
    for binding in sources.values():
        e99.check_binding(binding)
    for name, digest in code.items():
        file = Path(name)
        assert u.sha(file) == u.sha(out / 'src' / file.name) == digest
    finish = dict(arms=results, registration_arm='Y', checkpoint=results['Y']['checkpoint'])
    u.save(out / 'finish.json', finish)
    u.seal(out, dict(kind='v5_e110_review_pilot' if pilot else 'v5_e110_review', settings=settings,
                     sources=sources, finish=finish, code=code))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', required=True)
    parser.add_argument('--mode', required=True, choices=common.MODES)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args(argv)
    return run(args.tag, args.parent, args.mode, args.pilot)


if __name__ == '__main__':
    main()
