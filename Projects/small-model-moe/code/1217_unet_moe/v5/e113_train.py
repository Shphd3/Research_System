"""Run the E113 natural-context pulse and ordered C continuation."""
import argparse
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import e110_review as review
import e113_prepare as prepare
import e113_pulse as pulse


start, u, e99, engine = review.start, review.u, review.e99, review.engine
AT = (512, 2048)
ARMS = ('X', 'Y', 'skip', 'neutral')


def schedule(pilot):
    if pilot:
        return 8, (0, 1, 8), (0, 8), (1,)
    return 2048, (0, 1, 8, 32, 128, 256, 1024, 2048), (0, 32, 256, 1024, 2048), (32,)


def pairs_path(tag):
    archived = u.ROOT / 'analysis' / tag
    linked = u.ROOT / 'inputs' / tag
    if archived.exists() and linked.exists():
        assert archived.resolve() == linked.resolve()
    return (archived if archived.exists() else linked).resolve(strict=True)


def open_origin(at):
    assert at in AT
    root = u.ROOT / 'analysis' / 'e99base'
    meta, parent = e99.open_seal(root, ('config.json', 'settings.json', 'finish.json', 'final.pt'))
    assert meta['kind'] == 'v5_e99_fork_train'
    settings, finish = (u.read(root / f'{name}.json') for name in ('settings', 'finish'))
    assert settings == meta['settings'] and finish == meta['finish']
    spec = settings['fork']
    assert (spec['parent'], spec['start'], spec['rule'], spec['pilot']) == ('e70a2', 1536, 'shared', False)
    cfg, origin, fingerprint, stream, ancestry = e99.parent_inputs(dict(spec, start=min(at, spec['start'])))
    stage, corpus = ancestry['parent'], ancestry['corpus']
    assert cfg == u.read(root / 'config.json') and settings['stream'] == stream
    assert cfg['bf16'] and cfg['graph'] and cfg['lb'] == start.LB
    assert cfg['arch']['balance'] == 'aux' and cfg['batch'] == start.e70.BATCH
    review.review.check_reference(corpus, meta['sources']['corpus'])
    initialization = meta['sources']['parent']
    assert (stage['path'], stage['manifest_sha256']) == (initialization['path'], initialization['manifest_sha256'])
    if stage != initialization:
        e99.check_binding(initialization)
    final = parent['files']['final.pt']
    assert finish['end'] == e99.END and finish['checkpoints']['final.pt'] == dict(
        step=e99.END, tokens=e99.END * e99.TOKENS_PER_STEP, sha256=final)
    if at == e99.END:
        origin, digest, fingerprint = root / 'final.pt', final, None
    else:
        digest = stage['files'][f'train/step{at}.pt']
    return dict(cfg=cfg, spec=spec, origin=origin, digest=digest, fingerprint=fingerprint, ancestry=stream,
                sources=dict(parent=parent, stage=stage, initialization=initialization, corpus=corpus))


def continuation_rows(words, spans):
    assert tuple(spans['C']) == prepare.pairs.SPANS[2]
    lo, hi = spans['C']
    rows = words[lo:hi]
    assert rows.shape == (review.common.STEPS * start.e70.BATCH, start.e70.SPAN + 1)
    assert rows.dtype == np.uint16
    return rows


def open_inputs(tag, at):
    root = pairs_path(tag)
    manifest_path = root / 'manifest.json'
    digest = u.sha(manifest_path)
    panel, _, summary = prepare.open_prepared(root)
    manifest = u.read(manifest_path)
    assert u.sha(manifest_path) == digest
    pair_binding = dict(path=str(root), manifest_sha256=digest, files=manifest['files'])
    origin = open_origin(at)
    sources = origin['sources']
    parent, extended = (summary['sources'][name] for name in ('parent', 'extended'))
    corpus = sources['corpus']
    review.review.check_reference(corpus, {**parent, 'files': {
        key: parent['files'][key] for key in ('train.npy', 'train_index.npy', 'groups.npy')}})
    assert Path(extended['path']) == (u.ROOT / 'inputs' / 'dclm_e2e').resolve()
    for binding in (parent, extended):
        assert set(binding['files']) == set(prepare.FILES)
        e99.check_binding(binding)
    assert u.read(Path(parent['path']) / 'tokenizer.json') == u.read(Path(extended['path']) / 'tokenizer.json')
    assert summary['parent_prefix_equal'] and summary['group_count'] == start.SLOTS
    assert tuple(summary['spans']['parent']) == (0, start.e70.ROWS)
    assert tuple(tuple(summary['spans'][key]) for key in ('A', 'B', 'C')) == prepare.pairs.SPANS
    assert summary['split_sources'] == dict(parent='parent', A='extended', B='extended', C='extended')
    assert len(summary['isolation']) == 6 and not any(value for pair in summary['isolation'].values() for value in pair.values())
    assert summary['axis_values'] == dict(split=['A', 'B'], context=['c0', 'c1'], arm=['X', 'Y'])
    assert panel['prefixes'].shape == (start.SLOTS, 2, 2, prepare.WIDTH)
    assert panel['y'].shape == (start.SLOTS,)
    for split, (lo, hi) in enumerate(prepare.pairs.SPANS[:2]):
        ids = panel['source_row'][:, split]
        assert ((lo <= ids) & (ids < hi)).all()
    path = Path(extended['path'])
    rows = continuation_rows(np.load(path / 'train.npy', mmap_mode='r', allow_pickle=False), summary['spans'])
    groups = np.load(path / 'groups.npy', allow_pickle=False)
    corpus_root = Path(corpus['path'])
    np.testing.assert_array_equal(groups, np.load(corpus_root / 'groups.npy', allow_pickle=False))
    np.testing.assert_array_equal(groups[panel['y']], panel['y_group'])
    held = np.load(corpus_root / 'dev.npy', mmap_mode='r', allow_pickle=False)[:start.e70.DEV_ROWS]
    assert held.shape == (start.e70.DEV_ROWS, start.e70.SPAN + 1) and held.dtype == np.uint16
    assert u.digest(held) == origin['ancestry']['dev_sha256']
    sources.update(pairs=pair_binding, pairs_parent=parent, extended=extended)
    return dict(origin, at=at, panel=panel, rows=rows, groups=groups, held=held,
                continuation_span=summary['spans']['C'])


def save_scores(path, model, panel, groups, local, step, tokens):
    np.savez_compressed(path, local=local, step=step, tokens=tokens, **pulse.measure(model, panel, groups))


def save_checkpoint(out, filename, model, opt, cfg, at, arm, local, active, x, probe):
    path = out / filename
    receipt = start.save_pulse(path, model, opt, cfg, origin_step=at, arm=arm, review_steps=local,
                               active_count=active)
    audit = start.verify_reload(path, receipt, model, opt, cfg, x)
    audit['logits_batch'] = probe
    return dict(file=filename, checkpoint=receipt, reload=audit)


def apply_write(out, model, opt, cfg, at, arm, batch, first_review):
    device = first_review.device
    torch.cuda.synchronize(device)
    tick = perf_counter()
    update = pulse.native.apply_pulse(model, opt, pulse.compute_pulse(
        model, batch, arm, device, micro=start.MICRO, lb=start.LB), lr=start.LR)
    torch.cuda.synchronize(device)
    seconds = perf_counter() - tick
    assert update['count'] == start.SLOTS
    assert (update['forward_rows'], update['forward_inputs']) == (2 * start.SLOTS, 2 * start.SLOTS * prepare.WIDTH)
    log = out / 'pulse'
    log.mkdir()
    u.save(log / 'config.json', cfg)
    update['loads'] = update['loads'].cpu().tolist()
    events = start.log_pulse(log, at, update, cfg['lb'])
    saved = save_checkpoint(out, 'pulse.pt', model, opt, cfg, at, arm, 0, update['active_count'],
                            first_review, 'first_review')
    return dict(update, **saved, events=events, events_dir='pulse/tensorboard', update_wall_seconds=seconds,
                logical_slots_per_second=update['count'] / seconds,
                input_positions_per_second=update['forward_inputs'] / seconds)


def continue_arm(out, context, model, opt, bundle, active, tail, plan, arm, pulse_record):
    stop, scores_at, dev_at, numbered = plan
    cfg, at = context['cfg'], context['at']
    device = tail.device
    first, initial = start.coordinate(at)
    step, tokens = start.coordinate(at, stop)
    events = engine.tensorboard(out)
    events.prev = initial
    names = [f'layer{i}_load{j}' for i in range(model.depth) for j in range(model.experts)]
    history, blocks, curve, checkpoints = [], [], [], {}
    counts = bundle['counts']
    peak_allocated, peak_reserved = 0, 0

    def assess(local):
        absolute, seen = start.coordinate(at, local)
        if local in scores_at:
            save_scores(out / f'score_{local}.npz', model, context['panel'], context['groups'], local, absolute, seen)
        if local in dev_at:
            dev, buckets = e99.evaluate(model, context['held'], context['groups'], tail, context['spec'],
                                        batch=start.e70.BATCH, bf16=cfg['bf16'])
            np.savez_compressed(out / f'dev_{local}.npz', local=local, step=absolute, tokens=seen,
                                **{key: np.asarray(dev[key]) for key in review.DEV_FIELDS})
            curve.append(dict(local=local, step=absolute, tokens=seen, buckets=buckets))
            for bucket, values in buckets.items():
                for key in e99.METRICS:
                    if values[key] is not None:
                        events.tb.add_scalar(f'validation/{bucket}/{key}', values[key], seen)
        assert model.training

    def checkpoint(filename, local):
        if local < bundle['steps']:
            x, probe = bundle['x'][local], 'next_review'
        else:
            x = torch.as_tensor(context['held'][:start.e70.BATCH, :-1].astype(np.int64), device=device)
            probe = 'first_dev'
        checkpoints[filename] = save_checkpoint(out, filename, model, opt, cfg, at, arm, local,
                                                pulse_record['active_count'], x, probe)

    try:
        assess(0)
        with patch.object(engine, 'iteration', review.common.iteration_for('mixed')), \
                patch.object(engine, 'rate', lambda *_: start.LR):
            stepper = engine.Steps(cfg, model, opt, bundle, bundle['steps'])
            previous = 0
            for local in review.review.report_points(plan):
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
                block = review.log_block(events, cfg, names, records, counts[previous:local], active[previous:local],
                                         at, local, seconds)
                block['target_slots_per_second'] = block['increment'] / seconds
                blocks.append(block)
                history.append(records)
                events.tb.flush()
                print(out.parent.name, arm, local, block['step'], block['tokens'], block['ce'], seconds, flush=True)
                assess(local)
                if local in numbered:
                    checkpoint(f'step{local}.pt', local)
                previous = local
    finally:
        events.close()
    assert previous == stepper.count == stop and stepper.g is not None and model.training
    del stepper
    assert sum(block['increment'] for block in blocks) == tokens - initial
    assert sum(block['active_count'] for block in blocks) == int(active[:stop].sum()) == tokens - initial
    np.savez_compressed(out / 'updates.npz', rows=np.concatenate(history),
                        columns=['ce', 'balance', 'grad_norm', 'loss', *names], steps=np.arange(first + 1, step + 1),
                        count=counts[:stop], active_count=active[:stop], lr=np.full(stop, start.LR))
    u.save(out / 'blocks.json', blocks)
    u.save(out / 'curve.json', curve)
    event = engine.verify_events(out, step, tokens, cfg['lb'], initial=initial)
    checkpoint('final.pt', stop)
    elapsed = sum(block['update_wall_seconds'] for block in blocks)
    return dict(arm=arm, step=step, tokens=tokens, review_steps=stop, targets=tokens - initial,
                active_targets=int(active[:stop].sum()), pulse=pulse_record, checkpoints=checkpoints,
                events=event, initial_state_exact=True, cuda_graph_capture_call=4,
                update_wall_seconds=elapsed, target_slots_per_second=(tokens - initial) / elapsed,
                peak_bytes=dict(allocated=peak_allocated, reserved=peak_reserved))


def snapshot_code(out):
    code = review.snapshot_code(out)
    script = Path(__file__).resolve()
    paths = [Path(module.__file__).resolve() for module in (prepare.pairs, prepare, pulse)] + [script]
    for path in paths:
        for file in (path, path.with_name(f'test_{path.name}')):
            code[str(file)] = u.sha(file)
            shutil.copyfile(file, out / 'src' / file.name)
    return code


def run(tag, pairs_tag, at, pilot):
    assert tag.isidentifier() and pairs_tag.isidentifier()
    out = u.ROOT / 'analysis' / tag
    assert not out.exists(), out
    context = open_inputs(pairs_tag, at)
    cfg, panel, groups, rows = (context[key] for key in ('cfg', 'panel', 'groups', 'rows'))
    batch = pulse.pulse_batch(panel)
    plan = schedule(pilot)
    stop, score_points, dev_points, checkpoints = plan
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    settings = dict(command=sys.orig_argv, pairs=pairs_tag, parent='e99base', origin_step=at, pilot=pilot,
                    origin_checkpoint=dict(path=str(context['origin']), sha256=context['digest']),
                    fork_config=context['spec'], arms=ARMS, registration_arm='X', mode='mixed',
                    coordinate=start.COORDINATE, pulse_slots=start.SLOTS, pulse_forward_rows=len(batch['x']),
                    pulse_forward_inputs=batch['x'].size, pulse_micro=start.MICRO, lr=start.LR, lb=start.LB,
                    review_steps=stop, target_slots_per_review_step=e99.TOKENS_PER_STEP,
                    score_steps=score_points, dev_steps=dev_points, numbered_checkpoints=checkpoints,
                    stream_span=context['continuation_span'], stream_sha256=u.digest(rows),
                    dev_sha256=u.digest(context['held']), variants=pulse.VARIANTS,
                    score_axes=['variant', 'group', 'context'],
                    precision=dict(pulse='FP32', review='BF16 with FP32 CE', scores='FP32', dev='BF16'),
                    timing='Synchronized update wall time includes graph capture and excludes evaluation and persistence.',
                    environment=dict(python=sys.version, numpy=np.__version__, torch=str(torch.__version__),
                                     cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                                     gpu=torch.cuda.get_device_name(device),
                                     matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                                     cudnn_tf32=torch.backends.cudnn.allow_tf32))
    out.mkdir(exist_ok=False)
    code = snapshot_code(out)
    for name, value in (('config', cfg), ('settings', settings), ('sources', context['sources']), ('code', code)):
        u.save(out / f'{name}.json', value)
    side_stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    arms = {}
    with torch.cuda.stream(side_stream):
        bundle, active = review.common.pack(rows, groups, 'mixed', device)
        assert bundle['steps'] == review.common.STEPS
        np.testing.assert_array_equal(bundle['counts'], np.full(bundle['steps'], e99.TOKENS_PER_STEP))
        np.testing.assert_array_equal(active, bundle['counts'])
        tail = torch.as_tensor(groups >= 2, device=device)
        for arm in ARMS:
            model, opt = start.load_origin(context['origin'], context['digest'], cfg, context['spec'], at,
                                           context['fingerprint'])
            model.train()
            live = start.live_state(model, opt)
            if arm == ARMS[0]:
                initial = live
                save_scores(out / 'pre.npz', model, panel, groups, -1, at, at * e99.TOKENS_PER_STEP)
                e99.exact_tree(start.live_state(model, opt), initial)
            else:
                e99.exact_tree(live, initial)
                assert all(start.swap.same_bits(value, initial[0][name]).item() for name, value in live[0].items())
            del live
            folder = out / arm
            folder.mkdir()
            u.save(folder / 'config.json', cfg)
            u.save(folder / 'settings.json', dict(settings, arm=arm, sources='../sources.json', code='../code.json'))
            written = apply_write(folder, model, opt, cfg, at, arm, batch, bundle['x'][0])
            arms[arm] = continue_arm(folder, context, model, opt, bundle, active, tail, plan, arm, written)
            u.save(folder / 'finish.json', arms[arm])
            del model, opt
    torch.cuda.synchronize(device)
    os.link(out / 'X' / 'final.pt', out / 'final.pt')
    registered = arms['X']['checkpoints']['final.pt']['checkpoint']
    assert u.sha(out / 'final.pt') == registered['sha256']
    for binding in context['sources'].values():
        e99.check_binding(binding)
    for name, digest in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    finish = dict(arms=arms, registration_arm='X', checkpoint=registered, pre='pre.npz')
    u.save(out / 'finish.json', finish)
    u.seal(out, dict(kind='v5_e113_train_pilot' if pilot else 'v5_e113_train', settings=settings,
                     sources=context['sources'], code=code, finish=finish))
    manifest = u.read(out / 'manifest.json')
    u.check_files(out, manifest['files'])
    assert manifest['finish'] == u.read(out / 'finish.json')
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--pairs', required=True)
    parser.add_argument('--at', type=int, required=True, choices=AT)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args(argv)
    return run(args.tag, args.pairs, args.at, args.pilot)


if __name__ == '__main__':
    main()
