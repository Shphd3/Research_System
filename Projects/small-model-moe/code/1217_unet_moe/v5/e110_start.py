"""Run four single-update E110 arms from one sealed native starting point."""
import argparse
import os
from pathlib import Path
import platform
import shutil
import sys
from time import perf_counter

import numpy as np
import torch

import e106_swap as swap
import e107_restore as restore
import e108_common as common
import e108_train as review
import e109_delta as delta
import e110_pulse as pulse
from telemetry import save_state, store_rng


u, e99, e70, engine = review.u, review.e99, review.e70, review.engine
STARTS = (512, 1024, 1536, 2048)
SLOTS = 256
MICRO = 32
LR, LB = .0002, .01
COORDINATE = 'e110_completed_optimizer_updates'


def coordinate(origin_step, review_steps=0):
    """The pulse adds one optimizer update and 256 answer slots."""
    assert origin_step in STARTS and review_steps >= 0
    return origin_step + 1 + review_steps, (origin_step + review_steps) * e99.TOKENS_PER_STEP + SLOTS


def checkpoint_clock(*, origin_step, arm, review_steps, active_count):
    """active_count refers only to the original pulse, including on continuation."""
    assert arm in pulse.ARMS and active_count == (0 if arm == 'skip' else SLOTS)
    step, tokens = coordinate(origin_step, review_steps)
    return dict(origin_step=origin_step, arm=arm, review_steps=review_steps, active_count=active_count,
                step=step, tokens=tokens, data_cursor=step, coordinate=COORDINATE)


def check_clock(saved):
    expected = checkpoint_clock(origin_step=saved['origin_step'], arm=saved['arm'],
                                review_steps=saved['review_steps'], active_count=saved['active_count'])
    assert all(saved[key] == value for key, value in expected.items()), 'E110 checkpoint clock mismatch'
    return expected


def check_optimizer(model, opt, step):
    params = [p for group in opt.param_groups for p in group['params']]
    assert len(params) == len(set(params)) and set(params) == set(opt.state) == set(model.parameters())
    for slot in opt.state.values():
        assert slot['step'].item() == step
    finite = [value.isfinite().all() for value in model.parameters()]
    finite.extend(slot[key].isfinite().all() for slot in opt.state.values() for key in ('exp_avg', 'exp_avg_sq'))
    assert torch.stack(finite).all().item()


def save_pulse(path, model, opt, cfg, *, origin_step, arm, review_steps, active_count):
    """Save a complete native checkpoint using the E110 clock."""
    path = Path(path)
    clock = checkpoint_clock(origin_step=origin_step, arm=arm, review_steps=review_steps, active_count=active_count)
    check_optimizer(model, opt, clock['step'])
    saved = engine.pack_rng(model, opt, cfg, clock['step'], clock['tokens'])
    saved.update(clock)
    save_state(path, engine.snapshot(saved))
    return dict(clock, sha256=u.sha(path))


def load_pulse(path, *, sha256):
    """Restore model, AdamW and RNG on the engine's current CUDA device."""
    assert u.sha(path) == sha256
    saved = torch.load(path, map_location='cpu', weights_only=False)
    check_clock(saved)
    model, opt = engine.make_model(saved['config'])
    model.load_state_dict(saved['model'], strict=True)
    opt.load_state_dict(saved['optimizer'])
    for group in opt.param_groups:
        group['lr'] = group['lr'].to(group['params'][0].device)
    engine.load_rng(saved['rng'])
    check_optimizer(model, opt, saved['step'])
    assert u.sha(path) == sha256
    return model, opt, saved


def live_state(model, opt):
    device = next(model.parameters()).device.type
    return engine.snapshot((model.state_dict(), opt.state_dict(), store_rng(device)))


def open_inputs(parent_root, facts_root, stream_root, at):
    meta, parent = e99.open_seal(parent_root, ('config.json', 'settings.json', 'finish.json', 'final.pt'))
    assert meta['kind'] == 'v5_e99_fork_train'
    settings, finish = (u.read(parent_root / f'{name}.json') for name in ('settings', 'finish'))
    assert settings == meta['settings'] and finish == meta['finish']
    spec = settings['fork']
    assert (spec['parent'], spec['start'], spec['rule'], spec['pilot']) == ('e70a2', 1536, 'shared', False)
    cfg, path, fingerprint, ancestral, references = e99.parent_inputs(dict(spec, start=min(at, spec['start'])))
    assert cfg == u.read(parent_root / 'config.json') and settings['stream'] == ancestral and cfg['lb'] == LB
    review.check_reference(references['corpus'], meta['sources']['corpus'])
    initialization = meta['sources']['parent']
    verified_init = references['parent']
    assert (verified_init['path'], verified_init['manifest_sha256']) == (
        initialization['path'], initialization['manifest_sha256'])
    if verified_init != initialization:
        e99.check_binding(initialization)
    final = parent['files']['final.pt']
    assert finish['end'] == e99.END and finish['checkpoints']['final.pt'] == dict(
        step=e99.END, tokens=e99.END * e99.TOKENS_PER_STEP, sha256=final)
    if at == e99.END:
        path, digest, fingerprint = parent_root / 'final.pt', final, None
    else:
        digest = verified_init['files'][f'train/step{at}.pt']

    rows, groups, stream, stream_binding = common.load_prepared(stream_root)
    stream_sources = stream['sources']
    facts_ref = stream_sources['facts']
    fact_meta, facts_binding = e99.open_seal(facts_root, ('facts.npz', 'summary.json'),
                                             expected=facts_ref['manifest_sha256'])
    review.check_reference(facts_binding, facts_ref)
    assert fact_meta['kind'] == 'v5_e102_facts' and fact_meta['output']['sha256'] == facts_binding['files']['facts.npz']
    extended = stream_sources['dclm_e2e']
    review.check_reference(extended, fact_meta['source'])
    e99.check_binding(extended)
    corpus = references['corpus']
    review.check_reference(corpus, stream_sources['dclm'])
    corpus_root = Path(corpus['path'])
    np.testing.assert_array_equal(groups, np.load(corpus_root / 'groups.npy', allow_pickle=False))
    held = np.load(corpus_root / 'dev.npy', mmap_mode='r', allow_pickle=False)[:e70.DEV_ROWS]
    assert held.shape == (e70.DEV_ROWS, e70.SPAN + 1) and held.dtype == np.uint16
    assert u.digest(held) == ancestral['dev_sha256']
    assert u.digest(rows) == stream['stream_sha256']
    oracle = restore.common_oracle(facts_root)
    cut = oracle['documents']
    lines = np.load(stream_root / 'source_rows.npy', mmap_mode='r', allow_pickle=False)
    indices = np.load(stream_root / 'index.npy', mmap_mode='r', allow_pickle=False)
    assert u.digest(rows[:cut], lines[:cut], indices[:cut]) == stream['common_oracle_sha256'] == oracle['sha256']
    arrays = review.train.read_npz(facts_root / 'facts.npz')
    bindings = dict(parent=parent, stage=verified_init, corpus=corpus, stream=stream_binding,
                    facts=facts_binding, facts_source=extended)
    return cfg, spec, path, digest, fingerprint, rows, groups, held, arrays, stream, bindings


def load_origin(path, digest, cfg, spec, at, fingerprint):
    tokens = at * e99.TOKENS_PER_STEP
    if at == e99.END:
        model, opt, saved = e99.load_checkpoint(path, sha256=digest)
        assert saved['fork_config'] == spec and saved['perm'] is None
    else:
        assert u.sha(path) == digest
        saved = torch.load(path, map_location='cpu', weights_only=False)
        assert 'fork_config' not in saved and saved['config'] == cfg
        model, opt = engine.make_model(cfg)
        assert engine.load_state(cfg, path, model, opt) == (at, tokens)
        assert engine.fingerprint(model) == fingerprint and u.sha(path) == digest
    assert saved['config'] == cfg and saved['coordinate'] == e70.COORDINATE
    assert (saved['step'], saved['data_cursor'], saved['tokens']) == (at, at, tokens)
    assert model.topk == 2 and model.balance == 'aux' and saved['rng'][1] is not None
    assert all(p.dtype == torch.float32 for p in model.parameters())
    check_optimizer(model, opt, at)
    e99.exact_tree(live_state(model, opt), (saved['model'], saved['optimizer'], saved['rng']))
    return model, opt


def natural_batch(rows, groups, device):
    words = rows[:e70.BATCH]
    ids = torch.as_tensor(words.astype(np.int64), device=device)
    x, mixed = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
    keep = torch.as_tensor(groups[words[:, 1:]] < 2, device=device)
    return x, mixed, mixed.masked_fill(~keep, -100)


@torch.no_grad()
def difference(left, right, *, scale=1.):
    assert left.keys() == right.keys()
    return {name: (value.double() - right[name].double()) * scale for name, value in left.items()}


def offline_alignment(model, batch, device, x, mixed, common_y, definitions):
    seconds = {}
    natural = {}
    for name, y in (('mixed', mixed), ('common', common_y)):
        tick = perf_counter()
        natural[name] = pulse.compute_common_grad(model, x, y)
        seconds[name] = perf_counter() - tick
    answer = {}
    for arm in ('X', 'Y'):
        tick = perf_counter()
        answer[arm] = pulse.compute_pulse_ce_grad(model, batch, arm, device, micro=MICRO)
        seconds[arm] = perf_counter() - tick
    answer['diff'] = difference(answer['X'], answer['Y'], scale=.5)
    alignment = {name: {mode: pulse.group_alignment(gradient, ref, definitions) for mode, ref in natural.items()}
                 for name, gradient in answer.items()}
    return answer, dict(seconds=seconds, natural_target_slots=mixed.numel(),
                        common_active_count=int(common_y.ne(-100).sum()), gradient_alignment=alignment)


def update_alignment(endpoints, answer, definitions):
    return {
        'X_minus_skip_vs_gX': pulse.group_alignment(difference(endpoints['X'], endpoints['skip']), answer['X'], definitions),
        'Y_minus_skip_vs_gY': pulse.group_alignment(difference(endpoints['Y'], endpoints['skip']), answer['Y'], definitions),
        'd0_vs_gdiff': pulse.group_alignment(difference(endpoints['X'], endpoints['Y'], scale=.5), answer['diff'], definitions),
    }


def assess(out, model, arrays, held, groups, tail, spec, step, tokens):
    with swap.full_precision():
        facts = swap.measure(model, arrays, batch=MICRO, last=True, bf16=False)
    np.savez_compressed(out / f'facts_{step}.npz', step=step, tokens=tokens, candidate_order=review.WORLDS,
                        **{key: arrays[key] for key in review.FACT_KEYS}, **facts)
    dev, summary = e99.evaluate(model, held, groups, tail, spec, batch=e70.BATCH, bf16=True)
    np.savez_compressed(out / f'dev_{step}.npz', step=step, tokens=tokens, **dev)
    return facts, summary


@torch.no_grad()
def verify_reload(path, receipt, model, opt, cfg, next_x):
    expected = live_state(model, opt)
    restored, restored_opt, saved = load_pulse(path, sha256=receipt['sha256'])
    assert saved['config'] == cfg and all(saved[key] == value for key, value in check_clock(saved).items())
    assert check_clock(saved) == {key: value for key, value in receipt.items() if key != 'sha256'}
    e99.exact_tree(live_state(restored, restored_opt), expected)
    restored.train(model.training)
    with torch.autocast(next_x.device.type, dtype=torch.bfloat16, enabled=cfg['bf16']):
        e99.exact_tree(restored(next_x), model(next_x))
    return dict(exact=True, logits_batch='first_review', step=saved['step'], tokens=saved['tokens'])


def log_pulse(out, at, receipt, lb):
    step, tokens = coordinate(at)
    initial = at * e99.TOKENS_PER_STEP
    events = engine.tensorboard(out)
    events.prev = initial
    loads = {f'layer{i}_load{j}': value for i, layer in enumerate(receipt['loads']) for j, value in enumerate(layer)}
    extra = dict(active_count=receipt['active_count'], grad_norm=receipt['grad_norm'],
                 clip_factor=receipt['clip_factor'], ce_x=receipt['ce_xy'][0], ce_y=receipt['ce_xy'][1], **loads)
    try:
        events.log(step, tokens, SLOTS, receipt['ce'], LR, extra=extra, guide={'balance': (receipt['aux'], lb)})
    finally:
        events.close()
    result = engine.verify_events(out, step, tokens, lb, initial=initial)
    assert result['count'] == 1
    return result


def run(tag, parent_tag, facts_tag, stream_tag, at, round_index=0):
    assert at in STARTS and all(name.isidentifier() for name in (tag, parent_tag, facts_tag, stream_tag))
    home = u.ROOT / 'analysis'
    out, parent, facts_root, stream_root = (home / name for name in (tag, parent_tag, facts_tag, stream_tag))
    assert not out.exists(), out
    cfg, spec, path, digest, fingerprint, rows, groups, held, arrays, stream, sources = open_inputs(
        parent, facts_root, stream_root, at)
    batch = pulse.pulse_batch(arrays, round_index)
    assert batch['x'].shape == (SLOTS, e70.SPAN - 1) and arrays['eval_x'].shape[:-1] == (3, 128, 2, 2)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    tail = torch.as_tensor(groups >= 2, device=device)
    next_x, mixed, common_y = natural_batch(rows, groups, device)
    model, opt = load_origin(path, digest, cfg, spec, at, fingerprint)
    model.train()
    initial = live_state(model, opt)
    atoms, unions = delta._group_definitions(model)
    definitions = dict(atoms, **unions)
    out.mkdir(exist_ok=False)
    code = review.snapshot_code(out)
    script = Path(__file__).resolve()
    for file in (script, script.with_name('test_e110_start.py'), Path(pulse.__file__).resolve(),
                 Path(delta.__file__).resolve(), Path(pulse.__file__).with_name('test_e110_pulse.py').resolve(),
                 Path(review.train.facts.__file__).with_name('test_e102_facts.py').resolve()):
        code[str(file)] = u.sha(file)
        shutil.copyfile(file, out / 'src' / file.name)
    settings = dict(command=sys.orig_argv, parent=parent_tag, facts=facts_tag, stream=stream_tag, origin_step=at,
                    origin_checkpoint=dict(path=str(path), sha256=digest), arms=pulse.ARMS, round_index=round_index,
                    lr=LR, lb=LB, micro=MICRO, target_slots=SLOTS, input_positions=batch['x'].size,
                    fork_config=spec, stream_sha256=stream['stream_sha256'], dev_sha256=u.digest(held),
                    first_review_sha256=u.digest(rows[:e70.BATCH]), fact_axes=['template', 'pair', 'subject', 'carrier'],
                    candidate_order=review.WORLDS, pulse_precision='FP32, TF32 disabled, last-position logits',
                    dev_precision='BF16 autocast with native E99 loss decomposition',
                    environment=dict(python=sys.version, platform=platform.platform(), torch=str(torch.__version__),
                                     numpy=np.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                                     cudnn=torch.backends.cudnn.version(), matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                                     cudnn_tf32=torch.backends.cudnn.allow_tf32))
    u.save(out / 'config.json', cfg)
    u.save(out / 'settings.json', settings)
    u.save(out / 'groups.json', dict(atomic=atoms, unions=unions))
    np.savez_compressed(out / 'pulse_batch.npz', **batch, candidate_order=review.WORLDS)
    _, dev_before = assess(out, model, arrays, held, groups, tail, spec, at, at * e99.TOKENS_PER_STEP)
    answer_gradients, alignment = offline_alignment(model, batch, device, next_x, mixed, common_y, definitions)
    e99.exact_tree(live_state(model, opt), initial)
    assert all(p.grad is None for p in model.parameters())

    step, tokens = coordinate(at)
    arms, endpoints, margins = {}, {}, {}
    for arm in pulse.ARMS:
        model.load_state_dict(initial[0], strict=True)
        opt.load_state_dict(initial[1])
        for group in opt.param_groups:
            group['lr'] = group['lr'].to(device)
        engine.load_rng(initial[2])
        e99.exact_tree(live_state(model, opt), initial)
        arm_out = out / arm
        arm_out.mkdir()
        u.save(arm_out / 'config.json', cfg)
        torch.cuda.synchronize(device)
        tick = perf_counter()
        measured = pulse.compute_pulse(model, batch, arm, device, micro=MICRO, lb=LB)
        update = pulse.apply_pulse(model, opt, measured, lr=LR)
        torch.cuda.synchronize(device)
        elapsed = perf_counter() - tick
        assert update['count'] == SLOTS
        update['loads'] = update['loads'].cpu().tolist()
        event = log_pulse(arm_out, at, update, LB)
        facts_after, dev_after = assess(arm_out, model, arrays, held, groups, tail, spec, step, tokens)
        margins[arm] = facts_after['margin']
        if arm != 'neutral':
            endpoints[arm] = {name: p.detach().clone() for name, p in model.named_parameters()}
        checkpoint = save_pulse(arm_out / 'final.pt', model, opt, cfg, origin_step=at, arm=arm,
                                review_steps=0, active_count=update['active_count'])
        reload = verify_reload(arm_out / 'final.pt', checkpoint, model, opt, cfg, next_x)
        result = dict(update, step=step, tokens=tokens, checkpoint=checkpoint, reload=reload, events=event,
                      dev=dev_after, update_wall_seconds=elapsed, target_slots_per_second=SLOTS / elapsed,
                      input_positions_per_second=batch['x'].size / elapsed)
        u.save(arm_out / 'finish.json', result)
        arms[arm] = result
        print(tag, arm, step, tokens, update['ce'], elapsed, flush=True)

    alignment['update_alignment'] = update_alignment(endpoints, answer_gradients, definitions)
    alignment['projection_reference'] = 'Raw CE gradient. Negative inner product aligns the displacement with descent.'
    u.save(out / 'alignment.json', alignment)
    np.savez_compressed(out / 'paired_effect.npz', step=step, tokens=tokens,
                        effect=swap.paired_effect(margins['X'], margins['Y']), template_names=arrays['template_names'])
    os.link(out / 'Y' / 'final.pt', out / 'final.pt')
    assert u.sha(out / 'final.pt') == arms['Y']['checkpoint']['sha256']
    for binding in sources.values():
        e99.check_binding(binding)
    for name, expected in code.items():
        file = Path(name)
        assert u.sha(file) == u.sha(out / 'src' / file.name) == expected
    finish = dict(arms=arms, registration_arm='Y', checkpoint=arms['Y']['checkpoint'], dev_before=dev_before,
                  parameters=sum(p.numel() for p in model.parameters()), alignment='alignment.json')
    u.save(out / 'finish.json', finish)
    u.seal(out, dict(kind='v5_e110_start', settings=settings, sources=sources, finish=finish, code=code))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', required=True)
    parser.add_argument('--facts', required=True)
    parser.add_argument('--stream', required=True)
    parser.add_argument('--at', required=True, type=int, choices=STARTS)
    parser.add_argument('--round-index', type=int, default=0)
    args = parser.parse_args(argv)
    return run(args.tag, args.parent, args.facts, args.stream, args.at, args.round_index)


if __name__ == '__main__':
    main()
