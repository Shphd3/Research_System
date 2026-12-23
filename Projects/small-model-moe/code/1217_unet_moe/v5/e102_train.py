"""Continue two matched binding worlds from the same sealed optimizer state."""
import argparse
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from unittest.mock import patch

import universal as u
import numpy as np
import torch
from torch.nn import functional as F

import e99_train as e99
import e101_train as e101
import e102_facts as facts
from telemetry import store_rng


engine, e70 = e99.engine, e99.e70
START = e99.END
TOKENS = e99.TOKENS_PER_STEP
LR = .0002
MIX = facts.ROUND_STEPS * facts.ROUNDS
END = MIX + facts.REVIEW_STEPS
WORLDS = ('X', 'Y')


def schedule(parent, pilot):
    if pilot:
        assert parent == 'e99base', 'The eight-update pilot uses e99base'
        return 8, (0, 8), (0, 8)
    return END, (0, 64, 128, 256, MIX, END), (0, MIX, END)


def coordinate(local):
    step = START + local
    return step, step * TOKENS


def family(manifest):
    return {'v5_e99_fork_train': e99, 'v5_e101_stage_train': e101}[manifest['kind']]


def bundle_for(arrays, world, device):
    x, y = facts.training_xy(arrays, world)
    shape = (END, facts.BATCH, facts.SPAN)
    return dict(x=torch.as_tensor(x.astype(np.int64), device=device).reshape(shape),
                y=torch.as_tensor(y.astype(np.int64), device=device).reshape(shape),
                steps=END, counts=np.full(END, TOKENS, dtype=np.int64))


def freeze_stage(model, spec):
    control = model.stage
    alpha = control.alpha.tolist()
    control.policy = 'replay'
    return dict(spec, policy='replay'), alpha


def shared_iteration(cfg, model, opt, x, y, lr, guard=None):
    """Use the native update order with an explicit FP32 CE input."""
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group['lr'].copy_(lr * group['scale'])
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=cfg['bf16']):
        result = model(x)
        ce = F.cross_entropy(result['logits'].float().flatten(0, 1), y.flatten(), ignore_index=-100)
        aux, loads = result['aux'], result['loads']
        total = ce + cfg['lb'] * aux
    total.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=True)
    opt.step()
    if guard is not None:
        guard.apply(model)
    model.update_balance(loads)
    return torch.stack((ce.detach(), aux.detach(), norm.detach(), total.detach(), *loads.detach().flatten().unbind()))


def prediction(model, x, runner, tail, spec, perm):
    if runner is e101:
        result = e101.stage.stage_forward(model, x)
    else:
        result = e99.predict(model, x, tail, spec, perm)
    return result['logits'][:, -1]


@torch.no_grad()
def measure_bindings(model, arrays, runner, tail, spec, perm, *, batch=facts.BATCH, bf16=True):
    """Score identical prompts and keep only the candidate logits, NLLs and log Z."""
    prompts = arrays['eval_x']
    shape = prompts.shape[:-1]
    a, b = arrays['answer_x'], arrays['answer_y']
    candidates = np.broadcast_to(np.stack((a, b), axis=-1)[None, :, :, None, :], (*shape, 2)).reshape(-1, 2)
    device = tail.device
    training = model.training
    model.eval()
    chunks, partitions, losses = [], [], []
    try:
        flat = prompts.reshape(-1, prompts.shape[-1])
        for start in range(0, len(flat), batch):
            take = slice(start, start + batch)
            x = torch.as_tensor(flat[take].astype(np.int64), device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                logits = prediction(model, x, runner, tail, spec, perm)
            ids = torch.as_tensor(candidates[take], device=device, dtype=torch.long)
            with torch.autocast(device.type, enabled=False):
                scores = logits.float()
                nll = torch.stack([F.cross_entropy(scores, target, reduction='none')
                                   for target in ids.unbind(1)], dim=-1)
                losses.append(nll.cpu().numpy())
                chunks.append(scores.gather(1, ids).double().cpu().numpy())
                partitions.append(scores.logsumexp(-1).cpu().numpy())
    finally:
        model.train(training)
    return dict(candidate_logits=np.concatenate(chunks).reshape(*shape, 2),
                log_z=np.concatenate(partitions).reshape(shape),
                nll=np.concatenate(losses).reshape(*shape, 2))


def signed_scores(measurement, world):
    logits = measurement['candidate_logits']
    margin = logits[..., 0] - logits[..., 1]
    if world == 'Y':
        margin = -margin
    accuracy = (1. + np.sign(margin)) * .5
    return dict(**measurement, log_odds=margin, accuracy=accuracy)


def pair_summary(x, y, names):
    odds = .5 * (x['log_odds'] + y['log_odds'])
    accuracy = .5 * (x['accuracy'] + y['accuracy'])
    return {name: dict(n=int(odds[i].size), mean_log_odds=float(odds[i].mean()),
                       nll_x=float(x['nll'][i, ..., 0].mean()), nll_y=float(y['nll'][i, ..., 1].mean()),
                       pair_accuracy=float(accuracy[i].mean())) for i, name in enumerate(names)}


def restore_audit(path, digest, runner, model, opt, cfg, spec, perm, tail, x, local, split):
    step, tokens = coordinate(local)
    expected = engine.snapshot((model.state_dict(), opt.state_dict(), store_rng(x.device.type)))
    restored, restored_opt, saved = runner.load_checkpoint(path, sha256=digest)
    assert (saved['step'], saved['data_cursor'], saved['tokens']) == (step, step, tokens)
    assert saved['config'] == cfg
    if runner is e101:
        assert saved['stage_config'] == spec
    else:
        assert saved['fork_config'] == spec
        e99.exact_tree(saved['perm'], engine.snapshot(perm))
    actual = engine.snapshot((restored.state_dict(), restored_opt.state_dict(), store_rng(x.device.type)))
    e99.exact_tree(actual, expected)
    assert set(restored_opt.state) == set(restored.parameters())
    for group in restored_opt.param_groups:
        expected_lr = group['lr'].new_tensor(LR).mul_(group['scale'])
        e99.exact_tree(group['lr'], expected_lr)
        for param in group['params']:
            assert restored_opt.state[param]['step'].item() == step
    was_training = model.training
    model.eval()
    restored.eval()
    try:
        with torch.no_grad(), torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=cfg['bf16']):
            if runner is e101:
                result = e101.stage.stage_forward(model, x)
                actual = e101.stage.stage_forward(restored, x)
            else:
                result = e99.predict(model, x, tail, spec, perm)
                actual = e99.predict(restored, x, tail, spec, perm)
            e99.exact_tree(actual, result)
    finally:
        model.train(was_training)
    return dict(step=step, tokens=tokens, data_cursor=step, exact=True, logits_batch=split)


def train_world(out, world, parent_path, parent_sha, runner, arrays, held, groups, tail, plan, parent_tag,
                sealed_cfg, sealed_spec):
    stop, fact_steps, dev_steps = plan
    model, opt, parent = runner.load_checkpoint(parent_path, sha256=parent_sha)
    assert (parent['step'], parent['data_cursor'], parent['tokens']) == (START, START, coordinate(0)[1])
    cfg = parent['config']
    assert cfg == sealed_cfg
    assert parent['stage_config' if runner is e101 else 'fork_config'] == sealed_spec
    assert cfg['bf16'] and cfg['graph'] and cfg['lb'] == .01 and cfg['batch'] == facts.BATCH
    assert cfg['arch']['span'] == facts.SPAN and cfg['arch']['vocab'] == len(groups)
    params = [param for group in opt.param_groups for param in group['params']]
    assert len(params) == len(set(params)) and set(params) == set(opt.state) == set(model.parameters())
    for slot in opt.state.values():
        assert slot['step'].item() == START
        assert torch.isfinite(slot['exp_avg']).all() and torch.isfinite(slot['exp_avg_sq']).all()
    device = tail.device
    bundle = bundle_for(arrays, world, device)
    model.train()
    perm = None
    if runner is e101:
        spec, alpha = freeze_stage(model, parent['stage_config'])
        assert model.stage.block == e101.BLOCK and stop % model.stage.block == 0
        iteration = e101.iteration
    else:
        spec = parent['fork_config']
        perm = parent['perm'].to(device) if parent['perm'] is not None else None
        iteration = shared_iteration if spec['rule'] == 'shared' else e99.fork_iteration(spec, tail, perm)
    del parent
    out.mkdir(exist_ok=False)
    u.save(out / 'config.json', cfg)
    events = engine.tensorboard(out)
    events.prev = coordinate(0)[1]
    history, blocks, curve, pending, dynamics = [], [], [], [], []
    load_names = [f'layer{i}_load{j}' for i in range(model.depth) for j in range(model.experts)]
    torch.cuda.reset_peak_memory_stats(device)

    def assess(local):
        step, tokens = coordinate(local)
        if local in fact_steps:
            measured = measure_bindings(model, arrays, runner, tail, spec, perm, bf16=cfg['bf16'])
            scores = signed_scores(measured, world)
            assert all(np.isfinite(value).all() for value in scores.values())
            np.savez_compressed(out / f'facts_{local}.npz', step=step, tokens=tokens, local=local,
                                entity=arrays['entity'], answer_x=arrays['answer_x'], answer_y=arrays['answer_y'],
                                template_names=arrays['template_names'], **scores)
        if local in dev_steps:
            if runner is e101:
                data, summary = e101.evaluate(model, held, groups, tail, spec, bf16=cfg['bf16'])
            else:
                data, summary = e99.evaluate(model, held, groups, tail, spec, perm, bf16=cfg['bf16'])
            np.savez_compressed(out / f'dev_{step}.npz', step=step, **data)
            curve.append(dict(step=step, tokens=tokens, buckets=summary))
            for bucket, fields in summary.items():
                for key in e99.METRICS:
                    if fields[key] is not None:
                        events.tb.add_scalar(f'validation/{bucket}/{key}', fields[key], tokens)
            u.save(out / 'curve.json', curve)

    try:
        assess(0)
        torch.cuda.synchronize(device)
        tick = perf_counter()
        with patch.object(engine, 'iteration', iteration), patch.object(engine, 'rate', lambda *_: LR):
            stepper = engine.Steps(cfg, model, opt, bundle, END)
            for row in range(stop):
                local = row + 1
                step, tokens = coordinate(local)
                pending.append(stepper(row))
                if runner is e101 and local % e101.BLOCK == 0:
                    audit = model.stage.advance(step, override=alpha)
                    assert audit['start_step'] == step - e101.BLOCK
                    assert audit['even_steps'] == audit['odd_steps'] == e101.BLOCK // 2
                    assert all(route['tokens'] == e101.BLOCK * TOKENS for route in audit['routes'].values())
                    assert [h['alpha_used'] for h in audit['heads']] == [h['alpha_next'] for h in audit['heads']] == alpha
                    dynamics.append(audit)
                if local == 1 or local % 32 == 0 or local in fact_steps or local in dev_steps:
                    torch.cuda.synchronize(device)
                    elapsed = perf_counter() - tick
                    records = torch.stack(pending).cpu().numpy().astype(np.float64)
                    engine.check_steps(cfg, records)
                    counts = bundle['counts'][local - len(records):local]
                    ce, aux, grad, total, *loads = np.average(records, axis=0, weights=counts)
                    increment = int(counts.sum())
                    extra = dict(grad_norm=float(grad), objective=float(total),
                                 **dict(zip(load_names, map(float, loads), strict=True)))
                    events.log(step, tokens, increment, float(ce), LR, extra=extra,
                               guide={'balance': (float(aux), cfg['lb'])})
                    blocks.append(dict(step=step, tokens=tokens, increment=increment, ce=float(ce), aux=float(aux),
                                       lr=LR, update_wall_seconds=elapsed, train_step_seconds=elapsed / len(records), **extra))
                    history.extend(records.tolist())
                    pending.clear()
                    events.tb.flush()
                    print(parent_tag, world, step, tokens, float(ce), elapsed, flush=True)
                    if local in fact_steps or local in dev_steps:
                        assess(local)
                    torch.cuda.synchronize(device)
                    tick = perf_counter()
    finally:
        events.close()
    assert not pending and len(history) == stepper.count == stop and stepper.g is not None
    assert sum(row['increment'] for row in blocks) == stop * TOKENS
    if runner is e101:
        assert len(dynamics) == stop // e101.BLOCK
        u.save(out / 'dynamics.json', dynamics)
    peak = dict(allocated=torch.cuda.max_memory_allocated(device), reserved=torch.cuda.max_memory_reserved(device))
    del stepper
    step, tokens = coordinate(stop)
    np.savez_compressed(out / 'updates.npz', rows=np.asarray(history), columns=['ce', 'balance', 'grad_norm', 'loss', *load_names],
                        steps=np.arange(START + 1, step + 1), count=bundle['counts'][:stop], lr=np.full(stop, LR))
    u.save(out / 'blocks.json', blocks)
    event_check = engine.verify_events(out, step, tokens, cfg['lb'], initial=coordinate(0)[1])
    path = out / 'final.pt'
    if runner is e101:
        e101.save_checkpoint(path, model, opt, cfg, spec, step)
    else:
        e99.save_checkpoint(path, model, opt, cfg, spec, step, perm)
    digest = u.sha(path)
    if stop < END:
        x, split = bundle['x'][stop], 'next_train'
    else:
        x = torch.as_tensor(held[:facts.BATCH, :-1].astype(np.int64), device=device)
        split = 'first_dev'
    verified = restore_audit(path, digest, runner, model, opt, cfg, spec, perm, tail, x, stop, split)
    result = dict(world=world, start=START, end=step, tokens=tokens, updates=stop, targets=stop * TOKENS,
                  checkpoints={'final.pt': dict(step=step, tokens=tokens, sha256=digest)}, events=event_check,
                  reload=verified, total_parameters=sum(p.numel() for p in model.parameters()), peak_bytes=peak,
                  update_wall_seconds=sum(row['update_wall_seconds'] for row in blocks), spec=spec)
    u.save(out / 'finish.json', result)
    return result


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def pair_results(out, arrays, fact_steps):
    initial = coordinate(0)[0]
    x_dev, y_dev = (read_npz(out / world / f'dev_{initial}.npz') for world in WORLDS)
    assert x_dev.keys() == y_dev.keys()
    for key in x_dev:
        np.testing.assert_array_equal(x_dev[key], y_dev[key])
    result = []
    for local in fact_steps:
        x, y = (read_npz(out / world / f'facts_{local}.npz') for world in WORLDS)
        step, tokens = coordinate(local)
        for side in (x, y):
            assert (side['step'], side['tokens'], side['local']) == (step, tokens, local)
            for key in ('entity', 'answer_x', 'answer_y', 'template_names'):
                np.testing.assert_array_equal(side[key], arrays[key])
        if local == 0:
            np.testing.assert_array_equal(x['candidate_logits'], y['candidate_logits'])
            np.testing.assert_array_equal(x['log_z'], y['log_z'])
            np.testing.assert_array_equal(x['nll'], y['nll'])
            np.testing.assert_array_equal(x['log_odds'], -y['log_odds'])
        result.append(dict(local=local, step=step, tokens=tokens,
                           templates=pair_summary(x, y, arrays['template_names'].tolist())))
    u.save(out / 'curve.json', result)
    return result


def run(tag, parent_tag, facts_tag, pilot):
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

    assert all(name.isidentifier() for name in (tag, parent_tag, facts_tag))
    plan = schedule(parent_tag, pilot)
    home = u.ROOT / 'analysis'
    out, parent_root, facts_root = (home / name for name in (tag, parent_tag, facts_tag))
    assert not out.exists(), out
    meta, parent_binding = e99.open_seal(parent_root, ('final.pt', 'config.json', 'settings.json', 'finish.json'))
    runner = family(meta)
    finish = u.read(parent_root / 'finish.json')
    assert finish == meta['finish'] and finish['end'] == START
    parent_sha = parent_binding['files']['final.pt']
    assert finish['checkpoints']['final.pt'] == dict(step=START, tokens=coordinate(0)[1], sha256=parent_sha)
    parent_settings = u.read(parent_root / 'settings.json')
    assert parent_settings == meta['settings']
    spec = parent_settings['stage' if runner is e101 else 'fork']
    cfg, _, _, stream, sources = e99.parent_inputs(dict(parent=spec['parent'], start=0))
    assert cfg == u.read(parent_root / 'config.json') and stream == parent_settings['stream']
    assert sources['corpus'] == meta['sources']['corpus']
    ancestry = meta['sources']['parent']
    initialization = sources['parent']
    assert ancestry['path'] == initialization['path']
    assert ancestry['manifest_sha256'] == initialization['manifest_sha256']
    e99.check_binding(ancestry)
    corpus = Path(sources['corpus']['path'])
    dev, groups = (np.load(corpus / name, mmap_mode='r', allow_pickle=False) for name in ('dev.npy', 'groups.npy'))
    held = dev[:e70.DEV_ROWS]
    assert held.shape == (e70.DEV_ROWS, facts.SPAN + 1) and held.dtype == np.uint16
    assert u.digest(held) == stream['dev_sha256']
    fact_meta, fact_binding = e99.open_seal(facts_root, ('facts.npz', 'summary.json'))
    assert fact_meta['kind'] == 'v5_e102_facts' and fact_meta['output']['sha256'] == fact_binding['files']['facts.npz']
    fact_source = fact_meta['source']
    e99.check_binding(fact_source)
    fact_groups = np.load(Path(fact_source['path']) / 'groups.npy', allow_pickle=False)
    np.testing.assert_array_equal(fact_groups, groups)
    arrays = read_npz(facts_root / 'facts.npz')
    assert arrays['train_rows'].shape == (2, END * facts.BATCH, facts.SPAN + 1)
    assert arrays['mix_rows'] == MIX * facts.BATCH and arrays['eval_x'].shape[-1] == facts.SPAN
    out.mkdir(exist_ok=False)
    code = e70.snapshot(out, u, (u, util, engine, datasets_plus, events, nat_data, per_layer, pyramid,
                                 real_data, telemetry, terms, transfer_data, e99, e99.fork, e101, e101.stage, facts))
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e102_train.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    u.save(out / 'config.json', cfg)
    settings = dict(command=sys.orig_argv, parent=parent_tag, facts=facts_tag, pilot=pilot, lr=LR, start=START,
                    binding_local_steps=plan[1], natural_dev_local_steps=plan[2], dev_sha256=stream['dev_sha256'],
                    worlds=WORLDS, nll_candidate_order=WORLDS, template_names=arrays['template_names'].tolist(),
                    model_precision='BF16 autocast with explicit FP32 CE for training and evaluation',
                    binding_read='Full-sequence forward, then select final-position logits.',
                    torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda)
    u.save(out / 'settings.json', settings)
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    side_stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    with torch.cuda.stream(side_stream):
        tail = torch.as_tensor(groups >= 2, device=device)
        results = {world: train_world(out / world, world, parent_root / 'final.pt', parent_sha, runner,
                                      arrays, held, groups, tail, plan, parent_tag, cfg, spec) for world in WORLDS}
    torch.cuda.synchronize(device)
    pair_results(out, arrays, plan[1])
    os.link(out / 'Y' / 'final.pt', out / 'final.pt')
    assert u.sha(out / 'final.pt') == results['Y']['checkpoints']['final.pt']['sha256']
    bindings = dict(parent=parent_binding, facts=fact_binding, facts_source=fact_source,
                    initialization=ancestry, corpus=sources['corpus'])
    for binding in bindings.values():
        e99.check_binding(binding)
    for name, digest in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    finish = dict(worlds=results, registration_world='Y', checkpoints=results['Y']['checkpoints'])
    u.save(out / 'finish.json', finish)
    u.seal(out, dict(kind='v5_e102_pilot' if pilot else 'v5_e102_train', settings=settings,
                     sources=bindings, code=code, finish=finish))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', required=True)
    parser.add_argument('--facts', required=True)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args(argv)
    return run(args.tag, args.parent, args.facts, args.pilot)


if __name__ == '__main__':
    main()
