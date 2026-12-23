"""Continue the two sealed E107 worlds on the prepared E108 review stream."""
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

import e102_train as train
import e106_swap as swap
import e107_restore as restore
import e108_common as common
from telemetry import save_state, store_rng


u, e99, e70, engine = train.u, train.e99, train.e70, train.engine
START, START_TOKENS = train.coordinate(train.MIX)
TOKENS, LR, WORLDS = train.TOKENS, train.LR, train.WORLDS
FACT_KEYS = ('entity', 'answer_x', 'answer_y', 'template_names', 'eval_source_row')


def coordinate(local):
    return train.coordinate(train.MIX + local)


def schedule(pilot):
    """Return the update budget and the local facts, DEV and weights coordinates."""
    if pilot:
        return 8, (0, 1, 8), (0, 8), (1,)
    return (common.STEPS, (0, 1, 8, 32, 64, 128, 256, 512, 1024, 2048),
            (0, 64, 256, 1024, 2048), (1, 32, 256, 1024))


def report_points(plan):
    stop, facts, dev, weights = plan
    return sorted(({stop, *range(64, stop + 1, 64)} | set(facts) | set(dev) | set(weights)) - {0})


def check_reference(verified, reference):
    """Match a reference that may bind fewer files from the same sealed directory."""
    assert Path(verified['path']) == Path(reference['path'])
    assert verified['manifest_sha256'] == reference['manifest_sha256']
    assert all(verified['files'][name] == digest for name, digest in reference['files'].items())


def open_inputs(parent_root, stream_root, facts_root):
    parent, parent_binding = swap.open_complete(parent_root)
    assert parent['kind'] == 'v5_e107_restore'
    settings, finish = (u.read(parent_root / f'{name}.json') for name in ('settings', 'finish'))
    assert settings == parent['settings'] and finish == parent['finish']
    assert settings['facts'] == facts_root.name and not settings['pilot']
    assert settings['worlds'] == settings['nll_candidate_order'] == list(WORLDS)
    assert settings['replay_updates'] == finish['replay_updates'] == train.MIX
    assert settings['absolute_stop'] == finish['absolute_stop'] == START and settings['lr'] == LR
    assert parent['exact_replay'] == settings['exact_replay'] == finish['exact_replay']
    assert settings['common_oracle'] == finish['common_oracle'] == 'common_oracle.json'

    sources = parent['sources']
    base_ref = sources['parent']
    base_root = parent_root.parent / settings['parent']
    base, base_binding = e99.open_seal(base_root, tuple(base_ref['files']), expected=base_ref['manifest_sha256'])
    check_reference(base_binding, base_ref)
    assert base['kind'] == 'v5_e99_fork_train'
    spec = base['settings']['fork']
    assert spec['rule'] == 'shared' and not spec['pilot']
    cfg, _, _, ancestral_stream, ancestry = e99.parent_inputs(dict(parent=spec['parent'], start=0))
    assert cfg == u.read(base_root / 'config.json') == u.read(parent_root / 'config.json')
    assert ancestral_stream == base['settings']['stream']
    assert cfg['bf16'] and cfg['graph'] and cfg['lb'] == .01
    assert cfg['batch'] == common.BATCH and cfg['arch']['balance'] == 'aux'
    corpus = ancestry['corpus']
    for reference in (sources['corpus'], base['sources']['corpus']):
        check_reference(corpus, reference)
    assert ancestry['parent']['manifest_sha256'] == sources['initialization']['manifest_sha256']
    check_reference(sources['initialization'], ancestry['parent'])

    for world in WORLDS:
        record = u.read(parent_root / world / 'finish.json')
        assert record == finish['worlds'][world] and record['world'] == world and record['spec'] == spec
        assert u.read(parent_root / world / 'config.json') == cfg
        assert (record['start'], record['end'], record['tokens'], record['updates']) == (
            train.START, START, START_TOKENS, train.MIX)
        assert record['reload'] == dict(step=START, tokens=START_TOKENS, data_cursor=START,
                                        exact=True, logits_batch='next_train')
        digest = parent_binding['files'][f'{world}/final.pt']
        assert record['checkpoints']['final.pt'] == finish['world_checkpoints'][world] == dict(
            step=START, tokens=START_TOKENS, sha256=digest)
    assert parent_binding['files']['final.pt'] == parent_binding['files']['Y/final.pt']

    facts_ref = sources['facts']
    facts_meta, facts_binding = e99.open_seal(facts_root, ('facts.npz', 'summary.json'),
                                             expected=facts_ref['manifest_sha256'])
    check_reference(facts_binding, facts_ref)
    assert facts_meta['kind'] == 'v5_e102_facts'
    assert facts_meta['output']['sha256'] == facts_binding['files']['facts.npz']
    rows, groups, stream, stream_binding = common.load_prepared(stream_root)
    stream_refs = stream['sources']
    check_reference(facts_binding, stream_refs['facts'])
    check_reference(corpus, stream_refs['dclm'])
    extended = stream_refs['dclm_e2e']
    check_reference(extended, sources['facts_source'])
    check_reference(extended, facts_meta['source'])
    e99.check_binding(extended)
    assert (stream['steps'], stream['batch'], stream['span'], stream['review_steps']) == (
        common.STEPS, common.BATCH, train.facts.SPAN, train.facts.REVIEW_STEPS)
    assert u.digest(rows) == stream['stream_sha256']
    oracle = restore.common_oracle(facts_root)
    assert oracle == u.read(parent_root / 'common_oracle.json')
    size = oracle['documents']
    indices, lines = (np.load(stream_root / name, mmap_mode='r', allow_pickle=False)
                      for name in ('index.npy', 'source_rows.npy'))
    assert u.digest(rows[:size], lines[:size], indices[:size]) == stream['common_oracle_sha256'] == oracle['sha256']

    arrays = train.read_npz(facts_root / 'facts.npz')
    assert arrays['template_names'].tolist() == settings['template_names']
    corpus_root = Path(corpus['path'])
    np.testing.assert_array_equal(groups, np.load(corpus_root / 'groups.npy', allow_pickle=False))
    held = np.load(corpus_root / 'dev.npy', mmap_mode='r', allow_pickle=False)[:e70.DEV_ROWS]
    assert held.shape == (e70.DEV_ROWS, train.facts.SPAN + 1) and held.dtype == np.uint16
    assert u.digest(held) == settings['dev_sha256'] == ancestral_stream['dev_sha256']
    bindings = dict(parent=parent_binding, stream=stream_binding, facts=facts_binding, corpus=corpus,
                    facts_source=extended, base=base_binding, initialization=sources['initialization'])
    return cfg, spec, rows, groups, held, arrays, stream, oracle, parent['exact_replay'], bindings


def load_world(path, digest, cfg, spec, device):
    model, opt, saved = e99.load_checkpoint(path, sha256=digest)
    assert saved['config'] == cfg and saved['fork_config'] == spec and saved['perm'] is None
    assert (saved['step'], saved['data_cursor'], saved['tokens']) == (START, START, START_TOKENS)
    assert isinstance(opt, torch.optim.AdamW) and model.topk == 2 and model.balance == 'aux'
    params = [p for group in opt.param_groups for p in group['params']]
    assert len(params) == len(set(params)) and set(params) == set(opt.state) == set(model.parameters())
    for group in opt.param_groups:
        assert group['fused'] and group['capturable'] and group['betas'] == (.9, .95) and group['eps'] == 1e-8
        assert group['scale'] == 1. and group['lr'].item() == group['lr'].new_tensor(LR).item()
        for p in group['params']:
            assert p.device == device and p.dtype == torch.float32
            assert group['weight_decay'] == (cfg['decay'] if p.ndim >= 2 else 0.)
            slot = opt.state[p]
            assert slot['step'].item() == START
            assert torch.isfinite(slot['exp_avg']).all() and torch.isfinite(slot['exp_avg_sq']).all()
    assert saved['rng'][1] is not None
    actual = engine.snapshot((model.state_dict(), opt.state_dict(), store_rng(device.type)))
    e99.exact_tree(actual, (saved['model'], saved['optimizer'], saved['rng']))
    return model, opt


def pack_stream(rows, groups, mode, device, seed, labels):
    bundle, active = common.pack(rows, groups, mode, device, seed=seed)
    counts = labels['counts']
    expected = {'mixed': counts, 'common': labels['common_count'], 'random': labels['common_count'],
                'zero': np.zeros_like(counts)}
    np.testing.assert_array_equal(bundle['counts'], counts)
    np.testing.assert_array_equal(active, expected[mode])
    np.testing.assert_array_equal(bundle['y'].ne(-100).sum(dim=(1, 2)).cpu().numpy(), active)
    return bundle, active


def save_facts(out, model, arrays, local):
    step, tokens = coordinate(local)
    with swap.full_precision():
        measured = swap.measure(model, arrays, last=True, bf16=False)
    np.savez_compressed(out / f'facts_{local}.npz', local=local, step=step, tokens=tokens,
                        **{key: arrays[key] for key in FACT_KEYS}, **measured)


def pair_results(out, arrays, fact_points):
    curve = []
    for local in fact_points:
        step, tokens = coordinate(local)
        sides = []
        for world in WORLDS:
            data = train.read_npz(out / world / f'facts_{local}.npz')
            assert (data['local'], data['step'], data['tokens']) == (local, step, tokens)
            for key in FACT_KEYS:
                np.testing.assert_array_equal(data[key], arrays[key])
            sides.append(train.signed_scores(data, world))
        x, y = sides
        curve.append(dict(local=local, step=step, tokens=tokens,
                          templates=train.pair_summary(x, y, arrays['template_names'].tolist())))
    u.save(out / 'curve.json', curve)
    return curve


def save_weights(out, model, local):
    path = out / f'weights_{local}.pt'
    save_state(path, engine.snapshot(model.state_dict()))
    step, tokens = coordinate(local)
    return path.name, dict(local=local, step=step, tokens=tokens, sha256=u.sha(path))


def report_block(events, cfg, records, names, counts, active, local, seconds):
    engine.check_steps(cfg, records)
    ce, aux, grad, total, *loads = map(float, np.average(records, axis=0, weights=counts))
    step, tokens = coordinate(local)
    increment = int(counts.sum())
    extra = dict(active_count=int(active.sum()), grad_norm=grad, objective=total,
                 **dict(zip(names, loads, strict=True)))
    events.log(step, tokens, increment, ce, LR, extra=extra, guide={'balance': (aux, cfg['lb'])})
    return dict(local=local, step=step, tokens=tokens, increment=increment, ce=ce, aux=aux, lr=LR,
                update_wall_seconds=seconds, train_step_seconds=seconds / len(records), **extra)


def save_final(out, model, opt, cfg, spec, tail, x, local, split):
    path = out / 'final.pt'
    step, tokens = coordinate(local)
    e99.save_checkpoint(path, model, opt, cfg, spec, step, None)
    digest = u.sha(path)
    audit = train.restore_audit(path, digest, e99, model, opt, cfg, spec, None, tail, x,
                                train.MIX + local, split)
    return dict(step=step, tokens=tokens, sha256=digest), audit


def train_world(out, world, path, digest, cfg, spec, bundle, active, held, groups, tail, arrays, plan, mode):
    stop, fact_points, dev_points, weight_points = plan
    device = tail.device
    model, opt = load_world(path, digest, cfg, spec, device)
    model.train()
    out.mkdir(exist_ok=False)
    u.save(out / 'config.json', cfg)
    events = engine.tensorboard(out)
    events.prev = START_TOKENS
    names = [f'layer{i}_load{j}' for i in range(model.depth) for j in range(model.experts)]
    curve, blocks, history, weights = [], [], [], {}

    def assess(local):
        if local in fact_points:
            save_facts(out, model, arrays, local)
        if local in dev_points:
            step, tokens = coordinate(local)
            raw, summary = e99.evaluate(model, held, groups, tail, spec, bf16=cfg['bf16'])
            np.savez_compressed(out / f'dev_{step}.npz', local=local, step=step, tokens=tokens, **raw)
            curve.append(dict(local=local, step=step, tokens=tokens, buckets=summary))
            for bucket, fields in summary.items():
                for key in e99.METRICS:
                    if fields[key] is not None:
                        events.tb.add_scalar(f'validation/{bucket}/{key}', fields[key], tokens)
        if local in weight_points:
            name, receipt = save_weights(out, model, local)
            weights[name] = receipt

    peak = dict(allocated=0, reserved=0)
    counts = bundle['counts']
    try:
        assess(0)
        with patch.object(engine, 'iteration', common.iteration_for(mode)), patch.object(engine, 'rate', lambda *_: LR):
            stepper = engine.Steps(cfg, model, opt, bundle, bundle['steps'])
            previous = 0
            for local in report_points(plan):
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                tick = perf_counter()
                pending = [stepper(row) for row in range(previous, local)]
                torch.cuda.synchronize(device)
                seconds = perf_counter() - tick
                peak['allocated'] = max(peak['allocated'], torch.cuda.max_memory_allocated(device))
                peak['reserved'] = max(peak['reserved'], torch.cuda.max_memory_reserved(device))
                records = torch.stack(pending).cpu().numpy().astype(np.float64)
                del pending
                if mode == 'zero':
                    assert (records[:, 0] == 0.).all()
                block = report_block(events, cfg, records, names, counts[previous:local],
                                     active[previous:local], local, seconds)
                history.append(records)
                blocks.append(block)
                events.tb.flush()
                print(mode, world, block['step'], block['tokens'], block['ce'], block['active_count'], seconds, flush=True)
                assess(local)
                previous = local
    finally:
        events.close()
    assert previous == stepper.count == stop and stepper.g is not None
    del stepper
    step, tokens = coordinate(stop)
    assert sum(block['increment'] for block in blocks) == tokens - START_TOKENS
    assert sum(block['active_count'] for block in blocks) == int(active[:stop].sum())
    np.savez_compressed(out / 'updates.npz', rows=np.concatenate(history),
                        columns=['ce', 'balance', 'grad_norm', 'loss', *names], steps=np.arange(START + 1, step + 1),
                        count=counts[:stop], active_count=active[:stop], lr=np.full(stop, LR))
    u.save(out / 'blocks.json', blocks)
    u.save(out / 'curve.json', curve)
    event_check = engine.verify_events(out, step, tokens, cfg['lb'], initial=START_TOKENS)
    if stop < bundle['steps']:
        x, split = bundle['x'][stop], 'next_train'
    else:
        x = torch.as_tensor(held[:common.BATCH, :-1].astype(np.int64), device=device)
        split = 'first_dev'
    checkpoint, audit = save_final(out, model, opt, cfg, spec, tail, x, stop, split)
    receipt = dict(world=world, mode=mode, start=START, end=step, tokens=tokens, updates=stop,
                   targets=tokens - START_TOKENS, active_targets=int(active[:stop].sum()),
                   parent_checkpoint_sha256=digest, checkpoints={'final.pt': checkpoint}, weights=weights,
                   events=event_check, reload=audit, total_parameters=sum(p.numel() for p in model.parameters()),
                   peak_bytes=peak, update_wall_seconds=sum(block['update_wall_seconds'] for block in blocks),
                   cuda_graph_capture_call=4, spec=spec)
    u.save(out / 'finish.json', receipt)
    return receipt


def snapshot_code(out):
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

    code = e70.snapshot(out, u, (u, util, engine, datasets_plus, events, nat_data, per_layer, pyramid,
                                real_data, telemetry, terms, transfer_data, e99, e99.fork, train.e101,
                                train.e101.stage, train, train.facts, swap, restore, common))
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e108_train.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return code


def run(tag, mode, parent_tag, stream_tag, facts_tag, pilot):
    assert all(name.isidentifier() for name in (tag, parent_tag, stream_tag, facts_tag))
    home = u.ROOT / 'analysis'
    out, parent_root, stream_root, facts_root = (home / name for name in (tag, parent_tag, stream_tag, facts_tag))
    assert not out.exists(), out
    cfg, spec, rows, groups, held, arrays, stream, oracle, exact, bindings = open_inputs(
        parent_root, stream_root, facts_root)
    labels = train.read_npz(stream_root / 'labels.npz')
    np.testing.assert_array_equal(labels['counts'], np.full(common.STEPS, TOKENS))
    plan = schedule(pilot)
    stop, fact_points, dev_points, weight_points = plan
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    environment = dict(python=sys.version, platform=platform.platform(), torch=str(torch.__version__),
                       numpy=np.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                       device=str(device), gpu=torch.cuda.get_device_name(device),
                       capability=torch.cuda.get_device_capability(device),
                       matmul_precision=torch.get_float32_matmul_precision(),
                       matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                       cudnn_tf32=torch.backends.cudnn.allow_tf32)
    settings = dict(command=sys.orig_argv, environment=environment, mode=mode, pilot=pilot, parent=parent_tag,
                    stream=stream_tag, facts=facts_tag, worlds=WORLDS, nll_candidate_order=WORLDS,
                    fork_config=spec, start=START, start_tokens=START_TOKENS, updates=stop, lr=LR,
                    tokens_per_update=TOKENS, random_seed=stream['random_seed'],
                    binding_local_steps=fact_points, natural_dev_local_steps=dev_points,
                    weight_local_steps=weight_points, stream_sha256=stream['stream_sha256'], common_oracle=oracle,
                    dev_sha256=u.digest(held), exact_replay=exact,
                    e102_trajectory='historical suffix equivalence untested' if exact else 'independent E107 continuation',
                    training_precision='BF16 autocast with FP32 CE',
                    binding_precision='FP32, TF32 disabled, last-position logits',
                    timing='Synchronized update wall time including graph capture. Peak memory sampled at report boundaries before evaluation and writes.')
    out.mkdir(exist_ok=False)
    code = snapshot_code(out)
    u.save(out / 'config.json', cfg)
    u.save(out / 'settings.json', settings)
    side_stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    results = {}
    with torch.cuda.stream(side_stream):
        bundle, active = pack_stream(rows, groups, mode, device, stream['random_seed'], labels)
        tail = torch.as_tensor(groups >= 2, device=device)
        for world in WORLDS:
            name = f'{world}/final.pt'
            results[world] = train_world(out / world, world, parent_root / name, bindings['parent']['files'][name],
                                         cfg, spec, bundle, active, held, groups, tail, arrays, plan, mode)
    torch.cuda.synchronize(device)
    pair_results(out, arrays, fact_points)
    os.link(out / 'Y' / 'final.pt', out / 'final.pt')
    assert u.sha(out / 'final.pt') == results['Y']['checkpoints']['final.pt']['sha256']
    for receipt in bindings.values():
        e99.check_binding(receipt)
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    finish = dict(worlds=results, registration_world='Y', checkpoints=results['Y']['checkpoints'],
                  exact_replay=exact, e102_trajectory=settings['e102_trajectory'])
    u.save(out / 'finish.json', finish)
    u.seal(out, dict(kind='v5_e108_train_pilot' if pilot else 'v5_e108_train', settings=settings,
                     sources=bindings, code=code, finish=finish))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--mode', required=True, choices=common.MODES)
    parser.add_argument('--parent', required=True)
    parser.add_argument('--stream', required=True)
    parser.add_argument('--facts', required=True)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args(argv)
    return run(args.tag, args.mode, args.parent, args.stream, args.facts, args.pilot)


if __name__ == '__main__':
    main()
