"""Train a six-layer native MoE on the sealed DCLM prefix with five full checkpoints."""
import argparse
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy as np
import torch


PARENT = 'remote/n8e/results'
TEMPLATE = 'train/2841_base_01_rg_native/config.json'
DATA = 'inputs/dclm'
DATA_SEED = 702841
ROWS, SPAN, BATCH, DEV_ROWS = 65536, 256, 32, 512
T3_STOP = 155536
MARKS = (128, 512, 1024, 1536, 2048)
COORDINATE = 'completed_optimizer_updates'
INPUT_FILES = ('train.npy', 'train_index.npy', 'groups.npy', 'dev.npy', 'dev_index.npy')
CORPUS_MANIFEST_SHA = '56008a5fd0add5a558afdc8ec88a6719dfdb28eafeb6a1319338cdb583bb4c6f'
CORPUS_SOURCES = ['history_routing_train_dclm_global01_local0', 'history_routing_val_dclm_global10_local9']
TRAIN_SOURCE_DIR = Path('/data/share/dclm_baseline_1.0_10prct/dclm_baseline_1.0_10prct'
                        '/global-shard_01_of_10/local-shard_0_of_10')
CORPUS_SOURCE_DIGESTS = {
    str(TRAIN_SOURCE_DIR / 'shard_00000000_processed.jsonl.zst'):
        'c006fce0b12ea2366ed94503344c7bc539e17c0aa10159a632272dd6d2929bdb',
    str(TRAIN_SOURCE_DIR / 'shard_00000001_processed.jsonl.zst'):
        'ae6f05b12af96a05508bbe696e9e2904547239b42d3ca322495cbfbc6f62fa24',
    str(TRAIN_SOURCE_DIR / 'shard_00000002_processed.jsonl.zst'):
        '60c3eecb90ebda4cb3203a59af1e728bbe7e3250de478bb8dc43c8a755632585',
    '/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1/input/heldout_global10_local9_00000.jsonl.zst':
        '87492fac43700fc67579851681676c4d470405768741e3737ea2982b6f06dcf5',
}


def config_for(parent, seed):
    arch = parent['arch']
    expected = dict(engine='per_layer', vocab=8192, dim=256, hidden=256, heads=4,
                    experts=4, span=SPAN, depth=3, balance='aux', rotary=True)
    assert all(arch[key] == value for key, value in expected.items())
    assert arch.get('route', 'flat') == 'flat' and arch.get('topk', 2) == 2
    assert arch.get('match', 'gg') == 'gg' and arch.get('content_path', 'native') == 'native'
    assert not arch.get('lexical', False)
    assert all(arch.get(key) is None for key in (
        'first_window', 'condition', 'coupling', 'relation', 'last_phase', 'scales', 'resolution'))
    assert arch.get('rotary_layers') in (None, 'rrr')
    assert (parent['task'], parent['dose'], parent['data'], parent['batch']) == ('natural', 'base', DATA, BATCH)
    assert parent.get('epochs', 1) == 1 and parent['task_config']['rows'] == ROWS
    assert (parent['lr'], parent['decay'], parent['lb']) == (.002, .1, .01)
    assert parent['bf16'] and parent['graph'] and not parent['smoke']
    assert not parent.keys() & {'fork', 'teacher', 'refine', 'context_gain', 'decoder_rates', 'post_rates'}
    assert parent.get('guard') is None and not parent.get('rates')
    new_arch = dict(arch, depth=6)
    if arch.get('rotary_layers') == 'rrr':
        new_arch['rotary_layers'] = 'rrrrrr'
    task = dict(parent['task_config'], data_seed=DATA_SEED, rows=ROWS, split='dev', validation=DEV_ROWS,
                curve_rows=DEV_ROWS)
    protocol = dict(train_span=[0, ROWS], t3_span=[ROWS, T3_STOP], dev_span=[0, DEV_ROWS],
                    order='numpy.default_rng(data_seed).permutation(rows) after selecting the prefix',
                    coordinate=COORDINATE, checkpoints=list(MARKS))
    return dict(parent, arch=new_arch, task_config=task, seed=seed, world=seed,
                compact=False, label='rg6_clean', e70_protocol=protocol)


def row_order(rows):
    return np.random.default_rng(DATA_SEED).permutation(rows)


def stage_schedule(cfg, bundle):
    marks = tuple(cfg['e70_protocol']['checkpoints'])
    assert marks == MARKS and bundle['steps'] == marks[-1]
    return set(marks), {step: ('tail',) for step in marks}


def physical_dev_index(u, root, train_index, dev_index):
    """Give the verified DEV file a distinct shard ID for the isolation audit."""
    link = u.read(root / 'source.json')
    meta_path = Path(link['root']) / 'manifest.json'
    assert u.sha(meta_path) == link['manifest'] == CORPUS_MANIFEST_SHA, 'unexpected E70 upstream corpus manifest'
    source = u.read(meta_path)
    assert source['source'] == CORPUS_SOURCES, 'unexpected E70 corpus sources'
    assert source['digests'] == CORPUS_SOURCE_DIGESTS, 'unexpected E70 physical shard digests'
    np.testing.assert_array_equal(np.unique(train_index['shard']), [0, 1, 2])
    assert (dev_index['shard'] == 0).all(), 'unexpected E70 DEV shard IDs'
    audit_index = dev_index.copy()
    audit_index['shard'] = 3
    return audit_index


def audit_isolation(disjoint_documents, train, train_index, t3, t3_index, dev, dev_index):
    kept, audit = disjoint_documents(train, train_index, {'dev': (dev, dev_index), 't3': (t3, t3_index)})
    assert np.array_equal(kept['dev'], np.arange(len(dev))), audit['dev']
    assert audit['t3']['train_overlap'] == 0, audit['t3']
    return audit


def replace_stream(cfg, bundle, prefix, groups, validation, digest):
    batch, span = cfg['batch'], cfg['arch']['span']
    n = cfg['task_config']['rows']
    steps = bundle['steps']
    assert prefix.shape == (n, span + 1) and n == steps * batch and prefix.dtype == np.uint16
    assert prefix.max() < cfg['arch']['vocab']
    assert validation.shape == (cfg['task_config']['validation'], span + 1)
    np.testing.assert_array_equal(bundle['groups'], groups)
    for key in ('tail', 'curve'):
        vx, vy = bundle['tests'][key]
        np.testing.assert_array_equal(vx.cpu().numpy(), validation[:, :-1])
        np.testing.assert_array_equal(vy.cpu().numpy(), validation[:, 1:])
    assert bundle['post'] == digest(validation)
    order = row_order(n)
    words = prefix[order]
    device = bundle.pop('x').device
    del bundle['y']
    x, y = (torch.as_tensor(values.astype(np.int64), device=device).reshape(steps, batch, span)
            for values in (words[:, :-1], words[:, 1:]))
    # Compare the finished batch tensors with the immutable source slices before training.
    np.testing.assert_array_equal(x.cpu().numpy().reshape(n, span), prefix[order, :-1])
    np.testing.assert_array_equal(y.cpu().numpy().reshape(n, span), prefix[order, 1:])
    counts = np.full(steps, batch * span, dtype=np.int64)
    tail_count = np.cumsum((groups[words[:, 1:]] >= 2).reshape(steps, batch, span).sum((1, 2)))
    bundle.update(x=x, y=y, counts=counts, tail_count=tail_count, stream=digest(words))
    return order


def audit_payload(state, model, cfg, step, tokens):
    assert state['config'] == cfg
    assert state['step'] == state['data_cursor'] == step and state['coordinate'] == COORDINATE
    assert state['tokens'] == tokens and state['rng']
    model.load_state_dict(state['model'], strict=True)
    assert all(torch.isfinite(value).all() for value in state['model'].values())
    optimizer = state['optimizer']
    slots = optimizer['state']
    ids = [key for group in optimizer['param_groups'] for key in group['params']]
    assert len(ids) == len(set(ids)) == len(list(model.parameters())) and set(ids) == slots.keys()
    for item in slots.values():
        assert item['step'].item() == step
        assert torch.isfinite(item['exp_avg']).all() and torch.isfinite(item['exp_avg_sq']).all()


def audit_stages(u, engine, dst, cfg, bundle):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    counts, tails = bundle['counts'], bundle['tail_count']
    steps, tokens = len(counts), int(counts.sum())
    assert steps == MARKS[-1] and u.read(dst / 'config.json') == cfg
    info = u.read(dst / 'start.json')
    assert (info['stream'], info['post'], info['steps'], info['budget'], info['cursor']) == (
        bundle['stream'], bundle['post'], steps, tokens, 0)
    checkpoints = u.read(dst / 'checkpoints.json')
    names = ['final.pt' if step == steps else f'step{step}.pt' for step in MARKS]
    assert checkpoints.keys() == set(names)
    curve = u.read(dst / 'curve.json')
    assert [row['step'] for row in curve] == list(MARKS)
    metrics = u.read(dst / 'metrics.json')
    assert metrics['evals'] == curve and metrics['info'] == info
    with np.load(dst / 'updates.npz', allow_pickle=False) as updates:
        np.testing.assert_array_equal(updates['count'], counts)
        np.testing.assert_array_equal(updates['tail_count'], tails)
        channels = [f'layer{i}_load{j}' for i in range(6) for j in range(4)]
        np.testing.assert_array_equal(updates['columns'], ['ce', 'balance', 'grad_norm', 'loss', *channels])
        assert updates['rows'].shape == (steps, 28) and updates['lr'].shape == (steps,)
        engine.check_steps(cfg, updates['rows'])
    assert u.read(dst / 'events.json') == engine.verify_events(dst, steps, tokens, cfg['lb'])
    events = EventAccumulator(str(dst / 'tensorboard'), size_guidance={'scalars': 0}).Reload()
    for metric in ('nll', 'acc'):
        for event, row in zip(events.Scalars(f'validation/tail/{metric}'), curve, strict=True):
            assert event.step == row['tokens']
            np.testing.assert_allclose(event.value, row['tail'][metric], rtol=1e-6, atol=1e-7)
    timing = {}
    elapsed, previous = 0., 0
    for block in u.read(dst / 'blocks.json'):
        elapsed += (block['step'] - previous) * block['train_step_seconds']
        previous = block['step']
        timing[previous] = elapsed
    assert previous == steps
    np.testing.assert_allclose(elapsed, metrics['seconds'], rtol=1e-10, atol=1e-10)

    cpu = engine.build(cfg['arch'])
    model, optimizer = engine.make_model(cfg)
    rng = engine.store_rng('cuda')
    stages = []
    try:
        for step, name, row in zip(MARKS, names, curve, strict=True):
            expected = int(counts[:step].sum())
            path = dst / name
            record = checkpoints[name]
            assert record == dict(sha=u.sha(path), step=step, tokens=expected)
            assert row['tokens'] == expected and row['tail_seen'] == int(tails[step - 1])
            evaluation = dst / f'tail_{step}.npz'
            with np.load(evaluation, allow_pickle=False) as raw:
                assert raw['loss'].shape == raw['pred'].shape == (DEV_ROWS, SPAN)
                assert np.isfinite(raw['loss']).all() and row['tail']['n'] == DEV_ROWS * SPAN
                np.testing.assert_allclose(raw['loss'].mean(dtype=np.float64), row['tail']['nll'])
            state = torch.load(path, map_location='cpu', weights_only=False)
            audit_payload(state, cpu, cfg, step, expected)
            fingerprint = engine.fingerprint(cpu)
            del state
            assert engine.load_state(cfg, path, model, optimizer) == (step, expected)
            assert engine.fingerprint(model) == fingerprint
            stages.append(dict(**record, fingerprint=fingerprint, train_seconds=timing[step],
                               checkpoint=f'train/{name}', config='train/config.json', curve='train/curve.json',
                               evaluation=f'train/{evaluation.name}', validation=row['tail']))
    finally:
        engine.load_rng(rng)
    assert stages[-1]['fingerprint'] == metrics['final'] and stages[-1]['sha'] == metrics['sha']
    return stages


def snapshot(out, u, modules):
    src = out / 'src'
    src.mkdir()
    script = Path(__file__).resolve()
    paths = (script, script.with_name('test_e70_train.py'), *(Path(m.__file__).resolve() for m in modules))
    hashes = {}
    for path in paths:
        hashes[str(path)] = u.sha(path)
        shutil.copyfile(path, src / path.name)
    return hashes


def run(tag, seed):
    import datasets_plus
    import engine
    import events
    import per_layer
    import pyramid
    import real_data
    import sae_collect
    import telemetry
    import terms
    import transfer_data
    import universal as u
    import util

    assert tag.isidentifier()
    parent = u.ROOT / PARENT
    parent_manifest = parent / 'manifest.json'
    parent_sha = u.sha(parent_manifest)
    parent_files = {TEMPLATE: u.read(parent_manifest)['files'][TEMPLATE]}
    u.check_files(parent, parent_files)
    cfg = config_for(u.read(parent / TEMPLATE), seed)
    root = u.ROOT / DATA
    manifest = root / 'manifest.json'
    manifest_sha = u.sha(manifest)
    assert manifest_sha == cfg['asset_hash']
    corpus = u.read(manifest)
    assert (corpus['kind'], corpus['train'], corpus['span'], corpus['vocab']) == ('natural', 205666, SPAN, 8192)
    files = {key: corpus['files'][key] for key in (*INPUT_FILES, 'source.json')}
    u.check_files(root, files)
    train, index, groups, dev, dev_index = (
        np.load(root / key, mmap_mode='r', allow_pickle=False) for key in INPUT_FILES)
    assert len(train) == len(index) == corpus['train'] and len(dev) == len(dev_index) >= DEV_ROWS
    audit_dev_index = physical_dev_index(u, root, index, dev_index)
    prefix, validation = train[:ROWS], dev[:DEV_ROWS]
    audit = audit_isolation(sae_collect.disjoint_documents, prefix, index[:ROWS], train[ROWS:T3_STOP],
                            index[ROWS:T3_STOP], validation, audit_dev_index[:DEV_ROWS])

    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    code = snapshot(out, u, (engine, datasets_plus, transfer_data, real_data, per_layer, pyramid,
                             telemetry, events, terms, u, util, sae_collect))
    shutil.copyfile(parent / TEMPLATE, out / 'template_config.json')
    assert u.sha(out / 'template_config.json') == parent_files[TEMPLATE]
    bundle = engine.world(cfg)
    order = replace_stream(cfg, bundle, prefix, groups, validation, u.digest)
    order_path = out / 'row_order.npy'
    np.save(order_path, order, allow_pickle=False)
    np.testing.assert_array_equal(np.load(order_path, allow_pickle=False), order)
    stream = dict(train_sha256=bundle['stream'], dev_sha256=bundle['post'], row_order_sha256=u.sha(order_path),
                  protocol=cfg['e70_protocol'], deduplication=audit)
    u.save(out / 'stream.json', stream)
    with patch.object(datasets_plus, 'points', stage_schedule):
        engine.run(cfg, out / 'train', bundle=bundle, verify=True)
    stages = audit_stages(u, engine, out / 'train', cfg, bundle)
    u.save(out / 'stages.json', stages)
    u.check_files(root, files)
    u.check_files(parent, parent_files)
    assert u.sha(manifest) == cfg['asset_hash'] and u.sha(parent_manifest) == parent_sha
    for name, digest in code.items():
        path = Path(name)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    u.seal(out, dict(kind='v5_e70_train', config=cfg, command=sys.orig_argv, code=code, stages=stages,
                     parent=dict(path=PARENT, manifest_sha256=parent_sha, files=parent_files),
                     input=dict(path=DATA, manifest_sha256=cfg['asset_hash'], files=files), stream=stream))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--seed', type=int, required=True)
    args = parser.parse_args(argv)
    return run(args.tag, args.seed)


if __name__ == '__main__':
    main()
