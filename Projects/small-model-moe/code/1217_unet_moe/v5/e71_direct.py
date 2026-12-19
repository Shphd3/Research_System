"""Measure E71 update transfer at a sealed E70 checkpoint."""
import argparse
import csv
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

import e70_train
import e71_dynamics as dynamics
import lex_pairs
import lex_triples


PARENTS = ('e70a2', 'e70b')
SIDES = ('source', 'target')
BLOCKS, SAMPLES = 12, 24
COMMON_RANGES = ((155536, 157768), (157768, 160000))
COLUMNS = ('line', 'index', 'block', 'sample', 'kind', 'pos', 'token', 'target', 'nx', 'ny', 'nxy')
METRICS = ('group', 'action', 'source', 'target', 'gain', 'first_order', 'grad_dot', 'cosine',
           'source_grad_norm', 'target_grad_norm', 'update_norm', 'parameter_count', 'zero_gradient',
           'route_switch')


def _check_triples(data, arrays, assignment, blocks, samples, width, train_stop, t3_stop):
    train, index, groups, counts = arrays
    line, pos = data['line'], data['pos']
    assert line.shape == pos.shape == (blocks * 3 * samples,)
    assert ((train_stop <= line) & (line < t3_stop)).all(), 'ABC line outside T3'
    assert ((lex_pairs.FIRST <= pos) & (pos < train.shape[1] - 1)).all()
    expected = lex_triples.split_columns(train, index, groups, counts, line, pos, blocks, samples, width)
    for name, value in expected.items():
        np.testing.assert_array_equal(data[name], value, err_msg=name)
    x, y, kind = data['token'], data['target'], data['kind']
    assert ((groups[x] < 2) & (groups[y] >= 2) & (x != y) & (data['nx'] >= 1)).all()
    np.testing.assert_array_equal(assignment[x], data['block'])
    np.testing.assert_array_equal(data['ny'], kind > 0)
    np.testing.assert_array_equal(data['nxy'], kind == 2)
    for name in ('token', 'target', 'nx', 'position_bin'):
        matched = data[name].reshape(blocks, 3, samples)
        np.testing.assert_array_equal(matched, np.repeat(matched[:, :1], 3, axis=1), err_msg=name)


def _common_rows(a, candidates, train, index, groups):
    """Choose the lowest eligible unused line at each A position, in A order."""
    remaining = candidates.copy()
    lines = []
    for pos in a['pos']:
        words = train[remaining, pos:pos + 2]
        eligible = np.flatnonzero((groups[words] < 2).all(axis=1))
        assert len(eligible), f'no common document available at position {pos}'
        take = eligible[0]
        lines.append(remaining[take])
        remaining = np.delete(remaining, take)
    line = np.asarray(lines)
    pos = a['pos']
    x, y = train[line, pos], train[line, pos + 1]
    nx, ny, nxy, _ = lex_triples.prefix_counts(train[line], pos, x, y)
    return dict(line=line, index=index[line], block=a['block'], sample=a['sample'],
                kind=np.full_like(a['kind'], 3), pos=pos, token=x, target=y, nx=nx, ny=ny, nxy=nxy)


def build_panels(splits, arrays, assignment, fold, *, width, blocks=BLOCKS, samples=SAMPLES,
                 train_stop=e70_train.ROWS, t3_stop=e70_train.T3_STOP, common_ranges=COMMON_RANGES):
    """Select complementary T3 blocks and add position-matched common documents."""
    from sae_collect import disjoint_documents

    train, index, groups, _ = arrays
    abc, all_abc = {}, {}
    for side_number, side in enumerate(SIDES):
        data = splits[side]
        _check_triples(data, arrays, assignment, blocks, samples, width, train_stop, t3_stop)
        half = (fold + side_number) % 2
        take = data['block'] // (blocks // 2) == half
        abc[side] = {name: data[name][take] for name in COLUMNS}
        all_abc[side] = data['line']
    target_words = np.concatenate([splits[side]['target'][splits[side]['kind'] == 0] for side in SIDES])
    assert np.unique(target_words).size == len(target_words), 'T3 target reused across triples'
    words = [np.union1d(abc[side]['token'], abc[side]['target']) for side in SIDES]
    assert not np.intersect1d(*words).size, 'ABC vocabulary overlap across panels'

    # Audit all ABC documents before selecting D, and deduplicate all four D
    # candidate pools in fixed order so changing folds cannot reuse an identity.
    candidates = {}
    for side, (low, high) in zip(SIDES, common_ranges, strict=True):
        for half, lines in enumerate(np.split(np.arange(low, high), 2)):
            candidates[f'{side}.{half}'] = lines
    pools = {name: (train[lines], index[lines]) for name, lines in (all_abc | candidates).items()}
    kept, audit = disjoint_documents(train[:train_stop], index[:train_stop], pools)
    for side in SIDES:
        assert audit[side]['excluded'] == 0, (side, audit[side])

    result = {}
    for side in SIDES:
        data = abc[side]
        is_a = data['kind'] == 0
        a = {name: values[is_a] for name, values in data.items()}
        pool = f'{side}.{fold}'
        common = _common_rows(a, candidates[pool][kept[pool]], train, index, groups)
        combined = {name: np.concatenate((data[name], common[name])) for name in COLUMNS}
        order = np.lexsort((combined['sample'], combined['kind'], combined['block']))
        result[side] = {name: values[order] for name, values in combined.items()}
        counts = np.bincount(result[side]['kind'])
        np.testing.assert_array_equal(counts, np.full(4, blocks // 2 * samples))
    return result


def masked_inputs(train, data):
    """Return [N,T] visible prefixes with constant zero after the measured token."""
    words = train[data['line']]
    row = np.arange(len(words))
    pos = data['pos']
    np.testing.assert_array_equal(words[row, pos], data['token'])
    np.testing.assert_array_equal(words[row, pos + 1], data['target'])
    visible = np.arange(words.shape[1] - 1)[None, :] <= pos[:, None]
    return np.where(visible, words[:, :-1], 0).astype(np.int64)


def metric_rows(arm):
    """Yield CSV records in target class order. Positive gain is a CE decrease."""
    shared = {key: arm[key] for key in ('group', 'action', 'source', 'zero_gradient', 'parameter_count')}
    shared['source'] = -1 if arm['source'] is None else arm['source']
    shared['update_norm'] = arm['update_norm'].item()
    shared['source_grad_norm'] = None if arm['source_grad_norm'] is None else arm['source_grad_norm'].item()
    for j, gain in enumerate(arm['target_mean_gain']):
        route = arm['target_switch_rate'][j].tolist()
        row = dict(shared, target=j, gain=gain.item(), route_switch=sum(route) / len(route))
        for key in ('first_order', 'grad_dot', 'cosine', 'target_grad_norm'):
            row[key] = None if arm[key] is None else arm[key][j].item()
        row.update({f'route_switch_l{i}': rate for i, rate in enumerate(route)})
        yield row


def write_effects(out, arms, layers):
    """Write CSV rows as arms arrive and retain only the compact effect arrays."""
    records = []
    baseline = None
    fields = (*METRICS, *(f'route_switch_l{i}' for i in range(layers)))
    with (out / 'metrics.csv').open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        count = 0
        for arm in arms:
            writer.writerows(metric_rows(arm))
            if baseline is None:
                baseline = arm['baseline_nll'].cpu().numpy()
            source = -1 if arm['source'] is None else arm['source']
            records.append((arm['group'], arm['action'], source, arm['gain'].cpu().numpy(),
                            arm['switched'].cpu().numpy()))
            count += 1
            if count % 9 == 0:
                file.flush()
                print(arm['group'], count, flush=True)
    group, action, source, gain, switched = zip(*records)
    np.savez_compressed(out / 'effects.npz', group=group, action=action, source=source,
                        gain=np.stack(gain), switched=np.stack(switched), baseline_nll=baseline)
    return len(records)


def _sealed_files(u, root, kind, names):
    path = root / 'manifest.json'
    digest = u.sha(path)
    manifest = u.read(path)
    assert manifest['kind'] == kind
    files = {name: manifest['files'][name] for name in names}
    u.check_files(root, files)
    return manifest, dict(path=str(root), manifest_sha256=digest, files=files)


def _optimizer_equal(actual, saved):
    if torch.is_tensor(saved):
        torch.testing.assert_close(actual.detach().cpu(), saved, atol=0, rtol=0)
    elif isinstance(saved, dict):
        assert actual.keys() == saved.keys()
        for key, value in saved.items():
            _optimizer_equal(actual[key], value)
    elif isinstance(saved, (tuple, list)):
        for left, right in zip(actual, saved, strict=True):
            _optimizer_equal(left, right)
    else:
        assert actual == saved


def _native_batches(model, panel, batch):
    report = []
    for start in range(0, len(panel.x), batch):
        stop = min(start + batch, len(panel.x))
        part = slice(start, stop)
        chunk = dynamics.Panel(panel.x[part], panel.pos[part], panel.y[part], panel.kind[part])
        report.append(dict(start=start, stop=stop, **dynamics.check_native(model, chunk, batch)))
    return report


def run(tag, parent, step, fold, batch, groups):
    import engine
    import per_layer
    import pyramid
    import sae_collect
    import universal as u

    started = time.monotonic()
    assert tag.isidentifier() and parent in PARENTS and tag not in PARENTS
    assert step in e70_train.MARKS and fold in (0, 1) and batch > 0
    analysis = u.ROOT / 'analysis'
    out = analysis / tag
    home = analysis / parent
    dclm = u.ROOT / e70_train.DATA
    t3 = analysis / 't3triples'
    checkpoint = f'train/{"final.pt" if step == e70_train.MARKS[-1] else f"step{step}.pt"}'
    source_names = ('src/engine.py', 'src/per_layer.py', 'src/pyramid.py')
    parent_manifest, parent_input = _sealed_files(
        u, home, 'v5_e70_train', ('stages.json', 'train/config.json', checkpoint, *source_names))
    cfg = u.read(home / 'train/config.json')
    assert cfg == parent_manifest['config']
    stages = u.read(home / 'stages.json')
    assert stages == parent_manifest['stages']
    stage = stages[e70_train.MARKS.index(step)]
    tokens = step * e70_train.BATCH * e70_train.SPAN
    assert (stage['step'], stage['tokens'], stage['checkpoint'], stage['config']) == (
        step, tokens, checkpoint, 'train/config.json')
    assert stage['sha'] == parent_input['files'][checkpoint]
    assert cfg['e70_protocol']['train_span'] == [0, e70_train.ROWS]
    assert cfg['e70_protocol']['t3_span'] == [e70_train.ROWS, e70_train.T3_STOP]

    corpus = lex_pairs._input_identity(dclm, u)
    assert corpus['manifest_sha256'] == cfg['asset_hash'] == parent_manifest['input']['manifest_sha256']
    triples, triple_input = _sealed_files(u, t3, 'v5_lexical_triples',
                                         ('token_blocks.npy', 'source.npz', 'target.npz'))
    assert triples['input'] == corpus
    triple_cfg = triples['config']
    assert (triple_cfg['blocks'], triple_cfg['n'], triples['split_rows']) == (BLOCKS, SAMPLES, 3 * BLOCKS * SAMPLES)
    assert triple_cfg['line_range'] == cfg['e70_protocol']['t3_span']
    arrays = lex_pairs._load_inputs(dclm)
    assert arrays[0].shape == (205666, 257)
    assignment = np.load(t3 / 'token_blocks.npy', allow_pickle=False)
    splits = {}
    for side in SIDES:
        with np.load(t3 / f'{side}.npz', allow_pickle=False) as archive:
            splits[side] = {name: archive[name] for name in archive.files}
    rows = build_panels(splits, arrays, assignment, fold, width=triple_cfg['bin'])

    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, optimizer = engine.make_model(cfg)
    device = next(model.parameters()).device
    state = torch.load(home / checkpoint, map_location='cpu', weights_only=False)
    e70_train.audit_payload(state, model, cfg, step, tokens)
    assert engine.load_state(cfg, home / checkpoint, model, optimizer) == (step, tokens)
    saved_optimizer = state['optimizer']
    _optimizer_equal(optimizer.state_dict(), saved_optimizer)
    for group in optimizer.param_groups:
        assert group['fused'] and group['capturable'] and group['lr'].device == device
    assert all(slot['step'].device == device and int(slot['step'].item()) == step
               for slot in optimizer.state.values())
    assert all(param.dtype == torch.float32 and param.grad is None for param in model.parameters())
    fingerprint = engine.fingerprint(model)
    assert fingerprint == stage['fingerprint']
    model.eval()
    group_names = dynamics.parameter_groups(model)
    groups = tuple(group_names if groups is None else groups)
    assert len(groups) == len(set(groups)) and set(groups) <= group_names.keys()

    out.mkdir(exist_ok=False)
    snapshot = out / 'src'
    snapshot.mkdir()
    paths = [Path(__file__).resolve(), *(Path(module.__file__).resolve() for module in
             (dynamics, e70_train, lex_pairs, lex_triples, sae_collect, engine, per_layer, pyramid, u))]
    code = {path.name: u.sha(path) for path in paths}
    for name in source_names:
        assert code[Path(name).name] == parent_input['files'][name]
    for path in paths:
        shutil.copyfile(path, snapshot / path.name)
        assert u.sha(snapshot / path.name) == code[path.name]
    inputs = dict(parent=parent_input, triples=triple_input, corpus=dict(path=str(dclm), **corpus))
    config = dict(parent=parent, step=step, tokens=tokens, coordinate=e70_train.COORDINATE, fold=fold,
                  batch=batch, groups=list(groups), common_ranges=COMMON_RANGES, command=sys.orig_argv,
                  checkpoint_config=cfg, checkpoint_fingerprint=fingerprint)
    u.save(out / 'config.json', config)
    panels = {}
    for side in SIDES:
        data = rows[side]
        x = masked_inputs(arrays[0], data)
        np.savez_compressed(out / f'{side}.npz', x=x, **data)
        panels[side] = dynamics.Panel(*(torch.as_tensor(value, dtype=torch.long, device=device)
                                       for value in (x, data['pos'], data['target'], data['kind'])))
    torch.cuda.reset_peak_memory_stats(device)
    with torch.autocast('cuda', enabled=False):
        calibration = {side: _native_batches(model, panel, batch) for side, panel in panels.items()}
        u.save(out / 'calibration.json', calibration)
        arms = dynamics.sweep(model, optimizer, panels['source'], panels['target'], groups=groups, batch_size=batch)
        assert write_effects(out, arms, model.depth) == len(groups) * 9
    assert engine.fingerprint(model) == fingerprint
    for name, param in model.named_parameters():
        assert param.grad is None
        torch.testing.assert_close(param.detach().cpu(), state['model'][name], atol=0, rtol=0)
    _optimizer_equal(optimizer.state_dict(), saved_optimizer)
    for identity in inputs.values():
        assert u.sha(Path(identity['path']) / 'manifest.json') == identity['manifest_sha256']
    u.save(out / 'finish.json', dict(seconds=time.monotonic() - started, lr=[group['lr'].item()
           for group in optimizer.param_groups], peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
           peak_reserved_bytes=torch.cuda.max_memory_reserved(device), device=str(device),
           gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda, torch=str(torch.__version__),
           numpy=np.__version__, python=sys.version, step=step, tokens=tokens))
    u.seal(out, dict(kind='v5_e71_direct', config=config, inputs=inputs, code=code,
                     row_order='block, kind, sample', gain='baseline CE minus written CE',
                     route_switch='Changed unordered Top-2 at the selected position. CSV averages over rows and layers.'))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--parent', choices=PARENTS, required=True)
    parser.add_argument('--step', type=int, choices=e70_train.MARKS, required=True)
    parser.add_argument('--fold', type=int, choices=(0, 1), required=True)
    parser.add_argument('--batch', type=int, default=48)
    parser.add_argument('--groups', nargs='+')
    args = parser.parse_args(argv)
    return run(args.tag, args.parent, args.step, args.fold, args.batch, args.groups)


if __name__ == '__main__':
    main()
