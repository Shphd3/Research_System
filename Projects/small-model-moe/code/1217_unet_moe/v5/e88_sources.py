"""Measure cross-source transfer with independent E71 AdamW writes."""
import argparse
from itertools import combinations
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch

import e70_train
import e71_direct as direct
import e71_dynamics as dynamics
import e71_summary as summary


PANELS = {'e71a1024': ('e70a2', 1024), 'e71a2048': ('e70a2', 2048),
          'e71b1024': ('e70b', 1024), 'e71b2048': ('e70b', 2048)}
GROUPS = ('l4.q', 'l4.k', 'l4.qk', 'l4.v', 'l4.o', 'l4.ffn', 'l4.router', 'l5.qk')
SOURCES = (0, 2)
REPLAY_ATOL = 1e-5


def subset_plan(source):
    """Map the full set and lexicographic three-block sets to archived rows."""
    blocks = np.unique(source['block'])
    assert len(blocks) == 6
    subsets = np.ones((21, 6), dtype=bool)
    for mask, choice in zip(subsets[1:], combinations(range(6), 3), strict=True):
        mask[:] = False
        mask[list(choice)] = True
    complement = np.array([next(j for j, other in enumerate(subsets) if np.array_equal(other, ~mask))
                           for mask in subsets[1:]], dtype=np.int64)
    selected = (np.isin(source['block'], blocks[None, :]).all() and len(source['block']) == 576)
    assert selected
    rows = (subsets[:, np.searchsorted(blocks, source['block'])][:, None, :]
            & (source['kind'][None, None, :] == np.asarray(SOURCES)[None, :, None]))
    np.testing.assert_array_equal(rows.sum(-1), np.repeat([[144], *([[72]] * 20)], len(SOURCES), axis=1))
    return blocks, subsets, np.concatenate(([-1], complement)), rows


def identity_columns(panel):
    index = panel['index']
    return dict(line=panel['line'], physical=index[['shard', 'line']], text=index['text'],
                document_tokens=index['tokens'])


def check_documents(panels):
    columns = [identity_columns(panels[side]) for side in summary.SIDES]
    for name in columns[0]:
        values = np.concatenate([part[name] for part in columns])
        assert np.unique(values).size == len(values), ('reused document identity', name)


def source_overlap(source, rows, complement):
    """Count unique identity and token intersections for every complementary class pair."""
    visible = source['x'][np.arange(source['x'].shape[1]) <= source['pos'][:, None]]
    widths = source['pos'] + 1
    # Use the flat visible prefix stream and its original row membership.
    visible_row = np.repeat(np.arange(len(widths)), widths)
    columns = identity_columns(source) | dict(shard=source['index']['shard'], token=source['token'],
                                               target=source['target'])
    pairs = np.stack((source['token'], source['target']), axis=1)
    columns['xy_pair'] = np.unique(pairs, axis=0, return_inverse=True)[1]
    columns['token_or_target'] = np.stack((source['token'], source['target']), axis=1)
    result = []
    for subset, other in enumerate(complement[1:], 1):
        for i, kind in enumerate(SOURCES):
            for j, other_kind in enumerate(SOURCES):
                a, b = rows[subset, i], rows[other, j]
                counts = {name: int(np.intersect1d(values[a], values[b]).size)
                          for name, values in columns.items()}
                assert all(counts[name] == 0 for name in ('line', 'physical', 'text', 'document_tokens'))
                counts['visible_token'] = int(np.intersect1d(visible[a[visible_row]], visible[b[visible_row]]).size)
                result.append(dict(subset=subset, complement=int(other), source=kind,
                                   complement_source=other_kind, **counts))
    return result


def replay_audit(measured, expected, labels, target_lines):
    """Keep the rowwise evidence and report a strict absolute replay decision."""
    assert measured.shape == expected.shape == (len(labels), len(target_lines))
    error = np.abs(measured.astype(np.float64) - expected)
    failed = ~np.isfinite(error) | (error > REPLAY_ATOL)
    checks = []
    for label, values, bad in zip(labels, error, failed, strict=True):
        finite = np.isfinite(values)
        worst = int(np.argmax(np.where(finite, values, np.inf)))
        checks.append(dict(arm=label, max_abs=float(values[worst]) if finite.all() else None,
                           worst_row=worst, worst_line=int(target_lines[worst]),
                           over_threshold=int(bad.sum()), nonfinite=int((~finite).sum())))
    return error, failed, checks


def panel_on(data, device):
    return dynamics.Panel(*(torch.as_tensor(data[key], dtype=torch.long, device=device)
                            for key in ('x', 'pos', 'target', 'kind')))


def measure(model, optimizer, source, target, rows, batch, record):
    """Reuse the E71 target baseline and execute independent native AdamW steps."""
    names = dynamics.parameter_groups(model)
    params = dict(model.named_parameters())
    starts = {group: int(group.split('.')[0][1:]) for group in GROUPS}
    cached, baseline, routes = dynamics._target_baseline(model, target, batch, set(starts.values()))
    original = {group: {name: params[name].detach().clone() for name in names[group]} for group in GROUPS}
    losses, gains, norms, switched = [], [], [], []
    for subset, selected in enumerate(rows):
        gradients = {}
        for kind, take in zip(SOURCES, selected, strict=True):
            take = torch.as_tensor(take, device=source.x.device)
            picked = dynamics.Panel(source.x[take], source.pos[take], source.y[take],
                                    torch.zeros_like(source.kind[take]))
            gradients[kind], = dynamics.class_gradients(model, picked, batch)
        writes = dynamics.adamw_steps(model, optimizer, gradients, sources=SOURCES, include_zero=subset == 0)
        del gradients
        block = []
        for kind, step in writes.items():
            measured = []
            for group in GROUPS:
                before = original[group]
                values = {name: step.values[name] for name in before}
                nll, changed, delta = dynamics._read_arm(model, target, cached, routes, params, before,
                                                         values, starts[group], True)
                measured.append((nll.cpu().numpy(), (baseline - nll).cpu().numpy(),
                                 torch.linalg.vector_norm(delta).item(), changed.cpu().numpy()))
            arrays = tuple(np.stack(values) for values in zip(*measured, strict=True))
            if kind is None:
                zero_nll, zero_gain, zero_norm, zero_switched = arrays
            else:
                block.append(arrays)
        for output, values in zip((losses, gains, norms, switched), zip(*block, strict=True), strict=True):
            output.append(np.stack(values))
        record(subset, [int(take.sum()) for take in selected])
        if subset == 0:
            yield dict(baseline_nll=baseline.cpu().numpy(), nll=losses[0], gain=gains[0],
                       update_norm=norms[0], switched=switched[0], zero_nll=zero_nll, zero_gain=zero_gain,
                       zero_update_norm=zero_norm, zero_switched=zero_switched)
        del writes, step, values
    yield dict(nll=np.stack(losses), gain=np.stack(gains), update_norm=np.stack(norms),
               switched=np.stack(switched))


def check_restored(model, optimizer, state, engine, fingerprint):
    assert engine.fingerprint(model) == fingerprint
    direct._optimizer_equal(model.state_dict(), state['model'])
    assert all(param.grad is None for param in model.parameters())
    direct._optimizer_equal(optimizer.state_dict(), state['optimizer'])


def run(tag, e71_tag):
    import engine
    import per_layer
    import pyramid
    import universal as u
    import util

    started = perf_counter()
    assert tag.isidentifier() and tag != e71_tag
    parent_name, step = PANELS[e71_tag]
    out = u.ROOT / 'analysis' / tag
    if out.exists():
        raise FileExistsError(out)
    meta, rows, archived, binding = summary.open_run(u, e71_tag)
    assert (meta['parent'], meta['step']) == (parent_name, step)
    folder = Path(binding['path']).parent
    config, environment = (u.read(folder / f'{name}.json') for name in ('config', 'finish'))
    batch, tokens = config['batch'], config['tokens']
    cfg = config['checkpoint_config']
    parent, corpus = (binding['inputs'][key] for key in ('parent', 'corpus'))
    filename = 'train/final.pt' if step == summary.STEPS[-1] else f'train/step{step}.pt'
    checkpoint = Path(parent['path']) / filename
    for identity in binding['inputs'].values():
        u.check_files(Path(identity['path']), identity['files'])
    upstream_modules = (direct, dynamics, e70_train, engine, per_layer, pyramid,
                        direct.lex_pairs, direct.lex_triples, u)
    for module in upstream_modules:
        path = Path(module.__file__).resolve()
        assert u.sha(path) == binding['code'][path.name], path
    for module in (engine, per_layer, pyramid):
        name = Path(module.__file__).name
        assert binding['code'][name] == parent['files'][f'src/{name}']

    corpus_root = Path(corpus['path'])
    train, index = (np.load(corpus_root / name, mmap_mode='r', allow_pickle=False)
                    for name in ('train.npy', 'train_index.npy'))
    for side, data in rows.items():
        np.testing.assert_array_equal(data['index'], index[data['line']], err_msg=f'{side} index')
        np.testing.assert_array_equal(data['x'], direct.masked_inputs(train, data), err_msg=f'{side} prefix')
    check_documents(rows)
    blocks, subsets, complement, selected = subset_plan(rows['source'])
    overlap = source_overlap(rows['source'], selected, complement)
    assert len(rows['target']['line']) == 576
    native = summary.read_arrays(folder / 'effects.npz')['baseline_nll']
    expected = np.stack([native, *(archived[group, 'adam', source]['gain'].ravel()
                                   for source in SOURCES for group in GROUPS),
                         *(archived[group, 'zero', -1]['gain'].ravel() for group in GROUPS)])
    labels = ['baseline', *(f'{group}/adam/{source}' for source in SOURCES for group in GROUPS),
              *(f'{group}/zero/-1' for group in GROUPS)]

    out.mkdir(exist_ok=False)
    src = out / 'src'
    src.mkdir()
    script = Path(__file__).resolve()
    paths = (script, script.with_name('test_e88_sources.py'), *(Path(module.__file__).resolve()
             for module in (*upstream_modules, summary, util)))
    code = {path.name: u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)
    identity = {f'{side}_{key}': data[key] for side, data in rows.items() for key in (*direct.COLUMNS, 'x')}
    plan = dict(block_ids=blocks, subsets=subsets, complement=complement, source_ids=SOURCES,
                groups=GROUPS, source_rows=selected, **identity)
    np.savez_compressed(out / 'identity.npz', **plan)
    u.save(out / 'overlap.json', overlap)

    device = torch.device(environment['device'])
    assert device.type == 'cuda'
    torch.cuda.set_device(device)
    assert environment['gpu'] == torch.cuda.get_device_name(device)
    assert environment['torch'] == str(torch.__version__) and environment['cuda'] == torch.version.cuda
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats(device)
    model, optimizer = engine.make_model(cfg)
    model.eval()
    assert (model.depth, model.heads, model.head_dim, model.topk) == (6, 4, 64, 2)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    e70_train.audit_payload(state, model, cfg, step, tokens)
    assert engine.load_state(cfg, checkpoint, model, optimizer) == (step, tokens)
    assert all(group['fused'] and group['capturable'] and group['lr'].device == device
               for group in optimizer.param_groups)
    assert all(slot['step'].device == device for slot in optimizer.state.values())
    assert [group['lr'].item() for group in optimizer.param_groups] == environment['lr']
    assert all(param.device == device and param.dtype == torch.float32 for param in model.parameters())
    fingerprint = config['checkpoint_fingerprint']
    check_restored(model, optimizer, state, engine, fingerprint)
    source, target = (panel_on(rows[side], device) for side in summary.SIDES)
    calibration = u.read(folder / 'calibration.json')

    with torch.autocast('cuda', enabled=False), (out / 'subsets.jsonl').open('x', buffering=1) as log:
        import json

        tick = perf_counter()

        def record(subset, counts):
            nonlocal tick
            elapsed = perf_counter() - tick
            entry = dict(subset=subset, blocks=blocks[subsets[subset]].tolist(), source_counts=counts,
                         seconds=elapsed, peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
            print(json.dumps(entry), file=log, flush=True)
            print(e71_tag, 'subset', subset, counts, flush=True)
            tick = perf_counter()

        actual_calibration = {side: direct._native_batches(model, panel, batch)
                              for side, panel in zip(summary.SIDES, (source, target), strict=True)}
        u.save(out / 'calibration.json', actual_calibration)
        assert actual_calibration.keys() == calibration.keys()
        for side in summary.SIDES:
            for actual, original in zip(actual_calibration[side], calibration[side], strict=True):
                assert (actual['start'], actual['stop'], actual['top2_mismatches']) == (
                    original['start'], original['stop'], original['top2_mismatches'])
        tick = perf_counter()
        pending = measure(model, optimizer, source, target, selected, batch, record)
        full = next(pending)
        check_restored(model, optimizer, state, engine, fingerprint)
        measured = np.concatenate((full['baseline_nll'][None], full['gain'].reshape(-1, len(native)),
                                   full['zero_gain']))
        error, failed, checks = replay_audit(measured, expected, labels, rows['target']['line'])
        np.savez_compressed(out / 'replay.npz', labels=labels, actual=measured, expected=expected,
                            abs_error=error, failed=failed, **full)
        u.save(out / 'replay.json', dict(atol=REPLAY_ATOL, checks=checks))
        passed = not failed.any()
        if passed:
            all_writes, = pending
            assert all(np.isfinite(all_writes[key]).all() for key in ('nll', 'gain', 'update_norm'))
            zero = {key: value for key, value in full.items() if key.startswith('zero_')}
            np.savez_compressed(out / 'effects.npz', **plan, **all_writes, **zero,
                                baseline_nll=full['baseline_nll'])
        else:
            pending.close()
    check_restored(model, optimizer, state, engine, fingerprint)
    for identity_binding in binding['inputs'].values():
        path = Path(identity_binding['path'])
        u.check_files(path, identity_binding['files'])
        assert u.sha(path / 'manifest.json') == identity_binding['manifest_sha256']
    assert u.sha(Path(binding['path'])) == binding['manifest_sha256']
    for path in paths:
        assert u.sha(path) == u.sha(src / path.name) == code[path.name]
    settings = dict(command=sys.orig_argv, panel=meta, e71_config=config, e71_environment=environment,
                    checkpoint=filename, checkpoint_sha256=parent['files'][filename],
                    precision='FP32 no autocast or TF32', batch=batch, replay_atol=REPLAY_ATOL,
                    gain='Checkpoint CE minus CE after replacing only the named module with its exact AdamW values.',
                    update_norm='L2 norm of the FP32 checkpoint-relative module displacement, reduced in FP64.',
                    write='One native AdamW step from the same state per source and subset. Mean source CE only. '
                          'Clip gradients over the full parameter set at 1. Zero uses explicit zero gradients.',
                    axes=dict(nll=['subset', 'source', 'group', 'target row'], gain=['subset', 'source', 'group', 'target row'],
                              zero_gain=['group', 'target row'], source_rows=['subset', 'source', 'archived source row'],
                              update_norm=['subset', 'source', 'group'], switched=['subset', 'source', 'group', 'target row', 'layer']),
                    overlap='Unique intersections across complementary masks. Shard is the corpus source file ID. '
                            'Visible tokens exclude padding after the archived selected position.',
                    subset_order='Row 0 is all six blocks. Rows 1–20 are lexicographic triples. Complement -1 is undefined for row 0.')
    finish = dict(status='passed' if passed else 'replay_failed', seconds=perf_counter() - started,
                  torch=str(torch.__version__), cuda=torch.version.cuda, numpy=np.__version__, python=sys.version,
                  gpu=torch.cuda.get_device_name(device), device=str(device),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    u.save(out / 'config.json', settings)
    u.save(out / 'finish.json', finish)
    u.seal(out, dict(kind='v5_e88_sources', settings=settings, finish=finish, input=binding, code=code))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    assert passed, (e71_tag, f'E71 replay exceeded {REPLAY_ATOL}; evidence in {out / "replay.npz"}')
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out_tag')
    parser.add_argument('e71_tag', choices=PANELS)
    args = parser.parse_args(argv)
    return run(args.out_tag, args.e71_tag)


if __name__ == '__main__':
    main()
