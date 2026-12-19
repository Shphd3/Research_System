"""Replay sealed SS3 checkpoints or time their grouped hard inference."""
import argparse
import json
from pathlib import Path
import platform
import shutil
import sys
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
SYNTHETIC = HERE.parent / 'synthetic_structure'
sys.path.insert(0, str(SYNTHETIC))

from sources import ROOT, check_files, digest, read, save, seal, sha, strict, verify
from compact import Compact
from hard_dispatch import predict, prepare
from ss_model import Head

ARCHIVES = {('ss_p9', 'ss_tf10'): 'ss_d3', ('ss_r3', 'ss_tf12'): 'ss_v3'}
ARMS = ('flat0', 'flat', 'cap_cuv_5')
CAP = ARMS[-1]
CELL = 'c1n1'
STEP, TRAIN_BATCH = 448, 128
POSITIONS, EVAL_BATCH = 16384, 1024
TOLERANCE = 1e-4
SPEED_SEED, WARMUP, ROUNDS, CALLS = 7381, 10, 7, 30
BASE_FILES = ('ss_model.py', 'gates.py', 'ss_likelihood.py', 'ss_group.py',
              'sources.py', 'ss3_tasks.py', 'ss3_train.py')
CAP_FILES = ('compact.py', 'factor.py', 'metric_write.py', 'stream_metric.py',
             'product_features.py')


def archive_records(tag, modes, source, data, reader_hash):
    root = ROOT / tag
    spec = read(root / 'config.json')
    manifest = verify(tag)
    assert spec['data'] == source
    assert spec['digest'] == sha(ROOT / 'inputs' / source / 'manifest.json')
    assert spec['reader'] == data['reader'] == reader_hash
    assert manifest['families'] == data['families'] == spec['families']
    assert manifest['split'] == data['split'] == spec['split']
    assert manifest['kind'] == data['kind'] == spec['kind']
    assert CELL in spec['cells'] and set(modes) <= set(spec['modes'])
    folders = [(SYNTHETIC, BASE_FILES)]
    if CAP in modes:
        folders.append((HERE, CAP_FILES))
    for folder, files in folders:
        for filename in files:
            assert sha(folder / filename) == spec['source'][filename] == manifest['files']['src/' + filename], filename
    worlds = {item['w'] for item in data['records']}
    assert len(worlds) == len(data['records'])
    records = [r for r in manifest['records'] if r['cell'] == CELL and r['mode'] in modes]
    index = {(r['w'], r['mode']): r for r in records}
    assert len(index) == len(records) and index.keys() == {(w, a) for w in worlds for a in modes}
    return spec, index


def load_checkpoint(tag, spec, record, item):
    world, arm = item['w'], record['mode']
    assert record['w'] == world and record['cell'] == CELL
    assert record['name'] == f'w{world}_{CELL}_{arm}'
    folder = ROOT / tag / 'train' / record['name']
    final = folder / 'final.pt'
    assert sha(final) == record['sha']
    cp = torch.load(final, map_location='cpu', weights_only=False)
    cfg = cp['config']
    assert json.loads(json.dumps(cfg, allow_nan=False)) == read(folder / 'config.json')
    metrics = read(folder / 'metrics.json')
    assert metrics['sha'] == record['sha']
    assert metrics['step'] == cp['step'] == cp['data_cursor'] == STEP
    assert metrics['tokens'] == cp['tokens'] == STEP * TRAIN_BATCH
    assert cfg['mode'] == arm and cfg['cell'] == CELL and cfg['w'] == world
    assert cfg['data'] == spec['data'] and cfg['parent'] == spec['digest']
    assert cfg['reader'] == item['lector'] and cfg['stream'] == item['train']
    assert cfg['target'] == item['targets'][CELL]
    assert cfg['family'] == record['family'] == item['family']
    assert cfg['sibling'] == record['sibling'] == item['sibling']
    assert cfg['seed'] == 100000 + item['family']
    assert cfg['ss3_protocol'] == spec['source']['ss3_tasks.py']
    assert cfg['ss3_source'] == spec['source']['ss3_train.py']
    assert cp['history'].shape[0] == STEP and np.isfinite(cp['history']).all()
    with np.load(folder / 'updates.npz') as updates:
        np.testing.assert_array_equal(cp['history'], updates['rows'])
        assert updates['counts'].sum() == STEP * TRAIN_BATCH
    assert set(cp['outputs']) == {'old', 'x1', 'x2', 'x4', 'x8', 'x16', 'review'}
    model = Compact(arm) if arm == CAP else Head(arm)
    model.load_state_dict(cp['model'], strict=True)
    return model.float().eval().requires_grad_(False), cp['outputs']['review']


def held_rewrites(data):
    plan, raw = data['test_plan'], data['test_raw']
    young = plan >= 4
    alias, position = plan[young] - 4, raw[young]
    target = data['target'][alias]
    taught = data['allowed'][alias, position]
    truth = data[CELL][plan, raw]
    changed = np.zeros_like(young)
    changed[young] = truth[young] != data['bases'][data['p'][alias], position]
    np.testing.assert_array_equal(changed, data['role_' + CELL][plan, raw].astype(bool))
    held_target = np.zeros_like(young)
    held_target[young] = target & ~taught
    return held_target, held_target & changed, truth


def load_world(source, item):
    world = item['w']
    with np.load(ROOT / 'inputs' / source / f'w{world}.npz') as data:
        rows = data['test_rows']
        names = data['names'][data['test_plan']]
        assert rows.shape == names.shape == (POSITIONS,)
        assert np.array_equal(np.sort(data['names']), np.arange(20))
        assert digest(rows, names) == item['test']
        assert digest(data[CELL][data['train_plan'], data['train_raw']]) == item['targets'][CELL]
        held, changed, truth = held_rewrites(data)
        assert held.sum() == 512
        assert changed.sum() == 32 * item['audit']['held_modified']
    with np.load(ROOT / 'inputs' / 'ss_reader' / f"w{item['lector']}.npz") as reader:
        prefix = torch.from_numpy(reader['test'][rows])
    assert prefix.shape == (POSITIONS, 96) and prefix.dtype == torch.float32
    assert torch.isfinite(prefix).all()
    return prefix, torch.from_numpy(names).long(), torch.from_numpy(truth).long(), torch.from_numpy(changed)


def _require_scores(errors, label):
    if not torch.isfinite(errors).all() or (errors > TOLERANCE).any():
        raise ValueError(f'{label} exceeds absolute tolerance {TOLERANCE}: {errors.max().item()}')


def compare_scores(logits, dense, truth, saved_pred, saved_nll, changed):
    """Retain each argmax and compare mismatches using the reference score gap."""
    assert logits.shape == dense.shape == (len(truth), 16)
    assert saved_pred.shape == saved_nll.shape == changed.shape == truth.shape
    assert ((saved_pred >= 0) & (saved_pred < 16)).all(), 'invalid archived class'
    pred, dense_pred = logits.argmax(-1), dense.argmax(-1)
    nll = F.cross_entropy(logits, truth, reduction='none')
    dense_nll = F.cross_entropy(dense, truth, reduction='none')
    errors = {
        'logit_abs_error': (logits - dense).abs().amax(-1),
        'nll_error_vs_dense': (nll - dense_nll).abs(),
        'nll_error_vs_archive': (nll - saved_nll).abs(),
        'dense_nll_error_vs_archive': (dense_nll - saved_nll).abs(),
    }
    pairs = (
        ('dispatch_dense', pred, dense_pred, dense),
        ('dispatch_archive', pred, saved_pred, logits),
        ('dense_archive', dense_pred, saved_pred, dense),
    )
    for label, actual, reference, scores in pairs:
        # Against the archive only its class and NLL are available. Measure its
        # class gap in the current scores. For dense replay use the dense gap.
        candidate = actual if label == 'dispatch_dense' else reference
        gap = scores.amax(-1) - scores.gather(1, candidate[:, None]).squeeze(1)
        errors[label + '_original_score_gap'] = gap
    for label, error in errors.items():
        _require_scores(error, label)

    scopes = {}
    for label, mask in [('full', torch.ones_like(changed)), ('held_rewrite', changed)]:
        row = {'denominator': int(mask.sum())}
        for key, classes in [('dispatch', pred), ('dense', dense_pred), ('archive', saved_pred)]:
            row[key + '_correct'] = int(((classes == truth) & mask).sum())
        for key, error in errors.items():
            row['max_' + key] = float(error[mask].max()) if mask.any() else None
        for key, actual, reference, _ in pairs:
            disagree = mask & (actual != reference)
            gap = errors[key + '_original_score_gap']
            row[key + '_argmax_disagreements'] = int(disagree.sum())
            row[key + '_exact_tie_disagreements'] = int((disagree & (gap == 0)).sum())
        scopes[label] = row
    return scopes


@torch.no_grad()
def replay(model, arm, review, prefix, name, truth, changed, batch_size=EVAL_BATCH):
    prepared = prepare(model)
    results, dense, choices = [], [], []
    for inputs, names in zip(prefix.split(batch_size), name.split(batch_size), strict=True):
        result = predict(prepared, inputs, names)
        selected = result['selected']
        rows = result['expert_rows']
        assert selected.shape == (len(names), 2) and rows.shape == (8,)
        assert selected.dtype == rows.dtype == torch.long
        assert ((selected >= 0) & (selected < 8)).all()
        if arm == CAP:
            assert (selected[:, 0] < 4).all() and (selected[:, 1] >= 4).all()
        else:
            assert (selected[:, 0] != selected[:, 1]).all()
        assert int(rows.sum()) == 2 * len(names), 'incorrect logical row total'
        torch.testing.assert_close(rows, torch.bincount(selected.flatten(), minlength=8))
        output = model(inputs, names)
        results.append(result['logits'])
        dense.append(output['hard_logits' if arm == CAP else 'logits'])
        choices.append(selected)
    key = 'hard_' if arm == CAP else ''
    archived_classes = torch.as_tensor(review[key + 'pred']).long()
    archived_nll = torch.as_tensor(review[key + 'nll'])
    report = compare_scores(torch.cat(results), torch.cat(dense), truth, archived_classes, archived_nll, changed)
    selected = torch.cat(choices)
    report['full']['expert_rows'] = torch.bincount(selected.flatten(), minlength=8).tolist()
    report['held_rewrite']['expert_rows'] = torch.bincount(selected[changed].flatten(), minlength=8).tolist()
    return report


def timed(device, call):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    start = perf_counter()
    value = call()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return value, perf_counter() - start


def speed_indices(n, batch_size):
    """Draw 30 full batches from successive permutations of the same positions."""
    rng = np.random.default_rng(SPEED_SEED)
    batches_per_pass = n // batch_size
    passes = (CALLS + batches_per_pass - 1) // batches_per_pass
    order = np.stack([rng.permutation(n) for _ in range(passes)])
    return order.reshape(-1, batch_size)[:CALLS]


def speed_order(round_index):
    # Alternate direction and rotate the starting arm through all three arms.
    arms = ARMS if round_index % 2 == 0 else ARMS[::-1]
    shift = (round_index // 2) % len(arms)
    return arms[shift:] + arms[:shift]


@torch.no_grad()
def benchmark(models, prefix, name, device):
    prepared, preparation = {}, {}
    prefix, name = prefix.to(device), name.to(device)
    for arm in ARMS:
        model = models[arm].to(device=device, dtype=torch.float32)
        prepared[arm], preparation[arm] = timed(device, lambda: prepare(model))

    sequences, batches_by_size, max_logit_abs_error = {}, {}, {}
    for size in (128, 2048):
        order = speed_indices(len(name), size)
        sequences[str(size)] = digest(order)
        indices = torch.from_numpy(order).to(device)
        batches = tuple((prefix.index_select(0, ix), name.index_select(0, ix)) for ix in indices)
        batches_by_size[size] = batches
        inputs, names = batches[0]
        arm_errors = {}
        for arm in ARMS:
            logits = predict(prepared[arm], inputs, names)['logits']
            key = 'hard_logits' if arm == CAP else 'logits'
            dense = models[arm](inputs, names)[key]
            error = (logits - dense).abs()
            _require_scores(error, f'{device} {arm} B={size} logit_abs_error')
            arm_errors[arm] = error.max().item()
        max_logit_abs_error[str(size)] = arm_errors

    results = []
    for size, batches in batches_by_size.items():
        def calls(arm, inputs):
            for u, z in inputs:
                predict(prepared[arm], u, z)

        for arm in ARMS:
            calls(arm, batches[:WARMUP])
        for r in range(ROUNDS):
            arm_order = speed_order(r)
            for position, arm in enumerate(arm_order):
                _, elapsed = timed(device, lambda: calls(arm, batches))
                results.append(dict(batch_size=size, round=r + 1, arm=arm, position=position + 1,
                                    order=list(arm_order), samples=CALLS * size, batches=CALLS,
                                    samples_per_second=CALLS * size / elapsed,
                                    seconds_per_batch=elapsed / CALLS, seconds=elapsed))
    hardware = torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.machine()
    return dict(device=str(device), hardware=hardware, platform=platform.platform(),
                torch=str(torch.__version__), threads=torch.get_num_threads(),
                interop_threads=torch.get_num_interop_threads(), dtype='float32',
                matmul_precision=torch.get_float32_matmul_precision(), seed=SPEED_SEED,
                warmup_calls=WARMUP, orders_sha=sequences, prepare_order=list(ARMS),
                prepare_seconds=preparation, max_logit_abs_error=max_logit_abs_error,
                results=results)


def main(out_name, flat_archive, cap_archive, speed=None):
    source = ARCHIVES[flat_archive, cap_archive]
    assert out_name.isidentifier()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    reader = 'inputs/ss_reader'
    dataset = 'inputs/' + source
    assets = (flat_archive, cap_archive, dataset, reader)
    out = ROOT / 'analysis' / out_name
    out.mkdir(parents=True)
    strict(['um1217_' + key.replace('/', '_') for key in assets], out / 'access.json')
    verify(reader)
    data = verify(dataset)
    fingerprints = {key: sha(ROOT / key / 'manifest.json') for key in assets}
    assert data['reader'] == fingerprints[reader]
    assert data['steps'] == STEP and data['batch'] == TRAIN_BATCH
    for filename in ('sources.py', 'ss3_tasks.py'):
        assert sha(SYNTHETIC / filename) == data['files'][filename]
    flat_spec, flat = archive_records(flat_archive, ARMS[:2], source, data, fingerprints[reader])
    cap_spec, cap = archive_records(cap_archive, (CAP,), source, data, fingerprints[reader])
    worlds = sorted(data['records'], key=lambda row: (row['family'], row['sibling']))
    assert len({(row['family'], row['sibling']) for row in worlds}) == len(worlds)
    reports = []
    for item in worlds if speed is None else worlds[:1]:
        world = item['w']
        prefix, name, truth, changed = load_world(source, item)
        models, checkpoints = {}, {}
        identity = dict(world=world, family=item['family'], sibling=item['sibling'],
                        test_sequence=item['test'], reader=item['lector'])
        for arm in ARMS:
            archive, spec, record = (cap_archive, cap_spec, cap[world, arm]) if arm == CAP else (flat_archive, flat_spec, flat[world, arm])
            model, review = load_checkpoint(archive, spec, record, item)
            checkpoints[arm] = record['sha']
            if speed is None:
                report = replay(model, arm, review, prefix, name, truth, changed)
                reports.append(dict(**identity, arm=arm, archive=archive, checkpoint=record['sha'], **report))
            else:
                models[arm] = model
        if speed is not None:
            device = torch.device('cuda', torch.cuda.current_device()) if speed == 'cuda' else torch.device('cpu')
            result = benchmark(models, prefix, name, device)
            save(out / 'speed.json', dict(**identity, checkpoints=checkpoints, **result))
    if speed is None:
        assert len(reports) == len(worlds) * len(ARMS)
        save(out / 'replay.json', dict(cell=CELL, tolerance=TOLERANCE, batch_size=EVAL_BATCH,
                                       device='cpu', dtype='float32', rows=reports))
    for filename in ('hard_eval.py', 'hard_dispatch.py'):
        shutil.copyfile(HERE / filename, out / filename)
    seal(out, dict(inputs=fingerprints, data=source, flat_archive=flat_archive, cap_archive=cap_archive,
                   arms=list(ARMS), cell=CELL, step=STEP, tokens=STEP * TRAIN_BATCH,
                   worlds=len(worlds) if speed is None else 1, mode='replay' if speed is None else 'speed'))
    check_files(out, read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out_name')
    parser.add_argument('flat_archive')
    parser.add_argument('cap_archive')
    parser.add_argument('--speed', choices=('cpu', 'cuda'))
    args = parser.parse_args()
    main(args.out_name, args.flat_archive, args.cap_archive, args.speed)
