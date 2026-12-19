"""Launch paired G1 trajectories from a sealed E3 mix checkpoint."""
import argparse
from contextlib import contextmanager
import fcntl
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import e1_report as report
import g1_fork


trainer, data, sae, nr = report.trainer, report.data, report.sae, report.nr
FIELDS = {'arm', 'start', 'episodes', 'batch', 'k', 'layer', 'lr', 'seed'}
BRANCHES = ('none', 'shared', 'private')
STAGES = {
    'immediate': ('b_start', 'b_immediate_shared', 'b_immediate_private'),
    'fixed': ('b_fixed_none', 'b_fixed_shared', 'b_fixed_private'),
    'free': ('b_free_none', 'b_free_shared', 'b_free_private'),
    'late': ('b_fixed_none', 'b_late_shared', 'b_late_private'),
}
B_SCORES = set().union(*STAGES.values())


def validate(cfg):
    assert cfg.keys() == FIELDS and cfg['arm'].isidentifier()
    assert all(type(cfg[key]) is int for key in ('start', 'episodes', 'batch', 'k', 'layer', 'seed'))
    assert cfg['episodes'] > 0 and cfg['episodes'] % 3 == 0 and cfg['batch'] > 0 and cfg['k'] > 0
    assert math.isfinite(cfg['lr']) and cfg['lr'] > 0


def assignments(cfg):
    rng = np.random.default_rng(cfg['seed'])
    experts = np.concatenate([rng.permutation([1, 2, 3]) for _ in range(cfg['episodes'] // 3)])
    shape = (cfg['episodes'], cfg['k'] + 2, cfg['batch'])
    rows = np.arange(cfg['start'], cfg['start'] + math.prod(shape)).reshape(shape)
    return rows, experts


def verify_documents(words, index, rows, source):
    """Reject the whole requested interval if any document identity repeats."""
    lo, hi = int(rows.flat[0]), int(rows.flat[-1]) + 1
    reserved, train_stop = sae.EXTRA_TRAIN
    assert reserved <= lo < hi <= train_stop and hi <= len(words) == len(index)
    spans = [source[name]['span'] for name in ('train', 'test')]
    assert all(hi <= a or b <= lo for a, b in spans), 'G1 rows overlap the source arm'
    blocked = [slice(0, reserved), *(slice(a, b) for a, b in spans)]
    old_words = np.concatenate([words[block] for block in blocked])
    old_index = np.concatenate([index[block] for block in blocked])
    kept, audit = sae.disjoint_documents(old_words, old_index, {'g1': (words[lo:hi], index[lo:hi])})
    assert len(kept['g1']) == hi - lo, audit
    return audit


def episode_inputs(i, rows, expert, words, index, groups):
    a, b = words[rows[0]], words[rows[-1]]
    c = words[rows[1:-1]]
    masks = data.test_masks(b, groups, batch=len(b))
    return dict(episode=np.asarray(i), expert=np.asarray(expert), rows=rows, a_tokens=a, b_tokens=b,
                a_index=index[rows[0]], b_index=index[rows[-1]],
                c_answers=np.full(len(c), c.shape[1] * (c.shape[2] - 1), dtype=np.int64),
                c_tails=(groups[c[..., 1:]] >= 2).sum(axis=(1, 2)),
                **{f'b_mask_{name}': mask for name, mask in masks.items()})


def audit_episode(record, expected, binding, width):
    assert record['binding'].item() == binding
    for name, value in expected.items():
        np.testing.assert_array_equal(record[name], value, err_msg=name)
    expert = int(expected['expert'])
    positions = expected['b_mask_all'].shape
    a_routes = record['a_routes']
    assert a_routes.shape == positions and np.isin(a_routes, (0, 1, 2, 3)).all()
    selected = int((a_routes == expert).sum())
    assert int(record['a_selected']) == selected and bool(record['empty_a']) == (selected == 0)
    assert int(record['a_forwards']) == 1 and int(record['a_backwards']) == int(selected > 0)
    np.testing.assert_allclose(record['a_share'], selected / a_routes.size, rtol=1e-6, atol=0.)
    fields = set(expected) | {'binding', 'wall_seconds', 'empty_a', 'a_routes', 'a_selected', 'a_share',
                              'a_forwards', 'a_backwards'}
    assert float(record['wall_seconds']) >= 0.
    if selected:
        fields |= B_SCORES | {'a_hidden', 'a_probs', 'a_relative_position', 'a_logit_norm', 'a_nll', 'a_grad',
                              'write', 'write_l2', 'b_routes', 'b_grad', 'b_grad_cosine', 'b_predicted_improvement',
                              'b_reference_forwards', 'b_reference_backwards', 'b_selected', 'b_mismatch'}
        for name in ('a_hidden', 'a_grad', 'write', 'b_grad'):
            assert record[name].shape == (width,)
        assert record['a_probs'].shape == (4,)
        assert int(record['b_reference_forwards']) == int(record['b_reference_backwards']) == 1
        b_routes = record['b_routes']
        assert b_routes.shape == positions and np.isin(b_routes, (0, 1, 2, 3)).all()
        np.testing.assert_array_equal(record['b_selected'], b_routes == expert)
        np.testing.assert_array_equal(record['b_mismatch'], b_routes != expert)
        assert all(record[name].shape == positions and (record[name] >= 0.).all() for name in B_SCORES)
        for branch in BRANCHES:
            names = [f'{prefix}_{branch}' for prefix in ('c', 'b_switch', 'forwards', 'backwards')]
            fields.update(names)
            trace, switch, forwards, backwards = (record[name] for name in names)
            k = len(expected['c_answers'])
            assert trace.shape == (k, 4) and (trace >= 0.).all()
            assert 0. <= float(switch) <= 1. and int(backwards) == k
            assert int(forwards) == k + (4 if branch == 'none' else 3)
            np.testing.assert_allclose(trace[:, 2], trace[:, 0] + trainer.BALANCE * trace[:, 1], rtol=1e-6, atol=5e-6)
    assert record.keys() == fields
    for name, arr in record.items():
        if name == 'b_grad_cosine' and (not record['a_grad'].any() or not record['b_grad'].any()):
            assert np.isnan(arr), name
        elif arr.dtype.kind in 'fc':
            assert np.isfinite(arr).all(), name


def contrasts(record, mask):
    results = {}
    for stage, names in STAGES.items():
        none, shared, private = (float(record[name][mask].mean(dtype=np.float64)) for name in names) if mask.any() and not bool(record['empty_a']) else (None, None, None)
        results.update({f'{stage}_{key}': value for key, value in zip(
            ('none_nll', 'shared_nll', 'private_nll', 'private_improvement', 'shared_improvement', 'G'),
            (none, shared, private, none - private if none is not None else None,
             none - shared if none is not None else None, shared - private if none is not None else None), strict=True)})
    for stage in ('fixed', 'free', 'late'):
        results[f'{stage}_G_minus_immediate_G'] = (results[f'{stage}_G'] - results['immediate_G']
                                                   if results['immediate_G'] is not None else None)
    return results


def cost_row(record, sha, base_steps):
    empty = bool(record['empty_a'])
    k = 0 if empty else len(record['c_answers'])
    answers = int(record['c_answers'].sum()) if k else 0
    tails = int(record['c_tails'].sum()) if k else 0
    branch_fields = {f'{key}_{b}': int(record[f'{key}_{b}']) if k else 0
                     for b in BRANCHES for key in ('forwards', 'backwards')}
    b_calls = (1 + sum(branch_fields[f'forwards_{b}'] - k for b in BRANCHES)) if k else 0
    return dict(episode=int(record['episode']), expert=int(record['expert']), empty_a=empty, sha256=sha,
                a_selected=int(record['a_selected']), wall_seconds=float(record['wall_seconds']),
                a_forwards=1, a_backwards=int(not empty), b_forwards=b_calls, b_reference_backwards=int(not empty),
                b_forward_positions=b_calls * record['b_mask_all'].size,
                c_updates_per_branch=k, base_step_start=base_steps, base_step_end=base_steps + k,
                c_answers_per_branch=answers, c_tails_per_branch=tails,
                c_updates_all_branches=k * len(BRANCHES), c_answers_all_branches=answers * len(BRANCHES),
                c_tails_all_branches=tails * len(BRANCHES), **branch_fields)


@contextmanager
def locked(out):
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def commit_episode(folder, u, record):
    number = int(record['episode'])
    pending = folder / 'pending.npz'
    with pending.open('xb') as handle:
        np.savez_compressed(handle, **record)
        handle.flush()
        os.fsync(handle.fileno())
    digest = u.sha(pending)
    path = folder / f'{number:06d}-{digest}.npz'
    os.link(pending, path)
    pending.unlink()
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return path, digest


def read_episode(path, u, expected, binding, width):
    number, digest = path.stem.split('-')
    assert number == f'{int(expected["episode"]):06d}' and u.sha(path) == digest, path
    with np.load(path, allow_pickle=False) as raw:
        record = dict(raw.items())
    audit_episode(record, expected, binding, width)
    return record, digest


def load_source(u, engine, arm, progress):
    cfg, refs = arm['cfg'], arm['refs']
    initial = {}
    base, optimizer, fingerprint = trainer.load_base(
        u, engine, cfg, initial, refs['inputs'][sae.ORIGINAL_CORPUS]['manifest_sha256'])
    assert initial[trainer.N8E] == refs['inputs'][trainer.N8E] and fingerprint == refs['base_fingerprint']
    model = trainer.E1(base, cfg['mode'], **{key: cfg[key] for key in ('seed', 'spread', 'offset', 'public')})
    path = arm['root'] / 'mix.pt'
    assert u.sha(path) == arm['finish']['checkpoints']['mix.pt']
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert saved['config'] == cfg and saved['references'] == refs
    assert saved['step'] == saved['data_cursor'] == cfg['mix'] and saved['tokens'] == progress['answers']
    for key, value in progress.items():
        if key in report.TIMES:
            report.close(saved['progress'][key], value)
        else:
            assert saved['progress'][key] == value, key
    model.load_state_dict(saved['model'], strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    # AdamW casts moment tensors on load. Its tensor learning rates are group metadata.
    for group in optimizer.param_groups:
        group['lr'] = group['lr'].to(device=group['params'][0].device)
    trainer.clock(optimizer, base.parameters(), progress['base_steps'])
    model.eval()
    check_model = engine.snapshot(model.state_dict())
    check_opt = engine.snapshot(optimizer.state_dict())
    trainer.verify_tree(check_model, saved['model'])
    trainer.verify_tree(check_opt, saved['optimizer'])
    return model, optimizer, check_model, check_opt


def code_files(u):
    script = Path(__file__).resolve()
    names = ('e1_report', 'e1_train', 'e1_model', 'engine', 'per_layer', 'pyramid', 'g1_fork',
             'nat_data', 'nat_report', 'sae_collect', 'sae_step', 'universal', 'util', 'events', 'telemetry')
    paths = [script, script.with_name('test_g1_run.py'), u.REPO / 'tools/check_assets.py']
    paths.extend(Path(importlib.import_module(name).__file__).resolve() for name in names)
    return {str(path): u.sha(path) for path in paths}


def save_events(out, paths, base_lr, group_lrs):
    from events import ObjectiveEvents

    target = out / 'tensorboard'
    if target.exists():
        shutil.rmtree(target)
    events = ObjectiveEvents(out)
    step = tokens = 0
    try:
        for path in paths:
            with np.load(path, allow_pickle=False) as record:
                if bool(record['empty_a']):
                    continue
                for branch_id, branch in enumerate(BRANCHES):
                    for c_step, (count, tails, metrics) in enumerate(zip(
                            record['c_answers'], record['c_tails'], record[f'c_{branch}'], strict=True), 1):
                        ce, aux, _, norm = map(float, metrics)
                        step += 1
                        tokens += int(count)
                        extra = dict(episode=int(record['episode']), branch=branch_id, c_step=c_step,
                                     tail_answers=int(tails), base_grad_norm=norm, **group_lrs)
                        events.log(step, tokens, int(count), ce, base_lr, extra=extra, balance=aux)
    finally:
        events.close()
    if step:
        from telemetry import check_events

        check_events(out, step, tokens)
    return dict(updates=step, tokens=tokens)


def run(tag, recipe, resume=False):
    import engine
    import universal as u

    start = perf_counter()
    cfg = u.read(recipe)
    validate(cfg)
    assert tag.isidentifier() and tag != cfg['arm']
    out = u.ROOT / 'analysis' / tag
    if resume:
        assert out.is_dir()
    else:
        out.mkdir(parents=True, exist_ok=False)
    with locked(out):
        assert not (out / 'manifest.json').exists(), 'sealed output'
        return _run(u, engine, out, recipe, cfg, resume, start)


def _run(u, engine, out, recipe, cfg, resume, start):
    rows, experts = assignments(cfg)
    source_tag = cfg['arm']
    identity_path = out / 'identity.json'
    previous = u.read(identity_path) if resume else None
    if resume:
        assert previous['config'] == cfg and previous['recipe_sha256'] == u.sha(recipe)
    assets = (sae.EXTRA_CORPUS, sae.ORIGINAL_CORPUS, trainer.N8E, f'analysis/{source_tag}')
    receipt = out / f'access_{u.time.time_ns()}.json'
    flags = [arg for asset in assets for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    access_sha = u.sha(receipt)
    arm = report.open_arm(u, source_tag)
    assert arm['cfg']['mode'] == 'split' and 'path_grad' in arm['cfg']
    checked = {}
    arch = report.verify_inputs(u, arm, checked)
    assert 0 <= cfg['layer'] < arch['depth']
    extra = u.ROOT / sae.EXTRA_CORPUS
    raw = arm['refs']['inputs'][sae.EXTRA_CORPUS]
    sae.verify_extra_manifest(u.read(extra / 'manifest.json'), raw['manifest_sha256'])
    files = ('train.npy', 'train_index.npy', 'groups.npy')
    assert set(files) <= raw['files'].keys()
    words, index, groups = (np.load(extra / name, mmap_mode='r', allow_pickle=False) for name in files)
    assert words.shape[1] == data.SPAN + 1 and groups.shape == (arch['vocab'],)
    for key in ('train', 'test'):
        binding = arm['stream'][key]
        lo, hi = binding['span']
        assert u.digest(words[lo:hi], index[lo:hi]) == binding['sha256']
    audit = verify_documents(words, index, rows, arm['stream'])
    lo, hi = arm['stream']['train']['span']
    cumulative, _, _ = report.trace_audit(arm, arch, words[lo:hi], groups)
    progress = cumulative[arm['cfg']['mix']]
    base_steps = progress['base_steps']
    source_manifest = arm['root'] / 'manifest.json'
    identity = dict(config=cfg, recipe_sha256=u.sha(recipe), code=code_files(u), upstream=checked,
                    source=dict(path=str(source_manifest), sha256=arm['manifest_sha256'], config=arm['cfg'],
                                references=arm['refs'], mix_sha256=arm['finish']['checkpoints']['mix.pt'],
                                step=progress['step'], tokens=progress['answers'], base_steps=base_steps),
                    assignment_sha256=u.digest(rows, experts),
                    document_sha256=u.digest(words[rows.flat[0]:rows.flat[-1] + 1], index[rows.flat[0]:rows.flat[-1] + 1]),
                    deduplication=audit)
    src, folder = out / 'src', out / 'episodes'
    if resume:
        assert identity == previous, 'resume identity differs'
        (folder / 'pending.npz').unlink(missing_ok=True)
    else:
        src.mkdir()
        folder.mkdir()
        for filename in identity['code']:
            shutil.copyfile(filename, src / Path(filename).name)
        u.save(identity_path, identity)
    binding = u.sha(identity_path)
    for filename, sha in identity['code'].items():
        assert u.sha(src / Path(filename).name) == sha

    existing = {}
    for path in folder.glob('*.npz'):
        i = int(path.stem.split('-')[0])
        assert 0 <= i < len(rows) and i not in existing, path
        existing[i] = path
    assert not existing or resume
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    model, optimizer, initial_model, initial_opt = load_source(u, engine, arm, progress)
    fingerprint = engine.fingerprint(model)
    group_lrs = {f'base_group_{i}_lr': float(g['lr']) for i, g in enumerate(optimizer.param_groups)}

    summary, costs, paths = [], [], []
    with (out / 'progress.jsonl').open('w', buffering=1) as journal:
        for i, (block, expert) in enumerate(zip(rows, experts, strict=True)):
            expected = episode_inputs(i, block, expert, words, index, groups)
            if i in existing:
                path = existing[i]
                record, digest = read_episode(path, u, expected, binding, arch['dim'])
            else:
                torch.cuda.synchronize(device)
                tick = perf_counter()
                batches = trainer.ids(words[block], device)
                result = g1_fork.episode(model, optimizer, batches[0], batches[-1], batches[1:-1],
                                         layer=cfg['layer'], expert=int(expert), lr=cfg['lr'])
                torch.cuda.synchronize(device)
                elapsed = perf_counter() - tick
                record = dict(expected, **{key: value.numpy() for key, value in result.items()},
                              binding=np.asarray(binding), wall_seconds=np.asarray(elapsed),
                              empty_a=np.asarray(int(result['a_selected']) == 0))
                if not bool(record['empty_a']):
                    record.update(b_selected=record['b_routes'] == expert, b_mismatch=record['b_routes'] != expert)
                audit_episode(record, expected, binding, arch['dim'])
                path, digest = commit_episode(folder, u, record)
            paths.append(path)
            cost = cost_row(record, digest, base_steps)
            costs.append(cost)
            journal.write(json.dumps(dict(cost, recovered=i in existing), allow_nan=False) + '\n')
            for bucket in ('all', 'tail_first'):
                mask = record[f'b_mask_{bucket}']
                summary.append(dict(episode=i, expert=int(expert), bucket=bucket, n=int(mask.sum()),
                                    empty_a=cost['empty_a'], **contrasts(record, mask)))

    trainer.verify_tree(initial_model, engine.snapshot(model.state_dict()))
    trainer.verify_tree(initial_opt, engine.snapshot(optimizer.state_dict()))
    assert engine.fingerprint(model) == fingerprint
    trainer.clock(optimizer, model.base.parameters(), base_steps)
    for name, table in (('episode_costs', costs), ('contrasts', summary)):
        table_path = out / f'{name}.csv'
        if resume:
            table_path.unlink(missing_ok=True)
        nr.write_csv(table_path, table)
    events = save_events(out, paths, arm['cfg']['lr'], group_lrs)
    totals = {key: sum(row[key] for row in costs) for key in ('wall_seconds', 'a_forwards', 'a_backwards',
              'b_forwards', 'b_reference_backwards', 'b_forward_positions', 'c_updates_all_branches',
              'c_answers_all_branches', 'c_tails_all_branches')}
    assert (events['updates'], events['tokens']) == (totals['c_updates_all_branches'], totals['c_answers_all_branches'])
    settings = dict(command=[sys.executable, *sys.argv], torch=str(torch.__version__), numpy=np.__version__,
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device), dtype='float32',
                    tf32=False, deterministic=True, cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                    base_fingerprint=fingerprint, base_and_optimizer_replay_exact=True, base_lr=arm['cfg']['lr'],
                    group_lrs=group_lrs, branch_order=BRANCHES, buckets=nr.BUCKETS,
                    contrasts='Positive improvement is none minus write NLL. G is shared minus private NLL. Each delayed G is also compared with immediate G. Late uses the fixed no-write endpoint as its reference.',
                    exposures='TensorBoard clocks count executed C updates in episode then branch order. Each branch resets to the same mix state. C exposures repeat by branch. A and B calls are tracked separately.',
                    raw='Episode IDs are zero-based. rows has axes A, C batches in order, B by document. B mismatches include every original route other than the assigned expert. Empty A episodes have no B scores or C execution.',
                    timing='Episode wall time covers input transfer and synchronized model work, including branch resets and scoring. Run wall time covers this invocation. Episode totals include recovered episodes.',
                    costs=totals, empty_episodes=sum(row['empty_a'] for row in costs), events=events,
                    wall_seconds_this_invocation=perf_counter() - start)
    nr.verify_upstream(u, checked, {})
    assert u.sha(source_manifest) == arm['manifest_sha256']
    assert u.sha(arm['root'] / 'mix.pt') == identity['source']['mix_sha256']
    for filename, sha in identity['code'].items():
        assert u.sha(filename) == u.sha(src / Path(filename).name) == sha
    for path, row in zip(paths, costs, strict=True):
        assert u.sha(path) == row['sha256']
    assert u.sha(receipt) == access_sha and u.sha(identity_path) == binding
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_g1_trajectories', identity_sha256=binding, source=identity['source'],
                     access={receipt.name: access_sha}, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('recipe', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    return run(args.tag, args.recipe, args.resume)


if __name__ == '__main__':
    main()
