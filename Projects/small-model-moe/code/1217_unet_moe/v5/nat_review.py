"""Replay T4 review from sealed mix checkpoints and intervene on Adam only."""
import argparse
from copy import deepcopy
import importlib
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import nat_report as nr


ARMS = ('es3', 'c2', 'r2', 'r1')
MIX, MID, END = STEPS = (128, 144, 192)
POLICIES = ('original', 'reset', 'momentum_only', 'fixed')
ROUTED_POLICIES = (*POLICIES, 'reset_all', 'momentum_all', 'fixed_all')
OPERATIONS = {'original': None, 'reset': 'reset', 'momentum_only': 'momentum', 'fixed': 'fixed',
              'reset_all': 'reset', 'momentum_all': 'momentum', 'fixed_all': 'fixed'}
MAX_BYTES = 500_000_000
POSITION_BYTES_PER_BRANCH = 6_000_000


def policies(arm):
    return ROUTED_POLICIES if arm in ('r2', 'r1') else POLICIES


def exact(actual, expected):
    assert type(actual) is type(expected)
    if torch.is_tensor(actual):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            exact(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        for a, b in zip(actual, expected, strict=True):
            exact(a, b)
    else:
        assert actual == expected, (actual, expected)


@torch.no_grad()
def restore(arm, optimizer, params, saved):
    exact(saved['weights'].keys(), params.keys())
    exact(optimizer.state_dict()['param_groups'], saved['optimizer']['param_groups'])
    for name, param in params.items():
        value = saved['weights'][name]
        assert value.shape == param.shape and value.dtype == param.dtype
        param.copy_(value)
    # Optimizer loading can retain CPU tensor storage, including the step clocks.
    optimizer.load_state_dict(deepcopy(saved['optimizer']))
    arm.train()


def intervention(optimizer, policy):
    operation = OPERATIONS[policy]
    if operation is None:
        return operation, ()
    names = {group['name'] for group in optimizer.param_groups}
    target = {'shared'} if 'shared' in names else {'gain'}
    if policy.endswith('_all'):
        target.add('gate')
    assert target <= names
    params = tuple(p for g in optimizer.param_groups if g['name'] in target for p in g['params'])
    if operation == 'reset':
        for param in params:
            optimizer.state[param]['exp_avg'].zero_()
    return operation, params


def apply_after_clip(operation, params):
    if operation == 'momentum':
        for param in params:
            param.grad.zero_()
    elif operation == 'fixed':
        for param in params:
            param.grad = None


def supervised_labels(target, keep):
    return target.masked_fill(~keep, -100)


def update(optimizer, params, forward, x, target, keep, operation, selected):
    optimizer.zero_grad(set_to_none=True)
    logits = forward(x)
    labels = supervised_labels(target, keep)
    ce = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100)
    ce.backward()
    norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1., foreach=False, error_if_nonfinite=True)
    apply_after_clip(operation, selected)
    optimizer.step()
    return ce.detach(), norm.detach()


def check_fixed(optimizer, params, baseline, initial_state):
    for param in params:
        exact(param.detach(), baseline[param])
        exact(optimizer.state[param], initial_state[param])


def steps_and_counts(stream):
    return np.asarray([[exposure[key] for key in nr.EXPOSURES] for *_, exposure in stream], dtype=np.int64)


def document_rows(identity, sums, counts):
    n = counts.sum(0)
    totals = sums.sum(1)
    for step, total in zip(STEPS, totals, strict=True):
        for j, bucket in enumerate(nr.BUCKETS):
            yield dict(**identity, step=step, review_step=step - MIX, bucket=bucket,
                       documents=int(np.count_nonzero(counts[:, j])), n=int(n[j]), nll_sum=float(total[j]),
                       nll=float(total[j] / n[j]) if n[j] else None,
                       drift=float((total[j] - totals[0, j]) / n[j]) if n[j] else None)


def paired_rows(sums, counts, **bootstrap_options):
    """Use the same document draw across all arms, policies, buckets and four fixed models."""
    metadata, blocks = [], []
    for arm in ARMS:
        original = sums[arm, 'original']
        reference = original[:, -1] - original[:, 0]
        for policy in policies(arm):
            current = sums[arm, policy]
            drift = current[:, -1] - current[:, 0]
            comparisons = [('final_minus_mix', drift)]
            if policy != 'original':
                comparisons.append(('drift_minus_original', drift - reference))
            for contrast, values in comparisons:
                blocks.append(values)
                metadata.extend(dict(arm=arm, policy=policy, contrast=contrast, bucket=bucket)
                                for bucket in nr.BUCKETS)
    draws = nr.bootstrap(np.stack(blocks, axis=2), counts, **bootstrap_options)
    return [dict(meta, **stat) for meta, stat in zip(metadata, draws, strict=True)]


def archive_member(root, manifest, name):
    assert name in manifest['files'], name
    return root / name


def check_checkpoint(saved, cfg, arm_cfg, refs, step, totals):
    assert (saved['config'], saved['arm'], saved['references']) == (cfg, arm_cfg, refs)
    assert saved['progress']['step'] == step
    assert [saved['progress'][key] for key in nr.EXPOSURES] == totals.tolist()
    for value in saved['optimizer']['state'].values():
        assert int(value['step'].item()) == step


def read_stream(nt, u, root, manifest, cfg, refs):
    dclm = u.ROOT / 'inputs/dclm'
    names = ('train.npy', 'train_index.npy', 'groups.npy')
    assert set(names) <= refs['inputs'][str(dclm)]['files'].keys()
    train, index, groups = (np.load(dclm / name, mmap_mode='r', allow_pickle=False) for name in names)
    pools, spans, audit = nt.data.select_documents(train, index, cfg)
    expected = {key: dict(span=list(spans[key]), sha256=u.digest(*parts)) for key, parts in pools.items()}
    expected.update(deduplication=audit, reserved_span=[0, nt.data.RESERVED_END],
                    calibration_sha256=u.digest(train[:nt.data.CALIBRATION_ROWS], index[:nt.data.CALIBRATION_ROWS]))
    assert u.read(archive_member(root, manifest, 'stream.json')) == expected
    held, held_index = pools['test']
    masks = nr.read_masks(archive_member(root, manifest, 'test_masks.npz'), cfg)
    np.testing.assert_array_equal(masks['index'], held_index)
    for key, mask in nt.data.test_masks(held, groups, batch=cfg['batch']).items():
        np.testing.assert_array_equal(masks[key], mask)
    stream = list(nt.data.updates(pools['train'][0], groups, cfg))
    assert [step for step, *_ in stream] == list(range(1, END + 1))
    return stream, held, masks, expected


def prefix_statistics(path, columns, device):
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['prefix_names'], columns)
        mean, scale = saved['prefix_mean'], saved['prefix_scale']
    assert mean.shape == (len(columns),) and scale.shape == ()
    assert mean.dtype == scale.dtype == np.float32
    assert np.isfinite(mean).all() and np.isfinite(scale) and scale > 0
    return {'prefix': (torch.from_numpy(mean).to(device), torch.from_numpy(scale).to(device))}


def replay_branch(nt, engine, telemetry, dest, policy, base, cfg, arm_cfg, refs, statistics,
                  mix, final, stream, held, masks, archived_losses, archived_trace, u):
    arm, optimizer = nt.build_arm(base, arm_cfg, statistics, cfg['seed'])
    params = nt.trainables(arm)
    restore(arm, optimizer, params, mix)
    telemetry.load_rng(mix['rng'])
    assert not arm.model.training
    device = held.device
    view = arm_cfg['view']
    forward = lambda x: nt.logits_for(arm, x, view, None, statistics, {})
    baseline = {p: p.detach().clone() for p in params.values()}
    operation, selected = intervention(optimizer, policy)
    protected = deepcopy([optimizer.state[p] for p in selected]) if operation == 'fixed' else ()
    protected = dict(zip(selected, protected, strict=True)) if operation == 'fixed' else {}
    marks = set(STEPS)
    if policy == 'original':
        marks.update(archived_losses)
    sums, positions, rows = {}, {}, []
    keep_positions = policy in ('original', 'reset') and len(STEPS) * held.numel() * 4 <= POSITION_BYTES_PER_BRANCH

    def assess(step):
        arm.eval()
        values, first = nt.evaluate(forward, held, cfg['batch'])
        del first
        if step == MIX or policy == 'original':
            np.testing.assert_array_equal(values, archived_losses[step], err_msg=f'{arm_cfg["label"]}/{policy}/{step}')
        if step in STEPS:
            sums[step] = nr.document_sums(values, masks)
            if keep_positions:
                positions[step] = values
        arm.train()

    assess(MIX)
    for step, x, y, keep, exposure in stream:
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        started = perf_counter()
        begin.record()
        x_device, y_device = nt.ids(x, device), nt.ids(y, device)
        valid = torch.as_tensor(keep, device=device)
        ce, norm = update(optimizer, params, forward, x_device, y_device, valid, operation, selected)
        end.record()
        end.synchronize()
        row = dict(step=step, review_step=step - MIX, **exposure, ce=float(ce), grad_norm=float(norm),
                   step_seconds=begin.elapsed_time(end) / 1000, step_wall_seconds=perf_counter() - started)
        if policy == 'original':
            original = archived_trace[step - 1]
            np.testing.assert_allclose([row['ce'], row['grad_norm']],
                                       [float(original[key]) for key in ('ce', 'grad_norm')], rtol=0, atol=1e-6)
        for group in optimizer.param_groups:
            name = group['name']
            movement = [(p.detach() - baseline[p]).double().square().sum() for p in group['params']]
            row[name + '_from_mix_l2'] = float(torch.stack(movement).sum().sqrt())
            clocks = {int(optimizer.state[p]['step'].item()) for p in group['params']}
            clock, = clocks
            assert clock == (MIX if operation == 'fixed' and group['params'][0] in protected else step)
            row[name + '_adam_step'] = clock
        if protected:
            check_fixed(optimizer, selected, baseline, protected)
        rows.append(row)
        if step in marks:
            assess(step)
    reference = dict(base.named_parameters())
    assert all(torch.equal(p, reference[name]) for name, p in arm.model.named_parameters() if not p.requires_grad)
    weights, adam = engine.snapshot((params, optimizer.state_dict()))
    if policy == 'original':
        exact(weights, final['weights'])
        exact(adam, final['optimizer'])
    payload = dict(weights=weights, optimizer=adam, config=cfg, arm=arm_cfg, references=refs,
                   policy=policy, step=END, rng=telemetry.store_rng('cuda'))
    dest.mkdir(parents=True)
    path = dest / 'final.pt'
    torch.save(payload, path)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    exact({k: v for k, v in saved.items() if k != 'rng'}, {k: v for k, v in payload.items() if k != 'rng'})
    reopened, reopened_opt = nt.build_arm(base, arm_cfg, statistics, cfg['seed'])
    reopened_params = nt.trainables(reopened)
    restore(reopened, reopened_opt, reopened_params, saved)
    exact(engine.snapshot((reopened_params, reopened_opt.state_dict())), (weights, adam))
    nr.write_csv(dest / 'updates.csv', rows)
    if keep_positions:
        np.savez_compressed(dest / 'position_ce.npz', step=STEPS, loss=np.stack([positions[s] for s in STEPS]))
    return np.stack([sums[s] for s in STEPS]), u.sha(path)


def run(tag, tags):
    import engine
    import nat_train as nt
    import probe_capture
    import telemetry
    import universal as u

    assert tag.isidentifier() and len(tags) == len(set(tags)) == 4
    assert all(name.isidentifier() and name != tag for name in tags)
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    assets = (*nt.ASSETS, *(f'analysis/{name}' for name in tags))
    flags = [arg for path in assets for arg in ('--asset', u.registry_id(path))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags,
                    '--output', str((out / 'access.json').resolve())], cwd=u.REPO, check=True)
    torch.cuda.set_device(0)
    device = torch.device('cuda', 0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    settings = dict(runs=tags, arms=ARMS, steps=STEPS, policies={arm: policies(arm) for arm in ARMS},
                    bootstrap_seed=nr.SEED, bootstrap_draws=nr.DRAWS,
                    interval='Paired document resampling, shared draws and fixed equally weighted models.',
                    position_ce_max_uncompressed_bytes=POSITION_BYTES_PER_BRANCH)
    u.save(out / 'config.json', settings)
    u.save(out / 'environment.json', dict(command=[sys.executable, *sys.argv], python=sys.version,
           torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda, device=str(device),
           gpu=torch.cuda.get_device_name(device), dtype='float32', tf32=False, deterministic=True,
           cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG']))
    modules = ('nat_train', 'nat_data', 'nat_gain', 'nat_report', 'universal', 'util', 'engine', 'telemetry',
               'probe_capture', 'sae_collect', 'per_layer', 'pyramid', 'phase_layout', 'joint_query')
    paths = [Path(__file__).resolve(), *(Path(importlib.import_module(name).__file__).resolve() for name in modules)]
    src = out / 'src'
    src.mkdir()
    code = {path.name: u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)
    columns = importlib.import_module('nat_gain').PREFIX_NAMES
    upstream, sources, checkpoints, metrics = {}, {}, [], []
    all_sums = {(arm, policy): [] for arm in ARMS for policy in policies(arm)}
    lms, fingerprints = set(), set()
    for index, name in enumerate(tags):
        root = u.ROOT / 'analysis' / name
        manifest_path = root / 'manifest.json'
        digest = u.sha(manifest_path)
        manifest = u.read(manifest_path)
        assert manifest['kind'] == 'v5_natural_qk_continuation'
        u.check_files(root, manifest['files'])
        assert u.sha(manifest_path) == digest

        def member(relative):
            return archive_member(root, manifest, relative)

        cfg, refs = u.read(member('config.json')), u.read(member('references.json'))
        assert cfg == manifest['config'] and refs == manifest['references']
        nt.validate_config(cfg)
        assert (cfg['mix'], cfg['review']) == (MIX, END - MIX) and set(STEPS) <= set(cfg['eval_steps'])
        assert cfg['lm'] not in lms and refs['base_fingerprint'] not in fingerprints
        lms.add(cfg['lm'])
        fingerprints.add(refs['base_fingerprint'])
        sources[name] = dict(path=str(manifest_path), sha256=digest, lm=cfg['lm'])
        nr.verify_upstream(u, refs['inputs'], upstream)
        n11 = u.ROOT / 'remote/n11a/results'
        source_model = f'train/{cfg["lm"]}/source.json'
        assert source_model in refs['inputs'][str(n11)]['files']
        assert u.read(n11 / source_model)['model'] == refs['model']
        for asset_name, field in (('features.npz', 'features_sha256'), ('stream.json', 'stream_sha256'),
                                  ('test_masks.npz', 'test_masks_sha256')):
            assert refs[field] == manifest['files'][asset_name]
        torch.manual_seed(cfg['seed'])
        random.seed(cfg['draw'])
        np.random.seed(cfg['draw'])
        base = probe_capture.load_model(refs['model'])
        assert engine.fingerprint(base) == refs['base_fingerprint']
        assert base.dim == base.hidden == base.span == nt.data.SPAN
        stream, held_rows, masks, stream_identity = read_stream(nt, u, root, manifest, cfg, refs)
        comparable = {key: value for key, value in cfg.items() if key != 'lm'}
        if index == 0:
            design, common_stream, common_masks = comparable, stream_identity, masks
            counts = np.stack([masks[key].sum(1) for key in nr.BUCKETS], axis=-1)
        else:
            assert comparable == design and stream_identity == common_stream
            for key, mask in masks.items():
                np.testing.assert_array_equal(mask, common_masks[key])
        held = nt.ids(held_rows, device)
        counts_by_step = steps_and_counts(stream)
        totals = counts_by_step.cumsum(0)
        features = prefix_statistics(member('features.npz'), columns, device)
        for label in ARMS:
            arm_cfg, = (item for item in cfg['arms'] if item['label'] == label)
            assert (arm_cfg['mode'], arm_cfg['view']) == {
                'es3': ('shared', 'none'), 'c2': ('linear', 'prefix'),
                'r2': ('route', 'prefix'), 'r1': ('route', 'prefix'),
            }[label]
            statistics = {} if label == 'es3' else features
            finish = u.read(member(f'{label}/finish.json'))
            assert finish['reload_matches'] is True
            endpoints = []
            for filename, step in (('mix.pt', MIX), ('final.pt', END)):
                relative = f'{label}/{filename}'
                assert finish['checkpoints'][filename] == manifest['files'][relative]
                saved = torch.load(member(relative), map_location='cpu', weights_only=False)
                check_checkpoint(saved, cfg, arm_cfg, refs, step, totals[step - 1])
                endpoints.append(saved)
            trace_path = member(f'{label}/trace.csv')
            archived_totals, _ = nr.read_trace(trace_path, cfg, nt.data.SPAN)
            np.testing.assert_array_equal(archived_totals[1:], totals)
            archived_trace = nr.csv_rows(trace_path)
            losses = nr.read_losses(member(f'{label}/losses.npz'), cfg['eval_steps'], masks['all'].shape)
            archived_losses = {step: loss for step, loss in zip(cfg['eval_steps'], losses, strict=True) if step >= MIX}
            dest = out / name / label
            for policy in policies(label):
                sums, sha = replay_branch(nt, engine, telemetry, dest / policy, policy, base, cfg, arm_cfg, refs,
                                          features if statistics else {}, *endpoints, stream[MIX:], held, masks,
                                          archived_losses, archived_trace, u)
                all_sums[label, policy].append(sums)
                identity = dict(model=name, lm=cfg['lm'], arm=label, policy=policy)
                metrics.extend(document_rows(identity, sums, counts))
                checkpoints.append(dict(**identity, file=f'{name}/{label}/{policy}/final.pt', sha256=sha))
            del endpoints, losses, archived_losses
            assert engine.fingerprint(base) == refs['base_fingerprint']
            print(name, label, 'review complete', flush=True)
        del base, held
    all_sums = {key: np.stack(parts) for key, parts in all_sums.items()}
    nr.write_csv(out / 'trajectories.csv', metrics)
    nr.write_csv(out / 'contrasts.csv', paired_rows(all_sums, counts))
    keys = list(all_sums)
    np.savez_compressed(out / 'document_sums.npz', sums=np.stack(list(all_sums.values()), axis=1), counts=counts,
                        total_counts=counts.sum(0), step=STEPS, model=tags,
                        arm=[key[0] for key in keys], policy=[key[1] for key in keys], bucket=nr.BUCKETS,
                        line=common_masks['line'], index=common_masks['index'])
    assert all(u.sha(path) == u.sha(src / path.name) == code[path.name] for path in paths)
    assert all(u.sha(item['path']) == item['sha256'] for item in sources.values())
    for location, identity in upstream.items():
        assert u.sha(Path(location) / 'manifest.json') == identity['manifest_sha256']
        u.check_files(Path(location), identity['files'])
    u.seal(out, dict(kind='v5_natural_qk_review', config=settings, sources=sources, upstream=upstream,
                     code=code, stream=common_stream, checkpoints=checkpoints))
    files = u.read(out / 'manifest.json')['files']
    assert sum((out / name).stat().st_size for name in (*files, 'manifest.json')) < MAX_BYTES
    u.check_files(out, files)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('runs', nargs=4)
    args = parser.parse_args()
    run(args.tag, args.runs)
