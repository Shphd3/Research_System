"""Independently replay the fixed A0 held-out panel on a single GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

TAGS = ('a13p', 'a13b')
FORMAL = {1908: 500_000_000, 3816: 1_000_000_000}
ROLLING = tuple(range(500, 3501, 500))
RELEASE_FILES = ('a0_eval.py', 'a0_bridge.py', 'a0_inputs.py', 'ph_gqa.py')
PANEL_COUNTS = dict(all=2097152, common=1264730, middle=595671, tail=236751,
                    tail_first=167779, tail_seen=68972)


def snapshot_folder(root, tag, step):
    assert tag in TAGS and (step in FORMAL or step in ROLLING)
    if step in FORMAL:
        return root / 'remote' / tag / 'results/train/milestones' / f'token_{FORMAL[step]:012d}'
    return Path('/tmp') / f'um_v5_{tag}_{step}'


def verify_manifest(folder, published, step, tokens, u):
    path = folder / 'manifest.json'
    manifest = u.read(path)
    assert manifest == published, (folder, 'manifest differs from the training publication log')
    assert manifest['complete'] is True and manifest['optimizer_step'] == step and manifest['tokens_seen'] == tokens
    files = {item['path']: item for item in manifest['files']}
    assert len(manifest['files']) == 5 and set(files) == {
        'state.pt', *(f'rng_rank_{rank:05d}.pt' for rank in range(4)),
    }
    state = folder / 'state.pt'
    digest = hashlib.sha256()
    with state.open('rb') as handle:
        size = 0
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            size += len(block)
            digest.update(block)
    assert size > 0 and size == state.stat().st_size
    assert digest.hexdigest() == files['state.pt']['sha256'], (state, 'state SHA-256 mismatch')
    return dict(folder=str(folder), manifest_sha256=u.sha(path), state_sha256=digest.hexdigest(),
                state_bytes=size, optimizer_step=step, tokens_seen=tokens)


def read_rows(path, count):
    rows = []
    with path.open() as handle:
        for _ in range(count):
            raw = handle.readline()
            assert raw.endswith('\n'), (path, 'missing complete history row', len(rows) + 1)
            rows.append(json.loads(raw))
    return rows


def verify_history(train, spec, source, expected, stop, u):
    head = spec['first_done'] if 'first_done' in spec else 0
    previous = None
    rows = []
    if head:
        previous = Path(spec['resume_from']).parent.parent
        assert previous.name == 'train' and u.read(previous / 'source.json')['contract'] == source['contract']
        rows.extend(read_rows(previous / 'metrics.jsonl', min(head, stop)))
    rows.extend(read_rows(train / 'metrics.jsonl', max(0, stop - head)))
    for step, (row, ref) in enumerate(zip(rows, expected[:stop], strict=True), 1):
        assert row['optimizer_step'] == step
        assert [row['global_sample_mask_sha256'], row['effective_tokens_per_update'], row['tokens_seen']] == ref[:3]
        assert abs(row['learning_rate'] - ref[3]) < 1e-12 and row['original_a0'] == ref[4]
        assert row['global_sample_id_sha256'] == ref[5]
        assert row['lm_loss'] == row['total_loss'] and 0 < row['lm_loss'] < 50
    return rows, head, previous


def publications(train, steps, expected):
    wanted = set(steps)
    if not wanted:
        return {}
    found = {}
    with (train / 'checkpoints.jsonl').open() as handle:
        for raw in handle:
            assert raw.endswith('\n'), (train, 'publication record incomplete')
            item = json.loads(raw)
            step = item['step']
            if step in wanted:
                assert step not in found and item['tokens'] == expected[step - 1][2]
                assert item['kind'] == ('milestone' if step in FORMAL else 'recovery')
                found[step] = item['manifest']
                if found.keys() == wanted:
                    return found
    raise AssertionError((train, 'missing checkpoint publications', sorted(wanted - found.keys())))


def read_heldout(path, step, tokens, source_sha, masks, u):
    meta_path = path.with_suffix('.json')
    report = u.read(meta_path)
    raw_sha = u.sha(path)
    assert report['sha'] == raw_sha and report['source'] == source_sha
    assert report['step'] == step and report['tokens'] == tokens and report['bias_unchanged'] is True
    with np.load(path, allow_pickle=False) as archive:
        assert int(archive['tokens']) == tokens
        loss = archive['loss']
        ids = archive['seq_ids']
    assert loss.shape == masks['all'].shape and np.isfinite(loss).all() and (loss >= 0).all()
    np.testing.assert_array_equal(ids, np.arange(loss.shape[0]))
    metrics = {name: dict(count=int(mask.sum()), nll=float(loss[mask].mean(dtype=np.float64)))
               for name, mask in masks.items()}
    assert metrics == report['metrics']
    return loss, ids, dict(path=str(path), sha256=raw_sha, metadata_sha256=u.sha(meta_path),
                           source=source_sha, seq_ids_sha256=u.digest(ids.astype('<i8')), metrics=metrics)


def compare_positions(local, remote, masks):
    local_loss, local_ids, local_info = local
    remote_loss, remote_ids, remote_info = remote
    assert local_info['source'] == remote_info['source']
    np.testing.assert_array_equal(local_ids, remote_ids)
    assert local_loss.shape == remote_loss.shape == masks['all'].shape
    delta = local_loss.astype(np.float64) - remote_loss
    result = {}
    for name, mask in masks.items():
        counts = mask.sum(1)
        total = int(counts.sum())
        n = int(np.count_nonzero(counts))
        values = delta[mask]
        mean = float(values.mean())
        sequence_sum = np.where(mask, delta, 0.).sum(1)
        residual = (sequence_sum - mean * counts)[counts > 0]
        se = float(np.sqrt(n / (n - 1) * np.square(residual).sum()) / total) if n > 1 else None
        result[name] = dict(count=total, sequences=n, delta_nll=mean,
                            mean_abs_error=float(np.abs(values).mean()), max_abs_error=float(np.abs(values).max()),
                            se=se)
    return result


def open_model(folder, spec, identity, initial, expected, proof):
    import torch
    from a0_bridge import LayerRead
    from moe_baseline.train import seed_all

    cfg = spec['train']
    step, tokens = proof['optimizer_step'], proof['tokens_seen']
    saved = torch.load(folder / 'state.pt', map_location='cpu', weights_only=False, mmap=True)
    assert (saved['optimizer_step'], saved['tokens_seen']) == (step, tokens)
    ext = saved['extra_training_state']
    assert ext['model_config'] == cfg['model'] and ext['arm'] == cfg['arm'] == spec['variant']
    assert ext['initial_identity'] == initial == identity['identity'] and ext['window'] == cfg['window']
    assert ext['training_contract_sha256'] == identity['contract'] and len(ext['lane_states']) == 4
    seed_all(cfg['seed'])
    model = LayerRead(cfg['model'], cfg['arm'], cfg['window'])
    model.load_state_dict(saved['model'], strict=True)
    assert model.parameter_counts() == identity['params'] == initial['parameters']
    assert model.parameter_counts()['total'] == 507988992
    assert all(block.moe.load_bias_updates.item() == step and torch.isfinite(block.moe.load_bias).all()
               for block in model.blocks)
    scheduler, optimizer = saved['scheduler'], saved['optimizer']
    rates = [group['lr'] for group in optimizer['param_groups']]
    assert scheduler['last_epoch'] == step and rates == scheduler['_last_lr']
    if step < len(expected):
        assert abs(rates[0] - expected[step][3]) < 1e-12
    slots = [i for group in optimizer['param_groups'] for i in group['params']]
    assert len(slots) == len(set(slots)) == len(tuple(model.parameters()))
    assert set(slots) == optimizer['state'].keys()
    assert all(optimizer['state'][i]['step'].item() == step for i in slots)
    for param in model.parameters():
        assert param.dtype == torch.float32
        for block in param.detach().reshape(-1).split(1048576):
            assert torch.isfinite(block).all()
    model.config.gradient_checkpointing = cfg['rematerialize_first_seven']
    return model.eval(), dict(strict_model=True, parameters_finite=True, bias_updates=step,
                             optimizer_slots=len(slots), scheduler_epoch=step, next_lr=rates,
                             training_contract=identity['contract'])


def archive_release(release, out, spec, u):
    local = Path(__file__).resolve().parent
    names = [Path(name) for name in RELEASE_FILES]
    for name in names:
        assert u.sha(release / name) == u.sha(local / name), name
    native = [path.relative_to(release) for directory in ('moe_baseline', 'vendor/dense_sae')
              for path in sorted((release / 'native' / directory).glob('*.py'))]
    native_hashes = {path.as_posix(): u.sha(release / path) for path in native}
    proof = ''.join(f'{digest}  {path}\n' for path, digest in native_hashes.items())
    assert hashlib.sha256(proof.encode('ascii')).hexdigest() == spec['native_code']
    result = {}
    for name in (*names, *native):
        destination = out / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(release / name, destination)
        result[name.as_posix()] = u.sha(release / name)
        assert u.sha(destination) == result[name.as_posix()]
    return result


def run(dest, tag, steps):
    import universal as u

    assert tag in TAGS and steps and len(set(steps)) == len(steps)
    assert all(step in FORMAL or step in ROLLING for step in steps)
    assert Path(dest).name == dest and dest not in ('', '.', '..')
    out = u.ROOT / 'analysis' / dest
    out.mkdir()
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', '--asset', 'um1217_inputs_a0',
                    '--output', str((out / 'access.json').resolve())], cwd=u.REPO, check=True)
    remote = u.ROOT / 'remote' / tag
    results, release = remote / 'results', remote / 'release'
    train = results / 'train'
    spec_path = release / (tag + '.json')
    spec = u.read(spec_path)
    src = out / 'src'
    src.mkdir()
    release_hashes = archive_release(release, src, spec, u)
    archived = {name: u.sha(path) for name, path in {
        'a0_replay.py': Path(__file__).resolve(), 'spec.json': spec_path, 'source.json': train / 'source.json',
    }.items()}
    for name, path in (('a0_replay.py', Path(__file__).resolve()), ('spec.json', spec_path),
                       ('source.json', train / 'source.json')):
        shutil.copyfile(path, src / name)
        assert u.sha(src / name) == archived[name]
    sys.path[:0] = [str(release), str(release / 'native'), str(release / 'native/vendor')]
    import torch
    import torch.distributed as dist
    import a0_eval
    from a0_inputs import BASE, config
    from moe_baseline.train import json_digest

    base_manifest_path = BASE / 'manifest.json'
    base_manifest = u.read(base_manifest_path)
    base_sha = u.sha(base_manifest_path)
    u.check_files(BASE, base_manifest['files'])
    identity = u.read(src / 'source.json')
    initial = u.read(BASE / 'initial.json')
    assert spec['offline'] == 'a0_scale' and spec['variant'] == spec['train']['arm']
    assert spec['train'] == identity['model'] == config(spec['variant'])
    assert identity['contract'] == json_digest(spec['train'])
    assert identity['identity'] == initial and identity['params']['total'] == 507988992 and identity['world'] == 4
    assert u.sha(Path(initial['path'])) == initial['sha256']
    assert u.read(results / 'engineering_checked.json')['last_step'] == 3
    expected = u.read(BASE / 'batches.json')
    history, head, previous = verify_history(train, spec, identity, expected, max(steps), u)
    u.save(out / 'verified_history.json', history)
    published = publications(train, [step for step in steps if step > head], expected)
    if head:
        published.update(publications(previous, [step for step in steps if step <= head], expected))
    masks = a0_eval.panels()
    assert {name: int(mask.sum()) for name, mask in masks.items()} == PANEL_COUNTS
    source_sha = u.sha(BASE / 'eval.npy')
    torch.cuda.set_device(0)
    device = torch.cuda.get_device_properties(0)
    assert 'H100' in device.name and 'MIG' in device.name and '40gb' in device.name.lower().replace(' ', ''), device.name
    env = dict(command=[sys.executable, *sys.argv], python=sys.version, torch=str(torch.__version__),
               cuda=torch.version.cuda, device=device.name, device_bytes=device.total_memory, rank=0,
               world_size=1, backend='nccl', autocast='bfloat16', heldout_batch=2,
               matmul_precision=torch.get_float32_matmul_precision(), tf32=torch.backends.cuda.matmul.allow_tf32)
    u.save(out / 'environment.json', env)
    u.save(out / 'inputs.json', dict(tag=tag, steps=steps, base_manifest_sha256=base_sha,
           initial_sha256=initial['sha256'], eval_sha256=source_sha, release=release_hashes, copies=archived,
           history_sha256=u.sha(out / 'verified_history.json')))
    records = []
    for step in steps:
        tokens = expected[step - 1][2]
        if step in FORMAL:
            assert tokens == FORMAL[step]
        leaf = out / f'step_{step:09d}'
        leaf.mkdir()
        folder = snapshot_folder(u.ROOT, tag, step)
        proof = verify_manifest(folder, published[step], step, tokens, u)
        u.save(leaf / 'checkpoint.json', proof)
        reference = None
        raw_name = f'heldout_{step:09d}.npz'
        if step in FORMAL:
            original_train = previous if step <= head else train
            reference = read_heldout(original_train / raw_name, step, tokens, source_sha, masks, u)
            u.save(leaf / 'reference.json', reference[2])
        started = monotonic()
        model, checked = open_model(folder, spec, identity, initial, expected, proof)
        read_seconds = monotonic() - started
        u.save(leaf / 'forward_check.json', checked)
        torch.cuda.reset_peak_memory_stats()
        model.cuda()
        before = [(block.moe.load_bias.clone(), block.moe.load_bias_updates.clone()) for block in model.blocks]
        torch.cuda.synchronize()
        with TemporaryDirectory(prefix='a0_replay_nccl_') as tmp:
            dist.init_process_group('nccl', init_method=(Path(tmp) / 'store').as_uri(), rank=0, world_size=1)
            try:
                tick = monotonic()
                a0_eval.heldout(model, leaf, step, tokens)
                torch.cuda.synchronize()
                seconds = monotonic() - tick
            finally:
                dist.destroy_process_group()
        assert all(torch.equal(bias, block.moe.load_bias) and torch.equal(count, block.moe.load_bias_updates)
                   for (bias, count), block in zip(before, model.blocks, strict=True))
        memory = dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
        del model, before
        local = read_heldout(leaf / raw_name, step, tokens, source_sha, masks, u)
        if reference is not None:
            u.save(leaf / 'comparison.json', dict(local=local[2], reference=reference[2],
                   metrics=compare_positions(local, reference, masks),
                   se='Paired sequence-cluster SE of the position-weighted local-minus-reference mean'))
        record = dict(step=step, tokens=tokens, checkpoint=proof, forward_check=checked,
                      local={**local[2], 'path': str((leaf / raw_name).relative_to(out))},
                      reference_compared=reference is not None, read_seconds=read_seconds,
                      heldout_seconds=seconds, environment=env, **memory)
        u.save(leaf / 'receipt.json', record)
        records.append(record)
    assert u.sha(base_manifest_path) == base_sha and u.sha(BASE / 'eval.npy') == source_sha
    u.seal(out, dict(kind='a0_heldout_forward_replay', tag=tag, records=records,
                    base_manifest_sha256=base_sha, unchecked='RNG shards and optimizer moment contents'))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest')
    parser.add_argument('tag', choices=TAGS)
    parser.add_argument('steps', nargs='+', type=int)
    args = parser.parse_args()
    run(args.dest, args.tag, args.steps)
