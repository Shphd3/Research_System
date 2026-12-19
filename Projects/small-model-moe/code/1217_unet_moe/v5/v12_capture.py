"""Capture matched single-read losses and causal features on fresh DCLM documents."""
import argparse
import importlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import v06_utility as utility
import sae_collect


nt, trainer, report, signals = utility.nt, utility.trainer, utility.report, utility.signals
RUNS = ('v10h1c', 'v10h2', 'v10h3', 'v10h4')
ARMS = ('lx0s7', 'jfs7', 'jls6', 'lx7s7', 'jlb4')
STAGES = {'mix': 128, 'final': 192}
SPLITS = {'fit': (254818, 255842), 'tune': (255842, 256098), 'test': (256098, 256610)}
BATCH = 16
DICTIONARIES = ('sae', 'random')
DENSE = tuple(name for name in utility.VIEWS if name not in DICTIONARIES)
SUPPORT = ('successor_count', 'tail_successor_count', 'any_tail_successor', 'tail_successor_fraction',
           'tail_successor_unique_public_mass', 'public_tail_mass', 'latest_successor_is_tail',
           'public_argmax_is_tail', 'public_argmax_in_tail_successors', 'any_tail_pair_successor',
           'tail_pair_successor_unique_public_mass')


def document_splits(train, index):
    dev_start, dev_stop = sae_collect.EXTRA_DEV
    cursor = dev_start
    pools, spans = {}, {}
    for name, (lo, hi) in SPLITS.items():
        assert cursor == lo < hi <= dev_stop and (hi - lo) % BATCH == 0, name
        cursor = hi
        rows, ids = train[lo:hi], index[lo:hi]
        assert rows.shape == (hi - lo, nt.data.SPAN + 1) and rows.dtype == np.uint16
        assert len(ids) == len(rows)
        pools[name] = rows, ids
        spans[name] = lo, hi
    end = sae_collect.EXTRA_TRAIN[0]
    kept, audit = sae_collect.disjoint_documents(train[:end], index[:end], pools)
    for name, (lo, hi) in spans.items():
        np.testing.assert_array_equal(kept[name], np.arange(hi - lo), err_msg=f'{name}: {audit[name]}')
    return pools, spans, audit


@torch.no_grad()
def support_features(x, groups, public):
    position, _, _, successors, pairs = signals._prefix_sets(x)
    tail = groups[x] >= 2
    tail_successors = successors & tail[:, None, :]
    tail_pairs = pairs & tail[:, None, :]
    counts = successors.sum(-1)
    tail_counts = tail_successors.sum(-1)
    fraction = tail_counts.float() / counts.clamp_min(1)
    latest = signals._latest(successors, position)
    latest_tail = tail.gather(1, latest) & latest.ne(0)
    probability = public.softmax(-1)
    ids = x[:, None, :].expand_as(successors)
    unique = signals._token_presence(ids, tail_successors, probability)
    successor_mass = (probability * unique).sum(-1)
    argmax = public.argmax(-1, keepdim=True)
    argmax_in_successors = unique.gather(-1, argmax).squeeze(-1)
    del unique
    pair_mass = (probability * signals._token_presence(ids, tail_pairs, probability)).sum(-1)
    tail_mass = (probability * (groups >= 2)).sum(-1)
    return torch.stack((counts, tail_counts, tail_counts > 0, fraction, successor_mass, tail_mass, latest_tail,
                        groups[argmax.squeeze(-1)] >= 2, argmax_in_successors, tail_pairs.any(-1), pair_mass), dim=-1)


@torch.no_grad()
def feature_blocks(arm, x, basis, encoders, groups):
    ctx = arm.encode(x)
    public = arm._read(ctx.F, ctx.G, ctx.skip, arm._value(ctx))
    dense = signals.causal_views(arm, ctx, basis, encoders, public_logits=public, requested=DENSE)
    dense['support'] = support_features(x, groups, public), SUPPORT
    sparse = {name: encoders[name].encode(ctx.G) for name in DICTIONARIES}
    return public, dense, sparse


class Storage:
    """One contiguous document-major file per feature array or outcome."""

    def __init__(self, out, documents, length):
        self.out = out
        self.shape = (documents, length)
        self.arrays = {}
        self.schema = {}

    def write(self, name, part, tensor, dtype, **metadata):
        shape = (*self.shape, *tensor.shape[2:])
        assert tensor.shape[:2] == (part.stop - part.start, self.shape[1])
        spec = dict(file=name + '.npy', shape=list(shape), dtype=np.dtype(dtype).name, **metadata)
        if name not in self.arrays:
            self.arrays[name] = np.lib.format.open_memmap(self.out / spec['file'], mode='w+', dtype=dtype, shape=shape)
            self.schema[name] = spec
        assert self.schema[name] == spec
        self.arrays[name][part] = tensor.detach().cpu().numpy()

    def features(self, part, dense, sparse, encoders):
        for name, (value, columns) in dense.items():
            assert value.dtype == torch.float32 and value.shape[-1] == len(columns)
            assert torch.isfinite(value).all()
            self.write('feature_' + name, part, value, np.float32, columns=list(columns))
        for name, (indices, magnitudes) in sparse.items():
            encoder = encoders[name]
            width = encoder.decoder.shape[0]
            assert encoder.k == 16 and indices.shape == magnitudes.shape and indices.shape[-1] == 16
            assert width <= 65536 and ((0 <= indices) & (indices < width)).all()
            assert magnitudes.dtype == torch.float32 and torch.isfinite(magnitudes).all()
            self.write(f'feature_{name}_index', part, indices, np.uint16, dictionary_width=width)
            self.write(f'feature_{name}_magnitude', part, magnitudes, np.float32, dictionary_width=width)

    def loss(self, name, part, logits, y, **metadata):
        assert logits.dtype == torch.float32
        loss = nt.per_position_ce(logits, y)
        assert loss.dtype == torch.float32 and torch.isfinite(loss).all()
        self.write('loss_' + name, part, loss, np.float32, **metadata)

    def flush(self):
        for array in self.arrays.values():
            array.flush()


def recovered_checkpoint_config(u, source, arm_cfg, relative, digest):
    """Resolve the exact config recorded for a checkpoint in the v10h1c recovery."""
    root, manifest, full = (source[key] for key in ('root', 'manifest', 'cfg'))
    recovery = manifest['recovery']
    assert recovery['file'] == 'recovery.json'
    recovery_path = report.member(root, manifest, recovery['file'])
    assert u.sha(recovery_path) == recovery['sha256'] == manifest['files'][recovery['file']]
    ledger = u.read(recovery_path)
    assert Path(ledger['original']['path']) == root.parent / 'v10h1'
    assert Path(ledger['suffix']['path']) == root.parent / 'v10h1r'

    suffix_manifest_name = 'recovery/suffix/manifest.json'
    suffix_manifest_path = report.member(root, manifest, suffix_manifest_name)
    suffix_manifest_sha = recovery['suffix_manifest_sha256']
    assert u.sha(suffix_manifest_path) == suffix_manifest_sha == manifest['files'][suffix_manifest_name]
    assert ledger['suffix']['manifest_sha256'] == suffix_manifest_sha
    suffix_manifest = u.read(suffix_manifest_path)
    suffix_name = 'recovery/suffix/config.json'
    suffix_path = report.member(root, manifest, suffix_name)
    suffix_sha = u.sha(suffix_path)
    assert suffix_sha == manifest['files'][suffix_name] == suffix_manifest['files']['config.json']
    suffix = u.read(suffix_path)
    assert suffix == suffix_manifest['config']
    arms = suffix['arms']
    assert 0 < len(arms) < len(full['arms']) and suffix == dict(full, arms=full['arms'][-len(arms):]), (
        'recovery recipe is not the exact suffix of the full recipe')

    label = arm_cfg['label']
    merged_arm, = (arm for arm in full['arms'] if arm['label'] == label)
    assert merged_arm == arm_cfg
    record, = (item for item in ledger['arms'] if item['label'] == label)
    from_suffix = arm_cfg in arms
    expected_source = 'v10h1r' if from_suffix else 'v10h1'
    assert record['source'] == record['checkpoint_config_source'] == expected_source, label
    assert record['files'][relative] == digest, relative
    if from_suffix:
        assert suffix_manifest['files'][relative] == digest, relative
        assert record['config_sha256'] == suffix_sha, label
        return suffix

    full_path = report.member(root, manifest, 'config.json')
    assert u.sha(full_path) == manifest['files']['config.json'] == record['config_sha256'], label
    assert u.read(full_path) == full
    return full


def restore_arm(u, source, arm_cfg, stage, base, statistics):
    root, manifest, cfg, refs = (source[key] for key in ('root', 'manifest', 'cfg', 'refs'))
    label = arm_cfg['label']
    relative = f'{label}/{stage}.pt'
    path = report.member(root, manifest, relative)
    finish = u.read(report.member(root, manifest, f'{label}/finish.json'))
    digest = manifest['files'][relative]
    assert u.sha(path) == digest == finish['checkpoints'][path.name]
    checkpoint_cfg = cfg
    if source['tag'] == 'v10h1c':
        checkpoint_cfg = recovered_checkpoint_config(u, source, arm_cfg, relative, digest)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    step = STAGES[stage]
    assert saved['config'] == checkpoint_cfg, f'{relative}: checkpoint recipe differs from authorized config'
    assert (saved['arm'], saved['references'], saved['progress']['step']) == (arm_cfg, refs, step)
    arm, optimizer = trainer.build_arm(base, arm_cfg, statistics, cfg['seed'])
    trainer.restore_checkpoint(arm, optimizer, saved)
    return arm.eval().requires_grad_(False), digest


def close_prefix(left, right, stop):
    torch.testing.assert_close(left[:, :stop], right[:, :stop], atol=1e-5, rtol=1e-5)


def perturbed_suffix(x, vocab):
    stop = x.shape[1] // 2
    other = x.clone()
    other[:, stop:] = (other[:, stop:] + 1) % vocab
    return other, stop


def batch_parts(pools):
    offset = 0
    for split, (rows, _) in pools.items():
        for part in utility.document_batches(len(rows), BATCH):
            yield split, slice(offset + part.start, offset + part.stop), rows[part]
        offset += len(rows)


@torch.no_grad()
def capture_public(store, base, arm, pools, basis, encoders, groups, device, emit):
    timings = dict.fromkeys(pools, 0.)
    for split, part, rows in batch_parts(pools):
        started = perf_counter()
        words = nt.ids(rows, device)
        x, y = words[:, :-1], words[:, 1:]
        public, dense, sparse = feature_blocks(arm, x, basis, encoders, groups)
        if part.start == 0:
            torch.testing.assert_close(public, base(x)['logits'], atol=1e-5, rtol=1e-5)
            other, stop = perturbed_suffix(x, base.vocab)
            changed, changed_dense, changed_sparse = feature_blocks(arm, other, basis, encoders, groups)
            close_prefix(public, changed, stop)
            close_prefix(base(x)['logits'], base(other)['logits'], stop)
            for name, (value, columns) in dense.items():
                other_value, other_columns = changed_dense[name]
                assert columns == other_columns
                close_prefix(value, other_value, stop)
            for name, (idx, value) in sparse.items():
                other_idx, other_value = changed_sparse[name]
                torch.testing.assert_close(idx[:, :stop], other_idx[:, :stop], atol=0, rtol=0)
                close_prefix(value, other_value, stop)
            del changed, changed_dense, changed_sparse, other_value, other_idx
        store.features(part, dense, sparse, encoders)
        store.loss('native', part, public, y, arm='native', stage='frozen', step=0)
        timings[split] += perf_counter() - started
        emit('batch', arm='native', stage='frozen', split=split, start=part.start, stop=part.stop)
        del public, dense, sparse
    return timings


@torch.no_grad()
def capture_arm(store, arm, arm_cfg, stage, pools, basis, statistics, encoders, device, emit):
    timings = dict.fromkeys(pools, 0.)
    label, view = arm_cfg['label'], arm_cfg['view']

    def predict(x):
        return arm.top1(*trainer.make_features(arm, x, view, basis, statistics, encoders))

    for split, part, rows in batch_parts(pools):
        started = perf_counter()
        words = nt.ids(rows, device)
        x, y = words[:, :-1], words[:, 1:]
        logits = predict(x)
        if part.start == 0:
            other, stop = perturbed_suffix(x, arm.model.vocab)
            close_prefix(logits, predict(other), stop)
        store.loss(f'{label}_{stage}', part, logits, y, arm=label, stage=stage, step=STAGES[stage])
        timings[split] += perf_counter() - started
        emit('batch', arm=label, stage=stage, split=split, start=part.start, stop=part.stop)
        del logits
    return timings


def run(name, tag):
    import universal as u
    import engine
    import probe_capture

    assert name.isidentifier() and tag in RUNS and name != tag
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    out = u.ROOT / 'analysis' / name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    flags = [arg for asset in (*nt.ASSETS, sae_collect.EXTRA_CORPUS) for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    access_sha = u.sha(receipt)
    upstream = {}
    source = report.open_run(u, tag, upstream)
    cfg = source['cfg']
    assert 'corpus' not in cfg and (cfg['mix'], cfg['mix'] + cfg['review']) == tuple(STAGES.values())
    old_root, sae_dir, model_spec, inputs = sae_collect.assets(u, cfg, out)
    assert source['model'] == model_spec and inputs == source['refs']['inputs']
    nr = utility.nr
    nr.verify_upstream(u, inputs, upstream)
    report.audit_stream(u, cfg, source['refs'], source['stream'], source['masks'])
    extra = u.ROOT / sae_collect.EXTRA_CORPUS
    path = extra / 'manifest.json'
    extra_sha, manifest = u.sha(path), u.read(path)
    sae_collect.verify_extra_manifest(manifest, extra_sha)
    names = ('train.npy', 'train_index.npy', 'groups.npy')
    files = {key: manifest['files'][key] for key in names}
    assert files['groups.npy'] == inputs[str(old_root)]['files']['groups.npy']
    nr.verify_upstream(u, {str(extra): dict(manifest_sha256=extra_sha, files=files)}, upstream)
    train, index, groups = (np.load(extra / key, mmap_mode='r', allow_pickle=False) for key in names)
    prefix_end = sae_collect.EXTRA_TRAIN[0]
    prefix = manifest['ranges']['original_train']
    assert u.digest(train[:prefix_end]) == prefix['rows_sha256']
    assert u.digest(index[:prefix_end]) == prefix['index_sha256']
    old_train, old_index = (np.load(old_root / key, mmap_mode='r', allow_pickle=False) for key in names[:2])
    assert len(old_train) == len(old_index) == prefix_end
    assert (u.digest(old_train), u.digest(old_index)) == (prefix['rows_sha256'], prefix['index_sha256'])
    del old_train, old_index
    pools, spans, audit = document_splits(train, index)
    split_info = {}
    coordinates = {key: [] for key in ('line', 'index', *nt.data.BUCKETS)}
    offset = 0
    for split, (rows, ids) in pools.items():
        lo, hi = spans[split]
        split_info[split] = dict(corpus_range=[lo, hi], output_range=[offset, offset + len(rows)],
                                 documents=len(rows), positions=nt.data.SPAN * len(rows), sha256=u.digest(rows, ids))
        offset += len(rows)
        coordinates['line'].append(np.arange(lo, hi))
        coordinates['index'].append(ids)
        for bucket, mask in nt.data.test_masks(rows, groups, batch=BATCH).items():
            coordinates[bucket].append(mask)
    document_arrays = {key: np.concatenate(parts) for key, parts in coordinates.items()}
    np.savez_compressed(out / 'documents.npz', **document_arrays)

    modules = ('universal', 'util', 'engine', 'events', 'terms', 'telemetry', 'probe_capture', 'per_layer',
               'pyramid', 'joint_query', 'phase_layout', 'nat_data', 'nat_train', 'nat_report', 'nat_gain',
               'sae_collect', 'sae_step', 'topk_sae', 'pair_response', 'text_verify', 'v06', 'v07', 'v08',
               'v09', 'v10', 'ffn_credit', 'ffn_residual', 'v06_train', 'v06_report', 'v06_signals', 'v06_utility')
    paths = [Path(__file__).resolve(), *(Path(importlib.import_module(module).__file__).resolve() for module in modules)]
    hashes = {str(path): u.sha(path) for path in paths}
    src = out / 'src'
    src.mkdir()
    for path in paths:
        shutil.copyfile(path, src / path.name)

    torch.cuda.set_device(0)
    device = torch.device('cuda', 0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg['seed'])
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    base = probe_capture.load_model(model_spec)
    assert engine.fingerprint(base) == source['fingerprint']
    assert (base.dim, base.span, base.vocab) == (256, nt.data.SPAN, len(groups))
    encoders = nt.load_encoders(sae_dir, model_spec, cfg, device, u)
    arm_configs = {arm['label']: arm for arm in cfg['arms'] if arm['label'] in ARMS}
    assert set(arm_configs) == set(ARMS) and all(arm['mode'] in trainer.v06.SINGLE for arm in arm_configs.values())
    feature_path = report.member(source['root'], source['manifest'], 'features.npz')
    assert u.sha(feature_path) == source['refs']['features_sha256']
    with np.load(feature_path, allow_pickle=False) as archive:
        basis = tuple(torch.as_tensor(archive[key], device=device) for key in ('pca_center', 'pca_vectors'))
        views = sorted({arm['view'] for arm in arm_configs.values()} - {'none'})
        statistics = {view: tuple(torch.as_tensor(archive[f'{view}_{key}'], device=device) for key in ('mean', 'scale'))
                      for view in views}
    group_tensor = torch.as_tensor(np.array(groups), device=device)
    store = Storage(out, offset, nt.data.SPAN)
    timing, checkpoints = {}, {}
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        def emit(event, **fields):
            progress.write(json.dumps(dict(event=event, **fields), allow_nan=False) + '\n')

        public, optimizer = trainer.build_arm(base, arm_configs['lx0s7'], statistics, cfg['seed'])
        del optimizer
        public.eval().requires_grad_(False)
        fingerprint = engine.fingerprint(public)
        timing['native'] = capture_public(store, base, public, pools, basis, encoders, group_tensor, device, emit)
        assert engine.fingerprint(public) == fingerprint and engine.fingerprint(public.model) == source['fingerprint']
        del public
        for label in ARMS:
            for stage in STAGES:
                arm, digest = restore_arm(u, source, arm_configs[label], stage, base, statistics)
                key = f'{label}_{stage}'
                fingerprint = engine.fingerprint(arm)
                assert engine.fingerprint(arm.model) == source['fingerprint']
                timing[key] = capture_arm(store, arm, arm_configs[label], stage, pools, basis, statistics,
                                          encoders, device, emit)
                assert engine.fingerprint(arm) == fingerprint
                checkpoints[key] = dict(sha256=digest, step=STAGES[stage], fingerprint=fingerprint)
                del arm
        emit('capture_complete', documents=offset, positions=offset * nt.data.SPAN)
    store.flush()
    schema = dict(arrays=store.schema, splits=split_info,
                  documents=dict(file='documents.npz', arrays={key: dict(shape=list(value.shape), dtype=str(value.dtype))
                                                               for key, value in document_arrays.items()}),
                  coordinate='Global document order is fit, tune, test. Position t predicts the true next token.',
                  features='Raw public causal views. Hidden is G. Dictionary slots retain encoder order and exact values.',
                  support=('Tail means original group >= 2. Counts include duplicate observed successor occurrences. '
                           'Probability masses count each successor ID once. With no observed successor the count, '
                           'fraction, latest flag and set-based masses are zero.'),
                  causality='First full batch, change input positions 128 through 255, compare logits and all feature blocks at positions 0 through 127.')
    u.save(out / 'schema.json', schema)
    u.save(out / 'timing.json', timing)
    settings = dict(command=[sys.executable, *sys.argv], batch=BATCH, dtype='float32', tf32=False, deterministic=True,
                    torch=str(torch.__version__), numpy=np.__version__, gpu=torch.cuda.get_device_name(device),
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], disjointness=audit,
                    features_sha256=source['refs']['features_sha256'], checkpoints=checkpoints)
    u.save(out / 'settings.json', settings)
    assert engine.fingerprint(base) == source['fingerprint']
    source_path = Path(source['provenance']['path'])
    u.check_files(source['root'], source['manifest']['files'])
    assert u.sha(source_path) == source['provenance']['sha256']
    nr.verify_upstream(u, upstream, {})
    assert u.sha(receipt) == access_sha
    assert all(u.sha(path) == u.sha(src / path.name) == hashes[str(path)] for path in paths)
    u.seal(out, dict(kind='v5_v12_capture', source=source['provenance'], model=model_spec, upstream=upstream,
                     access_sha256=access_sha, sources=hashes, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('run', choices=RUNS)
    args = parser.parse_args(argv)
    return run(args.name, args.run)


if __name__ == '__main__':
    main()
