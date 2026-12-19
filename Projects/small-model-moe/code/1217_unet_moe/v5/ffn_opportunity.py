"""Capture frozen N10e last-layer FFN pair outcomes on sealed U7 documents."""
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

from ffn_credit import FFNCredit, PAIRS
import v12_capture as capture
import v12_route as route


CAPTURES = ('v10u7d1r', 'v10u7d2', 'v10u7d3', 'v10u7d4')
BATCH = 16
CE_ATOL = 2e-5
VOCAB_CHECK = ('feature_ffn', 'feature_current', 'pair_contents', 'logits')


def pair_ids(chosen):
    """Map unordered expert IDs to the corresponding FFNCredit.PAIRS column."""
    ordered = chosen.sort(dim=-1).values
    pairs = chosen.new_tensor(PAIRS)
    return (ordered.unsqueeze(-2) == pairs).all(dim=-1).to(torch.long).argmax(dim=-1)


def rank_order(scores, chosen):
    """Sort each group by descending score, with expert ID ascending on ties."""
    native = scores.topk(2, dim=-1, sorted=False).indices
    torch.testing.assert_close(chosen.sort(dim=-1).values, native.sort(dim=-1).values,
                               atol=0, rtol=0, msg='Native Top-2 membership')
    selected = torch.zeros_like(scores, dtype=torch.long).scatter_(-1, chosen, 1)
    score_order = scores.argsort(dim=-1, descending=True, stable=True)
    group_order = selected.gather(-1, score_order).argsort(dim=-1, descending=True, stable=True)
    return score_order.gather(-1, group_order)


def frozen_arm(base):
    arm = FFNCredit(base, 'exact').eval().requires_grad_(False)
    # The wrapper's training flag exposes exact pair contents. The backbone stays in eval mode.
    arm.train()
    arm.model.eval()
    return arm


def read_prefix(arm, x):
    """Expose the native FFN input and exact pair contents using prefix tokens alone."""
    with torch.no_grad():
        ctx = arm.encode(x)
    router = arm.model.layers[-1].router
    ffn_inputs = []

    def record_input(_, args):
        ffn_inputs.append(args[0].detach())

    with router.register_forward_pre_hook(record_input), torch.enable_grad():
        pred = arm.predict(ctx, None)
    feature_ffn, = ffn_inputs
    return dict(feature_ffn=feature_ffn, feature_current=pred['scores'].detach(), chosen=pred['chosen'].detach(),
                residual=pred['residual'].detach(), pair_contents=pred['pair_contents'].detach(),
                logits=pred['logits'].detach().squeeze(-2))


@torch.no_grad()
def measure_pairs(arm, read, target):
    """Consume the native logits and return per-position CE and causal features."""
    scores, chosen = read['feature_current'], read['chosen']
    ranks = rank_order(scores, chosen)
    native_pair = pair_ids(chosen)
    native_ce = capture.nt.per_position_ce(read.pop('logits'), target)
    losses = arm._pair_losses(read['residual'], read['pair_contents'], target)
    return dict(native_ce=native_ce, loss_pairs=losses, feature_current=scores,
                feature_ffn=read['feature_ffn'], ranks=ranks.to(torch.uint8), native_pair=native_pair.to(torch.uint8))


def verify_native(result, archived):
    native = result['native_ce']
    selected = result['loss_pairs'].gather(-1, result['native_pair'].long().unsqueeze(-1)).squeeze(-1)
    errors = {}
    for name, actual, expected in (('native_vs_u7', native, archived), ('native_pair_vs_native', selected, native)):
        error = float((actual - expected).abs().max())
        assert error <= CE_ATOL, (name, error, CE_ATOL)
        errors[name] = error
    return errors


@torch.no_grad()
def check_suffix(arm, original, words):
    """Perturb input suffix and score only targets unchanged by the perturbation."""
    stop = (words.shape[1] - 1) // 2
    changed = words.clone()
    changed[:, stop:] = (changed[:, stop:] + 1) % arm.model.vocab
    other = read_prefix(arm, changed[:, :-1])
    for name in VOCAB_CHECK:
        capture.close_prefix(original[name], other[name], stop)
    torch.testing.assert_close(original['chosen'][:, :stop], other['chosen'][:, :stop], atol=0, rtol=0)
    pair_stop = stop - 1
    for read, tokens in ((original, words), (other, changed)):
        if read is original:
            expected = arm._pair_losses(read['residual'][:, :pair_stop], read['pair_contents'][:, :pair_stop],
                                        tokens[:, 1:stop])
        else:
            actual = arm._pair_losses(read['residual'][:, :pair_stop], read['pair_contents'][:, :pair_stop],
                                      tokens[:, 1:stop])
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def verified_pools(u, source, checked):
    extra = u.ROOT / capture.sae_collect.EXTRA_CORPUS
    binding = checked[str(extra)]
    manifest_path = extra / 'manifest.json'
    digest = u.sha(manifest_path)
    assert digest == binding['manifest_sha256']
    capture.sae_collect.verify_extra_manifest(u.read(manifest_path), digest)
    old = u.ROOT / capture.sae_collect.ORIGINAL_CORPUS
    assert binding['files']['groups.npy'] == checked[str(old)]['files']['groups.npy']
    names = ('train.npy', 'train_index.npy', 'groups.npy')
    train, index, groups = (np.load(extra / name, mmap_mode='r', allow_pickle=False)
                            for name in names if name in binding['files'])
    docs = source['docs']
    pools = {}
    for split, (lo, hi) in capture.SPLITS.items():
        rows, ids = train[lo:hi], index[lo:hi]
        span = source['spans'][split]
        assert rows.shape == (hi - lo, capture.nt.data.SPAN + 1) and rows.dtype == np.uint16
        assert u.digest(rows, ids) == source['split_hashes'][split], split
        assert ids.dtype == docs['index'].dtype
        np.testing.assert_array_equal(docs['line'][span], np.arange(lo, hi), err_msg=split)
        np.testing.assert_array_equal(docs['index'][span], ids, err_msg=split)
        masks = capture.nt.data.test_masks(rows, groups, batch=BATCH)
        assert masks.keys() == set(route.nr.BUCKETS)
        for name, mask in masks.items():
            np.testing.assert_array_equal(docs[name][span], mask, err_msg=f'{split}/{name}')
        pools[split] = (rows, ids)
    return pools, len(groups)


def snapshot_sources(u, out):
    modules = ('v12_capture', 'v12_route', 'ffn_credit', 'v06', 'v07', 'v08', 'v09', 'v10',
               'ffn_residual', 'v06_signals', 'v06_train', 'v06_utility', 'v06_report', 'nat_gain',
               'nat_train', 'nat_report', 'nat_data', 'probe_capture', 'sae_collect', 'sae_step',
               'pair_response', 'text_verify', 'topk_sae', 'per_layer', 'pyramid', 'phase_layout',
               'joint_query', 'engine', 'events', 'terms', 'telemetry', 'universal', 'util')
    paths = [Path(__file__).resolve(), *(Path(importlib.import_module(name).__file__).resolve() for name in modules)]
    code = {str(path): u.sha(path) for path in paths}
    dest = out / 'src'
    dest.mkdir()
    for path in paths:
        shutil.copyfile(path, dest / path.name)
    return code


def record_batches(arm, pools, archived, store, device, emit):
    specs = dict(loss_pairs=(np.float32, 'True next-token CE in pair order'),
                 feature_current=(np.float32, 'Raw last FFN router logits in expert ID order'),
                 feature_ffn=(np.float32, 'Final norm2 output passed to the last FFN router'),
                 ranks=(np.uint8, 'Expert IDs in native-selected then remaining order, by descending score within each group'),
                 native_pair=(np.uint8, 'Zero-based index in pairs'))
    timing = {name: dict(batches=0, gpu_seconds=0., wall_seconds=0.) for name in pools}
    maxima = dict(native_vs_u7=0., native_pair_vs_native=0.)
    torch.cuda.reset_peak_memory_stats(device)
    for split, part, rows in capture.batch_parts(pools):
        started = perf_counter()
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        words = capture.nt.ids(rows, device)
        read = read_prefix(arm, words[:, :-1])
        if part.start == 0:
            check_suffix(arm, read, words)
        result = measure_pairs(arm, read, words[:, 1:])
        del read
        end.record()
        end.synchronize()
        gpu_seconds = begin.elapsed_time(end) / 1000
        expected = torch.tensor(archived[part], device=device)
        errors = verify_native(result, expected)
        for name, error in errors.items():
            maxima[name] = max(maxima[name], error)
        for name, (dtype, meaning) in specs.items():
            tensor = result[name]
            if dtype == np.float32:
                assert tensor.dtype == torch.float32 and torch.isfinite(tensor).all(), name
            store.write(name, part, tensor, dtype, meaning=meaning)
        elapsed = perf_counter() - started
        stats = timing[split]
        stats['batches'] += 1
        stats['gpu_seconds'] += gpu_seconds
        stats['wall_seconds'] += elapsed
        emit('batch', split=split, start=part.start, stop=part.stop, gpu_seconds=gpu_seconds,
             wall_seconds=elapsed, max_ce_error=errors)
        del result, expected, words
    store.flush()
    return dict(splits=timing, batches=sum(entry['batches'] for entry in timing.values()), max_ce_error=maxima,
                gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))


def run(name, tag):
    import engine
    import probe_capture
    import universal as u

    started = perf_counter()
    assert name.isidentifier() and tag in CAPTURES and name != tag
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    out = u.ROOT / 'analysis' / name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    assets = (*capture.nt.ASSETS, capture.sae_collect.EXTRA_CORPUS)
    flags = [arg for asset in assets for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    code = snapshot_sources(u, out)

    checked = {}
    source = route.open_capture(u, tag, checked)
    provenance = source['provenance']
    parent = provenance['source']
    parent_path = Path(parent['path'])
    assert u.sha(parent_path) == parent['sha256']
    cfg = u.read(parent_path)['config']
    pools, vocab = verified_pools(u, source, checked)
    archived = source['arrays']['loss_native']
    schema = source['schema']
    capture_path = Path(provenance['path'])
    capture_manifest = u.read(capture_path)
    del source

    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg['seed'])
    random.seed(cfg['draw'])
    np.random.seed(cfg['draw'])
    base = probe_capture.load_model(provenance['model'])
    fingerprint = parent['fingerprint']
    assert engine.fingerprint(base) == fingerprint
    assert (base.dim, base.span, base.vocab) == (256, capture.nt.data.SPAN, vocab)
    arm = frozen_arm(base)
    del base
    store = capture.Storage(out, *archived.shape)
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        def emit(event, **row):
            line = json.dumps(dict(event=event, **row), allow_nan=False)
            progress.write(line + '\n')
            print(line, flush=True)

        emit('capture_verified', capture=tag, sha256=provenance['sha256'])
        timing = record_batches(arm, pools, archived, store, device, emit)
        assert engine.fingerprint(arm.model) == fingerprint
        assert all(p.grad is None for p in arm.parameters())
        assert u.sha(capture_path) == provenance['sha256']
        u.check_files(capture_path.parent, capture_manifest['files'])
        assert u.sha(capture_path) == provenance['sha256'] and u.sha(parent_path) == parent['sha256']
        route.nr.verify_upstream(u, checked, {})
        assert u.sha(receipt) == receipt_sha
        assert all(u.sha(Path(path)) == u.sha(out / 'src' / Path(path).name) == digest for path, digest in code.items())
        emit('capture_complete', batches=timing['batches'], positions=archived.size, updates=0,
             max_ce_error=timing['max_ce_error'])

    references = {name: dict(file=spec['file'], sha256=capture_manifest['files'][spec['file']])
                  for name, spec in (('documents', schema['documents']), ('loss_native', schema['arrays']['loss_native']))}
    u.save(out / 'schema.json', dict(arrays=store.schema, splits=schema['splits'], pairs=PAIRS,
                                     source_arrays=references, coordinate=schema['coordinate'],
                                     ranks_tie_break='Expert ID ascending within each group. Membership exactly follows native Top-2.',
                                     causality='First batch compares features, logits and pair contents through position 127, and pair CE through position 126.'))
    timing['wall_seconds'] = perf_counter() - started
    u.save(out / 'timing.json', timing)
    settings = dict(command=[sys.executable, *sys.argv], python=sys.version, capture=tag, batch=BATCH,
                    updates=0, dtype='float32', tf32=False, deterministic=True, torch=str(torch.__version__),
                    numpy=np.__version__, device=str(device), gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], ce_atol=CE_ATOL,
                    extra_vocab_heads_per_token=len(PAIRS), extra_vocab_mac_per_token=len(PAIRS) * arm.model.dim * vocab,
                    extra_vocab_mac=len(PAIRS) * arm.model.dim * vocab * archived.size,
                    array_payload_bytes={key: value.nbytes for key, value in store.arrays.items()},
                    reused_array_payload_bytes=dict(loss_native=archived.nbytes,
                                                    documents=sum(np.prod(spec['shape']).item() * np.dtype(spec['dtype']).itemsize
                                                                  for key, spec in schema['documents']['arrays'].items()
                                                                  if key not in ('line', 'index'))),
                    compute='Native Top-2 selects two expert outputs. This capture executes dense expert matmuls and six extra vocabulary projections per measured position. MAC counts exclude first-batch causality checks.')
    u.save(out / 'settings.json', settings)
    u.seal(out, dict(kind='v5_ffn_opportunity', source=provenance, model=provenance['model'], upstream=checked,
                     sources=code, access_sha256=receipt_sha, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('capture', choices=CAPTURES)
    args = parser.parse_args(argv)
    return run(args.out, args.capture)


if __name__ == '__main__':
    main()
