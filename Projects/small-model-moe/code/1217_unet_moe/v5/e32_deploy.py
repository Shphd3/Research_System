"""Measure E32 inference from sealed E1 mix checkpoints on one GPU."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import e1_model
import e1_report as report
import e32_sparse


trainer, nr = report.trainer, report.nr
BATCH, LENGTH, PREFIX, DECODE = 16, 256, 128, 32
WARMUP, REPEATS = 5, 20


class NativeTopK(TorchDispatchMode):
    """Capture the native standard model's actual Top-2 calls."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func == torch.ops.aten.topk.default:
            self.calls.append((args[0], result[1]))
        return result


def dense_trace(model, tokens):
    selections = []
    if model.mode == 'standard':
        capture = NativeTopK()
        with capture:
            out = model(tokens)
        for scores, top in capture.calls:
            best = scores.gather(-1, top).argmax(-1, keepdim=True)
            selections.append((scores, top, top.gather(-1, best)))
    else:
        original = e1_model.route_from_primary

        def record(native, native_top, primary, x, value, gate, rule):
            scores, top = original(native, native_top, primary, x, value, gate, rule)
            selections.append((scores, top, primary))
            return scores, top

        with patch.object(e1_model, 'route_from_primary', record):
            out = model(tokens)
    assert len(selections) == model.base.depth
    routes, weights = [], []
    for scores, top, primary in selections:
        ordered = torch.cat((primary, e32_sparse.partner_of(top, primary)), dim=-1)
        routes.append(ordered)
        weights.append(scores.gather(-1, ordered).softmax(-1))
    return dict(logits=out['logits'], routes=torch.stack(routes), weights=torch.stack(weights))


def sparse_trace(model, tokens, *, cache=None):
    """Verify assignment counts against both routes and executed expert matmuls."""
    banks = {bank[expert].data_ptr(): (layer_index, expert, projection)
             for layer_index, layer in enumerate(model.base.layers)
             for projection, bank in enumerate((layer.expert_w1, layer.expert_w2))
             for expert in range(layer.experts)}
    matmul, route = torch.Tensor.__matmul__, e32_sparse.route_from_primary
    calls, native_partners = [], []

    def record_matmul(left, right):
        calls.append((*banks[right.data_ptr()], left.shape[0]))
        return matmul(left, right)

    def record_route(native, native_top, primary, x, value, gate, rule):
        native_partners.append(e32_sparse.partner_of(native_top, primary).squeeze(-1))
        return route(native, native_top, primary, x, value, gate, rule)

    with (patch.object(torch.Tensor, '__matmul__', record_matmul),
          patch.object(e32_sparse, 'route_from_primary', record_route)):
        out = e32_sparse.forward(model, tokens, cache=cache, trace=True)
    routes = out['routes']
    assert routes[..., 0].ne(routes[..., 1]).all()
    selected = torch.nn.functional.one_hot(routes, num_classes=model.base.experts)
    counts = selected.sum(dim=(1, 2))
    counts = counts.sum(dim=1, keepdim=True) if model.mode == 'standard' else counts
    torch.testing.assert_close(out['dispatch_counts'], counts, atol=0, rtol=0)
    assert counts.sum((1, 2)).eq(2 * tokens.numel()).all()
    expected = [(layer, expert, projection, rows)
                for layer, waves in enumerate(counts.tolist())
                for wave in waves
                for expert, rows in enumerate(wave) if rows
                for projection in (0, 1)]
    assert calls == expected
    if model.mode == 'standard':
        assert not native_partners
        changed = [0] * model.base.depth
    else:
        assert len(native_partners) == model.base.depth
        changed = routes[..., 1].ne(torch.stack(native_partners)).sum((1, 2)).tolist()
    out['partner_changes'] = changed
    return out


def absolute_error(actual, expected):
    delta = (actual.float() - expected.float()).abs()
    return float(delta.max()), float(delta.mean())


def comparison(actual, expected, name, start):
    logit_max, logit_mean = absolute_error(actual['logits'], expected['logits'])
    weight_max, weight_mean = absolute_error(actual['weights'], expected['weights'])
    same = actual['logits'].argmax(-1).eq(expected['logits'].argmax(-1))
    different = actual['routes'].ne(expected['routes'])
    matches = int(same.sum())
    return dict(comparison=name, start=start, positions=same.shape[1], targets=same.numel(),
                logits_max_abs=logit_max, logits_mean_abs=logit_mean,
                argmax_matches=matches, argmax_agreement=matches / same.numel(),
                argmax_matches_by_position=same.sum(0).tolist(),
                weights_max_abs=weight_max, weights_mean_abs=weight_mean,
                primary_mismatches_by_layer=different[..., 0].sum((1, 2)).tolist(),
                partner_mismatches_by_layer=different[..., 1].sum((1, 2)).tolist(),
                pair_mismatches_by_layer=different.any(-1).sum((1, 2)).tolist())


def select_positions(out, start, stop):
    return dict(logits=out['logits'][:, start:stop], routes=out['routes'][:, :, start:stop],
                weights=out['weights'][:, :, start:stop])


def cached_trace(model, tokens, prefix, steps):
    current = sparse_trace(model, tokens[:, :prefix], cache=())
    parts = [current]
    for position in range(prefix, prefix + steps):
        current = sparse_trace(model, tokens[:, position:position + 1], cache=current['cache'])
        parts.append(current)
    return {key: torch.cat([part[key] for part in parts], dim=axis)
            for key, axis in (('logits', 1), ('routes', 2), ('weights', 2))}


@torch.inference_mode()
def compare(model, tokens, prefix, steps, *, bf16):
    stop = prefix + steps
    with torch.autocast(tokens.device.type, dtype=torch.bfloat16, enabled=bf16):
        dense = dense_trace(model, tokens)
        sparse = sparse_trace(model, tokens)
        rows = [comparison(sparse, dense, 'sparse_vs_dense', 0)]
        dispatch = sparse['dispatch_counts'].tolist()
        partners = [dict(layer=layer, switched=count, positions=tokens.numel(), rate=count / tokens.numel())
                    for layer, count in enumerate(sparse['partner_changes'])]
        del dense, sparse
        full = sparse_trace(model, tokens[:, :stop])
        cached = cached_trace(model, tokens, prefix, steps)
        for name, start, end in (('prefill_vs_full', 0, prefix), ('decode_vs_full', prefix, stop)):
            rows.append(comparison(select_positions(cached, start, end),
                                   select_positions(full, start, end), name, start))
    return dict(comparisons=rows, partner_changes=partners, full_dispatch_counts=dispatch)


def timing_stats(milliseconds):
    p50, p90 = np.percentile(milliseconds, (50, 90)).tolist()
    return dict(p50_ms=p50, p90_ms=p90)


def time_cuda(call, device):
    for _ in range(WARMUP):
        call()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    samples = []
    for _ in range(REPEATS):
        start = perf_counter()
        call()
        torch.cuda.synchronize(device)
        samples.append(1000 * (perf_counter() - start))
    return dict(**timing_stats(samples), samples_ms=samples, baseline_allocated_bytes=baseline,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device))


@torch.inference_mode()
def benchmark(model, tokens):
    def forward(x, cache):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return e32_sparse.forward(model, x, cache=cache)

    for batch in (BATCH, 1):
        prefix = tokens[:batch, :PREFIX]
        next_token = tokens[:batch, PREFIX:PREFIX + 1]
        yield dict(batch=batch, phase='prefill', input_positions=PREFIX, past_positions=0,
                   **time_cuda(lambda: forward(prefix, ()), tokens.device))
        cache = forward(prefix, ())['cache']
        yield dict(batch=batch, phase='decode', input_positions=1, past_positions=PREFIX,
                   **time_cuda(lambda: forward(next_token, cache), tokens.device))
        del cache


def load_mix(u, engine, arm):
    cfg, refs = arm['cfg'], arm['refs']
    initial = {}
    base, optimizer, fingerprint = trainer.load_base(
        u, engine, cfg, initial, refs['inputs'][report.sae.ORIGINAL_CORPUS]['manifest_sha256'])
    assert fingerprint == refs['base_fingerprint'] and initial[trainer.N8E] == refs['inputs'][trainer.N8E]
    del optimizer
    dense_cfg = {key: value for key, value in cfg.items() if key != 'ffn_execution'}
    model = trainer.build_model(base, dense_cfg).eval()
    path = arm['root'] / 'mix.pt'
    digest = arm['finish']['checkpoints']['mix.pt']
    assert u.sha(path) == digest
    saved = torch.load(path, map_location='cpu', weights_only=False)
    progress = saved['progress']
    assert saved['config'] == cfg and saved['references'] == refs
    assert saved['step'] == saved['data_cursor'] == progress['step'] == cfg['mix']
    assert saved['tokens'] == progress['answers'] and progress['base_steps'] == trainer.PARENT_STEPS + cfg['mix']
    model.load_state_dict(saved['model'], strict=True)
    assert u.sha(path) == digest
    times = ('update_cuda_seconds', 'update_wall_seconds')
    clocks = {stage: {key: row[key] for key in times}
              for stage, row in (('mix', progress), ('final', arm['finish']['progress']))}
    return model, dict(start_fingerprint=fingerprint, mix_sha256=digest, archived_training_seconds=clocks)


def held_batch(u, arm):
    words, index, _ = report.load_corpus(u, arm)
    test = arm['stream']['test']
    start, stop = test['span']
    assert u.digest(words[start:stop], index[start:stop]) == test['sha256']
    rows, documents = words[start:start + BATCH], index[start:start + BATCH]
    assert len(rows) == BATCH and start + BATCH <= stop and rows.shape[1] == LENGTH + 1
    x = rows[:, :-1]
    document_ids = [dict(shard=int(row['shard']), line=int(row['line']),
                         text=row['text'].tobytes().hex(), tokens=row['tokens'].tobytes().hex())
                    for row in documents]
    return x, dict(lines=list(range(start, start + BATCH)), documents=document_ids,
                   input_sha256=u.digest(x, documents), shape=list(x.shape))


def run(tag, tags):
    import engine
    import universal as u

    assert tag.isidentifier() and tags and len(tags) == len(set(tags))
    assert all(name.isidentifier() and name != tag for name in tags)
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    corpus = report.requested_corpus(u, tags)
    receipt = out / 'access.json'
    assets = (corpus, report.sae.ORIGINAL_CORPUS, trainer.N8E, *(f'analysis/{name}' for name in tags))
    flags = [arg for asset in assets for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    access = u.sha(receipt)
    code = trainer.snapshot_sources(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e32_deploy.py'), Path(report.__file__).resolve()):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    settings = dict(command=[sys.executable, *sys.argv], torch=str(torch.__version__), cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(device), device=str(device), tf32=False, deterministic=True,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], warmups=WARMUP, repeats=REPEATS,
                    prefill=PREFIX, decode_steps=DECODE, training_updates=0,
                    correctness='Argmax agreement uses one causal next-token prediction per input position.',
                    partner_rate='Per layer, compare the selected partner with the native partner on the same sparse activation.',
                    timing='BF16 synchronized wall time. Decode reuses the same prefix cache. Peak allocation includes the live model and cache.')
    upstream, sources, results = {}, {}, {}
    comparisons, partners, timings, samples = [], [], [], []
    for name in tags:
        arm = report.open_arm(u, name)
        cfg = arm['cfg']
        assert trainer.corpus_path(cfg) == corpus
        assert cfg['mode'] == 'standard' or cfg['reuse_gate'] in e1_model.PRIMARY_EXPERT_GATES
        report.verify_inputs(u, arm, upstream)
        x, batch = held_batch(u, arm)
        if sources:
            assert settings['held_batch'] == batch, 'deployment arms must use the same held batch'
        settings['held_batch'] = batch
        tokens = trainer.ids(x, device)
        model, binding = load_mix(u, engine, arm)
        fingerprint = engine.fingerprint(model)
        results[name] = {}
        for precision, bf16 in (('fp32', False), ('bf16', True)):
            measured = compare(model, tokens, PREFIX, DECODE, bf16=bf16)
            results[name][precision] = measured
            comparisons.extend(dict(run=name, precision=precision, **row) for row in measured['comparisons'])
            partners.extend(dict(run=name, precision=precision, **row) for row in measured['partner_changes'])
        for timing in benchmark(model, tokens):
            milliseconds = timing.pop('samples_ms')
            row = dict(run=name, precision='bf16', **timing)
            timings.append(row)
            samples.extend(dict(run=name, batch=row['batch'], phase=row['phase'], repeat=i, milliseconds=value)
                           for i, value in enumerate(milliseconds, 1))
        assert engine.fingerprint(model) == fingerprint
        del model
        path = arm['root'] / 'manifest.json'
        assert u.sha(path) == arm['manifest_sha256']
        u.check_files(arm['root'], {'mix.pt': binding['mix_sha256'], 'stream.json': arm['refs']['stream_sha256']})
        sources[name] = dict(path=str(path), sha256=arm['manifest_sha256'], config=cfg,
                             references=arm['refs'], stream=arm['stream'], mix_fingerprint=fingerprint, **binding)
    for filename, rows in (('comparisons', comparisons), ('partners', partners),
                           ('timings', timings), ('timing_samples', samples)):
        nr.write_csv(out / f'{filename}.csv', rows)
    u.save(out / 'summary.json', dict(settings=settings, sources=sources, results=results, timings=timings))
    nr.verify_upstream(u, upstream, {})
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    assert u.sha(receipt) == access
    u.seal(out, dict(kind='v5_e32_deploy', settings=settings, sources=sources, upstream=upstream,
                     code=code, access_sha256=access))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('runs', nargs='+')
    args = parser.parse_args(argv)
    return run(args.out, args.runs)


if __name__ == '__main__':
    main()
