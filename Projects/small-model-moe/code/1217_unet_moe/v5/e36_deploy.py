"""Measure cached deployment of sealed E33–36 sparse mix checkpoints."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import torch
from torch.nn import functional as F

import e1_model as model
import e32_deploy as deploy
import e32_sparse as sparse


report, trainer, nr = deploy.report, deploy.trainer, deploy.nr
GATES = model.SELECTED_ONLY_FFN_GATES


def audit_routes(active, tokens):
    """Audit one sparse forward against expert matmuls and same-input native routing."""
    banks = {bank[expert].data_ptr(): (index, expert, projection)
             for index, layer in enumerate(active.base.layers)
             for projection, bank in enumerate((layer.expert_w1, layer.expert_w2))
             for expert in range(layer.experts)}
    ffn, matmul = sparse.sparse_ffn, torch.Tensor.__matmul__
    native_pairs, calls = [], []

    def record_ffn(layer, x, gate, rule, **kwargs):
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        with model._disable_autocast(x.device):
            native = F.linear(x.to(dtype), layer.router.weight.to(dtype))
            native_top, _ = model.primary_expert(native)
        native_pairs.append(native_top)
        return ffn(layer, x, gate, rule, **kwargs)

    def record_matmul(left, right):
        calls.append((*banks[right.data_ptr()], left.shape[0]))
        return matmul(left, right)

    with (patch.object(sparse, 'sparse_ffn', record_ffn),
          patch.object(torch.Tensor, '__matmul__', record_matmul)):
        out = sparse.forward(active, tokens, trace=True)

    routes = out['routes']
    assert len(native_pairs) == active.base.depth
    assert routes[..., 0].ne(routes[..., 1]).all()
    positions = tokens.numel()
    counts = F.one_hot(routes, num_classes=active.base.experts).sum(dim=(1, 2, 3))
    torch.testing.assert_close(out['dispatch_counts'], counts.unsqueeze(1))
    assert counts.sum(-1).eq(2 * positions).all()
    counts = counts.tolist()
    assert calls == [(layer, expert, projection, rows)
                     for layer, per_expert in enumerate(counts)
                     for expert, rows in enumerate(per_expert) if rows
                     for projection in (0, 1)]
    changed = pair_mismatch(routes, torch.stack(native_pairs)).sum((1, 2)).tolist()
    return [dict(layer=layer, changed=count, positions=positions, rate=count / positions,
                 **{f'expert_{expert}_count': rows for expert, rows in enumerate(per_expert)})
            for layer, (count, per_expert) in enumerate(zip(changed, counts, strict=True))]


def pair_mismatch(actual, expected):
    return actual.sort(dim=-1).values.ne(expected.sort(dim=-1).values).any(dim=-1)


def cache_comparison(cached, full, phase, start, stop):
    actual, expected = (out['logits'][:, start:stop] for out in (cached, full))
    maximum, mean = deploy.absolute_error(actual, expected)
    same = actual.argmax(-1).eq(expected.argmax(-1))
    matches = int(same.sum())
    routes, reference = (out['routes'][:, :, start:stop] for out in (cached, full))
    different = routes.ne(reference)
    return dict(comparison=phase, start=start, positions=stop - start, targets=same.numel(),
                logits_max_abs=maximum, logits_mean_abs=mean,
                argmax_matches=matches, argmax_agreement=matches / same.numel(),
                argmax_matches_by_position=same.sum(0).tolist(),
                primary_mismatches_by_layer=different[..., 0].sum((1, 2)).tolist(),
                partner_mismatches_by_layer=different[..., 1].sum((1, 2)).tolist(),
                pair_mismatches_by_layer=pair_mismatch(routes, reference).sum((1, 2)).tolist())


@torch.inference_mode()
def compare(active, tokens, prefix, steps, *, bf16):
    stop = prefix + steps
    with torch.autocast(tokens.device.type, dtype=torch.bfloat16, enabled=bf16):
        routing = audit_routes(active, tokens) if bf16 else []
        full = sparse.forward(active, tokens[:, :stop], trace=True)
        current = sparse.forward(active, tokens[:, :prefix], cache=(), trace=True)
        parts = [dict(logits=current['logits'], routes=current['routes'])]
        for position in range(prefix, stop):
            current = sparse.forward(active, tokens[:, position:position + 1], cache=current['cache'], trace=True)
            parts.append(dict(logits=current['logits'], routes=current['routes']))
        cached = {key: torch.cat([part[key] for part in parts], dim=axis)
                  for key, axis in (('logits', 1), ('routes', 2))}
        rows = [cache_comparison(cached, full, phase, start, end)
                for phase, start, end in (('prefill_vs_full', 0, prefix), ('decode_vs_full', prefix, stop))]
    return dict(comparisons=rows, routing=routing)


def load_mix(u, engine, arm):
    cfg, refs = arm['cfg'], arm['refs']
    initial = {}
    base, optimizer, fingerprint = trainer.load_base(
        u, engine, cfg, initial, refs['inputs'][report.sae.ORIGINAL_CORPUS]['manifest_sha256'])
    parent = trainer.parent_asset(cfg)
    assert fingerprint == refs['base_fingerprint'] and initial[parent] == refs['inputs'][parent]
    del optimizer
    active = trainer.build_model(base, cfg).eval()
    path = arm['root'] / 'mix.pt'
    digest = arm['finish']['checkpoints']['mix.pt']
    assert u.sha(path) == digest
    saved = torch.load(path, map_location='cpu', weights_only=False)
    progress = saved['progress']
    assert saved['config'] == cfg and saved['references'] == refs
    assert saved['step'] == saved['data_cursor'] == progress['step'] == cfg['mix']
    assert saved['tokens'] == progress['answers'] and progress['base_steps'] == trainer.PARENT_STEPS + cfg['mix']
    active.load_state_dict(saved['model'], strict=True)
    assert u.sha(path) == digest
    times = ('update_cuda_seconds', 'update_wall_seconds')
    clocks = {stage: {key: row[key] for key in times}
              for stage, row in (('mix', progress), ('final', arm['finish']['progress']))}
    return active, dict(start_fingerprint=fingerprint, mix_sha256=digest, archived_training_seconds=clocks)


def run(tag, tags):
    import engine
    import universal as u

    assert tag.isidentifier() and tags and len(tags) == len(set(tags))
    assert all(name.isidentifier() and name != tag for name in tags)
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    corpus = report.requested_corpus(u, tags)
    receipt = out / 'access.json'
    assets = dict.fromkeys((corpus, report.sae.ORIGINAL_CORPUS, *report.requested_parents(u, tags),
                            *(f'analysis/{name}' for name in tags)))
    flags = [arg for asset in assets for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    access = u.sha(receipt)
    code = trainer.snapshot_sources(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e36_deploy.py'), Path(deploy.__file__).resolve(),
                 script.with_name('test_e32_deploy.py'), Path(report.__file__).resolve()):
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
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], warmups=deploy.WARMUP,
                    repeats=deploy.REPEATS, prefill=deploy.PREFIX, decode_steps=deploy.DECODE, training_updates=0,
                    routing='One BF16 full-length forward. Per layer, compare unordered Top-2 IDs against native '
                            'routing on the same FFN input. The denominator includes every input position.',
                    correctness='Compare cached and full sparse forwards at the same precision. Record logit '
                                'errors, next-token argmax agreement and selected expert mismatches.',
                    timing='BF16 synchronized wall time. Decode reuses one prefix cache. Peak allocation includes '
                           'the live model and cache.')
    upstream, sources, results = {}, {}, {}
    comparisons, routing, timings, samples = [], [], [], []
    for name in tags:
        arm = report.open_arm(u, name)
        cfg = arm['cfg']
        assert trainer.corpus_path(cfg) == corpus and cfg['ffn_execution'] == 'selected'
        assert cfg['mode'] == 'standard' or (cfg['mode'] == 'continuous' and cfg['reuse_gate'] in GATES)
        report.verify_inputs(u, arm, upstream)
        x, batch = deploy.held_batch(u, arm)
        if sources:
            assert settings['held_batch'] == batch, 'deployment arms must use the same held batch'
        settings['held_batch'] = batch
        tokens = trainer.ids(x, device)
        active, binding = load_mix(u, engine, arm)
        fingerprint = engine.fingerprint(active)
        results[name] = {}
        for precision, bf16 in (('fp32', False), ('bf16', True)):
            measured = compare(active, tokens, deploy.PREFIX, deploy.DECODE, bf16=bf16)
            results[name][precision] = measured
            comparisons.extend(dict(run=name, precision=precision, **row) for row in measured['comparisons'])
            routing.extend(dict(run=name, precision=precision, **row) for row in measured['routing'])
        for timing in deploy.benchmark(active, tokens):
            milliseconds = timing.pop('samples_ms')
            timings.append(dict(run=name, precision='bf16', **timing))
            samples.extend(dict(run=name, batch=timing['batch'], phase=timing['phase'], repeat=i, milliseconds=value)
                           for i, value in enumerate(milliseconds, 1))
        assert engine.fingerprint(active) == fingerprint
        del active
        path = arm['root'] / 'manifest.json'
        assert u.sha(path) == arm['manifest_sha256']
        u.check_files(arm['root'], {'mix.pt': binding['mix_sha256'], 'stream.json': arm['refs']['stream_sha256']})
        sources[name] = dict(path=str(path), sha256=arm['manifest_sha256'], config=cfg,
                             references=arm['refs'], stream=arm['stream'], mix_fingerprint=fingerprint, **binding)
    for filename, rows in (('comparisons', comparisons), ('routing', routing),
                           ('timings', timings), ('timing_samples', samples)):
        nr.write_csv(out / f'{filename}.csv', rows)
    u.save(out / 'summary.json', dict(settings=settings, sources=sources, results=results, timings=timings))
    nr.verify_upstream(u, upstream, {})
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    assert u.sha(receipt) == access
    u.seal(out, dict(kind='v5_e36_deploy', settings=settings, sources=sources, upstream=upstream,
                     code=code, access_sha256=access))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    parser.add_argument('arms', nargs='+')
    args = parser.parse_args(argv)
    return run(args.out, args.arms)


if __name__ == '__main__':
    main()
