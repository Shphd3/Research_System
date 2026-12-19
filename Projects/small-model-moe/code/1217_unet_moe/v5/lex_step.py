"""Measure finite last-layer update transfer on frozen lexical pairs."""
import argparse
import importlib
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

import lex_pairs
import sae_collect as collect
import sae_step
from pair_response import PAIRS, responses


CONFIG_FIELDS = collect.CONFIG_FIELDS | {'pairs'}


def prefix_batch(rows, positions, device):
    """Preserve the visible prefix and keep the next-token label outside model input."""
    words = torch.as_tensor(rows.astype(np.int64), device=device)
    pos = torch.as_tensor(positions, dtype=torch.long, device=device)
    target = words[torch.arange(len(pos), device=device), pos + 1]
    hidden = torch.arange(words.shape[1], device=device)[None, :] > pos[:, None]
    return torch.where(hidden, words[:, :1], words), pos, target


def lexical_cache(stepper, words, pos, target):
    from dataclasses import replace

    return replace(stepper.cache(words, pos), target=target)


@torch.no_grad()
def capture_split(stepper, sae, random, train, selection, hook, *, fit):
    """Keep frozen row order and compare every cached read to a native forward."""
    chunks, caches = [], []
    max_logit_error = max_nll_error = max_score_error = 0.0
    for start in range(0, len(selection['line']), collect.BATCH):
        batch = slice(start, start + collect.BATCH)
        words, pos, target = prefix_batch(train[selection['line'][batch]], selection['pos'][batch], stepper.device)
        cache = lexical_cache(stepper, words, pos, target)
        caches.append(cache)
        read = stepper.read(cache)
        with sae_step._fp32(stepper.device):
            row = torch.arange(len(pos), device=stepper.device)
            native = stepper.model(words[:, :-1], trace=True)
            logits = native['logits'][row, pos]
            scores = native['scores'][row, pos, -1]
            nll = F.cross_entropy(logits, target, reduction='none')
            for name, value in (('logits', logits), ('scores', scores), ('nll', nll)):
                torch.testing.assert_close(read[name], value, atol=1e-4, rtol=3e-5)
            torch.testing.assert_close(collect.choose_pair(scores), read['pair'], atol=0, rtol=0)
            max_logit_error = max(max_logit_error, float((read['logits'] - logits).abs().max()))
            max_score_error = max(max_score_error, float((read['scores'] - scores).abs().max()))
            max_nll_error = max(max_nll_error, float((read['nll'] - nll).abs().max()))
            del native, logits, scores, nll

            h = getattr(cache, hook)
            idx, values = sae.encode(h)
            random_idx, random_values = random.encode(h)
            token = words[row, pos]
            token_repeated = ((words == token[:, None]) &
                              (torch.arange(words.shape[1], device=stepper.device) < pos[:, None])).any(1)
            result = {name: read[name] for name in ('X', 'scores', 'pair', 'nll', 'margin')}
            result.update(F=cache.F, G=cache.G, sae_idx=idx, sae_values=values, random_idx=random_idx,
                          random_values=random_values, token_repeated=token_repeated)
            if fit:
                pair_nll, pair = responses(stepper.model, read['h'], read['X'], read['scores'], target)
                torch.testing.assert_close(pair, read['pair'], atol=0, rtol=0)
                torch.testing.assert_close(pair_nll[row, pair], read['nll'], atol=3e-5, rtol=2e-6)
                result['pair_nll'] = pair_nll
            arrays = {name: collect._array(value) for name, value in result.items()}
            assert all(np.isfinite(value).all() for value in arrays.values())
            chunks.append(arrays)
    outputs = {name: np.concatenate([chunk[name] for chunk in chunks]) for name in chunks[0]}
    calibration = dict(samples=len(selection['line']), max_logit_error=max_logit_error,
                       max_nll_error=max_nll_error, max_score_error=max_score_error, pair_mismatch=0)
    return dict(selection, **outputs), collect.merge_cache(caches), calibration


def direction_rows(directions):
    return torch.stack([torch.cat([part.flatten() for part in direction.values]) for direction in directions])


def _unit_rows_fp64(rows):
    rows64 = rows.to(torch.float64)
    norms = torch.linalg.vector_norm(rows64, dim=1)
    divisor = torch.where(norms == 0, torch.ones_like(norms), norms)
    return rows64.div_(divisor[:, None]), norms


def direction_cosines(fit_rows, source_rows):
    """Recompute the diagnostic cosines from the exact stored FP32 components."""
    fit_cosine_fp32 = fit_rows @ fit_rows.T
    source_fit_cosine_fp32 = source_rows @ fit_rows.T
    fit_unit, fit_norm = _unit_rows_fp64(fit_rows)
    fit_cosine = fit_unit @ fit_unit.T
    source_unit, source_norm = _unit_rows_fp64(source_rows)
    return dict(fit_cosine=fit_cosine, source_fit_cosine=source_unit @ fit_unit.T,
                fit_cosine_fp32=fit_cosine_fp32, source_fit_cosine_fp32=source_fit_cosine_fp32,
                fit_direction_norm_fp64=fit_norm, source_direction_norm_fp64=source_norm)


def measure_group(stepper, fit, source, target, group, m, n, etas):
    """Reuse fold means for the finite sweeps and the source-to-fit direction matrix."""
    fit_directions = collect.feature_gradients(stepper, fit, group, m, n)
    fit_norm = torch.stack([direction.grad_norm for direction in fit_directions])
    fit_rows = direction_rows(fit_directions)
    del fit_directions
    source_directions = collect.feature_gradients(stepper, source, group, m, n)
    with sae_step._fp32(stepper.device):
        cosines = direction_cosines(fit_rows, direction_rows(source_directions))
    del fit_rows
    target_result = stepper.sweep(target, source_directions, etas, batch_size=collect.BATCH)
    source_self = []
    for i, direction in enumerate(source_directions):
        own = stepper.sweep(source[i * n:(i + 1) * n], (direction,), etas, batch_size=collect.BATCH)
        torch.testing.assert_close(own['applied_norm'][0], target_result['applied_norm'][i], atol=0, rtol=0)
        source_self.append(own['improvement'][0])
    parameters = tuple(stepper._parameters(group).values())
    tensors = dict(target_result, fit_grad_norm=fit_norm,
                   source_grad_norm=torch.stack([direction.grad_norm for direction in source_directions]),
                   source_self_improvement=torch.stack(source_self), parameter_norm=sae_step._norm(parameters))
    arrays = {name: collect._array(value) for name, value in tensors.items()}
    assert all(np.isfinite(value).all() for value in arrays.values())
    arrays.update({name: collect._array(value) for name, value in cosines.items()})
    return dict(arrays, parameter_count=sum(p.numel() for p in parameters),
                parameter_names=np.asarray(stepper.groups[group]), etas=np.asarray(etas))


def run(tag, config_path):
    import universal as u
    import engine
    import probe_capture
    from topk_sae import TopKSAE

    started = time.monotonic()
    cfg = u.read(config_path)
    assert cfg.keys() == CONFIG_FIELDS
    for name in (tag, cfg['pairs']):
        assert Path(name).name == name and name not in ('', '.', '..')
    assert cfg['hook'] in ('F', 'G') and cfg['groups']
    assert len(set(cfg['groups'])) == len(cfg['groups']) and set(cfg['groups']) <= sae_step.GROUPS.keys()
    assert cfg['etas'] and all(np.isfinite(eta) and eta >= 0 for eta in cfg['etas'])
    assert u.os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    u.save(out / 'config.json', cfg)
    src = out / 'src'
    src.mkdir()
    pairs_root = u.ROOT / 'analysis' / cfg['pairs']
    pairs_path = pairs_root / 'manifest.json'
    pairs_sha = u.sha(pairs_path)
    pair_manifest = u.read(pairs_path)
    selection_kind = pair_manifest['kind']
    if selection_kind == 'v5_lexical_triples':
        import lex_triples as selector

        states = selector.KINDS
        row_order = 'block, kind (A=0, B=1, C=2), sample. Frozen fit/source/target indices are preserved.'
        result_kind = 'v5_lexical_triple_step_transfer'
    else:
        assert selection_kind == 'v5_lexical_pairs'
        selector = lex_pairs
        states = 2
        row_order = '2*block+repeated, then sample. Frozen fit/source/target indices are preserved.'
        result_kind = 'v5_lexical_step_transfer'
    modules = ('universal', 'util', 'engine', 'per_layer', 'pyramid', 'probe_capture', 'pair_response',
               'topk_sae', 'sae_step', 'sae_collect', 'lex_pairs', 'joint_query', 'phase_layout')
    if selector is not lex_pairs:
        modules += (selector.__name__,)
    paths = [Path(__file__).resolve(), *(Path(importlib.import_module(name).__file__).resolve() for name in modules)]
    sources = {str(path): u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)
        assert u.sha(src / path.name) == sources[str(path)]
    dclm, sae_dir, model_spec, inputs = collect.assets(u, cfg, out)
    assert (cfg['m'], cfg['n']) == (states * pair_manifest['config']['blocks'], pair_manifest['config']['n'])
    assert pair_manifest['input']['manifest_sha256'] == inputs[str(dclm)]['manifest_sha256']
    selection = selector.verify(pairs_root, dclm)
    assert u.sha(pairs_path) == pairs_sha
    pairs_identity = dict(root=str(pairs_root), manifest_sha256=pairs_sha)
    if selector is not lex_pairs:
        pairs_identity.update(kind=selection_kind, selector=selector.__name__, row_order=row_order)
    u.save(out / 'pairs.json', pairs_identity)
    train = np.load(dclm / 'train.npy', mmap_mode='r', allow_pickle=False)
    index = np.load(dclm / 'train_index.npy', mmap_mode='r', allow_pickle=False)
    for split in selection.values():
        np.testing.assert_array_equal(split['index'], index[split['line']])

    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg['seed'])
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
    u.save(out / 'environment.json', dict(argv=sys.argv, python=sys.version, torch=str(torch.__version__),
           cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), numpy=np.__version__,
           cublas_workspace=u.os.environ['CUBLAS_WORKSPACE_CONFIG'], sources=sources))
    model = probe_capture.load_model(model_spec)
    fingerprint = engine.fingerprint(model)
    u.save(out / 'model.json', dict(source=model_spec, fingerprint=fingerprint))
    stepper = sae_step.Stepper(model)
    saved = torch.load(sae_dir / 'final.pt', map_location='cpu', weights_only=False)
    assert saved['config'] == u.read(sae_dir / 'config.json')
    assert u.read(sae_dir / 'metrics.json')['checkpoint'] == u.sha(sae_dir / 'final.pt')
    provenance = saved['config']['provenance']
    assert provenance['source'] == model_spec and provenance['hook'] == cfg['hook']
    assert saved['config']['seed'] == cfg['seed']
    sae = TopKSAE(256, collect.WIDTH, 16)
    sae.load_state_dict(saved['model'], strict=True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg['seed'])
        random = TopKSAE(256, collect.WIDTH, 16, sae.b_dec)
    sae = sae.to(stepper.device).eval().requires_grad_(False)
    random = random.to(stepper.device).eval().requires_grad_(False)
    del saved

    timings, calibrations, caches = {}, {}, {}

    def progress(name, begin):
        torch.cuda.synchronize()
        timings[name] = dict(seconds=time.monotonic() - begin, allocated_bytes=torch.cuda.memory_allocated(),
                             peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                             peak_reserved_bytes=torch.cuda.max_memory_reserved())
        u.save(out / 'progress.json', timings)
        print(name, timings[name]['seconds'], flush=True)

    for name in lex_pairs.SPLITS:
        begin = time.monotonic()
        arrays, caches[name], calibrations[name] = capture_split(
            stepper, sae, random, train, selection[name], cfg['hook'], fit=name == 'fit')
        np.savez(out / (name + '.npz'), **arrays)
        progress(name, begin)
    begin = time.monotonic()
    fit = selection['fit']
    assert len(fit['line']) >= 8, 'native gradient calibration needs at least eight fit positions'
    rng = np.random.default_rng(cfg['draw'])
    take = np.sort(rng.choice(len(fit['line']), min(12, len(fit['line'])), replace=False))
    words, _, _ = prefix_batch(train[fit['line'][take]], fit['pos'][take], stepper.device)
    take_device = torch.as_tensor(take, device=stepper.device)
    report = collect.calibrate(stepper, caches['fit'][take_device], words, cfg['groups'])
    u.save(out / 'calibration.json', dict(forward=calibrations, fit_gradient=dict(report, fit_indices=take.tolist())))
    assert report['passed'], report
    progress('calibration', begin)

    for group in cfg['groups']:
        begin = time.monotonic()
        result = measure_group(stepper, caches['fit'], caches['source'], caches['target'],
                               group, cfg['m'], cfg['n'], cfg['etas'])
        np.savez(out / (group + '.npz'), **result)
        for name in ('fit_cosine', 'source_fit_cosine', 'fit_cosine_fp32', 'source_fit_cosine_fp32',
                     'fit_direction_norm_fp64', 'source_direction_norm_fp64'):
            assert np.isfinite(result[name]).all(), (group, name)
        progress(group, begin)
    del caches
    assert engine.fingerprint(model) == fingerprint
    assert u.sha(pairs_path) == pairs_sha
    u.check_files(pairs_root, pair_manifest['files'])
    for location, identity in inputs.items():
        directory = Path(location)
        assert u.sha(directory / 'manifest.json') == identity['manifest_sha256']
        u.check_files(directory, identity['files'])
    for path in paths:
        assert u.sha(path) == u.sha(src / path.name) == sources[str(path)]
    u.save(out / 'finish.json', dict(seconds=time.monotonic() - started, stages=timings,
           peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
           fingerprint=fingerprint))
    u.save(out / 'schema.json', dict(
        row_order=row_order,
        inputs='Only true tokens through pos enter the model input. Later slots repeat the document first token.',
        target='True token at pos+1, used outside model forward for loss and offline matching.',
        token_repeated='Current token appears strictly before pos.',
        model_features='F and G use last-layer norm1 on early-layer outputs. X is the final norm2 output.',
        pair_nll='Fit only, [m*n,6], pair_response.PAIRS order.', expert_pairs=PAIRS,
        group_arrays='improvement, pair, switched, margin [source group,eta,target row]. Positive improvement is loss decrease.',
        displacement='applied_norm [source group,eta] measures the actual FP32 parameter displacement.',
        fit_cosine='FP64 cosine after re-normalizing stored FP32 directions, [fit group,fit group]. Zero rows remain zero.',
        source_fit_cosine='FP64 cosine with the same normalization, [source group,fit group], with no target gradients.',
        cosine_fp32='fit_cosine_fp32 and source_fit_cosine_fp32 retain the original FP32 dot products.',
        direction_norm_fp64='fit_direction_norm_fp64 and source_direction_norm_fp64 measure the stored FP32 direction rows before FP64 re-normalization. The CE gradient norms and sweep directions are measured as before.',
        source_self_improvement='[source group,eta,own source sample].'))
    u.seal(out, dict(kind=result_kind, config=cfg, inputs=inputs, pairs=pairs_identity,
                     fingerprint=fingerprint, sources=sources))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    cli.add_argument('config', type=Path)
    args = cli.parse_args()
    run(args.tag, args.config)
