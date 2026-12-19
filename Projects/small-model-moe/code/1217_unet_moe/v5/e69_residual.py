"""Compare residual feature routes, expert-pair utility and frozen readout updates."""
import argparse
from itertools import combinations
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch.nn import functional as F

import e69_cluster as c


report, trainer, nr = c.report, c.trainer, c.nr
PAIRS = tuple(combinations(range(4), 2))
REPRESENTATIONS = ('full', 'freq', 'svd', 'token', 'pred', 'onlytoken')
PSEUDOCOUNT, RIDGE, COMMON_RANK = 8, 1e-3, 8


def normalized(values):
    values = values.astype(np.float64)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    return np.divide(values, norms, out=np.zeros_like(values), where=norms != 0.)


def id_sums(values, ids, size):
    sums = np.zeros((size, values.shape[1]), dtype=values.dtype)
    np.add.at(sums, ids, values)
    return sums, np.bincount(ids, minlength=size)


def fit_common(blocks, vocab_groups):
    """Fit every nuisance prediction using only the two fit segments."""
    h, x = (normalized(np.concatenate([block[key] for block in blocks])) for key in ('h', 'x'))
    ids = np.concatenate([block['site'][:, c.INPUT] for block in blocks])
    h_mean, x_mean = h.mean(axis=0), x.mean(axis=0)
    centered, design = h - h_mean, x - x_mean
    freq_sum, freq_count = id_sums(h, vocab_groups[ids], int(vocab_groups.max()) + 1)
    freq_mean = np.broadcast_to(h_mean, freq_sum.shape).copy()
    np.divide(freq_sum, freq_count[:, None], out=freq_mean, where=freq_count[:, None] != 0)
    token_sum, token_count = id_sums(h, ids, len(vocab_groups))
    token_mean = (token_sum + PSEUDOCOUNT * freq_mean[vocab_groups]) / (token_count[:, None] + PSEUDOCOUNT)
    scatter = centered.T @ centered / len(h)
    eigenvalues, axes = np.linalg.eigh(scatter)
    common_axes = axes[:, -COMMON_RANK:][:, ::-1]
    # These eigenvectors are the right singular vectors of centered h.
    gram = design.T @ design / len(x)
    coefficient = np.linalg.solve(gram + RIDGE * np.eye(gram.shape[0]), design.T @ centered / len(x))
    return dict(h_mean=h_mean, x_mean=x_mean, freq_mean=freq_mean, freq_count=freq_count,
                token_mean=token_mean, token_count=token_count, common_axes=common_axes,
                common_eigenvalues=eigenvalues[-COMMON_RANK:][::-1], coefficient=coefficient)


def residual_features(block, fit, vocab_groups):
    h = normalized(block['h'])
    ids = block['site'][:, c.INPUT]
    centered = h - fit['h_mean']
    axes = fit['common_axes']
    token = fit['token_mean'][ids]
    prediction = fit['h_mean'] + (normalized(block['x']) - fit['x_mean']) @ fit['coefficient']
    return dict(full=block['h'], freq=h - fit['freq_mean'][vocab_groups[ids]],
                svd=centered - (centered @ axes) @ axes.T, token=h - token,
                pred=h - prediction, onlytoken=token)


def routing_fit(features, gradients, random, permutations, methods):
    pooled = np.concatenate(features)
    norm = np.linalg.norm(pooled, axis=-1)
    # Treat subtraction roundoff as zero in unit-h coordinates.
    live = norm > 32 * np.finfo(np.float64).eps
    if not live.any():
        return {}, None
    fallback = pooled[norm.argmax()]
    filled = tuple(fill_zero(block, fallback) for block in features)
    fits = c.fit_bases(filled, gradients, random, permutations)
    return {name: fits[name] for name in methods}, fallback


def fill_zero(features, fallback):
    live = np.linalg.norm(features, axis=-1) > 32 * np.finfo(np.float64).eps
    return np.where(live[:, None], features, fallback)


def routes_for(blocks, vocab_groups, rng):
    fit0, fit1, a, b = blocks
    gradients = [block['g'].astype(np.float64) for block in (fit0, fit1)]
    # Preserve E69t's RNG draw order before drawing partitions or shuffles.
    permutations = [rng.permutation(len(g)) for g in gradients]
    random = rng.standard_normal((a['h'].shape[1], c.WIDTH))
    bits = c.token_buckets(len(vocab_groups), rng)
    common = fit_common((fit0, fit1), vocab_groups)
    f0, f1, fa, fb = [residual_features(block, common, vocab_groups) for block in blocks]
    arrays = {f'common_{key}': value for key, value in common.items()}
    arrays.update(fit0_site=fit0['site'], fit1_site=fit1['site'])
    routes = {}
    energy = []
    for name in REPRESENTATIONS:
        methods = c.BASES if name == 'full' else ('cross', 'pca')
        features = f0[name], f1[name]
        if name == 'full':
            fits = c.fit_bases(features, gradients, random, permutations)
            fallback = None
        else:
            fits, fallback = routing_fit(features, gradients, random, permutations, methods)
            if fallback is not None:
                arrays[f'{name}_zero_fallback'] = fallback
        for method in methods:
            arm = f'{name}_{method}'
            if method not in fits:
                routes[arm] = (np.zeros(len(a['site']), dtype=np.int64),
                               np.zeros(len(b['site']), dtype=np.int64), 1)
                continue
            fit = fits[method]
            av, bv = fa[name], fb[name]
            if fallback is not None:
                av, bv = fill_zero(av, fallback), fill_zero(bv, fallback)
            routes[arm] = (c.route(av, fit), c.route(bv, fit), 2 * c.WIDTH)
            for field, value in zip(('mean', 'axes', 'rms', 'spectrum'), fit, strict=True):
                arrays[f'{arm}_{field}'] = value
        for role, h, values in (('fit0', fit0['h'], f0[name]), ('fit1', fit1['h'], f1[name]), ('B', b['h'], fb[name])):
            unit_h = normalized(h)
            measured = unit_h if name == 'full' else values
            numerator = float(np.square(measured).sum())
            denominator = float(np.square(unit_h).sum())
            energy.append(dict(representation=name, role=role, sites=len(h), energy=numerator,
                               unit_h_energy=denominator, energy_ratio=numerator / denominator,
                               zero_rows=int((np.linalg.norm(measured, axis=-1) <= 32 * np.finfo(np.float64).eps).sum()),
                               shared_fallback=not bool(fits)))
    return routes, bits, arrays, energy


def split_mask(allowed, target, answer_bits):
    return allowed & (answer_bits == answer_bits[target, None])


def split_gradients(base, a, words, start, tail, answer_bits, device):
    parts = []
    for begin in range(0, len(a['site']), c.CHUNK):
        sl = slice(begin, begin + c.CHUNK)
        target, allowed = c.support(words, start, a['site'][sl], tail, device)
        h = torch.from_numpy(a['h'][sl]).to(device)
        _, unit, _ = c.gradients(base, h, target, split_mask(allowed, target, answer_bits))
        parts.append(unit.cpu().numpy())
    return np.concatenate(parts)


@torch.no_grad()
def pair_responses(base, x, m, h, target, allowed, expert):
    layer = base.layers[-1]
    scores = F.linear(x, layer.router.weight)
    top, primary = c.sparse.primary_expert(scores)
    assert torch.equal(primary.squeeze(-1), expert)
    pre = h - m
    expert_outputs = torch.stack([F.gelu(x @ w1) @ w2
                                  for w1, w2 in zip(layer.expert_w1, layer.expert_w2, strict=True)], dim=1)
    pair_ids = torch.as_tensor(PAIRS, device=x.device)
    weights = scores[:, pair_ids].softmax(dim=-1)
    replacement = (expert_outputs[:, pair_ids] * weights[..., None]).sum(dim=2)
    own_logits = c.readout(base, h)
    own_losses = c.losses(own_logits, target, allowed)
    all_logits = c.readout(base, pre[:, None, :] + replacement)
    n = len(x)
    pair_losses = c.losses(all_logits.flatten(0, 1), target.repeat_interleave(len(PAIRS)),
                           allowed.repeat_interleave(len(PAIRS), dim=0)).reshape(n, len(PAIRS), 2)
    native = (top.sort(dim=-1).values[:, None] == pair_ids[None]).all(-1)
    assert native.sum(dim=-1).eq(1).all()
    logit_error = float((all_logits[native] - own_logits).abs().max())
    loss_error = float((pair_losses[native] - own_losses).abs().max())
    assert max(logit_error, loss_error) < 2e-4, (logit_error, loss_error)
    return own_losses[:, None] - pair_losses, logit_error, loss_error


def collect_pair_responses(base, block, words, start, tail, device):
    parts, logit_error, loss_error = [], 0., 0.
    for begin in range(0, len(block['site']), c.CHUNK):
        sl = slice(begin, begin + c.CHUNK)
        site = block['site'][sl]
        target, allowed = c.support(words, start, site, tail, device)
        x, m, h = (torch.from_numpy(block[key][sl]).to(device) for key in ('x', 'm', 'h'))
        values, le, ce = pair_responses(base, x, m, h, target, allowed,
                                        torch.as_tensor(site[:, c.EXPERT], device=device))
        parts.append(values.cpu().numpy())
        logit_error, loss_error = max(logit_error, le), max(loss_error, ce)
    return np.concatenate(parts), dict(native_max_logit_error=logit_error, native_max_ce_error=loss_error)


def predict_pairs(a_choice, a_bucket, a_group, b_load):
    """Predict six conditional utilities from A, with the opposite-bucket fallback."""
    k = b_load.shape[1]
    result = np.full((4, k, len(PAIRS)), np.nan)
    for receiving in range(4):
        selected = a_bucket == (receiving ^ 3)
        if not selected.any():
            assert not b_load[receiving].any(), 'empty opposite A bucket'
            continue
        local = a_choice[selected]
        pooled = local.mean(axis=0, dtype=np.float64)
        means = c.group_means(local, a_group[selected], k)
        result[receiving] = [pooled if mean is None else mean for mean in means]
    return result


def evaluate_actions(predicted, actual):
    """Action zero leaves the native output intact. Actions one to six index PAIRS."""
    best = predicted.argmax(axis=-1)
    row = np.arange(len(best))
    use_pair = predicted[row, best] > 0.
    action = np.where(use_pair, best + 1, 0)
    gain = np.where(use_pair[:, None], actual[row, best], 0.)
    pred = predicted - predicted.mean(axis=-1, keepdims=True)
    choice = actual[..., 1].astype(np.float64)
    truth = choice - choice.mean(axis=-1, keepdims=True)
    dot = np.einsum('ij,ij->i', pred, truth)
    norms = np.linalg.norm(pred, axis=-1) * np.linalg.norm(truth, axis=-1)
    cosine = np.divide(dot, norms, out=np.full_like(dot, np.nan), where=norms != 0.)
    return action, gain, dot, cosine


def analyze(active, blocks, words, vocab_groups, start, device, rng):
    fit0, fit1, a, b = blocks
    routes, bits, arrays, energy = routes_for(blocks, vocab_groups, rng)
    routes = {'shared': (np.zeros(len(a['site']), dtype=np.int64), np.zeros(len(b['site']), dtype=np.int64), 1),
              'native': (a['site'][:, c.EXPERT], b['site'][:, c.EXPERT], active.base.experts), **routes}
    step = .01 * float(np.median(np.linalg.norm(np.concatenate((fit0['h'], fit1['h'])), axis=1)))
    a_start, b_start = start + 2 * c.BLOCK, start + 3 * c.BLOCK
    a_words, b_words = words[2 * c.BLOCK:3 * c.BLOCK], words[3 * c.BLOCK:]
    tail = torch.as_tensor(vocab_groups >= 2, device=device)
    ga = split_gradients(active.base, a, a_words, a_start, tail, torch.as_tensor(bits[1], device=device), device)
    a_pair, a_check = collect_pair_responses(active.base, a, a_words, a_start, tail, device)
    b_pair, b_check = collect_pair_responses(active.base, b, b_words, b_start, tail, device)
    split_a, split_b = (c.buckets(block['site'], bits) for block in (a, b))
    mixed_a, mixed_b = np.full_like(split_a, 3), np.zeros_like(split_b)
    levels, loads, keys = [], [], []
    scores, chosen, actions, action_gains, dots, cosines = [], [], [], [], [], []
    for mode, ab, bb, gradient in (('mixed', mixed_a, mixed_b, a['g']), ('split', split_a, split_b, ga)):
        for name, (ag, bg, k) in routes.items():
            bias, al, bl, stability, halves = c.build_writes(gradient, ab, ag, a['site'][:, c.LINE],
                                                             bb, bg, k, step, a_start + c.BLOCK // 2)
            predictions = predict_pairs(a_pair[..., 1], ab, ag, bl)
            prefix = f'{mode}_{name}'
            arrays[f'{prefix}_bias'] = bias
            arrays[f'{prefix}_prediction'] = predictions
            for bucket, group in np.ndindex(4, k):
                donor = bucket ^ 3
                value = stability[bucket, group]
                loads.append(dict(mode=mode, route=name, a_bucket=donor, b_bucket=bucket, group=group,
                                  a_n=int(al[donor, group]), a_bucket_n=int(al[donor].sum()), b_n=int(bl[bucket, group]),
                                  a_first_n=int(halves[bucket, 0, group]), a_second_n=int(halves[bucket, 1, group]),
                                  update_norm=float(np.linalg.norm(bias[bucket, group])),
                                  centered_cosine=float(value) if np.isfinite(value) else None))
            available = np.isfinite(stability)
            stable_n = int(bl[available].sum())
            fallback_n = int(bl[al[::-1] == 0].sum())
            policies = [(False, bg)]
            if k > 1:
                policies.append((True, c.shuffled_routes(bg, bb, rng)))
            for shuffle, ids in policies:
                np.testing.assert_array_equal(c.load_table(bb, ids, k), bl)
                gains = c.score(active.base, b, b_words, b_start, tail, bias[bb, ids], device)
                action, utility, dot, cosine = evaluate_actions(predictions[bb, ids], b_pair)
                scores.append(gains)
                chosen.append(ids)
                keys.append((mode, name, 'shuffle' if shuffle else 'matched'))
                actions.append(action)
                action_gains.append(utility)
                dots.append(dot)
                cosines.append(cosine)
                valid = np.isfinite(cosine)
                levels.append(dict(mode=mode, route=name, shuffle=shuffle, n_b=len(ids), fallback_n=fallback_n,
                                   write_full=float(gains[:, 0].mean()), write_choice=float(gains[:, 1].mean()),
                                   write_linear_choice=float(gains[:, 2].mean()),
                                   stability_n_b=stable_n, stability=float(np.average(stability[available], weights=bl[available]))
                                   if stable_n else None, action_n=int(np.count_nonzero(action)),
                                   action_full=float(utility[:, 0].mean()), action_choice=float(utility[:, 1].mean()),
                                   centered_dot=float(dot.mean()), centered_cosine_n=int(valid.sum()),
                                   centered_cosine=float(cosine[valid].mean()) if valid.any() else None))
    arrays.update(site_fields=c.SITE_FIELDS, a_site=a['site'], b_site=b['site'], vocabulary_bits=bits,
                  a_bucket=np.stack((mixed_a, split_a)), b_bucket=np.stack((mixed_b, split_b)), modes=('mixed', 'split'),
                  route_names=tuple(routes), a_routes=np.stack([value[0] for value in routes.values()]),
                  policy_fields=('mode', 'route', 'assignment'), policies=keys, b_routes=np.stack(chosen),
                  loss_fields=('full', 'choice'), write_fields=('full', 'choice', 'linear_choice'),
                  a_original_ce=a['ce'], b_original_ce=b['ce'], expert_pairs=PAIRS,
                  a_pair_gains=a_pair, b_pair_gains=b_pair, write_gains=np.stack(scores),
                  actions=np.stack(actions), action_gains=np.stack(action_gains),
                  centered_dot=np.stack(dots), centered_cosine=np.stack(cosines))
    return arrays, levels, loads, energy, step, dict(A=a_check, B=b_check)


def run(tag, source, start):
    import engine
    import universal as u

    assert tag.isidentifier() and source.isidentifier() and tag != source
    arm = report.open_arm(u, source)
    cfg = arm['cfg']
    assert (cfg['corpus'], cfg['mode'], cfg['reuse_gate'], cfg['ffn_execution'], cfg['batch']) == (
        'dclm_e2e', 'continuous', 'soft_detach', 'selected', c.BATCH)
    upstream = {}
    arch = report.verify_inputs(u, arm, upstream)
    assert arch['experts'] == 4
    train, index, vocab_groups = report.load_corpus(u, arm)
    stop = start + 4 * c.BLOCK
    lo, hi = trainer.E2E_RANGES['e2e_train']
    assert lo <= start < stop <= hi
    ranges = [arm['stream'][key]['span'] for key in ('train', 'test')]
    assert all(end <= start or stop <= begin for begin, end in ranges)
    words, documents = train[start:stop], index[start:stop]
    assert trainer.data.SPAN == 256 and words.shape == (4 * c.BLOCK, 257) and words.dtype == np.uint16
    assert vocab_groups.shape == (arch['vocab'],)
    prior = [(train[:start], index[:start])]
    prior.extend((train[begin:end], index[begin:end]) for begin, end in ranges if stop <= begin)
    prefix, prefix_index = (np.concatenate(parts) for parts in zip(*prior, strict=True))
    kept, disjoint = trainer.data.disjoint_documents(prefix, prefix_index, {'sample': (words, documents)})
    assert np.array_equal(kept['sample'], np.arange(len(words))), disjoint
    del kept, prefix, prefix_index, prior
    digest = u.digest(words, documents)
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    code = c.snapshot(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e69_residual.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    active, binding = c.deploy.load_mix(u, engine, arm)
    fingerprint = engine.fingerprint(active)
    assert all(parameter.dtype == torch.float32 for parameter in active.parameters())
    active.requires_grad_(False)
    rng = np.random.default_rng(c.SEED)
    blocks, counts = [], []
    with torch.autocast(device.type, enabled=False):
        for i, role in enumerate(('fit0', 'fit1', 'A', 'B')):
            begin = i * c.BLOCK
            block, count = c.collect(active, words[begin:begin + c.BLOCK], vocab_groups, start + begin, device, rng)
            blocks.append(block)
            counts.append(dict(segment=i, role=role, **count))
        arrays, levels, loads, energy, step, pair_checks = analyze(active, blocks, words, vocab_groups, start, device, rng)
    assert engine.fingerprint(active) == fingerprint and u.digest(words, documents) == digest
    np.savez_compressed(out / 'sites.npz', **arrays, b_document_lines=np.arange(start + 3 * c.BLOCK, stop),
                        b_document_index=documents[3 * c.BLOCK:])
    for name, rows in (('counts', counts), ('summary', levels), ('loads', loads), ('energy', energy)):
        nr.write_csv(out / f'{name}.csv', rows)
    manifest = arm['root'] / 'manifest.json'
    assert u.sha(manifest) == arm['manifest_sha256']
    u.check_files(arm['root'], {'mix.pt': binding['mix_sha256'], 'stream.json': arm['refs']['stream_sha256']})
    nr.verify_upstream(u, upstream, {})
    for filename, sha in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == sha
    settings = dict(command=sys.orig_argv, span=[start, stop], data_sha256=digest, disjoint=disjoint,
                    roles=('fit0', 'fit1', 'A', 'B'), block=c.BLOCK, batch=c.BATCH, seed=c.SEED,
                    samples_per_document=c.SITES, min_offset=8, step=step, ridge=RIDGE, common_rank=COMMON_RANK,
                    token_pseudocount=PSEUDOCOUNT, training_updates=0, precision='float32', tf32=False, deterministic=True,
                    torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(device), cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                    randomness='Use E69t sampling, two fit permutations, random basis and two vocabulary splits in order. '
                               'Draw B route shuffles afterward within each write mode and bucket.',
                    features='Fit Common in unit-h coordinates. Unobserved token means use their fitted frequency mean. '
                             'An unobserved frequency group uses the overall fit mean. Zero residual routes use the '
                             'largest fitted residual direction, or one shared cluster if the fit has no nonzero rows. '
                             'Onlytoken energy describes the token mean itself. Pair reconstruction uses raw h and m.',
                    write='Mixed uses all A sites. Split uses the opposite A bucket and only redefines the A choice gradient. '
                          'Bias arrays are receiving bucket by group by hidden coordinate. Both modes score B against the '
                          'complete unseen tail choice set and full vocabulary. All CE gains are nats per sampled position.',
                    actions='Zero keeps the native output. One to six indexes expert_pairs in order. Choose using A mean '
                            'conditional gain against the full choice set in both modes. Prediction arrays are receiving '
                            'bucket by group by pair. Center across the six pairs for both vectors before dot or cosine.',
                    arrays='Pair gains are site by pair by loss. All policy arrays are policy-major then B site. '
                           'Use mode and route from policies to find receiving buckets and saved writes. '
                           'Undefined cosines are NaN in site arrays and excluded with a reported denominator. '
                           'Resample B by document line, holding fit and A fixed.')
    source_record = dict(run=source, manifest=str(manifest), manifest_sha256=arm['manifest_sha256'],
                         references=arm['refs'], config=cfg, mix_fingerprint=fingerprint, **binding)
    summary = dict(settings=settings, source=source_record, upstream=upstream, code=code,
                   counts=counts, pair_checks=pair_checks)
    u.save(out / 'summary.json', summary)
    u.seal(out, dict(kind='v5_e69_residual', **summary))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--source', required=True)
    parser.add_argument('--start', type=int, required=True)
    args = parser.parse_args(argv)
    return run(args.tag, args.source, args.start)


if __name__ == '__main__':
    main()
