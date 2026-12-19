"""Measure cross-document update clusters after a frozen common FFN."""
import argparse
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch.nn import functional as F

import e1_retention as retention
import e32_sparse as sparse
import e36_deploy as deploy
import e53_intervene as intervene


report, trainer, nr = deploy.report, deploy.trainer, deploy.nr
BLOCK, BATCH, SITES, WIDTH, SEED = 4096, 16, 8, 4, 69021
CHUNK = retention.CHUNK
FEATURES = ('x', 'm', 'h')
BASES = ('cross', 'pca', 'random', 'permute')
SITE_FIELDS = ('line', 'offset', 'expert', 'target_group', 'input_id', 'target_id')
LINE, POS, EXPERT, GROUP, INPUT, TARGET = range(len(SITE_FIELDS))


def sample_positions(eligible, rng):
    sites = []
    for doc, mask in enumerate(eligible):
        offsets = np.flatnonzero(mask[8:]) + 8
        picked = rng.choice(offsets, min(SITES, len(offsets)), replace=False)
        sites.extend((doc, t) for t in np.sort(picked))
    return np.asarray(sites, dtype=np.int64).reshape(-1, 2)


def first_positions(x, vocab):
    length = x.shape[1]
    first = x.new_full((len(x), vocab), length)
    first.scatter_reduce_(1, x, torch.arange(length, device=x.device).expand_as(x), reduce='amin')
    return first


def choice_mask(first, offsets, tail):
    return tail & (first > offsets[:, None])


def readout(base, h):
    return base.lm_head(base.final_norm(h)).float()


def losses(logits, targets, allowed):
    full = F.cross_entropy(logits, targets, reduction='none')
    choice = F.cross_entropy(logits.masked_fill(~allowed, -torch.inf), targets, reduction='none')
    return torch.stack((full, choice), dim=-1)


def gradients(base, hidden, targets, allowed):
    h = hidden.detach().requires_grad_(True)
    assert allowed.gather(1, targets[:, None]).all()
    ce = losses(readout(base, h), targets, allowed)
    grad, = torch.autograd.grad(ce[:, 1].sum(), h)
    norms = grad.norm(dim=-1)
    assert torch.isfinite(norms).all() and (norms > 0.).all(), 'undefined unit choice gradient'
    return ce.detach(), grad / norms[:, None], norms


@torch.no_grad()
def factual(active, x, docs, offsets):
    captured = {}
    base = active.base
    with (base.layers[-1].norm2.register_forward_hook(
              lambda _, args, output: captured.update(pre=args[0], x=output)),
          base.final_norm.register_forward_pre_hook(lambda _, args: captured.update(h=args[0]))):
        out = sparse.forward(active, x, trace=True)
    h = captured['h'][docs, offsets]
    return (captured['x'][docs, offsets], h - captured['pre'][docs, offsets], h,
            out['routes'][-1, docs, offsets, 0])


def collect(active, words, groups, start, device, rng):
    blocks, eligible_n = [], 0
    tail = torch.as_tensor(groups >= 2, device=device)
    for begin in range(0, len(words), BATCH):
        rows = words[begin:begin + BATCH]
        eligible = trainer.data.test_masks(rows, groups, batch=BATCH)['tail_first']
        eligible_n += int(eligible[:, 8:].sum())
        selected = sample_positions(eligible, rng)
        if not len(selected):
            continue
        doc, pos = selected.T
        x = trainer.ids(rows[:, :-1], device)
        docs, offsets = torch.as_tensor(selected.T, device=device)
        xv, mv, hv, expert = factual(active, x, docs, offsets)
        target = rows[doc, pos + 1]
        ids = trainer.ids(target, device)
        first = first_positions(x, len(groups))
        allowed = choice_mask(first[docs], offsets, tail)
        ce, g, norms = gradients(active.base, hv, ids, allowed)
        sites = np.column_stack((start + begin + doc, pos, expert.cpu().numpy(), groups[target],
                                 rows[doc, pos], target)).astype(np.int64)
        blocks.append((sites, *(v.cpu().numpy() for v in (xv, mv, hv, g, norms, ce))))
    assert blocks, 'no sampled sites in segment'
    arrays = {key: np.concatenate(parts) for key, parts in zip(
        ('site', *FEATURES, 'g', 'g_norm', 'ce'), zip(*blocks, strict=True), strict=True)}
    return arrays, dict(start=start, stop=start + len(words), documents=len(words), eligible=eligible_n,
                        sampled=len(arrays['site']), sampled_documents=len(np.unique(arrays['site'][:, LINE])))


def unit_rows(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    assert (norm > 0.).all(), 'undefined unit direction'
    return x / norm


def cross_matrices(x, g):
    c0, c1 = (a.T @ (b - b.mean(axis=0)) / len(a) for a, b in zip(x, g, strict=True))
    product = c0 @ c1.T
    return (product + product.T) * .5


def fit_bases(features, gradients, random, permutations):
    normalized = [unit_rows(array.astype(np.float64)) for array in features]
    mean = np.concatenate(normalized).mean(axis=0)
    x = [value - mean for value in normalized]
    pooled = np.concatenate(x)
    matrices = dict(cross=cross_matrices(x, gradients), pca=pooled.T @ pooled / len(pooled),
                    permute=cross_matrices(x, [g[order] for g, order in zip(gradients, permutations, strict=True)]))
    fits = {}
    for name in BASES:
        if name == 'random':
            axes, _ = np.linalg.qr(random, mode='reduced')
            values = np.diag(axes.T @ matrices['cross'] @ axes)
        else:
            eigenvalues, eigenvectors = np.linalg.eigh(matrices[name])
            axes, values = eigenvectors[:, -WIDTH:][:, ::-1], eigenvalues[-WIDTH:][::-1]
        rms = np.sqrt(np.mean((pooled @ axes) ** 2, axis=0))
        assert (rms > 0.).all(), name
        fits[name] = (mean, axes, rms, values)
    return fits


def route(features, fit):
    mean, axes, rms, _ = fit
    scores = (unit_rows(features.astype(np.float64)) - mean) @ axes / rms
    winner = np.abs(scores).argmax(axis=-1)
    return 2 * winner + (scores[np.arange(len(scores)), winner] < 0.)


def token_buckets(vocab, rng):
    bits = np.empty((2, vocab), dtype=np.int64)
    for row in bits:
        row[rng.permutation(vocab)] = np.arange(vocab) >= vocab // 2
    return bits


def buckets(site, bits):
    return 2 * bits[0, site[:, INPUT]] + bits[1, site[:, TARGET]]


def shuffled_routes(ids, bucket, rng):
    result = ids.copy()
    for key in range(4):
        rows = np.flatnonzero(bucket == key)
        result[rows] = ids[rng.permutation(rows)]
    return result


def load_table(bucket, group, k):
    return np.bincount(k * bucket + group, minlength=4 * k).reshape(4, k)


def group_means(g, ids, k):
    return [g[ids == j].mean(axis=0, dtype=np.float64) if (ids == j).any() else None for j in range(k)]


def build_writes(g, a_bucket, a_group, a_line, b_bucket, b_group, k, step, midpoint):
    """Index writes by receiving B bucket, using only the opposite A bucket."""
    a_load = load_table(a_bucket, a_group, k)
    b_load = load_table(b_bucket, b_group, k)
    bias = np.zeros((4, k, g.shape[1]), dtype=g.dtype)
    cos = np.full((4, k), np.nan)
    halves = np.zeros((4, 2, k), dtype=np.int64)
    for receiving in range(4):
        selected = a_bucket == (receiving ^ 3)
        if not selected.any():
            assert not b_load[receiving].any(), 'empty opposite A bucket'
            continue
        local, ids, lines = g[selected], a_group[selected], a_line[selected]
        pooled = local.mean(axis=0, dtype=np.float64)
        means = group_means(local, ids, k)
        present = np.stack([pooled if mean is None else mean for mean in means])
        bias[receiving] = (-step * unit_rows(present)).astype(g.dtype)
        first = lines < midpoint
        centered = []
        for i, half in enumerate((first, ~first)):
            values, groups = local[half], ids[half]
            halves[receiving, i] = np.bincount(groups, minlength=k)
            global_mean = values.mean(axis=0, dtype=np.float64) if len(values) else None
            centered.append([None if mean is None else mean - global_mean
                             for mean in group_means(values, groups, k)])
        for j, (a, b) in enumerate(zip(*centered, strict=True)):
            if a is not None and b is not None:
                denominator = np.linalg.norm(a) * np.linalg.norm(b)
                if denominator:
                    cos[receiving, j] = (a @ b) / denominator
    return bias, a_load, b_load, cos, halves


def support(words, start, site, tail, device):
    rows = site[:, LINE] - start
    unique, inverse = np.unique(rows, return_inverse=True)
    x = trainer.ids(words[unique, :-1], device)
    first = first_positions(x, len(tail))[torch.as_tensor(inverse, device=device)]
    return trainer.ids(site[:, TARGET], device), choice_mask(first, torch.as_tensor(site[:, POS], device=device), tail)


def check_explicit(base, h, target, allowed, norms, unit, step):
    bias = torch.zeros_like(h[0], requires_grad=True)
    # Weight each source loss by the inverse norm of its unmodified gradient.
    objective = (losses(readout(base, h + bias), target, allowed)[:, 1] / norms).mean()
    grad, = torch.autograd.grad(objective, bias)
    analytic = unit.mean(dim=0)
    torch.testing.assert_close(grad, analytic, atol=2e-7, rtol=2e-5)
    explicit = -step * grad / grad.norm()
    expected = -step * analytic / analytic.norm()
    torch.testing.assert_close(explicit, expected, atol=2e-7, rtol=2e-5)
    torch.testing.assert_close(losses(readout(base, h + explicit), target, allowed),
                               losses(readout(base, h + expected), target, allowed), atol=2e-6, rtol=2e-6)
    return dict(sites=len(h), norm=float(explicit.norm()), max_abs_error=float((explicit - expected).abs().max()))


@torch.no_grad()
def score(base, b, words, start, tail, offsets, device):
    """Exact readout gains and raw conditional-loss directional derivatives."""
    outcome = []
    for begin in range(0, len(b['site']), CHUNK):
        sl = slice(begin, begin + CHUNK)
        target, allowed = support(words, start, b['site'][sl], tail, device)
        h = torch.from_numpy(b['h'][sl]).to(device)
        delta = torch.from_numpy(offsets[sl]).to(device)
        after = losses(readout(base, h + delta), target, allowed).cpu().numpy()
        first = -b['g_norm'][sl] * np.einsum('ij,ij->i', b['g'][sl], offsets[sl])
        outcome.append(np.column_stack((b['ce'][sl] - after, first)))
    return np.concatenate(outcome)


def analyze(active, blocks, words, groups, start, device, rng):
    fit0, fit1, a, b = blocks
    g_fit = [block['g'].astype(np.float64) for block in (fit0, fit1)]
    permutations = [rng.permutation(len(g)) for g in g_fit]
    random = rng.standard_normal((a['h'].shape[1], WIDTH))
    step = .01 * float(np.median(np.linalg.norm(np.concatenate((fit0['h'], fit1['h'])), axis=1)))
    bits = token_buckets(len(groups), rng)
    a_bucket, b_bucket = (buckets(block['site'], bits) for block in (a, b))
    fit_arrays = dict(fit_site_counts=np.array([len(g) for g in g_fit]),
                      fit_g_mean=np.stack([g.mean(axis=0) for g in g_fit]))
    routes = {'shared': (np.zeros(len(a_bucket), dtype=np.int64), np.zeros(len(b_bucket), dtype=np.int64), 1),
              'native': (a['site'][:, EXPERT], b['site'][:, EXPERT], active.base.experts)}
    for key in FEATURES:
        fits = fit_bases((fit0[key], fit1[key]), g_fit, random, permutations)
        for method, fitted in fits.items():
            name = f'{key}_{method}'
            routes[name] = (route(a[key], fitted), route(b[key], fitted), 2 * WIDTH)
            for field, value in zip(('mean', 'axes', 'rms', 'spectrum'), fitted, strict=True):
                fit_arrays[f'{name}_{field}'] = value

    tail = torch.as_tensor(groups >= 2, device=device)
    a_start, b_start = start + 2 * BLOCK, start + 3 * BLOCK
    pick = np.flatnonzero(a_bucket == (b_bucket[0] ^ 3))[:SITES]
    assert len(pick), 'empty opposite A bucket for explicit check'
    y, allowed = support(words[2 * BLOCK:3 * BLOCK], a_start, a['site'][pick], tail, device)
    h, norm, unit = (torch.from_numpy(a[key][pick]).to(device) for key in ('h', 'g_norm', 'g'))
    explicit = check_explicit(active.base, h, y, allowed, norm, unit, step)
    results, groups_b, groups_a, levels, loads = {}, {}, {}, [], []
    for name, (ag, bg, k) in routes.items():
        bias, a_load, b_load, cos, halves = build_writes(a['g'], a_bucket, ag, a['site'][:, LINE],
                                                        b_bucket, bg, k, step, a_start + BLOCK // 2)
        groups_a[name] = ag
        policies = {name: bg}
        if k > 1:
            policies[f'{name}_shuffle'] = shuffled_routes(bg, b_bucket, rng)
        for policy, ids in policies.items():
            np.testing.assert_array_equal(load_table(b_bucket, ids, k), b_load)
            groups_b[policy] = ids
            values = score(active.base, b, words[3 * BLOCK:], b_start, tail, bias[b_bucket, ids], device)
            results[policy] = values
            available = np.isfinite(cos)
            stable_n = int(b_load[available].sum())
            fallback_n = int(b_load[a_load[::-1] == 0].sum())
            average = values.mean(axis=0, dtype=np.float64)
            levels.append(dict(policy=policy, n_b=len(ids), full_gain=float(average[0]), choice_gain=float(average[1]),
                               linear_choice_gain=float(average[2]), fallback_n=fallback_n, stability_n_b=stable_n,
                               stability=float(np.average(cos[available], weights=b_load[available])) if stable_n else None))
        for receiving, j in np.ndindex(4, k):
            source = receiving ^ 3
            loads.append(dict(policy=name, b_bucket=receiving, a_bucket=source, cluster=j,
                              a_n=int(a_load[source, j]), a_bucket_n=int(a_load[source].sum()),
                              b_n=int(b_load[receiving, j]), a_first_n=int(halves[receiving, 0, j]),
                              a_second_n=int(halves[receiving, 1, j]),
                              fallback=bool(a_load[source, j] == 0 and b_load[receiving, j] > 0),
                              update_norm=float(np.linalg.norm(bias[receiving, j])),
                              centered_cosine=float(cos[receiving, j]) if np.isfinite(cos[receiving, j]) else None))
    arrays = dict(**fit_arrays, a_site=a['site'], b_site=b['site'], a_bucket=a_bucket, b_bucket=b_bucket,
                  vocabulary_bits=bits, b_original_ce=b['ce'], site_fields=SITE_FIELDS,
                  ce_fields=('full', 'choice'), gain_fields=('full', 'choice', 'linear_choice'),
                  policies=tuple(results), a_policies=tuple(groups_a), gains=np.stack(list(results.values())),
                  a_routes=np.stack(list(groups_a.values())), b_routes=np.stack(list(groups_b.values())))
    return arrays, levels, loads, step, explicit


def snapshot(out, u):
    code = intervene.snapshot(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e69_cluster.py'), Path(intervene.__file__).resolve(),
                 Path(retention.__file__).resolve()):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    return code


def run(tag, source, start):
    import engine
    import universal as u

    assert tag.isidentifier() and source.isidentifier() and tag != source
    arm = report.open_arm(u, source)
    cfg = arm['cfg']
    assert (cfg['corpus'], cfg['mode'], cfg['reuse_gate'], cfg['ffn_execution'], cfg['batch']) == (
        'dclm_e2e', 'continuous', 'soft_detach', 'selected', BATCH)
    upstream = {}
    arch = report.verify_inputs(u, arm, upstream)
    train, index, groups = report.load_corpus(u, arm)
    stop = start + 4 * BLOCK
    lo, hi = trainer.E2E_RANGES['e2e_train']
    assert lo <= start < stop <= hi
    ranges = [arm['stream'][key]['span'] for key in ('train', 'test')]
    assert all(end <= start or stop <= begin for begin, end in ranges)
    words, documents = train[start:stop], index[start:stop]
    assert trainer.data.SPAN == 256 and words.shape == (4 * BLOCK, 257) and words.dtype == np.uint16
    assert groups.shape == (arch['vocab'],)
    prior = [(train[:start], index[:start])]
    prior.extend((train[begin:end], index[begin:end]) for begin, end in ranges if stop <= begin)
    prefix, prefix_index = (np.concatenate(parts) for parts in zip(*prior, strict=True))
    kept, disjoint = trainer.data.disjoint_documents(prefix, prefix_index, {'sample': (words, documents)})
    assert len(kept['sample']) == len(words), disjoint
    assert np.array_equal(kept['sample'], np.arange(len(words))), disjoint
    del kept, prefix, prefix_index, prior
    digest = u.digest(words, documents)
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    code = snapshot(out, u)

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    active, binding = deploy.load_mix(u, engine, arm)
    fingerprint = engine.fingerprint(active)
    assert all(parameter.dtype == torch.float32 for parameter in active.parameters())
    active.requires_grad_(False)
    rng = np.random.default_rng(SEED)
    blocks, counts = [], []
    with torch.autocast(device.type, enabled=False):
        for i, role in enumerate(('fit0', 'fit1', 'A', 'B')):
            block, count = collect(active, words[i * BLOCK:(i + 1) * BLOCK], groups, start + i * BLOCK, device, rng)
            blocks.append(block)
            counts.append(dict(segment=i, role=role, **count))
        arrays, levels, loads, step, explicit = analyze(active, blocks, words, groups, start, device, rng)
    assert engine.fingerprint(active) == fingerprint and u.digest(words, documents) == digest
    np.savez_compressed(out / 'sites.npz', **arrays, b_document_lines=np.arange(start + 3 * BLOCK, stop),
                        b_document_index=documents[3 * BLOCK:])
    for name, rows in (('counts', counts), ('gains', levels), ('loads', loads)):
        nr.write_csv(out / f'{name}.csv', rows)
    manifest = arm['root'] / 'manifest.json'
    assert u.sha(manifest) == arm['manifest_sha256']
    u.check_files(arm['root'], {'mix.pt': binding['mix_sha256'], 'stream.json': arm['refs']['stream_sha256']})
    nr.verify_upstream(u, upstream, {})
    for filename, sha in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == sha
    settings = dict(command=sys.orig_argv, span=[start, stop], data_sha256=digest, disjoint=disjoint,
                    batch=BATCH, block=BLOCK, seed=SEED, samples_per_document=SITES, min_offset=8,
                    torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(device), precision='float32', tf32=False, deterministic=True,
                    training_updates=0, step=step,
                    choice='Tail IDs absent through the current input. The same candidate set scores before and after.',
                    routing='Fit both segments jointly for feature centering and projection RMS. Center unit gradients '
                            'within each fit segment. Random spectrum records cross-matrix Rayleigh quotients.',
                    write='Read the opposite A bucket. Average unit choice gradients per group, then take a fixed '
                          'negative unit step. Empty groups use their A bucket mean. Shuffle permutes B groups within '
                          'each bucket. Shared has one group and no separate shuffle.',
                    stability='Split A by the midpoint document line. Subtract each half’s opposite-bucket mean '
                              'from its cluster mean. Report B-load-weighted cosine over defined clusters.',
                    results='Gains are before minus after. Linear choice gain uses the raw conditional gradient. '
                            'Gains and B routing are policy-major. Resample B by document line with A and fits fixed.')
    source_record = dict(run=source, manifest=str(manifest), manifest_sha256=arm['manifest_sha256'],
                         references=arm['refs'], config=cfg, mix_fingerprint=fingerprint, **binding)
    summary = dict(settings=settings, source=source_record, upstream=upstream, code=code, counts=counts,
                   explicit_bias_check=explicit, gains=levels)
    u.save(out / 'summary.json', summary)
    u.seal(out, dict(kind='v5_e69_cluster', **summary))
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
