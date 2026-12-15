"""Decompose L15 QK scores and probe frozen rare-context retrieval."""
import argparse
import fcntl
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from cluster_config import CODE, PANEL as OLD, RUN as OUT

GPU_LOCK = Path('/tmp/rs_1204_qwen35_l14_qwenscope_gpu.lock')
PRIOR = CODE.parent / '1204_attention_cluster_hypothesis'
sys.path.insert(0, str(PRIOR))
from score_effect import LENGTH, Operator, combine, contrast, sources
from group_frequency import save


PARTS = ('common_involved', 'within_cluster', 'cross_cluster', 'residual_involved')
CONDITIONS = ('native', 'split_softmax', 'remove_common', 'norm_matched_delete')


def collect(bank, token, ids, coefs, locations, nrows):
    weighted = bank.index_select(0, ids)
    weighted.mul_(coefs[:, None])
    result = bank.new_zeros((nrows, bank.shape[1]))
    result.index_add_(0, locations if locations is not None else token, weighted)
    return result


def score_batch(op, h, rms, ids, acts, decoder_inp, projected, memberships, perm, sign, gold, check):
    b, t, d = h.shape
    ntokens = b * t
    flat_ids, flat_acts = ids.reshape(ntokens, -1), acts.reshape(ntokens, -1)
    bucket = memberships[flat_ids]
    tok, column = torch.where((flat_acts != 0) & (bucket >= 0))
    feature, coefficient = flat_ids[tok, column], flat_acts[tok, column]
    membership = bucket[tok, column]
    branch_index = tok + membership * ntokens
    pieces = collect(projected, tok, feature, coefficient, branch_index, 9 * ntokens).view(9, b, t, -1)
    pieces *= rms[None, ..., None]
    selected_common = membership == 8
    common = collect(decoder_inp, tok[selected_common], feature[selected_common],
                     coefficient[selected_common], None, ntokens).view(b, t, d)
    common *= rms[..., None]
    shuffled_common = common[..., perm] * sign

    # The extractor verifies this cast reproduces the native BF16 input norm.
    normalized = (h * rms[..., None] * op.input_gamma).bfloat16().float()
    projected_native = op.projection(normalized)
    scaler = op.normalization(projected_native)
    query, key = op.qk(projected_native, scaler)
    native = op.dot(query, key)
    branch_q, branch_k = op.qk(pieces, scaler)
    common_q, common_k = branch_q[-1], branch_k[-1]
    specialist_q, specialist_k = branch_q[:-1].sum(0), branch_k[:-1].sum(0)
    residual_q, residual_k = op.qk(projected_native - pieces.sum(0), scaler)

    # Common has priority for pairs involving it, so this term equals the
    # scores removed by Common ablation. Residual then owns all remaining
    # pairs involving leftover coordinates, decoder bias and rounding.
    common_scores = op.dot(common_q, key) + op.dot(query - common_q, common_k)
    branch_scores = op.dot(branch_q, branch_k)
    within = branch_scores[:-1].sum(0)
    cross = op.dot(specialist_q, specialist_k) - within
    residual = op.dot(residual_q, residual_k + specialist_k) + op.dot(specialist_q, residual_k)
    component_replay = (common_scores + within + cross + residual - native).abs().flatten(1).amax(1)
    centered = op.centered(native)
    op_dims = (-3, -2, -1)
    result = {'native_energy': centered.square().sum(op_dims), 'score_replay_abs_max': component_replay}
    for label, score in zip(PARTS, (common_scores, within, cross, residual)):
        c = op.centered(score)
        result[f'{label}_energy'] = c.square().sum(op_dims)
        result[f'{label}_inner'] = (c * centered).sum(op_dims)

    energy = acts.new_zeros(9 * ntokens)
    energy.index_add_(0, branch_index, coefficient.square())
    _, split = combine(op, branch_scores, energy.view(9, b, t)[:-1])
    remove = op.probability(op.dot(query - common_q, key - common_k))
    random_q, random_k = op.qk(op.projection(shuffled_common), scaler)
    matched = op.probability(op.dot(query - random_q, key - random_k))
    native_prob = op.probability(native)
    result['rare_query_count'] = gold.any(-1).sum(-1)
    for label, p in zip(CONDITIONS, (native_prob, split, remove, matched)):
        result[f'{label}_correct_attention'] = (p * gold[:, None]).sum((-2, -1)).mean(-1)
        if label != 'native':
            result[f'{label}_native_tv'] = contrast(native_prob, p)

    diagnostics = {}
    if check:
        all_assigned = collect(decoder_inp, tok, feature, coefficient, None, ntokens).view(b, t, d)
        all_assigned *= rms[..., None]
        diagnostics = {
            'native_normalized_additivity_abs_max': float((all_assigned + (normalized - all_assigned) - normalized).abs().max()),
            'projected_specialist_common_replay_abs_max': float((op.projection(all_assigned) - pieces.sum(0)).abs().max()),
            'projected_common_replay_abs_max': float((op.projection(common) - pieces[-1]).abs().max()),
            'matched_direction_norm_relative_max': float(((common.norm(dim=-1) - shuffled_common.norm(dim=-1)).abs()
                                                          / common.norm(dim=-1).clamp_min(1e-10)).max()),
        }
        assert diagnostics['native_normalized_additivity_abs_max'] < 1e-4, diagnostics
        assert diagnostics['projected_specialist_common_replay_abs_max'] < .005, diagnostics
        assert diagnostics['projected_common_replay_abs_max'] < .005, diagnostics
        assert diagnostics['matched_direction_norm_relative_max'] < 1e-5, diagnostics
    return {key: value.cpu().numpy() for key, value in result.items()}, diagnostics


def summarize(out, raw):
    rng = np.random.default_rng(120431)
    n_docs = len(raw['docs'])
    weights = rng.poisson(1, (600, n_docs)).astype(np.float64)
    rows = []

    def metric(label, numerator, denominator, transform=lambda x: x):
        n, d = numerator.astype(np.float64), denominator.astype(np.float64)
        assert d.sum() > 0
        bootstrap = transform((weights @ n) / (weights @ d).clip(1e-10))
        lo, hi = np.quantile(bootstrap, [.025, .975])
        rows.append(dict(metric=label, estimate=float(transform(n.sum() / d.sum())),
                         lo=float(lo), hi=float(hi), denominator=float(d.sum()),
                         documents=int(np.count_nonzero(d))))

    for label in PARTS:
        metric(f'{label}_rms_relative', raw[f'{label}_energy'], raw['native_energy'], np.sqrt)
        metric(f'{label}_signed_projection', raw[f'{label}_inner'], raw['native_energy'])
    assert abs(sum(r['estimate'] for r in rows if r['metric'].endswith('signed_projection')) - 1) < 1e-6
    for label in CONDITIONS:
        metric(f'{label}_correct_attention', raw[f'{label}_correct_attention'], raw['rare_query_count'])
        if label != 'native':
            metric(f'{label}_native_tv', raw[f'{label}_native_tv'], np.ones(n_docs))
    for first, second in [('split_softmax', 'native'), ('remove_common', 'native'),
                          ('remove_common', 'norm_matched_delete')]:
        metric(f'{first}_minus_{second}_correct_attention',
               raw[f'{first}_correct_attention'] - raw[f'{second}_correct_attention'], raw['rare_query_count'])
    metric('remove_common_minus_norm_matched_delete_native_tv',
           raw['remove_common_native_tv'] - raw['norm_matched_delete_native_tv'], np.ones(n_docs))
    save(out / 'qwen35_score_results.csv', rows)


@torch.inference_mode()
def run(batch, cap):
    root = OUT / 'qwen35'
    out = OUT / 'attention'
    out.mkdir(exist_ok=True)
    with np.load(OUT / 'routing/groups8/qwen35_labels.npz') as z:
        assigned, shared, expected = z['token_ppmi'], z['shared'], z['holdout_docs']
    assert not np.any(assigned[shared] >= 0)
    assigned[shared] = 8
    membership = torch.from_numpy(assigned.astype(np.int64)).cuda()
    parity = json.loads((root / 'native_parity.json').read_text())
    assert parity['weight_mean_tv'] < .01, parity
    extraction = json.loads((root / 'extraction.json').read_text())['splits']
    assert all(extraction[k]['documents'] == n for k, n in {'build': 16384, 'replicate': 4096, 'fresh': 16384}.items())
    assert extraction['fresh']['native_input_rms_replay_max_abs_error'] == 0, extraction['fresh']
    op = Operator(torch.load(root / 'attention_operator.pt', map_location='cuda', weights_only=True))
    decoder = torch.from_numpy(np.load(OUT / 'qwen35_decoder.npy')).cuda().float()
    assert decoder.shape == (32768, 2048) and op.input_gamma.shape == (2048,)
    decoder_inp = decoder * op.input_gamma
    del decoder
    projected = op.projection(decoder_inp)
    rng = np.random.default_rng(120432)
    perm = torch.from_numpy(rng.permutation(2048)).cuda()
    sign = torch.from_numpy(rng.choice(np.array([1., -1.], dtype=np.float32), size=len(perm))).cuda()
    h = np.load(root / 'h_fresh.npy', mmap_mode='c')
    rms = np.load(root / 'rms_fresh.npy', mmap_mode='c')
    with np.load(OUT / 'qwen35_fresh.npz') as z:
        docs, ids, acts = (z[k] for k in ('docs', 'j', 'v'))
    with np.load(OLD / 'input_fresh.npz') as z:
        tokens = z['qwen35']
        assert np.array_equal(docs, z['docs']) and np.array_equal(docs, expected)
    assert h.shape == (len(docs), LENGTH, 2048) and rms.shape == (len(docs), LENGTH)
    assert ids.shape == acts.shape == (len(docs), LENGTH, 50) and tokens.shape == (len(docs), LENGTH + 1)
    with np.load(OLD / 'input_build.npz') as z:
        vocab = np.bincount(z['qwen35'][:, :LENGTH].flatten(), minlength=tokens.max() + 1)

    started = perf_counter()
    limit = len(docs) if cap is None else min(cap, len(docs))
    series, diagnostic = {}, {}
    for start in range(0, limit, batch):
        stop = min(start + batch, limit)
        gold = sources(tokens[start:stop], vocab)['repeat_rare20']
        sample, audit = score_batch(op, torch.from_numpy(h[start:stop]).cuda().float(),
                                    torch.from_numpy(rms[start:stop]).cuda().float(),
                                    torch.from_numpy(ids[start:stop].astype(np.int64)).cuda(),
                                    torch.from_numpy(acts[start:stop]).cuda().float(), decoder_inp, projected,
                                    membership, perm, sign, torch.from_numpy(gold).cuda(), check=start == 0)
        diagnostic.update(audit)
        for name, value in sample.items():
            series.setdefault(name, []).append(value)
        if start == 0 or (start // batch) % 60 == 0:
            print('score', stop, limit, f'{perf_counter()-started:.1f}s', diagnostic if start == 0 else '', flush=True)
    raw = {key: np.concatenate(values) for key, values in series.items()}
    raw['docs'] = docs[:limit]
    diagnostic['score_additivity_abs_max'] = float(raw['score_replay_abs_max'].max())
    assert diagnostic['score_additivity_abs_max'] < .001, diagnostic
    assert all(np.isfinite(value).all() for value in raw.values())
    print('checked', limit, int(raw['rare_query_count'].sum()), diagnostic, flush=True)
    if cap is None:
        np.savez_compressed(out / 'qwen35_score_raw.npz', **raw)
        summarize(out, raw)
        details = dict(scored_documents=limit, context_tokens=LENGTH, groups_total=8, groups_selected_at_most=2,
                       common_members=int(shared.sum()), rare_queries=int(raw['rare_query_count'].sum()),
                       rare_documents=int(np.count_nonzero(raw['rare_query_count'])),
                       native_replay_tv=float(parity['weight_mean_tv']), bootstrap_documents=600,
                       retrieval='Matching earlier positions after same prior bigram and actual next token. Discovery target count 1–20.',
                       split_softmax='Same frozen Q/K scales. Common self-score gets half the mass when specialists are available. The query selects two available specialist groups by coefficient-square mass, then combines their own softmaxes by relative mass.',
                       decomposition='Common-involved takes all bilinear pairs with Common, including Common/remainder. Within/cross are equal/different specialist pairs. Residual-involved takes all remaining pairs with leftover unassigned features, decoder bias, SAE reconstruction error and BF16 input rounding.',
                       matched_random='Fixed signed coordinate permutation at normalized L15 input, conserving Common vector norm per token. Apply the same saved token RMS and native projected Q/K RMS scales.',
                       rms_ratio='sqrt(sum squared centered component logits / sum squared centered native logits), over causally visible keys. Projection uses dot(component,native)/squared norm(native).',
                       run_seconds=perf_counter() - started, **diagnostic)
        (out / 'qwen35_details.json').write_text(json.dumps(details, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--cap', type=int)
    options = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    with GPU_LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(options.batch, options.cap)
