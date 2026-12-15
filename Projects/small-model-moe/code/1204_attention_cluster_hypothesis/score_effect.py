"""Intervene on native pre-softmax scores, with a causal repeated-context readout."""
import argparse
import fcntl
import json
import sys
from pathlib import Path

import numpy as np
import torch

from attention_inputs import rotate
from panel import GPU_LOCK, LENGTH, OUT

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '1203_qwen_representation_hypothesis'))
from group_frequency import save
from group_score import buckets, shuffle


class Operator:
    def __init__(self, payload):
        self.__dict__.update(payload)
        self.allowed = torch.ones((LENGTH, LENGTH), device='cuda', dtype=torch.bool).tril()
        self.widths = (self.heads * self.dim, self.keys * self.dim)
        self.n_visible = self.allowed.sum(-1, keepdim=True)
        self.weights = torch.cat((self.wq, self.wk), dim=0)

    def projection(self, h):
        return h @ self.weights.T

    def prepare(self, values):
        q, k = values.split(self.widths, dim=-1)
        return (q.unflatten(-1, (self.heads, self.dim)), k.unflatten(-1, (self.keys, self.dim)))

    def normalization(self, values):
        return [torch.rsqrt(v.square().mean(-1, keepdim=True) + self.eps) for v in self.prepare(values)]

    def qk(self, values, scaler):
        q, k = [rotate((v * s * g).transpose(-3, -2), self.cos, self.sin)
                for v,s,g in zip(self.prepare(values), scaler, (self.q_gamma, self.k_gamma))]
        return q, k.repeat_interleave(self.heads//self.keys, dim=-3)

    def dot(self, q, k):
        return (q @ k.transpose(-2, -1)) * self.scale

    def probability(self, score):
        return score.masked_fill(~self.allowed, -float('inf')).softmax(-1)

    def centered(self, score):
        score = score.masked_fill(~self.allowed, 0)
        mean = score.sum(-1, keepdim=True) / self.n_visible
        return (score - mean).masked_fill(~self.allowed, 0)


def sources(tokens, freq):
    """Label causal key positions containing the next token after a repeated bigram."""
    shape = (len(tokens), LENGTH, LENGTH)
    all_keys = np.zeros(shape, dtype=bool)
    rare = np.zeros_like(all_keys)
    for i, row in enumerate(tokens):
        seen = {}
        for t in range(1, LENGTH):
            context = (int(row[t-1]), int(row[t]))
            response = int(row[t+1])
            key = (context, response)
            earlier = [s for s in seen.get(key, ()) if s <= t-2]
            if earlier:
                all_keys[i, t, earlier] = True
                if 1 <= freq[response] <= 20:
                    rare[i, t, earlier] = True
            seen.setdefault(key, []).append(t+1)
    return {'repeat_any': all_keys, 'repeat_rare20': rare}


def contribution(weights, tok, location, ids, branch, groups, length):
    result = torch.zeros((groups * length, weights.shape[1]), device='cuda')
    index = tok + branch[ids]*length
    result.index_add_(0, index, weights)
    return result.view(groups, *location.shape[:-1], weights.shape[1])


def decode_common(decoder, common, position, ids, coeffs):
    if len(common) == 0:
        return torch.zeros((*position.shape[:-1], decoder.shape[-1]), device='cuda')
    chosen = torch.isin(ids, common)
    ix = torch.full((len(decoder),), -1, device='cuda', dtype=torch.long)
    ix[common] = torch.arange(len(common), device='cuda')
    dense = torch.zeros((position.shape[0]*position.shape[1], len(common)), device='cuda')
    dense.index_put_((position[chosen], ix[ids[chosen]]), coeffs[chosen], accumulate=True)
    return (dense @ decoder[common]).view(*position.shape[:-1], -1)


def combine(operator, branch_scores, group_energy):
    available = group_energy.topk(2, dim=0).indices
    gate = torch.zeros_like(group_energy).scatter_(0, available, 1.)
    chosen = group_energy * gate
    den = chosen.sum(0, keepdim=True)
    specialized = .5 * (den > 0)
    mix = torch.cat((chosen / den.clamp_min(1e-10) * specialized, 1. - specialized), dim=0)
    weight = mix[:, :, None, :, None]
    return (operator.probability((weight * branch_scores).sum(0)),
            (weight * operator.probability(branch_scores)).sum(0))


def contrast(x, y):
    return (.5 * (x - y).abs().sum(-1))[..., 1:].mean(dim=(-2, -1))


def score_batch(op, h, ids, a, decoder, projected, memberships, common, perm, sign, targets):
    order = torch.arange(ids.numel()//ids.shape[-1], device='cuda').reshape(*ids.shape[:-1], 1).expand_as(ids)
    main = memberships['fitted']
    all_count = 9
    accepted = (a > 0) & (main[ids] >= 0)
    feature = ids[accepted]
    token = order[accepted]
    values = projected[feature] * a[accepted][:, None]
    h_common = decode_common(decoder, common, order, ids, a)
    native = op.projection(h)
    scaler = op.normalization(native)
    q, k = op.qk(native, scaler)
    original_score = op.dot(q, k)
    original = op.probability(original_score)
    out = {}
    probabilities = {'native': original}
    for contrast_name, branch in memberships.items():
        pieces = contribution(values, token, order, feature, branch, all_count, h.shape[0]*h.shape[1])
        qq, kk = op.qk(pieces, scaler)
        branch_scores = op.dot(qq, kk)
        group_energy = torch.zeros((all_count*h.shape[0]*h.shape[1],), device='cuda')
        group_energy.index_add_(0, token + branch[feature]*(h.shape[0]*h.shape[1]), a[accepted].square())
        group_energy = group_energy.view(all_count, h.shape[0], h.shape[1])
        probabilities[f'{contrast_name}_one'], probabilities[f'{contrast_name}_separate'] = combine(
            op, branch_scores, group_energy[:-1])
        if contrast_name != 'fitted':
            continue
        r = op.projection(h - h_common)
        diff_center = op.centered(original_score - op.dot(q - qq[-1], k - kk[-1]))
        across_center = op.centered(op.dot(qq[:-1].sum(0), kk[:-1].sum(0)) - branch_scores[:-1].sum(0))
        native_center = op.centered(original_score)
        op_dims = (-3, -2, -1)
        native_energy = native_center.square().sum(op_dims)
        out.update(logit_common_energy=diff_center.square().sum(op_dims), logit_native_energy=native_energy,
                   logit_common_inner=(diff_center * native_center).sum(op_dims),
                   logit_cross_cluster_energy=across_center.square().sum(op_dims),
                   common_residual_norm_ratio=h_common.norm(dim=-1).sum(-1)/h.norm(dim=-1).sum(-1).clamp_min(1e-7))
        ablate = op.probability(op.dot(q - qq[-1], k - kk[-1]))
        recomputed = op.probability(op.dot(*op.qk(r, op.normalization(r))))
        qr, kr = op.qk(op.projection(h_common[..., perm] * sign), scaler)
        matched = op.probability(op.dot(q - qr, k - kr))
        probabilities.update(common_remove_fixednorm=ablate, common_remove_renorm=recomputed, normmatched_remove=matched)
        out['common_qk_project_replay_max'] = (pieces[-1] - op.projection(h_common)).abs().flatten(1).max(1).values
    for name, p in probabilities.items():
        if name != 'native':
            out[f'{name}__native_tv'] = contrast(original, p)
        for cohort, keys in targets.items():
            if name == 'native':
                out[f'{cohort}__n_queries'] = keys.any(-1).sum(-1)
            out[f'{name}__{cohort}__prob_sum'] = (p * keys[:, None]).sum((-2, -1)).mean(-1)
            indices = p.argmax(-1, keepdim=True)
            gold = keys[:, None].expand(-1, p.shape[1], -1, -1).gather(-1, indices).squeeze(-1)
            out[f'{name}__{cohort}__top1_sum'] = gold.sum(-1).float().mean(-1)
    return {key: v.cpu().numpy() for key, v in out.items()}


def summarize(arm, out, raw):
    rng = np.random.default_rng(120431)
    n = len(raw['docs'])
    weights = rng.poisson(1, (600, n)).astype(np.float32)
    rows = []

    def add(name, numerator, denominator, transform=lambda x: x):
        denom = denominator.sum()
        if denom <= 0:
            return
        sampled = transform((weights @ numerator) / (weights @ denominator).clip(1e-10))
        lo, hi = np.quantile(sampled, [.025,.975])
        rows.append(dict(model=arm, metric=name, estimate=float(transform(numerator.sum()/denom)),
                         lo=float(lo), hi=float(hi), denominator=float(denom),
                         documents=int((denominator > 0).sum())))

    ones = np.ones(n, dtype=np.float32)
    for key, value in raw.items():
        if key.endswith('__native_tv') or key == 'common_residual_norm_ratio':
            add(key, value, ones)
        if key.endswith('_sum'):
            cohort = key.split('__')[1]
            add(key, value, raw[f'{cohort}__n_queries'])
    add('common_centered_logit_rms_relative', raw['logit_common_energy'], raw['logit_native_energy'], np.sqrt)
    add('noncommon_cross_cluster_logit_rms_relative', raw['logit_cross_cluster_energy'], raw['logit_native_energy'], np.sqrt)
    add('common_centered_logit_signed_projection', raw['logit_common_inner'], raw['logit_native_energy'])
    add('common_tv_minus_normmatched', raw['common_remove_fixednorm__native_tv'] - raw['normmatched_remove__native_tv'], ones)
    for cohort in ('repeat_any', 'repeat_rare20'):
        den = raw[f'{cohort}__n_queries']
        for key in ('prob_sum', 'top1_sum'):
            score = lambda arm: raw[f'{arm}__{cohort}__{key}']
            for first, second in [('fitted_separate', 'fitted_one'), ('fitted_separate', 'random_separate'),
                                  ('fitted_separate', 'native'), ('common_remove_fixednorm','native'),
                                  ('common_remove_fixednorm','normmatched_remove')]:
                add(f'{first}_minus_{second}__{cohort}__{key}', score(first)-score(second), den)
    save(out / f'{arm}_score_results.csv', rows)


@torch.inference_mode()
def run(arm, batch, cap):
    root = OUT / arm
    out = OUT / 'attention'; out.mkdir(exist_ok=True)
    with np.load(OUT / 'routing' / 'groups8' / f'{arm}_labels.npz') as z:
        fit, common, freq, energy = z['token_ppmi'], z['shared'], z['event_counts'], z['feature_energy']
        expected = z['holdout_docs']
    rng = np.random.default_rng(120432)
    chance = shuffle(fit, buckets(np.flatnonzero(fit >= 0), freq, energy), rng)
    memberships = {}
    for name, membership in [('fitted',fit), ('random',chance)]:
        assert not (membership[common] >= 0).any()
        membership[common] = 8
        memberships[name] = torch.from_numpy(membership.astype(np.int64)).cuda()
    common_ids = torch.from_numpy(np.flatnonzero(common)).cuda()
    op = Operator(torch.load(root/'attention_operator.pt', map_location='cuda', weights_only=True))
    scale = torch.load(root/'sae.pt', map_location='cpu', weights_only=True)['scale']
    decoder = torch.from_numpy(np.load(OUT/f'{arm}_decoder.npy')).cuda() * scale.cuda()
    projected = op.projection(decoder)
    perm = torch.from_numpy(rng.permutation(decoder.shape[-1])).cuda()
    sign = torch.from_numpy(rng.choice(np.array([1.,-1.], dtype=np.float32), size=len(perm))).cuda()
    h = np.load(root/'h_fresh.npy', mmap_mode='c')
    with np.load(OUT/f'{arm}_fresh.npz') as z:
        docs, ids, val = [z[k] for k in ('docs','j','v')]
    with np.load(OUT/'input_fresh.npz') as z:
        tokens = z[arm]
        assert np.array_equal(docs,z['docs']) and np.array_equal(docs,expected)
    with np.load(OUT/'input_build.npz') as z:
        vocab = np.bincount(z[arm][:, :LENGTH].flatten(), minlength=tokens.max()+1)
    limit = len(docs) if cap is None else min(cap, len(docs))
    series = {}
    for start in range(0,limit,batch):
        stop = min(start+batch, limit)
        batch_results = score_batch(op, torch.from_numpy(h[start:stop]).cuda().float(),
                                    torch.from_numpy(ids[start:stop].astype(np.int64)).cuda(),
                                    torch.from_numpy(val[start:stop]).cuda(), decoder, projected,
                                    memberships, common_ids, perm, sign,
                                    {key: torch.from_numpy(v).cuda() for key,v in sources(tokens[start:stop],vocab).items()})
        for key,value in batch_results.items():
            series.setdefault(key, []).append(value)
        if start == 0 or (start//batch) % 100 == 0:
            assert all(np.isfinite(value).all() for value in batch_results.values())
            print(arm, start, limit, flush=True)
    raw = {key: np.concatenate(values) for key,values in series.items()}
    raw['docs'] = docs[:limit]
    replay = raw['common_qk_project_replay_max']
    assert np.max(replay) < .02, np.max(replay)
    assert all(np.isfinite(value).all() for value in raw.values())
    for cohort in ('repeat_any', 'repeat_rare20'):
        n = raw[f'{cohort}__n_queries']
        print(arm, cohort, int(n.sum()), int((n > 0).sum()), flush=True)
    if cap is None:
        np.savez_compressed(out/f'{arm}_score_raw.npz', **raw)
        summarize(arm, out, raw)
        (out/f'{arm}_details.json').write_text(json.dumps(dict(
            scored_documents=limit, context_tokens=LENGTH, groups_selected_at_most=2, groups_total=8,
            common_members=len(common_ids), matched_random_seed=120432,
            common_projected_decomposition_max_error=float(replay.max()),
            judge='Probability on earlier key positions with the same prior bigram and actual next-token identity. Rare cohort: target token occurred 1–20 times in independent discovery prefixes.',
            branch='C×C and group-specific G×G scores. The same Q/K normalization scales from frozen native attention are held in each term. Query active group coefficient squares choose at most 2 groups. The common branch and the specialized branches share equal total mass when both are available.',
            perturbation='Random sign-permutation of common uses the identical per-token hidden-vector norm. Drop common both with fixed original head normalizers and with recalculated normalizers.'), indent=2)+'\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--arm', choices=('qwen3','qwen35'), required=True)
    cli.add_argument('--batch', type=int, default=16)
    cli.add_argument('--cap', type=int)
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    with GPU_LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.arm, args.batch, args.cap)
