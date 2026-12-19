"""Measure cross-document transfer of independent last-layer expert updates."""
import argparse
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from e1_model import merge_heads
import e32_sparse as sparse
import e36_deploy
import e53_intervene


report, trainer, nr = e36_deploy.report, e36_deploy.trainer, e36_deploy.nr
data = trainer.data
TAG = 'e53d'
START, STOP, BLOCK, FIT_BLOCKS, BATCH = 567138, 575330, 128, 32, 16
SEED, CANDIDATES, STEP_SIZE, RIDGE = 56021, 8, .01, .001
DOC, POS, EXPERT, GROUP, TAIL, INPUT, TARGET = range(7)
SITE_FIELDS = ('doc_line', 'offset', 'expert', 'target_group', 'input_tail', 'input_id', 'target_id')
BASE_SITE = ('p', 'f_norm', 'position_fraction', 'entropy')
EXTRA_SITE = ('mass', 'peak', 'cue', 'D_norm', 'U_norm')
BASE = ('cos_z', 'cos_x', 'cos_f', 'cos_router', *(f'{side}_{key}' for side in ('a', 'b') for key in BASE_SITE))
PLUS = (*BASE, 'cos_D', 'cos_U', *(f'{side}_{key}' for side in ('a', 'b') for key in EXTRA_SITE))


def source_candidates(a, b, rng):
    eligible = np.flatnonzero((a[:, EXPERT:TAIL + 1] == b[EXPERT:TAIL + 1]).all(axis=1)
                              & (a[:, INPUT] != b[INPUT]) & (a[:, TARGET] != b[TARGET]))
    docs = np.unique(a[eligible, DOC])
    if len(docs) < CANDIDATES:
        return None, len(docs)
    chosen = rng.choice(docs, CANDIDATES, replace=False)
    return np.array([rng.choice(eligible[a[eligible, DOC] == doc]) for doc in chosen]), len(docs)


@torch.no_grad()
def sample_batch(active, words, groups, line, side, rng, device):
    base = active.base
    layer = base.layers[-1]
    tokens = trainer.ids(words[:, :-1], device)
    capture = {}
    soft_read = sparse.soft_read

    def observe_read(attention, values, normalized, gate, rule, match, *, training):
        y = soft_read(attention, values, normalized, gate, rule, match, training=training)
        if gate is active.adapters[-1]:
            p, mass, cue = match
            shifted = F.pad(merge_heads(values).float()[:, 1:], (0, 0, 0, 1))
            capture.update(D=torch.bmm(p, shifted) - mass.unsqueeze(-1) * merge_heads(attention.float()),
                           U=merge_heads(y - attention), mass=mass, peak=p.amax(-1), cue=cue)
        return y

    with (patch.object(sparse, 'soft_read', observe_read),
          layer.norm2.register_forward_hook(lambda _, args, out: capture.update(x=out)),
          base.final_norm.register_forward_pre_hook(lambda _, args: capture.update(h=args[0])),
          base.tok_emb.register_forward_hook(lambda _, args, out: capture.update(z=out))):
        out = sparse.forward(active, tokens, trace=True)
    eligible = data.test_masks(words, groups, batch=BATCH)['tail_first'] & (capture['mass'].cpu().numpy() >= .1)
    eligible[:, :8] = False
    sampled = []
    for doc, row in enumerate(eligible):
        positions = np.flatnonzero(row)
        sampled.extend((doc, int(t)) for t in rng.choice(positions, min(len(positions), 4 if side == 'A' else 1),
                                                         replace=False))
    doc, t = np.asarray(sampled, dtype=np.int64).reshape(-1, 2).T
    di = torch.as_tensor(doc, device=device)
    ti = torch.as_tensor(t, device=device)
    expert = out['routes'][-1, di, ti, 0]
    p = out['weights'][-1, di, ti, 0]
    x = capture['x'][di, ti]
    f = x.new_empty((len(doc), layer.expert_w2.shape[1]))
    for e in expert.unique().tolist():
        mask = expert == e
        f[mask] = F.gelu(x[mask] @ layer.expert_w1[e])
    target = words[doc, t + 1]
    token = words[doc, t]
    site = np.column_stack((line + doc, t, expert.cpu().numpy(), groups[target], groups[token] >= 2,
                            token, target)).astype(np.int64)
    result = {key: value[di, ti] for key, value in capture.items()}
    result.update(f=f, router=F.linear(x, layer.router.weight), p=p, position_fraction=ti.float() / data.SPAN)
    return site, result, int(eligible.sum())


def readout(base, h):
    return base.lm_head(base.final_norm(h))


def losses(base, h, target):
    return F.cross_entropy(readout(base, h), target, reduction='none')


def site_gradients(base, hidden, targets):
    ce, grad, entropy = [], [], []
    for h, y in zip(hidden.split(BATCH), targets.split(BATCH), strict=True):
        h = h.detach().requires_grad_(True)
        logits = readout(base, h)
        loss = F.cross_entropy(logits, y, reduction='none')
        grad.append(torch.autograd.grad(loss.sum(), h)[0])
        ce.append(loss.detach())
        logp = logits.detach().log_softmax(-1)
        entropy.append(-(logp.exp() * logp).sum(-1))
    return torch.cat(ce), torch.cat(grad), torch.cat(entropy)


def moved_hidden(h_b, f_b, p_b, f_a, g_a):
    return h_b - STEP_SIZE * (p_b * (f_b * f_a).sum(-1)).unsqueeze(-1) * g_a


def check_explicit_update(base, w2, a, b, y_a, y_b, predicted):
    h_a, f_a, p_a = a
    h_b, f_b, p_b = b
    w2 = w2.detach()
    weight = w2.clone().requires_grad_(True)
    h = h_a + p_a * (f_a @ weight - f_a @ w2)
    dw, = torch.autograd.grad(losses(base, h.unsqueeze(0), y_a), weight)
    with torch.no_grad():
        displacement = -STEP_SIZE * (dw / dw.norm())
        updated = w2 + displacement
        actual_h = h_b + p_b * ((f_b @ updated) - (f_b @ w2))
        actual = losses(base, actual_h.unsqueeze(0), y_b)
        torch.testing.assert_close(displacement.norm(), w2.new_tensor(STEP_SIZE))
        torch.testing.assert_close(actual, predicted, atol=3e-6, rtol=2e-6)
    return dict(explicit_after=float(actual), analytic_after=float(predicted), frobenius=float(displacement.norm()))


def measure_pairs(active, site, values, source, target, out, explicit):
    base = active.base
    device = values['h'].device
    used, reverse = np.unique(np.concatenate((source.ravel(), target)), return_inverse=True)
    source = torch.as_tensor(reverse[:source.size].reshape(source.shape), device=device)
    target = torch.as_tensor(reverse[source.numel():], device=device)
    site = site[used]
    values = {key: value[used.tolist()] for key, value in values.items()}
    y = torch.as_tensor(site[:, TARGET], device=device)
    ce, gradient, values['entropy'] = site_gradients(base, values['h'], y)
    with torch.no_grad():
        f_norm, g_norm = values['f'].norm(dim=-1), gradient.norm(dim=-1)
        zero = (f_norm == 0) | (g_norm == 0)
        if zero.any():
            flags = zero.cpu().numpy()
            nr.write_csv(out / 'zero_gradient.csv', [dict(zip(SITE_FIELDS, row.tolist(), strict=True),
                         f_norm=f, g_norm=g) for row, f, g in zip(site[flags], f_norm[zero].tolist(),
                                                                  g_norm[zero].tolist(), strict=True)])
            raise AssertionError('Zero W2 gradient at a retained endpoint')
        f_unit, g_unit = values['f'] / f_norm[:, None], gradient / g_norm[:, None]
        values.update(f_norm=f_norm, D_norm=values['D'].norm(dim=-1), U_norm=values['U'].norm(dim=-1))
        a, b = source, target[:, None].expand_as(source)
        cosine = lambda key: F.cosine_similarity(values[key][a], values[key][b], dim=-1)
        pair_features = ([cosine(key) for key in ('z', 'x', 'f', 'router')]
                         + [values[key][side] for side in (a, b) for key in BASE_SITE]
                         + [cosine('D'), cosine('U')]
                         + [values[key][side] for side in (a, b) for key in EXTRA_SITE])
        updated = moved_hidden(values['h'][b], values['f'][b], values['p'][b], f_unit[a], g_unit[a])
        after = torch.cat([losses(base, h, label) for h, label in zip(updated.flatten(0, 1).split(BATCH),
                           y[b].flatten().split(BATCH), strict=True)]).reshape_as(a)
        g_cos = (g_unit[a] * g_unit[b]).sum(-1)
        w2_cos = g_cos * (f_unit[a] * f_unit[b]).sum(-1)
        result = dict(features=torch.stack(pair_features, dim=-1).cpu().numpy(),
                      gain=(ce[b] - after).cpu().numpy(), g_cos=g_cos.cpu().numpy(), w2_cos=w2_cos.cpu().numpy(),
                      zero_D=(values['D_norm'] == 0).cpu().numpy(), zero_U=(values['U_norm'] == 0).cpu().numpy(),
                      used_sites=site)
    if explicit:
        i, j = int(a[0, 0]), int(b[0, 0])
        endpoints = [tuple(values[key][k] for key in ('h', 'f', 'p')) for k in (i, j)]
        expert = int(site[i, EXPERT])
        result['explicit'] = dict(a=site[i].tolist(), b=site[j].tolist(), **check_explicit_update(
            base, base.layers[-1].expert_w2[expert], *endpoints, y[i:i + 1], y[j:j + 1], after[0, 0:1]))
    return result


def predict_ridge(features, gain, fit):
    x = features[fit].reshape(-1, features.shape[-1]).astype(np.float64)
    y = gain[fit].reshape(-1).astype(np.float64)
    mean, intercept = x.mean(axis=0), float(y.mean())
    live = np.ptp(x, axis=0) != 0
    scale = x[:, live].std(axis=0)
    design = (x[:, live] - mean[live]) / scale
    n = len(y)
    coef = np.linalg.solve(design.T @ design / n + RIDGE * np.eye(int(live.sum())),
                           design.T @ (y - intercept) / n)
    prediction = intercept + ((features[..., live] - mean[live]) / scale) @ coef
    return prediction, dict(columns=np.flatnonzero(live).tolist(), mean=mean[live].tolist(),
                            scale=scale.tolist(), coefficients=coef.tolist(), intercept=intercept, fit_pairs=n)


def policy_results(gain, scores):
    """Return per-B gains and positive indicators, integrating random selection over the pool."""
    outcomes = {'random': (gain.mean(axis=1, dtype=np.float64), (gain > 0).mean(axis=1),
                           np.full(len(gain), -1, dtype=np.int64))}
    for name, score in scores.items():
        choice = score.argmax(axis=1)
        chosen = gain[np.arange(len(gain)), choice]
        outcomes[name] = (chosen, chosen > 0, choice)
    return outcomes


def held_tables(block, gain, scores):
    outcomes = policy_results(gain, scores)
    held = block >= FIT_BLOCKS
    n = int(held.sum())
    assert n > 0
    summary = [dict(policy=name, n_b=n, mean_gain=float(values[held].mean(dtype=np.float64)),
                    positive_fraction=float(positive[held].mean())) for name, (values, positive, _) in outcomes.items()]
    diff = outcomes['plus'][0].astype(np.float64) - outcomes['base'][0]
    paired = []
    for k in range(FIT_BLOCKS, 2 * FIT_BLOCKS):
        values = diff[block == k]
        paired.append(dict(block=k, n_b=len(values), sum_plus_minus_base=float(values.sum()),
                           mean_plus_minus_base=float(values.mean()) if len(values) else None))
    return outcomes, summary, paired


def collect(active, words, groups, out, device):
    rng = np.random.default_rng(SEED)
    pairs, denominators, sampled = [], [], []
    explicit = None
    for block, rows in enumerate(words.reshape(-1, BLOCK, data.SPAN + 1)):
        sites, features, eligible = [], [], {'A': 0, 'B': 0}
        for start in range(0, BLOCK, BATCH):
            side = 'A' if start < BLOCK // 2 else 'B'
            site, values, count = sample_batch(active, rows[start:start + BATCH], groups,
                                               START + block * BLOCK + start, side, rng, device)
            sites.append(site)
            features.append(values)
            eligible[side] += count
        a_count = sum(map(len, sites[:BLOCK // (2 * BATCH)]))
        site = np.concatenate(sites)
        a_indices, b_indices = [], []
        for j, b in enumerate(site[a_count:], a_count):
            picked, n_docs = source_candidates(site[:a_count], b, rng)
            sampled.append(dict(block=block, side='B', **dict(zip(SITE_FIELDS, b.tolist(), strict=True)),
                                available_source_docs=n_docs, retained=picked is not None))
            if picked is not None:
                a_indices.append(picked)
                b_indices.append(j)
        sampled.extend(dict(block=block, side='A', **dict(zip(SITE_FIELDS, a.tolist(), strict=True)),
                            available_source_docs=None, retained=None) for a in site[:a_count])
        totals = dict(block=block, split='fit' if block < FIT_BLOCKS else 'held', eligible_a=eligible['A'],
                      eligible_b=eligible['B'], sampled_a=a_count, sampled_b=len(site) - a_count,
                      dropped_b=len(site) - a_count - len(b_indices), retained_b=len(b_indices),
                      pairs=len(b_indices) * CANDIDATES, zero_D_sites=0, zero_U_sites=0)
        denominators.append(totals)
        if b_indices:
            a, b = np.stack(a_indices), np.asarray(b_indices)
            values = {key: torch.cat([batch[key] for batch in features]) for key in features[0]}
            measured = measure_pairs(active, site, values, a, b, out, explicit is None)
            if explicit is None:
                explicit = measured['explicit']
            for key in ('zero_D', 'zero_U'):
                totals[f'{key}_sites'] = int(measured[key].sum())
            pairs.append(dict(block=np.full(len(b), block), a=site[a], b=site[b],
                              **{key: measured[key] for key in ('features', 'gain', 'g_cos', 'w2_cos')}))
    assert len(denominators) == 2 * FIT_BLOCKS and explicit is not None
    return {key: np.concatenate([item[key] for item in pairs]) for key in pairs[0]}, denominators, sampled, explicit


def run(tag):
    import engine
    import universal as u

    assert tag.isidentifier() and tag != TAG
    started = perf_counter()
    out = u.ROOT / 'analysis' / tag
    out.mkdir(parents=True, exist_ok=False)
    code = e53_intervene.snapshot(out, u)
    script = Path(__file__).resolve()
    for path in (script, script.with_name('test_e56_transfer.py')):
        code[str(path)] = u.sha(path)
        shutil.copyfile(path, out / 'src' / path.name)
    arm = report.open_arm(u, TAG)
    cfg = arm['cfg']
    assert (cfg['corpus'], cfg['mode'], cfg['reuse_gate'], cfg['ffn_execution']) == (
        'dclm_e2e', 'continuous', 'soft_detach', 'selected')
    upstream = {}
    report.verify_inputs(u, arm, upstream)
    train, index, groups = report.load_corpus(u, arm)
    lo, hi = trainer.E2E_RANGES['e2e_dev']
    assert lo <= START < STOP <= hi
    assert all(end <= START or STOP <= begin for begin, end in
               (arm['stream'][key]['span'] for key in ('train', 'test')))
    words, documents = train[START:STOP], index[START:STOP]
    assert words.shape == (STOP - START, data.SPAN + 1) and words.dtype == np.uint16
    kept, disjoint = data.disjoint_documents(train[:START], index[:START], {'sample': (words, documents)})
    assert len(kept['sample']) == len(words), disjoint
    source_digest = u.digest(words, documents)
    del kept
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    active, binding = e36_deploy.load_mix(u, engine, arm)
    fingerprint = engine.fingerprint(active)
    for parameter in active.parameters():
        assert parameter.dtype == torch.float32
        parameter.requires_grad_(False)
    with torch.autocast('cuda', enabled=False):
        pairs, counts, sampled, explicit = collect(active, words, groups, out, device)
    assert engine.fingerprint(active) == fingerprint
    fit = pairs['block'] < FIT_BLOCKS
    assert fit.any() and (~fit).any()
    assert len(pairs['b']) == sum(row['retained_b'] for row in counts)
    a, b = pairs['a'], pairs['b']
    assert not np.intersect1d(np.concatenate((a[fit, :, DOC].ravel(), b[fit, DOC])),
                              np.concatenate((a[~fit, :, DOC].ravel(), b[~fit, DOC]))).size
    gain, x = pairs['gain'], pairs['features']
    base, base_fit = predict_ridge(x[..., :len(BASE)], gain, fit)
    plus, plus_fit = predict_ridge(x, gain, fit)
    scores = dict(max_x=x[..., PLUS.index('cos_x')], max_D=x[..., PLUS.index('cos_D')],
                  max_gradient=pairs['w2_cos'], oracle=gain, base=base, plus=plus)
    outcomes, levels, paired = held_tables(pairs['block'], gain, scores)
    choices = np.stack([item[2] for item in outcomes.values()], axis=-1)
    policy_gain = np.stack([item[0] for item in outcomes.values()], axis=-1)
    np.savez_compressed(out / 'pairs.npz', **pairs, feature_names=PLUS, site_fields=SITE_FIELDS,
                        base_prediction=base, plus_prediction=plus, fit=fit, policies=tuple(outcomes),
                        selected_slot=choices, policy_gain=policy_gain, document_index=documents)
    for name, rows in (('counts', counts), ('sampled_sites', sampled), ('held_policy', levels), ('held_blocks', paired)):
        nr.write_csv(out / f'{name}.csv', rows)
    manifest = arm['root'] / 'manifest.json'
    assert u.sha(manifest) == arm['manifest_sha256'] and u.digest(words, documents) == source_digest
    u.check_files(arm['root'], {'mix.pt': binding['mix_sha256'], 'stream.json': arm['refs']['stream_sha256']})
    nr.verify_upstream(u, upstream, {})
    for filename, digest in code.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    source = dict(run=TAG, manifest=str(manifest), manifest_sha256=arm['manifest_sha256'], config=cfg,
                  references=arm['refs'], mix_fingerprint=fingerprint, **binding)
    settings = dict(command=[sys.executable, *sys.argv], python=sys.version, torch=str(torch.__version__),
                    cuda=torch.version.cuda, numpy=np.__version__, gpu=torch.cuda.get_device_name(device),
                    device=str(device), tf32=False, autocast=False, deterministic=True,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], training_updates=0, batch=BATCH,
                    span=[START, STOP], data_sha256=source_digest, disjoint_audit=disjoint, seed=SEED,
                    block_documents=BLOCK, fit_blocks=FIT_BLOCKS, candidates=CANDIDATES, w2_frobenius=STEP_SIZE,
                    ridge=RIDGE, sampling='Contiguous blocks in archive order. Sample A positions up to four per '
                    'document and B positions up to one. Sample source documents uniformly without replacement '
                    'within each B pool, then sample one eligible A position uniformly in each selected document.',
                    eligibility='Native tail_first target bucket, zero-based offset at least 8 and match mass at '
                    'least 0.1. Source pools require equal primary expert, gold frequency group and input '
                    'frequency bin, plus different input and gold IDs. IDs and gold statistics are audit or '
                    'candidate restrictions only. Ridge predictors use causal features.',
                    outcomes='Gain is full-vocabulary CE before minus CE after one independent normalized W2 '
                    'update. Max_gradient uses the W2 gradient cosine and oracle uses actual gain. Random '
                    'averages gain and positive indicators over all eight candidate slots. Held estimates '
                    'weight each retained B equally. Tied greedy choices use the first slot.',
                    arrays='Pair matrices use retained B by sampled source slot. Features add a final feature '
                    'axis. Site arrays end with site_fields. Policy arrays use retained B by policies. '
                    'selected_slot is zero-based and -1 marks the random expectation. Zero D and U counts '
                    'refer to distinct retained endpoints within each block.')
    summary = dict(settings=settings, source=source, upstream=upstream, code=code,
                   explicit_w2_check=explicit, fits=dict(base=base_fit, plus=plus_fit), held=levels,
                   totals={split: {key: sum(row[key] for row in counts if row['split'] == split)
                                   for key in counts[0] if key not in ('block', 'split')} for split in ('fit', 'held')},
                   wall_seconds=perf_counter() - started)
    u.save(out / 'summary.json', summary)
    u.seal(out, dict(kind='v5_e56_transfer', **summary))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out')
    return run(parser.parse_args(argv).out)


if __name__ == '__main__':
    main()
