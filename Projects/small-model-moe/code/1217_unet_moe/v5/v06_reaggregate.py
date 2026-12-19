"""Audit frozen V06 reads and ensembles on the sealed held documents."""
import argparse
import importlib
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F

import v06_utility as utility
from v06_utility import nr, nt, report, signals, trainer, v06
from pyramid import _disable_autocast


TOLERANCE = 3e-6
TOKEN_CHUNK = 256
DONOR_SEED = 712
FIXED = ('public', 'fixed_1', 'fixed_2', 'fixed_3')
MIXTURES = ('mixture', 'uniform', 'marginal', 'mixture_cycle', 'mixture_shuffled')
HARD = ('hard', 'oracle', 'hard_cycle', 'hard_shuffled')
CONTENT = ('scores', 'attention', 'channels', 'hard_q_only', 'hard_k_only')
POLICIES = ('native', *FIXED, *HARD, *MIXTURES, 'logits', *CONTENT)
RETROSPECTIVE = ('oracle', 'marginal', 'hard_shuffled', 'mixture_shuffled')
REFERENCES = ('public', 'hard', 'mixture')


def project_qk(arm, ctx, q_gain=None, k_gain=None):
    """Apply gains at the arm's training site, then use its native heads and RoPE."""
    if isinstance(arm, trainer.v07.V07) and arm.site == 'projected':
        q, k = arm._query(ctx.F, ctx.G), arm._key(ctx.G)
        q = q if q_gain is None else q * q_gain
        k = k if k_gain is None else k * k_gain
    else:
        q, k = arm._query(ctx.F, ctx.G, q_gain), arm._key(ctx.G, k_gain)
    return tuple(arm._rotary(arm._heads(tensor)) for tensor in (q, k))


def mixed_content(banks, value, pi):
    """Combine matched-route row scores or normalized reads using the query gate."""
    position = torch.arange(value.shape[-2], device=value.device)
    future = position[None, :] > position[:, None]
    fused_scores = 0
    fused_read = 0
    for route, (q, k) in enumerate(banks):
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
        weight = pi[:, None, :, route, None]
        fused_scores = fused_scores + weight * scores
        attention = scores.masked_fill(future, -torch.inf).softmax(-1)
        fused_read = fused_read + weight * (attention @ value)
    return fused_scores.masked_fill(future, -torch.inf).softmax(-1) @ value, fused_read


def selected_content(banks, value, route, *, parts):
    """A selected query uses one route for every visible key in its row."""
    public_q, public_k = banks[0]
    result = 0
    for r, (q, k) in enumerate(banks):
        attended = F.scaled_dot_product_attention(q if parts == 'q' else public_q,
                                                  k if parts == 'k' else public_k, value, is_causal=True)
        result = result + attended.masked_fill((route != r)[:, None, :, None], 0)
    return result


def channel_content(arm, ctx, value, pi):
    # This is the V06 fused read. A key at j uses the gate computed at j.
    gains = arm._gains()
    projected = isinstance(arm, trainer.v07.V07) and arm.site == 'projected'
    fused = 1 + pi @ (gains - 1) if projected else pi @ gains
    q, k = project_qk(arm, ctx, *fused.chunk(2, dim=-1))
    return F.scaled_dot_product_attention(q, k, value, is_causal=True)


def gate_policies(log_gate, shuffled, marginal):
    cycle = log_gate.new_tensor((0, 2, 3, 1), dtype=torch.long)
    inverse = log_gate.new_tensor((0, 3, 1, 2), dtype=torch.long)
    route = v06._route_indices(log_gate)
    actions = dict(hard=route, hard_cycle=cycle[route], hard_shuffled=v06._route_indices(shuffled))
    mixtures = dict(mixture=log_gate, uniform=torch.full_like(log_gate, -math.log(v06.ROUTES)),
                    marginal=marginal.expand_as(log_gate), mixture_cycle=log_gate.index_select(-1, inverse),
                    mixture_shuffled=shuffled)
    return actions, mixtures


def token_metrics(logits, target):
    log_p = logits.log_softmax(-1)
    return -log_p.gather(-1, target[..., None]).squeeze(-1), log_p.amax(-1).exp()


def distribution_metrics(logits, target, actions, mixtures):
    """Reduce one vocabulary chunk at a time. Only position metrics leave the batch."""
    flat_logits = logits.permute(2, 0, 1, 3).flatten(1, 2)
    y = target.flatten()
    action = {name: value.flatten() for name, value in actions.items()}
    log_priors = torch.stack(tuple(mixtures[name].flatten(0, 1) for name in MIXTURES), dim=1)
    metrics = {name: [] for name in (*FIXED, *HARD, *MIXTURES, 'logits')}
    oracle = []
    for block in utility.document_batches(len(y), TOKEN_CHUNK):
        routes = flat_logits[:, block].transpose(0, 1)
        gold = y[block, None, None].expand(-1, v06.ROUTES, 1)
        log_p = routes.log_softmax(-1)
        answer = log_p.gather(-1, gold).squeeze(-1)
        maximum = log_p.amax(-1).exp()
        best = answer.argmax(-1)
        oracle.append(best)
        for r, name in enumerate(FIXED):
            metrics[name].append((-answer[:, r], maximum[:, r]))
        for name, choice in (*((key, value[block]) for key, value in action.items()), ('oracle', best)):
            metrics[name].append((-answer.gather(1, choice[:, None]).squeeze(1),
                                  maximum.gather(1, choice[:, None]).squeeze(1)))
        weights = log_priors[block]
        joint = -(weights + answer[:, None]).logsumexp(-1)
        probabilities = weights.exp()
        confidence = torch.bmm(probabilities, log_p.exp()).amax(-1)
        for r, name in enumerate(MIXTURES):
            loss = math.log(v06.ROUTES) - answer.logsumexp(-1) if name == 'uniform' else joint[:, r]
            metrics[name].append((loss, confidence[:, r]))
        averaged = torch.bmm(probabilities[:, :1], routes).squeeze(1)
        metrics['logits'].append(token_metrics(averaged, y[block]))
    metrics = {name: tuple(torch.cat(column).reshape_as(target) for column in zip(*parts, strict=True))
               for name, parts in metrics.items()}
    return metrics, torch.cat(oracle).reshape_as(target)


@torch.no_grad()
def gate_panel(arm, context_for, rows, batch, device):
    """First pass uses prefixes only. Cache log priors at original coordinates."""
    result = []
    for part in utility.document_batches(len(rows), batch):
        x = nt.ids(rows[part, :-1], device)
        with _disable_autocast(device):
            ctx, features = context_for(x)
            result.append(arm._log_gate(ctx, features).cpu())
    return torch.cat(result)


def allocations(actions, mixtures):
    hard = actions['hard']
    for r, name in enumerate(('native', *FIXED)):
        actions[name] = torch.full_like(hard, max(0, r - 1))
    for name in ('hard_q_only', 'hard_k_only'):
        actions[name] = hard
    weighted = dict(mixtures)
    for name in ('logits', 'scores', 'attention', 'channels'):
        weighted[name] = mixtures['mixture']
    shares = {name: F.one_hot(choice, v06.ROUTES) for name, choice in actions.items()}
    shares.update({name: gate.exp() for name, gate in weighted.items()})
    entropy_gate = dict(weighted, hard=mixtures['mixture'], hard_cycle=mixtures['mixture_cycle'],
                        hard_shuffled=mixtures['mixture_shuffled'], hard_q_only=mixtures['mixture'],
                        hard_k_only=mixtures['mixture'])
    entropy = {name: torch.special.entr(gate.exp()).sum(-1) for name, gate in entropy_gate.items()}
    return shares, entropy


@torch.no_grad()
def score_batch(base, arm, context_for, words, log_gate, shuffled, marginal):
    x, y = words[:, :-1], words[:, 1:]
    with _disable_autocast(x.device):
        ctx, features = context_for(x)
        pred = arm.predict(ctx, features)
        torch.testing.assert_close(pred['log_gate'], log_gate, atol=0, rtol=0)
        assert pred['logits'].dtype == torch.float32
        actions, mixtures = gate_policies(log_gate, shuffled, marginal)
        metrics, actions['oracle'] = distribution_metrics(pred['logits'], y, actions, mixtures)
        del pred
        metrics['native'] = token_metrics(base(x)['logits'], y)
        hard_sparse, _ = token_metrics(arm.top1(ctx, features), y)
        value = arm._value(ctx)
        q_gain, k_gain = arm._gains().chunk(2, dim=-1)
        banks = [project_qk(arm, ctx)]
        banks.extend(project_qk(arm, ctx, q, k) for q, k in zip(q_gain[1:], k_gain[1:], strict=True))
        pi = log_gate.exp()
        score_read, attention_read = mixed_content(banks, value, pi)
        metrics['scores'] = token_metrics(arm._finish(ctx.skip, score_read), y)
        metrics['attention'] = token_metrics(arm._finish(ctx.skip, attention_read), y)
        metrics['channels'] = token_metrics(arm._finish(ctx.skip, channel_content(arm, ctx, value, pi)), y)
        for parts, name in (('q', 'hard_q_only'), ('k', 'hard_k_only')):
            read = selected_content(banks, value, actions['hard'], parts=parts)
            metrics[name] = token_metrics(arm._finish(ctx.skip, read), y)
        shares, entropy = allocations(actions, mixtures)
    return metrics, shares, entropy, hard_sparse


def donor_panel(log_gate, donors):
    """Copy a whole document's gate trace, aligned by query position."""
    return log_gate.index_select(0, donors)


@torch.no_grad()
def score_panel(base, arm, context_for, rows, masks, donors, batch, device):
    log_gate = gate_panel(arm, context_for, rows, batch, device)
    shuffled = donor_panel(log_gate, donors)
    marginal = log_gate.double().exp().mean(dim=0).log().float().to(device)
    sums, confidence, loads, entropy, sparse = [], [], [], [], []
    for part in utility.document_batches(len(rows), batch):
        words = nt.ids(rows[part], device)
        metrics, shares, entropies, hard_sparse = score_batch(
            base, arm, context_for, words, log_gate[part].to(device), shuffled[part].to(device), marginal)
        local = {bucket: masks[bucket][part] for bucket in nr.BUCKETS}

        def reduce(value):
            return nr.document_sums(value.cpu().numpy(), local)

        loss, maximum = (torch.stack([metrics[name][j] for name in POLICIES]) for j in (0, 1))
        assert torch.isfinite(loss).all() and torch.isfinite(maximum).all() and torch.isfinite(hard_sparse).all()
        sums.append(reduce(loss))
        confidence.append(reduce(maximum))
        weight = torch.stack([shares[name] for name in POLICIES])
        loads.append(np.stack([reduce(weight[..., r]) for r in range(v06.ROUTES)], axis=-1))
        entropy.append({name: reduce(value) for name, value in entropies.items()})
        sparse.append(reduce(hard_sparse))
    gate_entropy = {name: np.concatenate([part[name] for part in entropy]) for name in entropy[0]}
    return (np.concatenate(sums, axis=1), np.concatenate(confidence, axis=1),
            np.concatenate(loads, axis=1), gate_entropy, np.concatenate(sparse))


def verify_scores(source, label, sums, loads, sparse):
    cfg, counts = source['cfg'], source['counts']
    mix = cfg['mix']
    position = cfg['eval_steps'].index(mix)
    member = lambda name: report.member(source['root'], source['manifest'], f'{label}/{name}')
    archived = report.read_documents(member('document_sums.npz'), cfg['eval_steps'], counts, source['masks'], v06.ROUTES)
    logged = nr.read_summary(member('summary.csv'))
    mapping = dict(public='public', hard='top1', mixture='mix', uniform='uniform', oracle='oracle')
    totals = counts.sum(0)
    valid = totals > 0
    book = {}
    for policy, original in (*mapping.items(), ('native', 'top1'), ('hard_sparse', 'top1')):
        actual = sparse if policy == 'hard_sparse' else sums[POLICIES.index(policy)]
        reference = source['native'][original][0] if policy == 'native' else archived[original][position]
        actual_total, reference_total = actual.sum(0), reference.sum(0)
        error = (actual_total[valid] - reference_total[valid]) / totals[valid]
        np.testing.assert_allclose(error, 0., atol=TOLERANCE, rtol=0, err_msg=f'{source["tag"]}/{label}/{policy}')
        book[policy] = {bucket: float(delta) for bucket, delta in zip(np.asarray(nr.BUCKETS)[valid], error, strict=True)}
        if policy in mapping:
            for j, bucket in enumerate(nr.BUCKETS):
                row = logged[label, mix, bucket]
                assert int(row['n']) == totals[j]
                report.close(float(row[original + '_nll_sum']), reference_total[j])
    for policy, field in (('hard', 'route_count'), ('oracle', 'best_count')):
        expected = [[int(logged[label, mix, bucket][f'{field}_{r}']) for r in range(v06.ROUTES)] for bucket in nr.BUCKETS]
        np.testing.assert_array_equal(loads[POLICIES.index(policy)].sum(0), expected)
    gate_index = POLICIES.index('mixture')
    for b, bucket in enumerate(nr.BUCKETS):
        if valid[b]:
            expected = [float(logged[label, mix, bucket][f'prior_mean_{r}']) for r in range(v06.ROUTES)]
            np.testing.assert_allclose(loads[gate_index, :, b].sum(0) / totals[b], expected, atol=TOLERANCE, rtol=0)
    for original, shuffled in (('hard', 'hard_shuffled'), ('mixture', 'mixture_shuffled')):
        left, right = (loads[POLICIES.index(name), :, 0].sum(0) for name in (original, shuffled))
        np.testing.assert_allclose(left, right, atol=0 if original == 'hard' else 1e-8, rtol=0)
    return book


def summaries(model, arm, counts, sums, confidence, loads, entropy, variance=None):
    n = counts.sum(0)
    for i, policy in enumerate(POLICIES):
        kind = 'gate_mass' if policy in (*MIXTURES, 'logits', 'scores', 'attention', 'channels') else 'assignment'
        for j, bucket in enumerate(nr.BUCKETS):
            total = float(sums[i, :, j].sum())
            denominator = int(n[j])
            route = loads[i, :, j].sum(0)
            row = dict(model=model, arm=arm, policy=policy, bucket=bucket, n=denominator,
                       documents=int(np.count_nonzero(counts[:, j])), nll_sum=total,
                       nll=total / denominator if denominator else None, load_kind=kind,
                       nondeployable=policy in RETROSPECTIVE,
                       mean_max_confidence=float(confidence[i, :, j].sum()) / denominator if denominator else None,
                       gate_entropy=float(entropy[policy][:, j].sum()) / denominator if denominator and policy in entropy else None,
                       between_model_nll_variance=float(variance[i, j]) if denominator and variance is not None else None)
            row.update({f'action_share_{r}': float(value) / denominator if denominator else None
                        for r, value in enumerate(route)})
            yield row


def paired_rows(arm, sums, counts, draws):
    pairs = [(policy, ref) for policy in POLICIES for ref in REFERENCES if policy != ref]
    pairs.append(('mixture', 'mixture_shuffled'))
    for part in utility.document_batches(len(pairs), report.CONTRAST_BATCH):
        group = pairs[part]
        deltas = np.stack([sums[:, POLICIES.index(left)] - sums[:, POLICIES.index(right)]
                           for left, right in group], axis=2)
        results = nr.bootstrap(deltas, counts, seed=nr.SEED, draws=draws)
        totals = counts.sum(0)
        variance = deltas.sum(1).var(axis=0) / np.where(totals > 0, totals, np.nan) ** 2
        for i, (left, right) in enumerate(group):
            for j, bucket in enumerate(nr.BUCKETS):
                yield dict(arm=arm, policy=left, reference=right, bucket=bucket,
                           between_model_delta_variance=float(variance[i, j]) if totals[j] else None, **next(results))


def copy_sources(out, u):
    names = ('v06_utility', 'v06', 'v07', 'v06_train', 'v06_report', 'v06_signals', 'nat_train', 'nat_data',
             'nat_report', 'nat_gain', 'universal', 'util', 'engine', 'probe_capture', 'per_layer', 'pyramid',
             'joint_query', 'phase_layout', 'sae_collect', 'sae_step', 'topk_sae', 'pair_response', 'text_verify')
    paths = [Path(__file__).resolve(), *(Path(importlib.import_module(name).__file__).resolve() for name in names)]
    assert len({path.name for path in paths}) == len(paths)
    src = out / 'src'
    src.mkdir()
    hashes = {str(path): u.sha(path) for path in paths}
    for path in paths:
        shutil.copyfile(path, src / path.name)
    return paths, hashes


def run(args):
    import engine
    import probe_capture
    import sae_collect
    import universal as u

    assert args.name.isidentifier() and all(name.isidentifier() for name in (*args.runs, *args.arms))
    assert args.name not in args.runs and 'pooled' not in args.runs and len(set(args.runs)) == 4
    assert len(set(args.arms)) == len(args.arms) and 1 <= args.batch <= 16 and args.draws > 0
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    flags = [field for asset in nt.ASSETS for field in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    upstream = {}
    runs = [report.open_run(u, name, upstream) for name in args.runs]
    reference = runs[0]
    fingerprints = {reference['fingerprint']: reference['provenance']}
    for source in runs[1:]:
        report.check_pairing(reference, source, 'analyze', fingerprints)
        fingerprints[source['fingerprint']] = source['provenance']
    report.audit_stream(u, reference['cfg'], reference['refs'], reference['stream'], reference['masks'])
    masks, counts = reference['masks'], reference['counts']
    lo, hi = reference['stream']['test']['span']
    held = np.load(u.ROOT / 'inputs/dclm/train.npy', mmap_mode='r', allow_pickle=False)[lo:hi]
    assert reference['stream']['test']['sha256'] == u.digest(held, masks['index'])
    donors = utility.donor_order(len(held), DONOR_SEED)
    np.testing.assert_array_equal(np.sort(donors.numpy()), np.arange(len(held)))
    assert (donors != torch.arange(len(held))).all()
    np.savez_compressed(out / 'test_masks.npz', **masks, donors=donors.numpy())
    mask_sha = u.sha(out / 'test_masks.npz')
    paths, hashes = copy_sources(out, u)

    torch.cuda.set_device(0)
    device = torch.device('cuda', 0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    seed = reference['cfg']['seed']
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    verification, model_rows = {}, []
    files = {label: [] for label in args.arms}
    for source in runs:
        name, cfg = source['tag'], source['cfg']
        directory = out / name
        directory.mkdir()
        _, sae_dir, spec, inputs = sae_collect.assets(u, cfg, directory)
        assert spec == source['model'] and inputs == source['refs']['inputs']
        nr.verify_upstream(u, inputs, upstream)
        base = probe_capture.load_model(spec)
        assert engine.fingerprint(base) == source['fingerprint']
        encoders = nt.load_encoders(sae_dir, spec, cfg, device, u)
        verification[name] = {}
        for label in args.arms:
            arm, arm_cfg, basis, statistics, mix_sha = utility.load_arm(u, source, label, base, device)
            fingerprint = engine.fingerprint(arm)

            def context_for(x):
                return trainer.make_features(arm, x, arm_cfg['view'], basis, statistics, encoders)

            sums, confidence, loads, entropy, sparse = score_panel(base, arm, context_for, held, masks, donors,
                                                                  args.batch, device)
            error = verify_scores(source, label, sums, loads, sparse)
            assert engine.fingerprint(arm) == fingerprint
            path = directory / f'{label}_document_sums.npz'
            np.savez_compressed(path, line=masks['line'], index=masks['index'], counts=counts, buckets=nr.BUCKETS,
                                policies=POLICIES, nll_sums=sums, confidence_sums=confidence, loads=loads,
                                entropy_policies=tuple(entropy), entropy_sums=np.stack(tuple(entropy.values())),
                                sparse_hard_nll_sums=sparse)
            files[label].append(path)
            model_rows.extend(summaries(name, label, counts, sums, confidence, loads, entropy))
            verification[name][label] = dict(step=cfg['mix'], mix_sha256=mix_sha, arm_fingerprint=fingerprint,
                                             arm=arm_cfg, archived_masks_sha256=source['refs']['test_masks_sha256'],
                                             bucket_nll_errors=error, archived_loads_verified=True)
            del arm, basis, statistics
        assert engine.fingerprint(base) == source['fingerprint']
        del base, encoders
        print(name, 'verified and scored', flush=True)

    pooled_rows, contrasts = [], []
    for label, members in files.items():
        by_model, confidence, loads, entropy = [], [], [], []
        for path in members:
            with np.load(path, allow_pickle=False) as saved:
                by_model.append(saved['nll_sums'])
                confidence.append(saved['confidence_sums'])
                loads.append(saved['loads'])
                entropy.append(dict(zip(saved['entropy_policies'], saved['entropy_sums'], strict=True)))
        sums = np.stack(by_model)
        total_n = counts.sum(0)
        variance = sums.sum(2).var(axis=0) / np.where(total_n > 0, total_n, np.nan) ** 2
        mean_entropy = {name: np.mean([entry[name] for entry in entropy], axis=0) for name in entropy[0]}
        pooled_rows.extend(summaries('pooled', label, counts, sums.mean(0), np.mean(confidence, axis=0),
                                     np.mean(loads, axis=0), mean_entropy, variance))
        contrasts.extend(paired_rows(label, sums, counts, args.draws))
    nr.write_csv(out / 'model_summary.csv', model_rows)
    nr.write_csv(out / 'summary.csv', pooled_rows)
    nr.write_csv(out / 'paired.csv', contrasts)
    u.save(out / 'verification.json', verification)
    settings = dict(options=vars(args), command=[sys.executable, *sys.argv], numpy=np.__version__,
                    torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                    dtype='float32', tf32=False, deterministic=True, cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                    stream=reference['stream'], masks_sha256=mask_sha, donor_seed=DONOR_SEED,
                    replay_bucket_atol=TOLERANCE, bootstrap_seed=nr.SEED, bootstrap_draws=args.draws,
                    bootstrap='Fixed models. Average model document sums first. Resample shared documents in sync and divide by the sampled bucket token count. Percentile 95% intervals omit empty-bucket draws.',
                    variance='Population variance over four observed model means or contrasts.',
                    controls='The private swap maps 1 to 2 to 3 to 1. Hard applies the swap after native tie-breaking. A shared seeded donor cycle preserves the full-panel gate and hard-load marginals at every position. Target-defined bucket loads may change. Marginal is the arithmetic mean gate probability across held documents at that position.',
                    aggregation='Probability uses normalized vocabulary distributions. Logits uses raw vocabulary scores. Scores mixes pre-softmax matched-route QK rows. Attention mixes attended shared-V vectors. Both finish once. Channels applies each token gate to its own Q and K gains. Hard Q/K ablations select a bank per query and use that bank over all visible keys.',
                    diagnostics='Confidence is mean maximum vocabulary probability. Load shares are hard assignments or effective per-route gate mass as labeled. Entropy is in nats for policies that receive a gate distribution. A document-sum row uses the original bucket mask.')
    u.save(out / 'settings.json', settings)
    for source in runs:
        u.check_files(source['root'], source['manifest']['files'])
        assert u.sha(Path(source['provenance']['path'])) == source['provenance']['sha256']
    nr.verify_upstream(u, upstream, {})
    assert u.sha(receipt) == receipt_sha and u.sha(out / 'test_masks.npz') == mask_sha
    assert all(u.sha(path) == u.sha(out / 'src' / path.name) == hashes[str(path)] for path in paths)
    u.seal(out, dict(kind='v5_v06_reaggregate', runs={item['tag']: item['provenance'] for item in runs},
                     upstream=upstream, access_sha256=receipt_sha, sources=hashes, verification=verification,
                     settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('runs', nargs=4)
    parser.add_argument('--arms', nargs='+', required=True)
    parser.add_argument('--draws', type=int, default=nr.DRAWS)
    parser.add_argument('--batch', type=int, default=16)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
