"""Keep coarse attention mass while changing the conditional read within each group."""
import argparse
from itertools import islice
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from pyramid import _disable_autocast
import v15_exchange as exchange


trainer, report, nr, nt = exchange.trainer, exchange.report, exchange.nr, exchange.nt
MIX, END, BATCH, LENGTH, DOCUMENTS = exchange.MIX, exchange.END, exchange.BATCH, exchange.LENGTH, exchange.DOCUMENTS
GROUPS = ('old', 'random', 'old_soft', 'gate', 'freq', 'history')
DIRECTIONS = ('forward', 'reverse')
STAGES = ('mix', 'final')
METHODS = ('public', 'flat', *(f'{group}_{direction}' for group in GROUPS for direction in DIRECTIONS))
RANDOM_SEED = 121711
FLAT_ATOL = 1e-3
FLAT_MEAN_ATOL = 1e-5
ROUTER_ATOL = 1e-4
ROUTER_GAP_EPS = torch.finfo(torch.float32).eps


def random_lookup(vocab, device):
    generator = torch.Generator(device='cpu').manual_seed(RANDOM_SEED)
    return torch.randint(4, (vocab,), generator=generator).to(device)


def memberships(arm, ctx, log_gate, name, token_groups, random_groups):
    """Return key memberships [batch, key, group] from visible tokens and prefix features."""
    if name == 'old_soft':
        return ctx.scores.softmax(dim=-1)
    if name == 'old':
        ids, width = ctx.scores.argmax(dim=-1), ctx.scores.shape[-1]
    elif name == 'random':
        ids, width = random_groups[ctx.tokens], 4
    elif name == 'gate':
        ids, width = log_gate.argmax(dim=-1), log_gate.shape[-1]
    elif name == 'freq':
        ids, width = (token_groups[ctx.tokens] >= 2).long(), 2
    elif name == 'history':
        model = arm.model
        previous = F.normalize(model.final_norm(ctx.skip[:, :-1]), dim=-1)
        readout = F.normalize(model.lm_head.weight[ctx.tokens[:, 1:]], dim=-1)
        signal = model.dim ** .5 * (previous * readout).sum(dim=-1)
        ids, width = F.pad((signal > 0).long(), (1, 0)), 2
    else:
        raise KeyError(name)
    return F.one_hot(ids, num_classes=width).to(log_gate.dtype)


def group_mass(attention, groups):
    return attention @ groups.unsqueeze(1)


def nested(public, private, groups):
    """Use public latent group mass and private within-group conditionals.

    Empty groups contribute zero. A private group below the smallest normal
    mass uses the public conditional. Hard memberships preserve observable
    group masses. Soft memberships preserve the latent mixture weights.
    """
    public_mass = group_mass(public, groups)
    private_mass = group_mass(private, groups)
    result = torch.zeros_like(public)
    tiny = torch.finfo(private.dtype).tiny
    for index, membership in enumerate(groups.unbind(dim=-1)):
        mass = public_mass[..., index:index + 1]
        candidate_mass = private_mass[..., index:index + 1]
        use_private = candidate_mass >= tiny
        denominator = torch.where(use_private, candidate_mass, 1.)
        key_weight = membership[:, None, None, :]
        # In a fallback group, public mass times its own conditional simplifies to public * g.
        weighted_private = torch.where(use_private, private, 0.) * key_weight
        result = result + torch.where(use_private, (weighted_private / denominator) * mass, public * key_weight)
    return result / result.sum(dim=-1, keepdim=True)


def attention_paths(arm, ctx, features):
    """Build both full-square causal paths with shared Q/K projections and one V."""
    log_gate = arm._log_gate(ctx, features)
    probabilities = log_gate.exp()
    q_gain, k_gain = (1 + probabilities @ (arm._gains() - 1)).chunk(2, dim=-1)
    projected_q, projected_k = arm._query(ctx.F, ctx.G), arm._key(ctx.G)
    q0, k0 = (arm._rotary(arm._heads(x)) for x in (projected_q, projected_k))
    q1, k1 = (arm._rotary(arm._heads(x)) for x in (projected_q * q_gain, projected_k * k_gain))
    scale = arm.model.head_dim ** -.5
    position = torch.arange(ctx.tokens.shape[1], device=ctx.tokens.device)
    future = position[None, :] > position[:, None]
    bias = arm._relation_bias(ctx, log_gate, probabilities)
    public = ((q0 @ k0.transpose(-2, -1)) * scale).masked_fill(future, -torch.inf).softmax(dim=-1)
    private = ((q1 @ k1.transpose(-2, -1)) * scale + bias).masked_fill(future, -torch.inf).softmax(dim=-1)
    return public, private, arm._value(ctx), log_gate


def predict(arm, ctx, features, group, token_groups, random_groups, *, reverse=False):
    """Return trainer-compatible logits and gate for a differentiable nested read."""
    with _disable_autocast(ctx.tokens.device):
        public, private, value, log_gate = attention_paths(arm, ctx, features)
        g = memberships(arm, ctx, log_gate, group, token_groups, random_groups)
        coarse, conditional = (private, public) if reverse else (public, private)
        logits = arm._finish(ctx.skip, nested(coarse, conditional, g) @ value)
    return dict(logits=logits.unsqueeze(-2), log_gate=log_gate)


def tv(a, b):
    return .5 * (a - b).abs().sum(dim=-1)


def capture_router_scores(router, score):
    captured = []

    def capture(_, inputs, output):
        captured.append(output.detach().clone())

    with router.register_forward_hook(capture):
        loss = score()
    scores, = captured
    return loss, scores


def score_with_pinned_router(router, scores, score):
    with router.register_forward_hook(lambda module, inputs, output: scores):
        return score()


def audit_flat_batch(native, flat, native_scores, flat_scores, replay, document_start):
    """Audit the raw comparison and replay the entire batch if membership changed."""
    drift = (flat_scores.double() - native_scores.double()).abs().amax(dim=-1)
    router_max = float(drift.max())
    assert router_max <= ROUTER_ATOL, ('FFN router score drift', document_start, router_max)
    native_pair, flat_pair = (scores.topk(2, dim=-1, sorted=False).indices.sort(dim=-1).values
                              for scores in (native_scores, flat_scores))
    flipped = (native_pair != flat_pair).any(dim=-1)
    raw_error = (flat - native).abs()
    over = raw_error > FLAT_ATOL
    assert not (over & ~flipped).any(), ('Flat NLL exceeded tolerance with unchanged Top-2', document_start)
    same_max = float(raw_error.masked_fill(flipped, 0.).max())
    locations = flipped.nonzero().tolist()
    records = []
    forced_max = None
    replay_seconds = 0.
    if locations:
        ordered = native_scores.topk(3, dim=-1, sorted=True).values.double()
        gap = ordered[..., 1] - ordered[..., 2]
        assert (gap[flipped] <= 2 * drift[flipped] + ROUTER_GAP_EPS).all(), (
            'Top-2 boundary gap exceeds observed score drift', document_start)
        started = perf_counter()
        forced = replay(native_scores)
        forced_max = float((forced - native).abs().max())
        replay_seconds = perf_counter() - started
        assert forced_max <= FLAT_ATOL, ('Pinned-router NLL exceeded tolerance', document_start, forced_max)
        for doc, position in locations:
            key = doc, position
            records.append(dict(document=document_start + doc, position=position,
                                native_pair=native_pair[key].tolist(), flat_pair=flat_pair[key].tolist(),
                                native_nll=float(native[key]), flat_nll=float(flat[key]), pinned_nll=float(forced[key]),
                                raw_abs_error=float(raw_error[key]), over_limit=bool(over[key]),
                                native_boundary_gap=float(gap[key]), router_max_abs_drift=float(drift[key])))
    return dict(router_max=router_max, same_max=same_max, forced_max=forced_max,
                replay_seconds=replay_seconds, flips=records)


@torch.no_grad()
def measure(arm, view, calibration, held, masks, token_groups, random_groups):
    torch.cuda.reset_peak_memory_stats(held.device)
    started = perf_counter()
    native_parts = []
    parts = {method: [] for method in METHODS}
    mass_rows, movement_rows = {}, {}
    query_count = 0
    router = arm.model.layers[-1].router
    assert arm.model.topk == 2
    batch_audits = []
    replay_positions = 0
    with _disable_autocast(held.device):
        for batch, rows in enumerate(held.split(BATCH)):
            ctx, features = trainer.make_features(arm, rows[:, :-1], view, *calibration)
            target = rows[:, 1:]
            # Independently score the original trainer path against the archived corner.
            def score_native():
                return trainer.score_batch(arm.predict(ctx, features), target)['top1']

            native_loss, native_scores = capture_router_scores(router, score_native)
            native_parts.append(native_loss.cpu().numpy())
            p0, p1, value, log_gate = attention_paths(arm, ctx, features)
            query_count += p0.shape[0] * p0.shape[1] * p0.shape[2]

            def score_attended(attended):
                logits = arm._finish(ctx.skip, attended).unsqueeze(-2)
                assert logits.dtype == torch.float32
                pred = dict(logits=logits, log_gate=log_gate)
                return trainer.score_batch(pred, target)['top1']

            def record(method, attention):
                parts[method].append(score_attended(attention @ value).cpu().numpy())

            record('public', p0)
            flat_attended = p1 @ value

            def score_flat():
                return score_attended(flat_attended)

            flat_loss, flat_scores = capture_router_scores(router, score_flat)
            parts['flat'].append(flat_loss.cpu().numpy())

            def replay(scores):
                return score_with_pinned_router(router, scores, score_flat)

            audit = audit_flat_batch(native_loss, flat_loss, native_scores, flat_scores, replay, batch * BATCH)
            batch_audits.append(audit)
            if audit['forced_max'] is not None:
                replay_positions += target.numel()
            del native_loss, native_scores, flat_loss, flat_scores, flat_attended
            for group in GROUPS:
                g = memberships(arm, ctx, log_gate, group, token_groups, random_groups)
                m0, m1 = group_mass(p0, g), group_mass(p1, g)
                masses = torch.stack([g.sum((0, 1), dtype=torch.float64),
                                      m0.sum((0, 1, 2), dtype=torch.float64),
                                      m1.sum((0, 1, 2), dtype=torch.float64)], dim=-1)
                maxima = [m.amax(dim=-1).sum(dtype=torch.float64) for m in (m0, m1)]
                mass_stats = torch.stack([*maxima, tv(m0, m1).sum(dtype=torch.float64)])
                if group in mass_rows:
                    old_masses, old_stats = mass_rows[group]
                    masses, mass_stats = masses + old_masses, mass_stats + old_stats
                mass_rows[group] = masses, mass_stats
                for direction, coarse, candidate in (('forward', p0, p1), ('reverse', p1, p0)):
                    method = f'{group}_{direction}'
                    changed = nested(coarse, candidate, g)
                    record(method, changed)
                    coarse_mass = m0 if direction == 'forward' else m1
                    changed_mass = group_mass(changed, g)
                    if group != 'old_soft':
                        torch.testing.assert_close(changed_mass, coarse_mass, atol=2e-6, rtol=0)
                    movement = torch.stack([tv(changed, p0).sum(dtype=torch.float64),
                                            tv(changed, p1).sum(dtype=torch.float64),
                                            tv(changed_mass, coarse_mass).sum(dtype=torch.float64)])
                    if method in movement_rows:
                        movement = movement + movement_rows[method]
                    movement_rows[method] = movement
                    del changed, changed_mass
    native = np.concatenate(native_parts)
    losses = np.stack([np.concatenate(parts[method]) for method in METHODS])
    assert native.shape == masks['all'].shape and native.dtype == np.float32
    assert losses.shape == (len(METHODS), *native.shape) and losses.dtype == np.float32
    assert np.isfinite(native).all() and np.isfinite(losses).all()
    error = np.abs(losses[METHODS.index('flat')] - native)
    mean_error = float(error.mean(dtype=np.float64))
    assert mean_error <= FLAT_MEAN_ATOL, ('Mean raw flat NLL drift', mean_error)
    flips = [row for audit in batch_audits for row in audit['flips']]
    for row in flips:
        row['corpus_line'] = int(masks['line'][row['document']])
    over_limit = [row for row in flips if row['over_limit']]
    assert len(over_limit) == int(np.count_nonzero(error > FLAT_ATOL))
    replays = [audit for audit in batch_audits if audit['forced_max'] is not None]
    routing_audit = dict(positions=int(error.size), top2_flips=len(flips),
                         unchanged_top2_positions=int(error.size) - len(flips), over_limit_count=len(over_limit),
                         flips=flips, over_limit=over_limit,
                         router_max_abs_drift=max(audit['router_max'] for audit in batch_audits),
                         same_top2_max_abs_nll=max(audit['same_max'] for audit in batch_audits),
                         flip_min_boundary_gap=min((row['native_boundary_gap'] for row in flips), default=None),
                         flip_max_boundary_gap=max((row['native_boundary_gap'] for row in flips), default=None),
                         replay_batches=len(replays), replay_positions=replay_positions,
                         extra_finish_calls=len(replays), extra_vocab_projections=replay_positions,
                         replay_seconds=sum(audit['replay_seconds'] for audit in replays),
                         forced_max_abs_nll=max((audit['forced_max'] for audit in replays), default=None),
                         raw_and_pinned_nll_atol=FLAT_ATOL, raw_mean_nll_atol=FLAT_MEAN_ATOL,
                         router_score_atol=ROUTER_ATOL, boundary_epsilon=ROUTER_GAP_EPS)
    marginals = []
    for group, (masses, stats) in mass_rows.items():
        public_max, private_max, mass_tv = (stats / query_count).tolist()
        for group_id, (keys, public_mass, private_mass) in enumerate(masses.tolist()):
            marginals.append(dict(group=group, group_id=group_id, key_assignment_mass=keys,
                                  keys=held.shape[0] * LENGTH, queries=query_count,
                                  public_mean_mass=public_mass / query_count, private_mean_mass=private_mass / query_count,
                                  public_mean_max_mass=public_max, private_mean_max_mass=private_max, mean_mass_tv=mass_tv))
    movements = []
    for method, total in movement_rows.items():
        public_tv, private_tv, mass_tv = (total / query_count).tolist()
        group, direction = method.rsplit('_', 1)
        movements.append(dict(method=method, group=group, direction=direction, queries=query_count,
                              mean_tv_vs_public=public_tv, mean_tv_vs_private=private_tv, mean_mass_tv_vs_coarse=mass_tv))
    sums = nr.document_sums(losses, masks)
    diagnostics = dict(seconds=perf_counter() - started, peak_allocated_bytes=torch.cuda.max_memory_allocated(held.device),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(held.device),
                       flat_vs_sdpa_max_abs=float(error.max()), flat_vs_sdpa_mean_abs=mean_error,
                       flat_ffn_router_audit=routing_audit)
    return native, sums, marginals, movements, diagnostics


def study_arm(u, engine, source, cfg_arm, base, calibration, held, token_groups, random_groups, totals, emit):
    cfg, masks, counts = (source[key] for key in ('cfg', 'masks', 'counts'))
    label, view = cfg_arm['label'], cfg_arm['view']
    assert cfg_arm.keys() == trainer.V15_FIELDS and cfg_arm['compatibility'] == exchange.ARMS[label]

    def member(name):
        return report.member(source['root'], source['manifest'], f'{label}/{name}')

    _, clocks, writing = report.trace_metrics(member('trace.csv'), cfg, cfg_arm, totals)
    report.budget_row(source['root'], source['manifest'], u, cfg, cfg_arm, totals, clocks, writing,
                      dict(run=source['tag'], lm=cfg['lm']))
    finish = u.read(member('finish.json'))
    arm, optimizer = trainer.build_arm(base, cfg_arm, calibration[1], cfg['seed'])
    arm.eval()
    exchange.cost.verify_budget(arm, LENGTH, view, calibration[2], u.read(member('budget.json')))
    archived = report.read_documents(member('document_sums.npz'), cfg['eval_steps'], counts, masks, 1)['top1']
    archived = archived[[cfg['eval_steps'].index(step) for step in (MIX, END)]]
    with np.load(member('top1_positions.npz'), allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw['steps'], (MIX, END))
        positions = raw['top1']
    assert positions.shape == (2, DOCUMENTS, LENGTH) and positions.dtype == np.float32
    report.close(nr.document_sums(positions, masks), archived)
    results, marginals, movement, diagnostics = [], [], [], {}
    for i, (stage, step) in enumerate(zip(STAGES, (MIX, END), strict=True)):
        _, checkpoint = exchange.archived_checkpoint(u, engine, source, cfg_arm, arm, optimizer,
                                                     f'{stage}.pt', step, totals, clocks, finish)
        native, sums, masses, moves, timing = measure(arm, view, calibration, held, masks, token_groups, random_groups)
        assert engine.fingerprint(arm) == checkpoint['fingerprint']
        native_sums = nr.document_sums(native, masks)
        corner = exchange.audit_corner(native, native_sums, positions[i], archived[i], counts)
        np.testing.assert_array_equal(native, positions[i])
        np.testing.assert_array_equal(native_sums, archived[i])
        identity = dict(model=source['tag'], lm=cfg['lm'], arm=label, stage=stage, step=step)
        marginals.extend(dict(**identity, **row) for row in masses)
        movement.extend(dict(**identity, **row) for row in moves)
        diagnostics[stage] = dict(checkpoint=checkpoint, corner=corner, **timing)
        results.append(sums)
        emit('stage_complete', **identity, flat_vs_sdpa_max_abs=timing['flat_vs_sdpa_max_abs'], seconds=timing['seconds'])
    return np.stack(results), marginals, movement, diagnostics


def contrasts(sums, arms):
    methods = {method: i for i, method in enumerate(METHODS)}
    for i, arm in enumerate(arms):
        for s, stage in enumerate(STAGES):
            panel = sums[:, i, s]
            for method in METHODS[2:]:
                for reference in ('flat', 'public'):
                    yield (arm, stage, method, reference), panel[:, methods[method]] - panel[:, methods[reference]]
            pairs = [(f'old_{direction}', f'random_{direction}') for direction in DIRECTIONS]
            for method, reference in (*pairs, ('old_forward', 'old_reverse')):
                yield (arm, stage, method, reference), panel[:, methods[method]] - panel[:, methods[reference]]
        for method, m in methods.items():
            yield (arm, 'final_minus_mix', method, method), sums[:, i, 1, m] - sums[:, i, 0, m]


def paired_rows(sums, arms, counts, *, draws=nr.DRAWS):
    pending = iter(contrasts(sums, arms))
    while batch := list(islice(pending, report.CONTRAST_BATCH)):
        labels, deltas = zip(*batch, strict=True)
        stats = nr.bootstrap(np.stack(deltas, axis=2), counts, seed=nr.SEED, draws=draws)
        keys = (dict(arm=arm, stage=stage, method=method, reference=reference, bucket=bucket)
                for arm, stage, method, reference in labels for bucket in nr.BUCKETS)
        yield from (dict(**key, **stat) for key, stat in zip(keys, stats, strict=True))


def summary_rows(identity, sums, arms, counts):
    total = sums.sum(axis=-2)
    support = counts.sum(axis=0)
    for a, arm in enumerate(arms):
        for s, stage in enumerate(STAGES):
            for m, method in enumerate(METHODS):
                for b, bucket in enumerate(nr.BUCKETS):
                    n, loss = int(support[b]), float(total[a, s, m, b])
                    yield dict(**identity, arm=arm, stage=stage, method=method, bucket=bucket,
                               n=n, nll_sum=loss, nll=loss / n if n else None)


def run(name, tags, arms):
    import engine
    import probe_capture
    import sae_collect
    import universal as u

    assert name.isidentifier() and len(tags) == len(set(tags)) == 4
    assert all(tag.isidentifier() and tag not in (name, 'pooled') for tag in tags)
    assert len(arms) == len(exchange.ARMS) and set(arms) == exchange.ARMS.keys()
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    out = u.ROOT / 'analysis' / name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    preflight = {sae_collect.corpus_path(u.read(u.ROOT / 'analysis' / tag / 'config.json')) for tag in tags}
    assert preflight == {'inputs/dclm_extra'}
    corpus, = preflight
    flags = [arg for asset in (corpus, *nt.ASSETS[1:]) for arg in ('--asset', u.registry_id(asset))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    hashes = exchange.copy_sources(u, out)
    script = Path(__file__).resolve()
    hashes[str(script)] = u.sha(script)
    shutil.copyfile(script, out / 'src' / script.name)

    upstream = {}
    runs = [report.open_run(u, tag, upstream) for tag in tags]
    reference = runs[0]
    fingerprints = {reference['fingerprint']: reference['provenance']}
    for source in runs[1:]:
        report.check_pairing(reference, source, 'analyze', fingerprints)
        fingerprints[source['fingerprint']] = source['provenance']
    cfg, masks, counts = (reference[key] for key in ('cfg', 'masks', 'counts'))
    assert sae_collect.corpus_path(cfg) == corpus
    assert (cfg['mix'], cfg['mix'] + cfg['review'], cfg['batch'], cfg['test_rows']) == (MIX, END, BATCH, DOCUMENTS)
    assert nt.data.SPAN == LENGTH and masks['all'].shape == (DOCUMENTS, LENGTH)
    totals = report.audit_stream(u, cfg, reference['refs'], reference['stream'], masks)
    corpus_root = u.ROOT / corpus
    train, index, groups = (np.load(corpus_root / f'{field}.npy', mmap_mode='r', allow_pickle=False)
                            for field in ('train', 'train_index', 'groups'))
    lo, hi = reference['stream']['test']['span']
    held_rows, held_index = train[lo:hi], index[lo:hi]
    assert held_rows.shape == (DOCUMENTS, LENGTH + 1) and held_rows.dtype == np.uint16
    np.testing.assert_array_equal(held_index, masks['index'])
    np.testing.assert_array_equal(masks['line'], np.arange(lo, hi))
    assert u.digest(held_rows, held_index) == reference['stream']['test']['sha256']

    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    held = nt.ids(held_rows, device)
    token_groups = torch.tensor(groups, device=device)
    random_groups = random_lookup(len(groups), device)
    selected = {arm['label']: arm for arm in cfg['arms']}
    views = {selected[label]['view'] for label in arms}
    pieces = {piece for view in views for piece in view.split('+')}
    values, model_rows, marginal_rows, movements, diagnostics = [], [], [], [], {}
    with (out / 'progress.jsonl').open('x', buffering=1) as progress:
        def emit(event, **fields):
            message = json.dumps(dict(event=event, **fields), allow_nan=False)
            progress.write(message + '\n')
            print(message, flush=True)

        for source in runs:
            tag, model_cfg = source['tag'], source['cfg']
            assets = out / 'assets' / tag
            assets.mkdir(parents=True)
            dclm, sae_dir, spec, inputs = sae_collect.assets(u, model_cfg, assets)
            assert dclm == corpus_root and spec == source['model'] and inputs == source['refs']['inputs']
            base = probe_capture.load_model(spec).eval().requires_grad_(False)
            assert engine.fingerprint(base) == source['fingerprint'] and groups.shape == (base.vocab,)
            features = report.member(source['root'], source['manifest'], 'features.npz')
            basis, stats = exchange.cost.load_calibration(features, views, device)
            encoders = nt.load_encoders(sae_dir, spec, model_cfg, device, u) if pieces & trainer.DICTIONARY_VIEWS else {}
            panel, diagnostics[tag] = [], {}
            for label in arms:
                sums, masses, moves, audit = study_arm(u, engine, source, selected[label], base,
                    (basis, stats, encoders), held, token_groups, random_groups, totals, emit)
                panel.append(sums)
                marginal_rows.extend(masses)
                movements.extend(moves)
                diagnostics[tag][label] = audit
            assert engine.fingerprint(base) == source['fingerprint']
            values.append(np.stack(panel))
            model_rows.extend(summary_rows(dict(model=tag, lm=model_cfg['lm'], n_models=1), values[-1], arms, counts))
            del base, encoders, basis, stats
    sums = np.stack(values)
    nr.write_csv(out / 'model_summary.csv', model_rows)
    pooled = dict(model='pooled', lm='pooled', n_models=len(runs))
    nr.write_csv(out / 'pooled.csv', list(summary_rows(pooled, sums.mean(0), arms, counts)))
    nr.write_csv(out / 'paired.csv', list(paired_rows(sums, arms, counts)))
    nr.write_csv(out / 'group_marginals.csv', marginal_rows)
    nr.write_csv(out / 'attention_movement.csv', movements)
    axes = ['model', 'arm', 'stage', 'method', 'document', 'bucket']
    np.savez_compressed(out / 'document_sums.npz', sums=sums, counts=counts, axes=axes, model=tags, arms=arms,
                        lm=[source['cfg']['lm'] for source in runs], stages=STAGES, steps=(MIX, END), methods=METHODS,
                        buckets=nr.BUCKETS, line=masks['line'], index=masks['index'])
    u.save(out / 'diagnostics.json', diagnostics)
    settings = dict(command=[sys.executable, *sys.argv], corpus=corpus, stream=reference['stream'], arms=arms,
                    stages=dict(zip(STAGES, (MIX, END), strict=True)), groups=GROUPS, methods=METHODS, axes=axes,
                    random_seed=RANDOM_SEED, flat_position_atol=FLAT_ATOL, flat_mean_atol=FLAT_MEAN_ATOL,
                    ffn_router_atol=ROUTER_ATOL, ffn_router_boundary_epsilon=ROUTER_GAP_EPS, batch=BATCH,
                    flat_audit='Every raw NLL excess requires a Top-2 membership flip. Flip gaps must be within twice the observed row score drift plus FP32 epsilon. Replay every affected batch with exact native FFN router scores and check every position at the original absolute NLL tolerance.',
                    flat_replay='Diagnostic only. All document sums and comparisons use the unpinned FP32 predictions at every position. Flip coordinates are zero-based held document and position, with the sealed corpus line alongside.',
                    directions=dict(forward='Public group mass with private conditionals',
                                    reverse='Private group mass with public conditionals'),
                    scoring='Explicit FP32 attention paths. Direct native FP32 Top1 is checked exactly against both corners.',
                    marginals='Count membership mass once per input key. Attention marginals and TV average over documents, heads and causal queries.',
                    paired='Method minus reference. Temporal differences are FINAL minus MIX within each method.',
                    bootstrap=dict(seed=nr.SEED, draws=nr.DRAWS, batch=nr.DRAW_BATCH, unit='paired document, fixed models'),
                    torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(device), deterministic=True, tf32=False,
                    cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    u.save(out / 'settings.json', settings)
    for source in runs:
        provenance = source['provenance']
        path = Path(provenance['path'])
        assert u.sha(path) == provenance['sha256']
        u.check_files(source['root'], source['manifest']['files'])
        assert u.sha(path) == provenance['sha256']
    nr.verify_upstream(u, upstream, {})
    assert u.sha(receipt) == receipt_sha
    for filename, digest in hashes.items():
        path = Path(filename)
        assert u.sha(path) == u.sha(out / 'src' / path.name) == digest
    u.seal(out, dict(kind='v5_v15_nested', runs={source['tag']: source['provenance'] for source in runs},
                     upstream=upstream, sources=hashes, access_sha256=receipt_sha, settings=settings))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('runs', nargs=4)
    parser.add_argument('--arms', nargs=2, choices=tuple(exchange.ARMS), required=True)
    args = parser.parse_args(argv)
    return run(args.name, args.runs, args.arms)


if __name__ == '__main__':
    main()
