"""Replay mixed-phase answers to repair cue routing on a frozen K-only reader."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import math
import multiprocessing as mp
import sys
from time import perf_counter

import numpy as np
import torch

import qk_credit as credit
import qk_cue_cache as cache


base, profile, data, qr = cache.base, cache.profile, cache.data, cache.qr
PAIR_COUNT, ROUTES, WORDS = cache.PAIR_COUNT, cache.ROUTES, cache.WORDS
BATCH = 1024
CHANNELS = ROUTES
PANELS = ('old_seen', 'old_held', 'tail_seen', 'tail_held')
POLICIES = ('native_hard', 'native_channels', 'public', 'primary', 'self', 'repair', 'rolled',
            'only_wrong', 'channels_repair', 'channels_displaced', 'oracle')
EDIT_POLICIES = ('hard_euclidean', 'hard_equal', 'hard_frequency')
EDIT_MARGIN = math.log(57)
EDIT_RIDGE = .01
Q58_WORLDS = tuple(range(174201, 174361))


class Feedback(credit.CreditState):
    """Per-cue counts and answer credit from the mixed training stream."""

    def __init__(self, pairs):
        super().__init__(pairs)
        self.hits = torch.zeros_like(self.total, dtype=torch.int64)
        self.posterior = torch.zeros_like(self.total)
        self.repair = torch.zeros_like(self.total)
        self.events = torch.zeros_like(self.count)

    @torch.no_grad()
    def update(self, ids, log_prior, branches, observed):
        answer = base.answer_log_likelihoods(branches, observed)
        likelihood = answer.softmax(-1).double()
        hits = branches.argmax(-1).eq(observed[:, None])
        prior_hit = hits.gather(1, log_prior.argmax(-1, keepdim=True)).squeeze(1)
        events = ~prior_hit & hits.any(-1)
        self.count.index_add_(0, ids, torch.ones_like(ids))
        self.total.index_add_(0, ids, likelihood)
        self.hits.index_add_(0, ids, hits.long())
        self.posterior.index_add_(0, ids, (log_prior + answer).softmax(-1).double())
        self.events.index_add_(0, ids, events.long())
        self.repair.index_add_(0, ids[events], likelihood[events])


def check_prior(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
    torch.testing.assert_close(actual.argmax(-1), expected.argmax(-1), atol=0, rtol=0)


@torch.no_grad()
def collect_feedback(model, words, observed, old_log_prior):
    state = Feedback(len(old_log_prior))
    for x, y in zip(words.split(BATCH), observed.split(BATCH), strict=True):
        ids = credit.pair_ids(x)
        prior, branches = profile.read_branches(model, x)
        check_prior(prior, old_log_prior[ids])
        state.update(ids, prior, branches, y)
    expected = torch.bincount(credit.pair_ids(words), minlength=len(old_log_prior))
    torch.testing.assert_close(state.count, expected, atol=0, rtol=0)
    for sums, count in ((state.total, state.count), (state.posterior, state.count), (state.repair, state.events)):
        torch.testing.assert_close(sums.sum(-1), count.double(), atol=0, rtol=2e-7)
    return state


@torch.no_grad()
def choose_policies(old_log_prior, state):
    """Compile decisions from the frozen prior and mixed feedback alone."""
    old = old_log_prior.argmax(-1)
    seen = state.count.gt(0)
    supported = seen.nonzero(as_tuple=True)[0]
    anchor = .5 * old_log_prior.double().exp()
    primary = torch.where(seen, (anchor + state.total).argmax(-1), old)
    posterior = torch.where(seen, (anchor + state.posterior).argmax(-1), old)
    repair = torch.where(state.events.ge(2), (anchor + state.repair).argmax(-1), old)
    rolled = old.clone()
    rolled[supported] = (anchor[supported] + state.total[supported].roll(1, dims=0)).argmax(-1)
    old_hits = state.hits.gather(1, old[:, None]).squeeze(1)
    replace = seen & primary.ne(old) & (2 * old_hits <= state.count)
    channels = torch.full_like(old, CHANNELS)
    hybrid = torch.where(replace, primary, channels)
    displaced = channels.clone()
    # The sentinel and hard route move together, preserving override counts and routes.
    displaced[supported] = hybrid[supported].roll(1, dims=0)
    return dict(native_hard=old, native_channels=channels, public=torch.zeros_like(old), primary=primary,
                self=posterior, repair=repair, rolled=rolled, only_wrong=torch.where(replace, primary, old),
                channels_repair=hybrid, channels_displaced=displaced)


def route_margin(scores, target):
    column = target[:, None]
    return (scores.gather(1, column) - scores.scatter(1, column, -torch.inf).amax(1, keepdim=True)).squeeze(1)


def minimum_gate_edit(seen_features, x, desired, weights):
    """Solve the equality-constrained quadratic in float64."""
    width = x.shape[1]
    metric = torch.eye(width, dtype=x.dtype, device=x.device)
    if weights is not None:
        raw = seen_features.T @ (weights[:, None] * seen_features)
        metric = raw + (EDIT_RIDGE * raw.trace() / width) * metric
    basis = torch.linalg.solve(metric, x.T)
    return basis @ torch.linalg.solve(x @ basis, desired)


@torch.no_grad()
def edit_gate(model, old_log_prior, state, choices, digest):
    """Fit on mixed feedback and compile hard routes using the actual linear head."""
    gate = model.gate
    assert gate.kind == 'linear' and not gate.split and not model.spec['split']
    cues = torch.arange(PAIR_COUNT, device=model.A.device)
    hidden = model.A[cues // WORDS] * model.B[cues % WORDS]
    old_logits = gate(hidden)
    check_prior(old_logits.log_softmax(-1), old_log_prior)
    old_routes = choices['native_hard']
    assert torch.equal(old_logits.argmax(-1), old_routes)

    design = torch.cat((hidden.double(), hidden.new_ones((len(hidden), 1)).double()), dim=1)
    original = torch.cat((gate.head.weight.T, gate.head.bias[None]), dim=0).double()
    planned = choices['channels_repair']
    changed = planned.ne(CHANNELS)
    seen = state.count.gt(0)
    x, target = design[changed], planned[changed]
    count, width = x.shape
    routes = original.shape[1]
    assert not (changed & ~seen).any()
    if count:
        assert torch.linalg.matrix_rank(x).item() == count, 'Correction features must have full row rank'
        logits = (design @ original)[changed]
        increase = EDIT_MARGIN - route_margin(logits, target)
        desired = torch.zeros_like(logits).scatter_(1, target[:, None], increase[:, None])
        desired -= desired.mean(1, keepdim=True)
    observed = state.count[seen].double()
    weighting = (None, torch.ones_like(observed) / len(observed), observed / observed.sum())
    seen_features = design[seen]
    other_seen = seen & ~changed
    decisions, fits = {}, {}
    for name, weights in zip(EDIT_POLICIES, weighting, strict=True):
        started = perf_counter()
        head = deepcopy(gate.head)
        norm, covariance_mac, solve_product_mac, equality_check_mac = 0., 0, 0, 0
        if count:
            delta = minimum_gate_edit(seen_features, x, desired, weights)
            torch.testing.assert_close(x @ delta, desired, atol=1e-8, rtol=1e-8)
            fitted = original + delta
            # Round the completed weights and bias once when storing them in the native head.
            head.weight.copy_(fitted[:-1].T)
            head.bias.copy_(fitted[-1])
            norm = float(delta.norm())
            covariance_mac = len(seen_features) * width**2 if weights is not None else 0
            solve_product_mac = count * width * (count + routes)
            equality_check_mac = count * width * routes
        seconds = perf_counter() - started
        scores = head(hidden)
        assert torch.isfinite(scores).all()
        picked = scores.argmax(-1)
        decisions[name] = picked
        if count:
            assert torch.equal(picked[changed], target), (name, 'Native-precision target route')
            error = float((route_margin(scores[changed].double(), target) - EDIT_MARGIN).abs().max())
        else:
            assert torch.equal(scores, old_logits) and torch.equal(picked, old_routes)
            error = None
        different = picked.ne(old_routes)
        drift = scores[other_seen].double() - old_logits[other_seen].double()
        fits[name] = dict(fit_seconds=seconds, correction_count=count,
                          cue_weights=None if weights is None else weights.tolist(),
                          weight=head.weight.tolist(), bias=head.bias.tolist(),
                          head_sha256=digest(head.weight.numpy(), head.bias.numpy()),
                          delta_frobenius_norm=norm, max_margin_error=error,
                          mean_squared_logit_drift_other_seen=float(drift.square().mean()) if drift.numel() else None,
                          changed_other_seen=int((different & other_seen).sum()),
                          changed_unsupported=int((different & ~seen).sum()),
                          covariance_mac=covariance_mac, solve_product_mac=solve_product_mac,
                          equality_check_mac=equality_check_mac, gate_application_mac=len(hidden) * head.weight.numel())
    audit = dict(seen_cues=seen.nonzero(as_tuple=True)[0].tolist(),
                 correction_cues=changed.nonzero(as_tuple=True)[0].tolist(), targets=target.tolist(),
                 original_gate_check_mac=len(hidden) * gate.head.weight.numel(),
                 target_logit_mac=len(hidden) * width * routes if count else 0, policies=fits)
    return decisions, audit


def support_rows(world, old_log_prior, state, decisions):
    rows = []
    for pair, prior in enumerate(old_log_prior.double().exp()):
        a, b = divmod(pair, WORDS)
        row = dict(world=world, pair=pair, cue_a=a + 71, cue_b=b + 83,
                   n=int(state.count[pair]), repair_count=int(state.events[pair]))
        row.update({f'{name}_route': int(choice[pair]) for name, choice in decisions.items()})
        for route in range(ROUTES):
            row.update({f'prior_{route}': float(prior[route]), f'hits_{route}': int(state.hits[pair, route]),
                        f'S_{route}': float(state.total[pair, route]), f'posterior_{route}': float(state.posterior[pair, route]),
                        f'R_{route}': float(state.repair[pair, route])})
        rows.append(row)
    return rows


def policy_logits(ids, branches, channels, decisions):
    """Gather the actual output of the already selected read for each policy."""
    bank = np.concatenate((branches, channels[:, None]), axis=1)
    row = np.arange(len(ids))
    return {name: (route[ids], bank[row, route[ids]]) for name, route in decisions.items()}


def score_panel(ids, branches, channels, clean, decisions, support, identity):
    chosen = policy_logits(ids, branches, channels, decisions)
    channel_ok = channels.argmax(-1) == clean
    channel_ce = data.expected_nll(channels, clean)
    expert_ok = branches.argmax(-1) == clean[:, None]
    expert_ce = data.expected_nll(branches, np.broadcast_to(clean[:, None], expert_ok.shape))
    # The held outcome selects only this retrospective, per-panel/function oracle.
    pairs, inverse = np.unique(ids, return_inverse=True)
    n = np.bincount(inverse)
    cue_ce = np.zeros((len(pairs), ROUTES), dtype=np.float64)
    cue_hits = np.zeros((len(pairs), ROUTES), dtype=np.int64)
    np.add.at(cue_ce, inverse, expert_ce)
    np.add.at(cue_hits, inverse, expert_ok)
    oracle = cue_ce.argmin(-1)
    best = oracle[inverse]
    chosen['oracle'] = best, branches[np.arange(len(ids)), best]
    native = chosen['native_hard'][0]
    results = []
    for policy, (route, logits) in chosen.items():
        hit = logits.argmax(-1) == clean
        total = float(data.expected_nll(logits, clean).sum())
        nll = total / len(clean)
        transition = profile.report.transition_counts(channel_ok, hit)
        results.append(dict(**identity, policy=policy, nondeployable=policy == 'oracle', n=len(clean),
                            correct=int(hit.sum()), accuracy=float(hit.mean()), nll_sum=total, nll=nll,
                            risk=nll - profile.report.ENTROPY, changed_from_hard_count=int((route != native).sum()),
                            channel_read_count=int((route == CHANNELS).sum()),
                            correct_to_wrong=transition['correct_to_wrong'], wrong_to_correct=transition['wrong_to_correct']))
    by_cue = []
    for i, pair in enumerate(pairs):
        subset = inverse == i
        row = dict(support[pair], panel=identity['panel'], e=identity['e'], n=int(n[i]),
                   observed_n=support[pair]['n'], oracle_route=int(oracle[i]),
                   channels_correct=int(channel_ok[subset].sum()), channels_nll_sum=float(channel_ce[subset].sum()))
        row['channels_nll'] = row['channels_nll_sum'] / n[i]
        for route in range(ROUTES):
            row[f'route_{route}_correct'] = int(cue_hits[i, route])
            row[f'route_{route}_nll_sum'] = float(cue_ce[i, route])
            row[f'route_{route}_nll'] = float(cue_ce[i, route] / n[i])
        by_cue.append(row)
    return results, by_cue


@torch.no_grad()
def evaluate(model, panels, old_log_prior, choices, support, points, world):
    decisions = {arm: value.numpy() for arm, value in choices.items()}
    results, diagnostics = [], []
    assert set(panels) == set(PANELS)
    for name in PANELS:
        panel = panels[name]
        words = panel['x'].flatten(0, 1)
        ids = credit.pair_ids(words)
        prior, branches = profile.read_branches(model, words)
        check_prior(prior, old_log_prior[ids])
        hard_prior, hard, _, picked = profile.agg._read(model, words, 'hard', 'k', 'native')
        check_prior(hard_prior, old_log_prior[ids])
        torch.testing.assert_close(picked, choices['native_hard'][ids], atol=0, rtol=0)
        ix = torch.arange(len(words))
        torch.testing.assert_close(hard, branches[ix, picked], atol=1e-5, rtol=1e-5)
        # Reuse the actual native hard logits even for a control that chooses the old route.
        branches[ix, picked] = hard
        channels, _ = profile.agg.predict(model, words, 'channels', 'k', 'native')
        ids = ids.numpy().reshape(ROUTES, data.EVAL_ROWS)
        branches = branches.double().numpy().reshape(ROUTES, data.EVAL_ROWS, ROUTES, data.COLORS)
        channels = channels.double().numpy().reshape(ROUTES, data.EVAL_ROWS, data.COLORS)
        for e in range(ROUTES):
            rows, by_cue = score_panel(ids[e], branches[e], channels[e], panel['y'][e], decisions, support,
                                       dict(world=world, panel=name, e=e))
            for row in rows[:2]:
                read = 'hard' if row['policy'] == 'native_hard' else 'channels'
                archived = points[read, name, e]
                assert row['n'] == int(archived['n'])
                keys = ('accuracy', 'nll', 'risk')
                np.testing.assert_allclose([row[k] for k in keys], [float(archived[k]) for k in keys],
                                           atol=1e-6, rtol=0, err_msg=f'{world}/{name}/{e}/{read}')
            results.extend(rows)
            diagnostics.extend(by_cue)
    return results, diagnostics


@torch.no_grad()
def study_world(model, training, panels, points, world, digest, *, edit=False):
    started = perf_counter()
    model.requires_grad_(False)
    fingerprint = qr.weights_hash(model)
    x, y = training[:2]
    words = x[data.WARM:qr.JOINT].flatten(0, 1)
    observed = y[data.WARM:qr.JOINT].flatten().long()
    assert len(words) == len(observed) == data.MIX * data.BATCH
    cues = torch.arange(PAIR_COUNT)
    old_log_prior = profile.old_gate(model, cues // WORDS, cues % WORDS)
    state = collect_feedback(model, words, observed, old_log_prior)
    choices = choose_policies(old_log_prior, state)
    feedback_end = perf_counter()
    if edit:
        edited, edit_audit = edit_gate(model, old_log_prior, state, choices, digest)
        choices.update(edited)
    decision_end = perf_counter()
    support = support_rows(world, old_log_prior, state, choices)
    # Held panel identities and outcomes enter only once the decision table is fixed.
    base.check_table_disjoint(x.numpy(), {name: (panel['x'].numpy(), None) for name, panel in panels.items()})
    panel_rows, diagnostics = evaluate(model, panels, old_log_prior, choices, support, points, world)
    assert qr.weights_hash(model) == fingerprint and all(p.grad is None for p in model.parameters())
    mac = {read: profile.ar.forward_mac(model, read, diagnostic=False) for read in ('probability', 'hard', 'channels')}
    gate_mac = model.gate.head.weight.numel()
    held_n = len(PANELS) * ROUTES * data.EVAL_ROWS
    audit = dict(world=world, joint_weights_sha256=fingerprint, mixed_words_sha256=digest(words.numpy()),
                 mixed_observed_sha256=digest(observed.numpy()), decisions_sha256=digest(*(v.numpy() for v in choices.values())),
                 feedback_seconds=feedback_end - started, evaluation_and_audit_seconds=perf_counter() - decision_end,
                 mixed_examples=len(words), evaluated_examples=held_n, supported_cues=int(state.count.count_nonzero()),
                 repair_events=int(state.events.sum()), frozen_gate_table_mac=PAIR_COUNT * gate_mac,
                 feedback_replay_mac=len(words) * mac['probability'], evaluation_read_mac=held_n * sum(mac.values()),
                 joint_load_verification_mac=held_n * (mac['hard'] + mac['channels']),
                 native_forward_mac_per_example=mac, compiled_hard_mac_per_example=mac['hard'] - gate_mac,
                 compiled_channel_mac_per_example=mac['channels'] - gate_mac,
                 hybrid_override_cues=int(choices['channels_repair'].ne(CHANNELS).sum()),
                 displaced_override_cues=int(choices['channels_displaced'].ne(CHANNELS).sum()))
    if edit:
        audit['gate_edit'] = dict(edit_audit, seconds=decision_end - feedback_end)
    return dict(support=support, panels=panel_rows, cue_diagnostics=diagnostics), audit


def process_world(tag, expected, cfg, record, item, points, primary):
    """Open and verify the same frozen joint checkpoint used by the cue cache."""
    import universal as u

    source_tag, dataset_tag = base.ARCHIVES[tag]
    source, dataset = base.dose.open_archives(u, 'v5/' + source_tag, 'inputs/' + dataset_tag)
    archive = base.AnalysisArchive(u, tag)
    assert (archive.sha, source.sha, dataset.sha) == expected
    model, _, training, panels, _, joint_sha = base.load_joint(archive, source, dataset, cfg, record, item, points, primary)
    edit_options = dict(edit=True) if tag == 'q58recent' else {}
    rows, audit = study_world(model, training, panels, points, record['world'], u.digest, **edit_options)
    audit['joint_file_sha256'] = joint_sha
    return rows, audit, dict(analysis=archive.finish(), source=source.finish(), dataset=dataset.finish())


def run(args):
    import universal as u
    import util

    assert args.name.isidentifier() and args.name != args.archive
    assert args.workers > 0 and len(args.worlds) == len(set(args.worlds))
    edit = args.archive == 'q58recent'
    if edit:
        assert tuple(args.worlds) == Q58_WORLDS
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    archive, source, dataset, cfg, records, items, points, primary, receipt_sha = base.open_joint_study(
        u, args.archive, args.worlds, receipt)
    if args.archive == 'q51base':
        assert len(args.worlds) == 40 and set(args.worlds) == set(archive.manifest['worlds'])
    if edit:
        assert tuple(sorted(archive.manifest['worlds'])) == Q58_WORLDS
    st = base.st
    prefix = sys.modules[st.latent.PrefixRouter.__module__]
    paths, hashes = base.sc.copy_sources(out, u, (sys.modules[__name__], cache, credit, credit.s, profile, base,
                                                  profile.ar, profile.agg, base.dose, st, qr, profile.report, data,
                                                  st.core, st.gain, st.latent, st.prior, prefix, prefix.learn,
                                                  sys.modules[st.TopKSAE.__module__], u, util))
    expected = archive.sha, source.sha, dataset.sha
    upstream = dict(analysis=archive, source=source, dataset=dataset)
    tables, audits = defaultdict(list), []
    with (out / 'progress.jsonl').open('x', buffering=1) as progress, ProcessPoolExecutor(
            max_workers=min(args.workers, len(args.worlds)), mp_context=mp.get_context('spawn'), initializer=qr.cpu_setup) as pool:
        jobs = [pool.submit(process_world, args.archive, expected, cfg, records[w], items[w], points[w], primary[w])
                for w in args.worlds]
        for world, job in zip(args.worlds, jobs, strict=True):
            rows, audit, bindings = job.result()
            assert audit['world'] == world
            audits.append(audit)
            for name, values in rows.items():
                tables[name].extend(values)
            for role, checked in bindings.items():
                parent = upstream[role]
                assert (checked['path'], checked['sha256']) == (str(parent.path), parent.sha)
                for name, digest in checked['files'].items():
                    assert digest == parent.manifest['files'][name]
                    if role != 'analysis':
                        assert digest == archive.manifest['inputs'][role]['files'][name]
                    parent.used[name] = digest
            progress.write(json.dumps(dict(world=world, status='complete')) + '\n')
    for name, rows in tables.items():
        profile.report.write_csv(out / f'{name}.csv', rows)
    inputs = {role: reader.finish() for role, reader in upstream.items()}
    settings = dict(options=vars(args), command=[sys.executable, *sys.argv], device='cpu', threads_per_worker=1,
                    numpy=np.__version__, torch=str(torch.__version__), checkpoint_step=qr.JOINT,
                    policies=(*POLICIES[:-1], *EDIT_POLICIES, POLICIES[-1]) if edit else POLICIES,
                    panels=PANELS, replay_step_range=[data.WARM, qr.JOINT], replay_batch=BATCH, prior_weight=.5,
                    repair_min_events=2, only_wrong_max_accuracy=.5, channels_route_code=CHANNELS,
                    feedback='S sums likelihood-only credit. Posterior sums include the native prior. R sums likelihood-only credit when native hard misses and any expert hits the archived noisy answer.',
                    displacement='Cyclic roll by +1 among sorted supported cues, preserving the channel sentinel together with the replacement route.',
                    evaluation='Clean accuracy and exact expected NLL under uniform redraw noise. Oracle minimizes held NLL per cue within each panel and function. Held outcomes and function labels are absent from deployable decisions.',
                    transitions='Correctness transitions are relative to native channels. Changed from hard counts a different hard route or any channel read. Channel reads are also reported separately.',
                    accounting='Nominal forward matrix MACs. Replay charges a second pass over all mixed examples. Evaluation enumerates four experts and independently reads native hard and channels. Deployed policies use one hard read or one channel blend per example. Compiled read costs omit the cached cue gate projection and exclude table lookup, scalar credit work and hashing.')
    if edit:
        settings['gate_edit'] = dict(
            version=1, target_margin=EDIT_MARGIN, covariance_ridge=EDIT_RIDGE,
            corrections='Use only cues overridden by channels_repair and its proposed hard routes. Center the requested logit change across the four routes.',
            geometry='Use the identity metric or normalized mixed-support cue weights with trace-scaled ridge. Equal weights each seen cue once. Frequency weights by observed count. Audit cue weights follow seen_cues order.',
            rounding='Multiply frozen cue embeddings in model precision. Fit the equality constraint in float64 and round the completed linear weight and bias once to model dtype. Compile argmax decisions from the resulting nn.Linear scores.',
            drift='Mean squared native-logit change over all four logits and uncorrected mixed-support cues. Margin error is measured from native logits on corrected cues.',
            accounting='Record covariance, explicit solve products, equality verification, and gate applications separately. Dense matrix MACs exclude factorization, linear solves, rank checks and scalar work. An uncached edited gate has the native hard projection cost.')
    for name, value in (('inputs', inputs), ('settings', settings), ('world_audit', audits)):
        u.save(out / f'{name}.json', value)
    base.sc.verify_sources(out, u, paths, hashes)
    assert u.sha(receipt) == receipt_sha
    u.seal(out, dict(kind='v5_qk_cue_repair', settings=settings, inputs=inputs, sources=hashes, access_sha256=receipt_sha))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--archive', choices=base.ARCHIVES, default='q51base')
    parser.add_argument('--worlds', type=int, nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=2)
    return parser.parse_args(argv)


if __name__ == '__main__':
    run(parse_args())
