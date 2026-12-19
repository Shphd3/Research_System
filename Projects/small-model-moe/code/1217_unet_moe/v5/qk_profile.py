"""Test transfer to synonyms using frozen routing responses from past inputs."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from math import sqrt
import multiprocessing as mp
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import qk_new_pairs as base


ar, agg, data, qr, report = base.ar, base.agg, base.data, base.qr, base.report
MARKS = base.MARKS
WORDS, ROUTES = data.PAIR_WORDS, base.st.latent.ROUTES
SIDE = WORDS * ROUTES
WIDTH = 2 * SIDE
DATA_SEED, SHUFFLE_SEED = 121838, 121839
BETAS, EPS = (.9, .95), 1e-8
ARMS = ('freeze', 'function', 'shuffled', 'identity', 'hidden', 'seen', 'frequency',
        'popular', 'spectral', 'scores', 'joint', 'open', 'single')
RATES = (.03, .10, .3, 1.)
FEATURES = tuple(arm for arm in ARMS if arm not in ('freeze', 'open', 'single'))
METHODS = ('temper', 'repair', 'both', 'flat', 'none', 'blend')
REVISE_ARMS = ('freeze', *(f'{feature}__{method}' for feature in FEATURES for method in METHODS))
STUDY_ARMS = {'old': ARMS, 'revise': REVISE_ARMS}


def arm_parts(arm):
    feature, _, method = arm.partition('__')
    return feature, method


def uses_blend(arm):
    return arm == 'single' or arm_parts(arm)[1] == 'blend'


def make_task(train_x, panels, pairs, aliases, world):
    """Use rule metadata only to author and verify the offline task."""
    data.verify_pairs(pairs)
    rng = np.random.default_rng(world + DATA_SEED)
    classes = rng.choice(4, 2, replace=False)
    rules = rng.choice(np.arange(1, ROUTES), 2, replace=False)
    original = train_x.numpy()
    x = original[qr.JOINT:].copy()
    historical_ids = data.pair_ids(original[:qr.JOINT])
    pair_a, pair_b = np.divmod(np.arange(WORDS ** 2), WORDS)
    class_a, class_b = pairs['class_a'][pair_a], pairs['class_b'][pair_b]
    held = pairs['pair_held'].ravel()
    public = pairs['pair_e'].ravel() == 0
    assert not held[historical_ids].any()
    stable = public & ~np.isin(class_a, classes)
    background = np.flatnonzero(stable & ~held)
    groups, taught = {}, []
    labels = np.zeros(WORDS ** 2, dtype=np.uint8)
    for cls, rule in zip(classes, rules, strict=True):
        affected = public & (class_a == cls)
        pair = rng.choice(np.flatnonzero(affected & ~held))
        taught.append(pair)
        labels[affected] = rule
        same_a, same_b = pair_a == pair_a[pair], pair_b == pair_b[pair]
        groups['taught', int(rule)] = np.array([pair])
        groups['novel', int(rule)] = np.flatnonzero(affected & ~same_a & ~same_b)
        groups['overlap', int(rule)] = np.flatnonzero(affected & (same_a ^ same_b))
        assert tuple(len(groups[panel, int(rule)]) for panel in ('taught', 'novel', 'overlap')) == (1, 4, 4)
    groups['stable', 0] = np.flatnonzero(stable & held)
    assert len(background) == 12 and len(groups['stable', 0]) == 6
    assert np.isin(np.r_[taught, background], historical_ids).all()

    slots = np.stack([rng.choice(data.BATCH, len(taught), replace=False) for _ in range(data.REVIEW)])
    taught_mask = np.zeros(x.shape[:2], dtype=bool)
    indices = np.arange(data.REVIEW)[:, None], slots
    taught_mask[indices] = True
    ids = np.empty(x.shape[:2], dtype=np.int64)
    ids[indices] = taught
    ids[~taught_mask] = rng.choice(background, int((~taught_mask).sum()))
    rule = labels[ids]
    base.set_cues(x, ids)
    np.testing.assert_array_equal(data.pair_ids(x), ids)
    np.testing.assert_array_equal(np.sort(rule, axis=1)[:, -2:], np.broadcast_to(np.sort(rules), slots.shape))
    assert np.array_equal(rule != 0, taught_mask)
    _, clean = data.select_rows(x, aliases, rule)
    noise_state = rng.bit_generator.state
    observed, noise = data.corrupt(clean, rng)
    evaluation = {}
    for (panel, e), support in groups.items():
        source = panels['old_seen' if panel == 'stable' else 'tail_held']
        words = source['x'][e].numpy().copy()
        repeats, rem = divmod(data.EVAL_ROWS, len(support))
        assert rem == 0
        assigned = rng.permutation(np.repeat(support, repeats))
        base.set_cues(words, assigned)
        pos, target = data.select_rows(words, aliases, e)
        np.testing.assert_array_equal(pos, source['pos'][e])
        np.testing.assert_array_equal(target, source['y'][e])
        np.testing.assert_array_equal(data.pair_ids(words), assigned)
        if panel != 'taught':
            assert not np.isin(support, ids).any()
        evaluation[panel, e] = words, target
        if panel == 'novel':
            local = data.select_rows(words, aliases, 0)[1]
            assert (local != target).all()
            evaluation['novel_local', e] = words, local
    tail = panels['tail_held']
    for e in range(1, ROUTES):
        words, target = tail['x'][e].numpy(), tail['y'][e]
        pos, check = data.select_rows(words, aliases, e)
        np.testing.assert_array_equal(pos, tail['pos'][e])
        np.testing.assert_array_equal(check, target)
        assert (pairs['pair_e'].ravel()[data.pair_ids(words)] == e).all()
        evaluation['old_tail', e] = words, target
    for words, target in evaluation.values():
        assert words.shape == (data.EVAL_ROWS, 45) and target.shape == (data.EVAL_ROWS,)
        assert np.unique(data.table_keys(words)).size == data.EVAL_ROWS
    base.check_table_disjoint(original, evaluation)
    offline = dict(pair=ids, rule=rule, slots=slots, clean=clean, redrawn=noise, held=held,
                   historical_counts=np.bincount(historical_ids.ravel(), minlength=WORDS ** 2),
                   classes=classes.tolist(), rules=rules.tolist(), taught=[int(pair) for pair in taught],
                   background=background.tolist(), noise_state=noise_state)
    return (torch.from_numpy(x), torch.from_numpy(observed).long()), evaluation, offline


def cue_ids(x):
    return x[..., 42] - 71, x[..., 43] - 83


def old_gate(model, a, b):
    gate = model.gate(model.A[a] * model.B[b])
    return gate if model.spec['split'] else gate.log_softmax(-1)


def normalized_side(rows):
    return F.pad(F.normalize(rows, dim=-1), (0, SIDE - rows.shape[-1]))


@torch.no_grad()
def history_profiles(model, past_x, world, arms):
    """Only observed historical pairs can contribute frozen responses to a profile."""
    assert past_x.shape == (qr.JOINT, data.BATCH, 45)
    a, b = cue_ids(past_x)
    counts = torch.bincount((a * WORDS + b).flatten(), minlength=WORDS ** 2).reshape(WORDS, WORDS)
    seen = counts.ne(0)
    modes = {'function' if arm in ('open', 'single') else arm_parts(arm)[0] for arm in arms}
    tables, audit = {}, dict(history_examples=counts.sum().item(), history_pairs=seen.sum().item(),
                            history_gate_rows=0, spectral_product_mac=0)
    if modes.intersection(('function', 'shuffled')):
        a, b = seen.nonzero(as_tuple=True)
        values = model.A.new_zeros((WORDS, WORDS, ROUTES))
        values[a, b] = old_gate(model, a, b).exp() - 1 / ROUTES
        tables['function'] = values.flatten(1), values.transpose(0, 1).flatten(1)
        audit['history_gate_rows'] = len(a)
        if 'shuffled' in modes:
            rng = torch.Generator(device='cpu').manual_seed(world + SHUFFLE_SEED)
            orders = [torch.randperm(WORDS, generator=rng) for _ in range(2)]
            tables['shuffled'] = tuple(table[order] for table, order in zip(tables['function'], orders, strict=True))
            audit['shuffle_orders'] = [order.tolist() for order in orders]
    if 'identity' in modes:
        eye = torch.eye(WORDS, dtype=model.A.dtype, device=model.A.device)
        tables['identity'] = eye, eye
    if 'hidden' in modes:
        tables['hidden'] = model.A, model.B
    for name in ('seen', 'popular', 'frequency', 'spectral'):
        if name not in modes:
            continue
        matrix = (seen if name == 'seen' else counts).to(model.A)
        if name in ('frequency', 'spectral'):
            matrix = matrix.log1p()
        if name == 'spectral':
            left, singular, right = torch.linalg.svd(matrix.double(), full_matrices=False)
            matrix = ((left[:, :4] * singular[:4]) @ right[:4]).to(model.A)
            audit['spectral_product_mac'] = WORDS * WORDS * 4
        tables[name] = matrix, matrix.T
    audit['history_gate_mac'] = audit['history_gate_rows'] * model.gate.head.weight.numel()
    return counts, {name: tuple(normalized_side(side) for side in pair) for name, pair in tables.items()}, audit


@torch.no_grad()
def features(model, tables, x, prior, arm):
    arm, _ = arm_parts(arm)
    a, b = cue_ids(x)
    if arm in ('scores', 'joint'):
        values = prior.exp() if arm == 'scores' else model.A[a] * model.B[b]
        side = normalized_side(values)
        sides = side, side
    else:
        name = 'function' if arm in ('open', 'single') else arm
        first, second = tables[name]
        sides = first[a], second[b]
    return torch.cat(sides, dim=-1) / sqrt(2)


@torch.no_grad()
def base_prior(prior, method):
    if method in ('', 'repair'):
        return prior
    winner = prior.argmax(-1, keepdim=True)
    if method == 'flat':
        scores = torch.full_like(prior, .1).scatter_(-1, winner, .7).log()
    else:
        scores = (.9 * prior.double().exp() + .1 / ROUTES).log().to(prior)
        top = scores.gather(-1, winner)
        other = scores.scatter(-1, winner, -torch.inf).amax(-1, keepdim=True)
        # Keep the original winner strict even when calibration rounds a gap to zero.
        raised = torch.nextafter(other, torch.full_like(other, torch.inf))
        scores.scatter_(-1, winner, torch.where(top > other, top, raised))
    other = scores.scatter(-1, winner, -torch.inf).amax(-1, keepdim=True)
    assert scores.gather(-1, winner).gt(other).all()
    return scores


def gate_scores(prior, phi, weight, arm, *, calibrated=None):
    residual = F.linear(phi, weight)
    if arm != 'open' and arm_parts(arm)[1] != 'none':
        residual = prior[:, :1].exp() * residual
    return (prior if calibrated is None else calibrated) + residual


@torch.no_grad()
def repair_signal(prior, logits, y):
    answer = base.answer_log_likelihoods(logits, y)
    old = prior.argmax(-1, keepdim=True)
    best = answer.argmax(-1, keepdim=True)
    predicted = logits.argmax(-1)
    eligible = predicted.gather(-1, old).squeeze(-1).ne(y) & predicted.gather(-1, best).squeeze(-1).eq(y)
    return answer.softmax(-1), eligible


@torch.no_grad()
def revise_credit(prior, calibrated, likelihood, eligible, method):
    if method == 'temper':
        return likelihood
    anchor = prior.exp() if method == 'repair' else calibrated.softmax(-1)
    return torch.where(eligible[:, None], likelihood, anchor)


@torch.no_grad()
def read_branches(model, x):
    prior, logits, _, _ = agg._read(model, x, 'probability', 'k', 'native')
    assert prior.shape == (len(x), ROUTES) and logits.shape == (len(x), ROUTES, data.COLORS)
    assert torch.isfinite(prior).all() and torch.isfinite(logits).all()
    torch.testing.assert_close(prior.exp().sum(-1), torch.ones_like(prior[:, 0]))
    return prior, logits


@torch.no_grad()
def blend_inputs(model, x):
    f, keys, colors, _, _ = ar.st.core.cue_features(x, model.K.dtype)
    return f, keys, model.V[colors]


def blended_logits(model, inputs, log_gate):
    f, keys, values = inputs
    k = (1 + log_gate.exp() @ (model.K - 1)).unsqueeze(1)
    q = torch.ones_like(model.Q[:1]).expand(len(f), -1, -1)
    branches = torch.arange(ROUTES, device=f.device)
    attention = agg._branch_scores(model, f, keys, q, k, branches).softmax(-1)
    return agg._value_logits(model, None, values, attention, branches).squeeze(1)


def update_loss(model, prior, phi, weight, arm, y, teacher=None, inputs=None, *, calibrated=None):
    log_gate = gate_scores(prior, phi, weight, arm, calibrated=calibrated).log_softmax(-1)
    if uses_blend(arm):
        return F.cross_entropy(blended_logits(model, inputs, log_gate), y)
    return -(teacher * log_gate).sum(-1).mean()


@torch.no_grad()
def score(prior, current, logits, clean):
    # Select each read from its prefix scores before using any answer.
    index = torch.arange(len(clean))
    selected = current.argmax(-1)
    old = prior.argmax(-1)
    chosen = logits[index, selected].double().numpy()
    y = torch.as_tensor(clean).long()
    hits = logits.argmax(-1).eq(y[:, None])
    probs = chosen - np.logaddexp.reduce(chosen, axis=-1, keepdims=True)
    nll = float(data.expected_nll(chosen, clean).mean())
    mass = current.double().softmax(-1).mean(0)
    return dict(n=len(clean), accuracy=float(hits[index, selected].double().mean()),
                nll=nll, risk=nll - report.ENTROPY,
                old_accuracy=float(hits[index, old].double().mean()),
                public_accuracy=float(hits[:, 0].double().mean()),
                any_expert_accuracy=float(hits.any(-1).double().mean()),
                target_probability=float(np.exp(probs[np.arange(len(y)), clean]).mean()),
                **{f'prior_{route}': float(p) for route, p in enumerate(mass)})


@torch.no_grad()
def evaluation_cache(model, evaluation, tables, arms):
    cache = {}
    for (panel, rule), (words, _) in evaluation.items():
        if panel == 'novel_local':
            assert words is evaluation['novel', rule][0]
            continue
        x = torch.from_numpy(words)
        prior, logits = read_branches(model, x)
        hard_prior, hard_logits, _, pick = agg._read(model, x, 'hard', 'k', 'native')
        torch.testing.assert_close(prior, hard_prior, atol=0, rtol=0)
        torch.testing.assert_close(prior.argmax(-1), pick)
        selected = logits[torch.arange(len(x)), pick]
        torch.testing.assert_close(selected, hard_logits)
        torch.testing.assert_close(selected.argmax(-1), hard_logits.argmax(-1))
        cache[panel, rule] = prior, logits, {arm: features(model, tables, x, prior, arm) for arm in arms}
    return cache


def train_world(model, past_x, stream, evaluation, world, arms, rates, digest, *, study='old'):
    """Advance all conditions on the same current batch using fresh Adam states."""
    frozen_hash = qr.weights_hash(model)
    model.requires_grad_(False)
    started = perf_counter()
    counts, tables, audit = history_profiles(model, past_x, world, arms)
    audit['history_seconds'] = perf_counter() - started
    audit['history_tensors_sha256'] = digest(counts.numpy(), *(side.numpy() for pair in tables.values() for side in pair))
    audit['history_table_order'] = list(tables)
    active = tuple(arm for arm in arms if arm != 'freeze')
    weights, optimizers, clocks = {}, {}, {}
    for arm in active:
        for rate in rates:
            key = arm, rate
            weight = torch.nn.Parameter(model.A.new_zeros((ROUTES, WIDTH)))
            weights[key] = weight
            optimizers[key] = torch.optim.Adam([weight], lr=rate, betas=BETAS, eps=EPS, foreach=False)
            clocks[key] = 0.
    started = perf_counter()
    eval_cache = evaluation_cache(model, evaluation, tables, active)
    audit['evaluation_cache_seconds'] = perf_counter() - started
    audit['evaluation_cache_forward_mac'] = len(eval_cache) * data.EVAL_ROWS * sum(
        ar.forward_mac(model, read, diagnostic=False) for read in ('probability', 'hard'))
    curves, updates, cache_trace = [], [], []
    router = model.gate.head.weight.numel()
    teacher_mac = ar.forward_mac(model, 'probability', diagnostic=False)
    blend_mac = ROUTES * model.K.shape[-1] + agg.MATCH_MAC + 4 * data.COLORS
    residual_mac = ROUTES * WIDTH
    revise = study == 'revise'
    methods = tuple(dict.fromkeys(arm_parts(arm)[1] for arm in active))
    needs_teacher = any(not uses_blend(arm) for arm in active)
    needs_blend = any(uses_blend(arm) for arm in active)
    eval_bases = ({key: {method: base_prior(prior, method) for method in methods}
                   for key, (prior, _, _) in eval_cache.items()} if revise else {})
    frozen_rows = {}
    baseline_hashes = {}

    @torch.no_grad()
    def measure(step):
        for (panel, rule), (_, clean) in evaluation.items():
            cache_key = ('novel', rule) if panel == 'novel_local' else (panel, rule)
            prior, logits, phis = eval_cache[cache_key]
            identity = dict(world=world, update=step, panel=panel, rule=rule,
                            target_rule=0 if panel == 'novel_local' else rule, inference='hard')
            if step == 0:
                frozen_rows[panel, rule] = score(prior, prior, logits, clean)
            if 'freeze' in arms:
                curves.append(dict(**identity, arm='freeze', rate=0., **frozen_rows[panel, rule]))
            for (arm, rate), weight in weights.items():
                calibrated = eval_bases[cache_key][arm_parts(arm)[1]] if revise else None
                current = gate_scores(prior, phis[arm], weight, arm, calibrated=calibrated)
                if step == 0 and revise:
                    index = torch.arange(len(prior))
                    original_pick, new_pick = prior.argmax(-1), current.argmax(-1)
                    torch.testing.assert_close(current, calibrated, rtol=0, atol=0)
                    torch.testing.assert_close(new_pick, original_pick, rtol=0, atol=0)
                    torch.testing.assert_close(logits[index, new_pick].argmax(-1),
                                               logits[index, original_pick].argmax(-1), rtol=0, atol=0)
                if step == 0 and not revise:
                    torch.testing.assert_close(current, prior, rtol=0, atol=0)
                    result = frozen_rows[panel, rule]
                else:
                    result = score(prior, current, logits, clean)
                curves.append(dict(**identity, arm=arm, rate=rate, **result))

    for (panel, rule), (prior, logits, _) in eval_cache.items():
        baseline_hashes[f'{panel}/{rule}'] = digest(prior.numpy(), logits.numpy())
    measure(0)
    if 'freeze' in arms:
        updates.append(dict(world=world, arm='freeze', rate=0., update=0, adam_step=0, n=0, loss=None,
                            seconds=0., update_seconds=0., cached_forward_mac=0, uncached_forward_mac=0,
                            weight_sha256=None))
        if revise:
            updates[-1].update(repair_eligible=None, teacher_non_old_mass=None)
    for step, (x, y) in enumerate(zip(*stream, strict=True), 1):
        if active:
            started = perf_counter()
            with torch.no_grad():
                teacher = None
                if needs_teacher:
                    prior, logits = read_branches(model, x)
                    if revise:
                        teacher, eligible = repair_signal(prior, logits, y)
                    else:
                        teacher = base.teacher_targets(logits, y, 'likelihood')
                else:
                    prior = old_gate(model, *cue_ids(x))
                inputs = blend_inputs(model, x) if needs_blend else None
                phis = {arm: features(model, tables, x, prior, arm) for arm in active}
                if revise:
                    batch_bases = {method: base_prior(prior, method) for method in methods}
                    credits, credit_stats = {}, {}
                    for method, calibrated in batch_bases.items():
                        if method == 'blend':
                            credits[method], credit_stats[method] = None, (None, None)
                        else:
                            credit = revise_credit(prior, calibrated, teacher, eligible, method)
                            credits[method] = credit
                            old = prior.argmax(-1, keepdim=True)
                            non_old = credit.double().scatter(-1, old, 0.).sum(-1)
                            credit_stats[method] = int(eligible.sum()), float(non_old.mean())
            cache_trace.append(dict(world=world, update=step, n=len(x), seconds=perf_counter() - started,
                                    old_gate_reads_per_example=1, teacher_reads_per_example=ROUTES if needs_teacher else 0,
                                    forward_mac=len(x) * (teacher_mac if needs_teacher else router)))
            for key, weight in weights.items():
                arm, rate = key
                _, method = arm_parts(arm)
                optimizer = optimizers[key]
                credit = credits[method] if revise else teacher
                calibrated = batch_bases[method] if revise else None
                started = perf_counter()
                optimizer.zero_grad(set_to_none=True)
                loss = update_loss(model, prior, phis[arm], weight, arm, y, credit, inputs, calibrated=calibrated)
                loss.backward()
                optimizer.step()
                seconds = perf_counter() - started
                clocks[key] += seconds
                adam_step = int(optimizer.state[weight]['step'].item())
                assert adam_step == step and torch.isfinite(loss).item()
                blended = uses_blend(arm)
                cached_mac = residual_mac + (blend_mac if blended else 0)
                updates.append(dict(world=world, arm=arm, rate=rate, update=step, adam_step=adam_step, n=len(y),
                                    loss=float(loss.detach()), seconds=seconds, update_seconds=clocks[key],
                                    cached_forward_mac=len(y) * cached_mac,
                                    uncached_forward_mac=len(y) * (cached_mac + (router if blended else teacher_mac)),
                                    weight_sha256=digest(weight.detach().numpy())))
                if revise:
                    count, mass = credit_stats[method]
                    updates[-1].update(repair_eligible=count, teacher_non_old_mass=mass)
        if step in MARKS:
            measure(step)
    assert qr.weights_hash(model) == frozen_hash and all(p.grad is None for p in model.parameters())
    audit.update(initial_reader_sha256=baseline_hashes, exact_initial_gate=True, frozen_weights_sha256=frozen_hash,
                 trainable_parameters_per_active_condition=ROUTES * WIDTH,
                 training_cache_seconds=sum(row['seconds'] for row in cache_trace),
                 training_cache_forward_mac=sum(row['forward_mac'] for row in cache_trace))
    return dict(curves=curves, updates=updates, batch_cache=cache_trace), audit


def task_records(world, stream, evaluation, offline, digest):
    x, y = (part.numpy() for part in stream)
    ids = offline['pair']
    training_counts = np.bincount(ids.ravel(), minlength=WORDS ** 2)
    replacements = [dict(world=world, update=i + 1, slot=j, pair=int(ids[i, j]), rule=int(offline['rule'][i, j]),
                         clean=int(offline['clean'][i, j]), observed=int(y[i, j]), redrawn=bool(offline['redrawn'][i, j]))
                    for i, j in np.ndindex(ids.shape)]
    mappings, evaluation_audit = [], {}
    for (panel, rule), (words, clean) in evaluation.items():
        order = data.pair_ids(words)
        uniq, counts = np.unique(order, return_counts=True)
        evaluation_audit[f'{panel}/{rule}'] = dict(sha256=digest(words, clean), pair_order=order.tolist())
        for pair, n in zip(uniq, counts, strict=True):
            a, b = divmod(int(pair), WORDS)
            mappings.append(dict(world=world, panel=panel, rule=rule, target_rule=0 if panel == 'novel_local' else rule,
                                 pair=int(pair), cue_a=a + 71, cue_b=b + 83, historical_held=bool(offline['held'][pair]),
                                 past_count=int(offline['historical_counts'][pair]),
                                 new_training_count=int(training_counts[pair]), evaluation_count=int(n)))
    audit = dict(data_seed=world + DATA_SEED, shuffle_seed=world + SHUFFLE_SEED, classes=offline['classes'],
                 rules=offline['rules'], taught_pairs=offline['taught'], background_pairs=offline['background'],
                 taught_slots=offline['slots'].tolist(), noise_state=offline['noise_state'],
                 review_pair_counts=training_counts.tolist(), historical_pair_counts=offline['historical_counts'].tolist(),
                 training_sha256=digest(x, y, ids, offline['rule'], offline['clean'], offline['redrawn']),
                 evaluation=evaluation_audit, table_disjoint=True)
    return dict(mappings=mappings, replacements=replacements), audit


@torch.no_grad()
def profile_diagnostics(model, past_x, mappings, offline, world, arms):
    """Use offline identities only after training, with one feature vector per unique pair."""
    representations = tuple(dict.fromkeys(arm_parts(arm)[0] for arm in arms if arm != 'freeze'))
    if not representations:
        return [], dict(profile_forward_mac=0, profile_seconds=0.)
    started = perf_counter()
    _, tables, setup = history_profiles(model, past_x, world, representations)
    ids = sorted({row['pair'] for row in mappings})
    index = {pair: i for i, pair in enumerate(ids)}
    x = torch.zeros((len(ids), 45), dtype=torch.long)
    base.set_cues(x.numpy(), np.asarray(ids))
    prior = old_gate(model, *cue_ids(x))
    winner = prior.argmax(-1).tolist()
    top = prior.topk(2, dim=-1).values
    gap = (top[:, 0] - top[:, 1]).tolist()
    taught = [index[pair] for pair in offline['taught']]
    first_rule, second_rule = offline['rules']
    rows = []
    for representation in representations:
        unit = F.normalize(features(model, tables, x, prior, representation), dim=-1).double()
        dots = (unit @ unit[taught].T).tolist()
        for row in mappings:
            i = index[row['pair']]
            first, second = dots[i]
            correct, score_match = None, None
            if row['panel'] in ('novel', 'overlap'):
                assert row['rule'] in (first_rule, second_rule)
                if first == second:
                    score_match = .5
                else:
                    correct = row['rule'] == (first_rule if first > second else second_rule)
                    score_match = float(correct)
            rows.append(dict(world=row['world'], panel=row['panel'], rule=row['rule'], pair=row['pair'],
                             representation=representation, old_top1=winner[i], old_log_gap=gap[i],
                             historical_count=row['past_count'], taught_pair_1=offline['taught'][0],
                             taught_pair_2=offline['taught'][1], taught_rule_1=first_rule, taught_rule_2=second_rule,
                             dot_1=first, dot_2=second, correct_match=correct, match_score=score_match))
    mac = (setup['history_gate_mac'] + setup['spectral_product_mac']
           + len(ids) * (model.gate.head.weight.numel() + 2 * WIDTH * len(representations)))
    return rows, dict(profile_forward_mac=mac, profile_seconds=perf_counter() - started)


def process_world(tag, expected, source_cfg, record, item, points, primary, arms, rates, study='old'):
    import universal as u

    source_tag, dataset_tag = base.ARCHIVES[tag]
    source, dataset = base.dose.open_archives(u, 'v5/' + source_tag, 'inputs/' + dataset_tag)
    archive = base.AnalysisArchive(u, tag)
    assert (archive.sha, source.sha, dataset.sha) == expected
    model, _, training, panels, path, joint_sha = base.load_joint(
        archive, source, dataset, source_cfg, record, item, points, primary)
    world = record['world']
    past_x = training[0][:qr.JOINT]
    with np.load(path, allow_pickle=False) as raw:
        fields = ('class_a', 'class_b', 'pair_e', 'pair_held', 'pair_perm')
        stream, evaluation, offline = make_task(training[0], panels, {key: raw[key] for key in fields},
                                                raw['alias_to_place'], world)
    records, task_audit = task_records(world, stream, evaluation, offline, u.digest)
    rows, learner_audit = train_world(model, past_x, stream, evaluation, world, arms, rates, u.digest, study=study)
    if study == 'revise':
        rows['profiles'], diagnostic_audit = profile_diagnostics(model, past_x, records['mappings'], offline, world, arms)
        learner_audit.update(diagnostic_audit)
    audit = dict(world=world, joint_file_sha256=joint_sha, exact_joint_evaluation=True,
                 past_inputs_sha256=u.digest(past_x.numpy()), **task_audit, **learner_audit)
    return dict(**rows, **records), audit, dict(analysis=archive.finish(), source=source.finish(), dataset=dataset.finish())


def run(args):
    import universal as u
    import util

    assert args.name.isidentifier() and args.name != args.archive
    assert len(args.worlds) == len(set(args.worlds)) and args.workers > 0
    assert len(args.arms) == len(set(args.arms)) and len(args.rates) == len(set(args.rates))
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    archive, source, dataset, cfg, records, items, points, primary, receipt_sha = base.open_joint_study(
        u, args.archive, args.worlds, receipt)
    st = base.st
    prefix = sys.modules[st.latent.PrefixRouter.__module__]
    paths, hashes = base.sc.copy_sources(out, u, (sys.modules[__name__], base, ar, agg, base.dose, st, qr, report,
                                                  data, st.core, st.gain, st.latent, st.prior, prefix, prefix.learn,
                                                  sys.modules[st.TopKSAE.__module__], u, util))
    expected = archive.sha, source.sha, dataset.sha
    upstream = dict(analysis=archive, source=source, dataset=dataset)
    tables, audits = defaultdict(list), []
    with (out / 'progress.jsonl').open('x', buffering=1) as progress, ProcessPoolExecutor(
            max_workers=min(args.workers, len(args.worlds)), mp_context=mp.get_context('spawn'),
            initializer=qr.cpu_setup) as pool:
        jobs = [pool.submit(process_world, args.archive, expected, cfg, records[w], items[w], points[w], primary[w],
                            args.arms, args.rates, args.study) for w in args.worlds]
        for world, job in zip(args.worlds, jobs, strict=True):
            rows, audit, inputs = job.result()
            for key, entries in rows.items():
                tables[key].extend(entries)
            audits.append(audit)
            for role, checked in inputs.items():
                parent = upstream[role]
                assert (checked['path'], checked['sha256']) == (str(parent.path), parent.sha)
                for key, digest in checked['files'].items():
                    assert parent.manifest['files'][key] == digest
                    if role != 'analysis':
                        assert archive.manifest['inputs'][role]['files'][key] == digest
                    parent.used[key] = digest
            progress.write(json.dumps(dict(world=world, status='complete')) + '\n')
    for key, rows in tables.items():
        if rows:  # A freeze-only run builds no training batch cache.
            report.write_csv(out / f'{key}.csv', rows)
    u.save(out / 'world_audit.json', audits)
    inputs = {role: reader.finish() for role, reader in upstream.items()}
    u.save(out / 'inputs.json', inputs)
    options = dict(vars(args))
    if args.study == 'old':
        del options['study']
    settings = dict(options=options, command=[sys.executable, *sys.argv], updates=MARKS,
                    device='cpu', threads_per_worker=1, deterministic=True, torch=str(torch.__version__),
                    numpy=np.__version__, data_seed_offset=DATA_SEED, shuffle_seed_offset=SHUFFLE_SEED,
                    adam=dict(betas=BETAS, eps=EPS), feature_width=WIDTH, residual_shape=[ROUTES, WIDTH],
                    task='Class and rule metadata is offline. The stream ledger records the complete review cue and redraw order over the original review evidence tables.',
                    features='Only original inputs through joint contribute historical counts or response profiles. Scores and joint use the current visible pair. Every side is L2 normalized and padded to 48.',
                    objective='Four detached likelihoods supervise gate CE over all 64 observed labels. Single uses answer CE through one blended K read. Only the new residual matrix has an optimizer.',
                    evaluation='Hard prefix selection precedes answer scoring. Old accuracy uses the frozen gate hard choice. Novel_local uses identical inputs and predictions with the ordinary target, indexed by the reassigned rule.',
                    costs='Forward matrix MACs only. Batch cache work is shared across active arms and rates. Cached update MACs include the residual and any live blended read. Uncached update MACs additionally charge the old gate and any four teacher reads. Historical setup, evaluation, backward, scalar work and SVD decomposition are outside the update MACs.',
                    clocks='The update clock covers loss, backward and Adam. Shared training cache, history and evaluation-cache times are recorded separately. Freeze is measured once and reused at all checkpoints.')
    if args.study == 'revise':
        settings.update(
            objective=('Temper uses the likelihood teacher. Repair, both, flat and none use that teacher only when the old route misses the observed answer and the likelihood winner predicts it. Other rows target that method’s frozen base prior. The loss averages all 64 rows. Blend uses observed-answer CE through one blended K read.'),
            calibration=('Temper, both, none and blend mix the old prior with 10% uniform mass. Flat assigns .7 to the original winner and .1 to each other route. Repair uses the raw prior. A rounded top tie is resolved by raising the original winner to the next representable log score. The residual is multiplied by the raw public probability except in none.'),
            costs=('Each cached update uses 4 × 96 residual MACs per example. Blend also uses 4 × K width MACs for gain blending, 32 × 24 + 4 × 24 for matching, and 4 × 16 for the value read. Uncached likelihood methods charge the old gate and four separate match and value reads. Uncached blend charges the old gate in addition to its cached cost. Cache rows charge actual shared old reads once. Prior calibration, eligibility and teacher statistics are scalar operations. Post-training diagnostics have a separate forward MAC and time ledger excluding SVD decomposition.'),
            diagnostic=('Repair eligibility counts apply to all likelihood methods. Non-old teacher mass is averaged over the full batch and excludes the raw old top route. Blend and freeze have no teacher statistics. Profile diagnostics follow training and compare unit vectors with the two taught vectors. Novel and overlap ties score .5 and leave correct_match blank.'))
    u.save(out / 'settings.json', settings)
    base.sc.verify_sources(out, u, paths, hashes)
    assert u.sha(receipt) == receipt_sha
    u.seal(out, dict(kind='v5_qk_profile', settings=settings, inputs=inputs, sources=hashes, access_sha256=receipt_sha))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--archive', choices=base.ARCHIVES, default='q29v0')
    parser.add_argument('--worlds', type=int, nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--study', choices=STUDY_ARMS, default='old')
    parser.add_argument('--arms', choices=tuple(dict.fromkeys((*ARMS, *REVISE_ARMS))), nargs='+')
    parser.add_argument('--rates', type=float, nargs='+', default=RATES)
    args = parser.parse_args(argv)
    allowed = STUDY_ARMS[args.study]
    if args.arms is None:
        args.arms = allowed
    elif not set(args.arms).issubset(allowed):
        parser.error(f'arm unavailable for --study {args.study}')
    return args


if __name__ == '__main__':
    run(parse_args())
