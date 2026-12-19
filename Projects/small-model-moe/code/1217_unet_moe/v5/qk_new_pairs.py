"""Continue a sealed K-only reader on exceptions to its public cue rule."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import csv
from hashlib import sha256
import json
import multiprocessing as mp
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import qk_aggregate_run as ar
import qk_dose as dose
import syn_confirm as sc
import syn_transfer as st


agg, data, qr, report = ar.agg, ar.data, ar.qr, ar.report
ARCHIVES = {'q29v0': ('q20a', 'v5d4'), 'q30cheap': ('q30a', 'v5g7'), 'q49base': ('q49a', 'v5g8'),
            'q51base': ('q51a', 'v5g9'), 'q54base': ('q54a', 'v5h0'), 'q58recent': ('q58a', 'v5h2'),
            'q62recent': ('q62a', 'v5h3')}
ARMS = ('freeze', 'all', 'guard', 'gate_ce', 'likelihood', 'winner', 'shuffled')
TEACHERS = ('likelihood', 'winner', 'shuffled')
CONDITION = st.latent.CONDITION
# Each write arm specifies its base objective and the condition tensors it updates.
WRITE_ARMS = {
    'local_ab': ('likelihood', ('A', 'B')),
    'local_a': ('likelihood', ('A',)),
    'local_b': ('likelihood', ('B',)),
    'global': ('likelihood', ('gate_weight', 'gate_bias')),
    'local_hard': ('winner', ('A', 'B')),
    'local_ce': ('gate_ce', ('A', 'B')),
    'anchor': ('likelihood', CONDITION),
    'same_anchor': ('likelihood', CONDITION),
    'wrong_anchor': ('likelihood', CONDITION),
    'local_anchor': ('likelihood', ('A', 'B')),
}
ANCHORS = ('anchor', 'same_anchor', 'wrong_anchor', 'local_anchor')
# Each past arm specifies the probe construction, target shuffle and active tensors.
PAST_ARMS = {
    'past': ('roll', False, CONDITION),
    'past_wrong': ('roll', True, CONDITION),
    'local_past': ('roll', False, ('A', 'B')),
    'replay': ('replay', False, CONDITION),
    'replay_wrong': ('replay', True, CONDITION),
    'local_replay': ('replay', False, ('A', 'B')),
    'soft_past': ('soft', False, CONDITION),
    'soft_wrong': ('soft', True, CONDITION),
}
# Each repair arm specifies recurrence, target, replay and active tensors.
REPAIR_ARMS = {
    'repair_all': (False, 'likelihood', True, CONDITION),
    'repair_ab': (False, 'likelihood', True, ('A', 'B')),
    'repair_a': (False, 'likelihood', True, ('A',)),
    'recur_all': (True, 'likelihood', True, CONDITION),
    'recur_ab': (True, 'likelihood', True, ('A', 'B')),
    'recur_a': (True, 'likelihood', True, ('A',)),
    'recur_b': (True, 'likelihood', True, ('B',)),
    'recur_wrong': (True, 'shuffled', True, ('A', 'B')),
    'recur_hard': (True, 'winner', True, ('A', 'B')),
    'recur_free': (True, 'likelihood', False, ('A', 'B')),
    'repair_free': (False, 'likelihood', False, ('A', 'B')),
}
TIMING_MATCH = {'exact_ab': 'exact', 'any_ab': 'winner', 'cosine_ab': 'cosine',
                'size_ab': 'eligible_count', 'anysize_ab': 'batch_count'}
TIMING_ARMS = ('freeze', 'gate_ce', 'likelihood', 'repair_ab', 'recur_ab', 'local_replay', *TIMING_MATCH)
TIMINGS = ('regular', 'shuffle', 'gapped')
TIMING_SEED_OFFSET = 1218370
SIZE_SEED_OFFSET = 121837
SIZE_ARMS = ('size_ab', 'anysize_ab')
REPAIR_METHODS = REPAIR_ARMS | dict.fromkeys(TIMING_MATCH, REPAIR_ARMS['recur_ab'])
REPAIR_REPLAY = tuple(arm for arm, (_, _, replay, _) in REPAIR_METHODS.items() if replay)
RECUR_COSINE = .90
CONDITION_ARMS = WRITE_ARMS | {arm: ('likelihood', names) for arm, (_, _, names) in PAST_ARMS.items()}
CONDITION_ARMS |= {arm: (objective, names) for arm, (_, objective, _, names) in REPAIR_METHODS.items()}
DISTILL_ARMS = (*ANCHORS, *PAST_ARMS, *REPAIR_REPLAY)
STUDY_ARMS = {'old': ARMS, 'write': tuple(WRITE_ARMS), 'past': tuple(PAST_ARMS),
              'repair': tuple(REPAIR_ARMS), 'timing': TIMING_ARMS}
PROBE_ROLL = 17
PAST_SEED_OFFSET = 121834
SOFT_WEIGHTS = (.75, .25)
READS = ('channels', 'hard')
MARKS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
SEED_OFFSET = 121831
RULES = np.array([1, 2, 3, 1, 2, 3])
RATES = dict(lr_q=(0., .08, .08, .08), lr_c=.036, lr_v=.004)
GATE_RATES = dict(lr_q=0., lr_c=.036, lr_v=0., lr_private_value=0.)


class AnalysisArchive(st.Archive):
    """Use the usual member verification for an analysis without a registry ID."""
    def __init__(self, u, tag):
        self.u = u
        self.root = u.ROOT / 'analysis' / tag
        self.path = self.root / 'manifest.json'
        self.sha = u.sha(self.path)
        self.manifest = u.read(self.path)
        assert self.manifest['kind'] == 'v5_qk_aggregate'
        self.used = {}


def set_cues(x, ids):
    a, b = np.divmod(ids, data.PAIR_WORDS)
    x[..., 42], x[..., 43] = a + 71, b + 83


def pair_assignment(pairs, rng):
    data.verify_pairs(pairs)
    held = data.pool(pairs, 0, True)
    a, b = np.divmod(held, data.PAIR_WORDS)
    for ids in (a, b):
        np.testing.assert_array_equal(np.sort(ids), np.arange(data.PAIR_WORDS))
    ordered = rng.permutation(held)
    return ordered[:len(RULES)], ordered[len(RULES):]


def check_table_disjoint(x, panels):
    train = np.unique(data.table_keys(x))
    for name, (words, _) in panels.items():
        assert not np.intersect1d(train, data.table_keys(words)).size, name


def make_task(training, panels, pairs, aliases, world):
    """Create one paired stream and evaluation set using offline rule metadata."""
    rng = np.random.default_rng(world + SEED_OFFSET)
    new, common = pair_assignment(pairs, rng)
    original_x = training[0][qr.JOINT:].numpy()
    original_y = training[1][qr.JOINT:].numpy()
    assert not training[2][qr.JOINT:].any()
    old_ids = data.pair_ids(training[0].numpy())
    assert not pairs['pair_held'].ravel()[old_ids].any()
    x, y = original_x.copy(), original_y.copy()
    slots = np.stack([rng.choice(data.BATCH, len(new), replace=False) for _ in x])
    updates = np.arange(len(x))[:, None]
    changed = x[updates, slots]
    set_cues(changed, new)
    _, clean = data.select_rows(changed, aliases, RULES)
    _, old_clean = data.select_rows(original_x[updates, slots], aliases, 0)
    assert (clean != old_clean).all()
    observed, noise = data.corrupt(clean, rng)
    x[updates, slots], y[updates, slots] = changed, observed
    np.testing.assert_array_equal(data.pair_ids(x)[updates, slots], np.broadcast_to(new, slots.shape))
    untouched = np.ones(y.shape, dtype=bool)
    untouched[updates, slots] = False
    np.testing.assert_array_equal(x[untouched], original_x[untouched])
    np.testing.assert_array_equal(y[untouched], original_y[untouched])

    old, tail = panels['old_seen'], panels['tail_held']
    evaluation = {(('old_common' if e == 0 else 'old_rare'), e): (old['x'][e].numpy(), old['y'][e])
                  for e in range(4)}
    groups = (common, *(new[RULES == e] for e in range(1, 4)))
    for e, ids in enumerate(groups):
        words, target = tail['x'][e].numpy().copy(), tail['y'][e]
        repeats, remainder = divmod(len(words), len(ids))
        assert remainder == 0
        assigned = rng.permutation(np.repeat(ids, repeats))
        set_cues(words, assigned)
        pos, check = data.select_rows(words, aliases, e)
        np.testing.assert_array_equal(check, target)
        np.testing.assert_array_equal(pos, tail['pos'][e])
        np.testing.assert_array_equal(data.pair_ids(words), assigned)
        evaluation['held_common' if e == 0 else 'new_rare', e] = words, target
    check_table_disjoint(x, evaluation)
    eval_common = data.pair_ids(evaluation['held_common', 0][0])
    assert not np.isin(eval_common, data.pair_ids(x)).any()
    mapping = dict(pairs=np.concatenate((new, common)), rules=np.concatenate((RULES, np.zeros_like(common))),
                   slots=slots, clean=clean, observed=observed, noise=noise)
    return (torch.from_numpy(x), torch.from_numpy(y)), evaluation, mapping


def replacement_digest(words, pair, rule, clean, observed, noise):
    """Hash complete inserted records in canonical order, retaining duplicates."""
    rows = np.column_stack((words.reshape(-1, words.shape[-1]),
                            *(field.ravel() for field in (pair, rule, clean, observed, noise))))
    return sha256(b''.join(sorted(row.tobytes() for row in rows.astype('<i8')))).hexdigest()


def retime_task(stream, evaluation, mapping, world, timing):
    """Move whole inserted examples within the original designated slots."""
    x, y = (part.numpy() for part in stream)
    slots = mapping['slots']
    steps, per_step = slots.shape
    positions = np.arange(steps)[:, None], slots
    original = np.arange(slots.size).reshape(slots.shape)
    order = original
    if timing == 'shuffle':
        rng = np.random.default_rng(world + TIMING_SEED_OFFSET)
        order = rng.permutation(original.ravel()).reshape(slots.shape)
    elif timing == 'gapped':
        half = per_step // 2
        order = np.empty_like(original)
        order[::2] = original[:, :half].reshape(-1, per_step)
        order[1::2] = original[:, half:].reshape(-1, per_step)
    np.testing.assert_array_equal(np.sort(order.ravel()), original.ravel())

    words = x[positions]
    pair = np.broadcast_to(mapping['pairs'][:per_step], slots.shape)
    rule = np.broadcast_to(RULES, slots.shape)
    fields = dict(pair=pair, rule=rule, **{key: mapping[key] for key in ('clean', 'observed', 'noise')})
    before = replacement_digest(words, *fields.values())
    source_step, source_column = np.divmod(order, per_step)
    fields = {key: value[source_step, source_column] for key, value in fields.items()}
    if timing != 'regular':
        x, y = x.copy(), y.copy()
        x[positions] = words[source_step, source_column]
        y[positions] = fields['observed']
        check_table_disjoint(x, evaluation)
        stream = torch.from_numpy(x), torch.from_numpy(y)
    np.testing.assert_array_equal(data.pair_ids(x)[positions], fields['pair'])
    np.testing.assert_array_equal(y[positions], fields['observed'])
    after = replacement_digest(x[positions], *fields.values())
    assert before == after
    ids, counts = np.unique(fields['pair'], return_counts=True)
    np.testing.assert_array_equal(ids, np.sort(mapping['pairs'][:per_step]))
    np.testing.assert_array_equal(counts, np.full(per_step, steps))
    if timing == 'gapped':
        pairs = mapping['pairs'][:per_step].reshape(2, -1)
        wanted = np.tile(np.concatenate((pairs, pairs), axis=1), (steps // 2, 1))
        np.testing.assert_array_equal(fields['pair'], wanted)
        np.testing.assert_array_equal(fields['rule'], rule)
    audit = dict(timing=timing, inserted_examples=int(slots.size), inserted_multiset_sha256=after,
                 inserted_pair_counts={int(pair_id): int(count) for pair_id, count in zip(ids, counts, strict=True)})
    return stream, dict(mapping, **fields, source_step=source_step, source_column=source_column), audit


def answer_log_likelihoods(logits, y):
    target = y[:, None, None].expand(-1, st.latent.ROUTES, 1)
    return logits.log_softmax(-1).gather(-1, target).squeeze(-1)


@torch.no_grad()
def teacher_targets(logits, y, arm):
    """Normalize answer likelihoods across routes without the prefix prior."""
    answer = answer_log_likelihoods(logits, y)
    if arm == 'winner':
        return F.one_hot(answer.argmax(-1), st.latent.ROUTES).to(answer.dtype)
    credit = answer.softmax(-1)
    return credit.roll(1, dims=-1) if arm == 'shuffled' else credit


def update(model, state, x, y, arm):
    if arm == 'freeze':
        return None, 0
    if arm in TEACHERS:
        log_gate, logits, _, _ = agg._read(model, x, 'probability', 'k', 'native')
        credit = teacher_targets(logits.detach(), y, arm)
        loss = -(credit * log_gate).sum(-1).mean()
        weights = st.latent._weights(model)
        names = st.latent.CONDITION
        grads = dict(zip(names, torch.autograd.grad(loss, tuple(weights[name] for name in names)), strict=True))
        grads.update({name: torch.zeros_like(weights[name]) for name in ('Q', 'K', 'V')})
        load = credit.sum(0)
        rates = dict(GATE_RATES, lr_q=load.new_zeros(st.latent.ROUTES))
        agg._apply(state, weights, grads, load, rates, 'k', 'shared')
        return float(loss.detach()), len(x)
    rates = GATE_RATES if arm == 'gate_ce' else RATES
    write = 'guard' if arm == 'guard' else 'all'
    result = agg.step(model, state, x, y, rates=rates, read='channels', parts='k', write=write)
    return float(result['loss']), result['admitted'] if arm == 'guard' else len(x)


def probe_loss(model, reference, x, arm):
    """Distill the initial gate on visible cue tokens only."""
    a, b = x[:, 42] - 71, x[:, 43] - 83
    real = a * data.PAIR_WORDS + b
    if arm == 'same_anchor':
        eligible = torch.ones_like(real, dtype=torch.bool)
    else:
        b = b.roll(PROBE_ROLL)
        eligible = ~torch.isin(a * data.PAIR_WORDS + b, real)
    pairs = (a * data.PAIR_WORDS + b)[eligible]
    if arm != 'same_anchor':
        assert not torch.isin(pairs, real).any()

    log_gate = model.gate(model.A[a] * model.B[b]).log_softmax(-1)
    with torch.no_grad():
        target = reference.gate(reference.A[a] * reference.B[b]).log_softmax(-1).exp()
    return masked_probe_ce(log_gate, target, eligible, arm == 'wrong_anchor'), pairs


def masked_probe_ce(log_gate, target, eligible, wrong):
    if wrong:
        target[eligible] = target[eligible].roll(1, dims=0)
    ce = -(target * log_gate).sum(-1)
    # The gates run on the full batch. An empty mask has zero loss and gradient.
    return ce.masked_fill(~eligible, 0.).sum() / max(1, int(eligible.sum()))


def past_pair_bank(train_x):
    """Index only the visible pairs consumed before the joint checkpoint."""
    ids = data.pair_ids(train_x[:qr.JOINT].numpy())
    bank = np.zeros(data.PAIR_WORDS ** 2, dtype=bool)
    bank[ids] = True
    return torch.from_numpy(bank)


def past_probe_batch(x, bank, generator, arm):
    """Return proposed pair IDs and a slot mask derived only from inputs."""
    mode, _, _ = PAST_ARMS[arm]
    a, b = x[:, 42] - 71, x[:, 43] - 83
    real = a * data.PAIR_WORDS + b
    if mode == 'roll':
        first = a * data.PAIR_WORDS + b.roll(PROBE_ROLL)
        return first, None, bank[first] & ~torch.isin(first, real)

    ids, = bank.nonzero(as_tuple=True)  # Ascending pair ID defines the sampling order.
    first = ids[torch.randint(len(ids), (len(x),), generator=generator)]
    eligible = bank[first] & ~torch.isin(first, real)
    if mode == 'replay':
        return first, None, eligible
    second = ids[torch.randint(len(ids), (len(x),), generator=generator)]
    eligible = eligible & bank[second] & ~torch.isin(second, real)
    return first, second, eligible


def past_probe_loss(model, reference, probes, arm):
    first, second, eligible = probes

    def features(reader, ids):
        a = ids // data.PAIR_WORDS
        b = ids % data.PAIR_WORDS
        return reader.A[a] * reader.B[b]

    def log_probs(reader):
        z = features(reader, first)
        if second is not None:
            z = SOFT_WEIGHTS[0] * z + SOFT_WEIGHTS[1] * features(reader, second)
        return reader.gate(z).log_softmax(-1)

    log_gate = log_probs(model)
    with torch.no_grad():
        target = log_probs(reference).exp()
    return masked_probe_ce(log_gate, target, eligible, PAST_ARMS[arm][1])


def update_write(model, state, x, y, arm, reference, *, past_probes=None):
    objective, names = CONDITION_ARMS[arm]
    if objective == 'gate_ce':
        loss, *_ = agg._loss(model, x, y, 'channels', 'k')
    else:
        log_gate, logits, _, _ = agg._read(model, x, 'probability', 'k', 'native')
        credit = teacher_targets(logits.detach(), y, objective)
        loss = -(credit * log_gate).sum(-1).mean()
    pairs = ()
    if arm in ANCHORS:
        distillation, eligible_pairs = probe_loss(model, reference, x, arm)
        loss = loss + distillation
        pairs = eligible_pairs.tolist()
    elif arm in PAST_ARMS:
        first, _, eligible = past_probes
        loss = loss + past_probe_loss(model, reference, past_probes, arm)
        pairs = first[eligible].tolist()
    apply_condition_update(model, state, loss, names)
    return float(loss.detach()), len(x), pairs


def apply_condition_update(model, state, loss, names):
    weights = st.latent._weights(model)
    grads = torch.autograd.grad(loss, tuple(weights[name] for name in names))
    # The clock belongs to the active condition block. Never call Adam for
    # omitted tensors, since an inherited moment can move a zero-gradient weight.
    with torch.no_grad():
        state.condition_steps.add_(1)
        for name, grad in zip(names, grads, strict=True):
            weights[name].add_(state.shared_offsets(name, grad, state.condition_steps, GATE_RATES['lr_c']))


@torch.no_grad()
def repair_credit(reference, x, y, logits, arm, previous, *, size_generator=None):
    recur, objective, _, _ = REPAIR_METHODS[arm]
    z = reference.A[x[:, 42] - 71] * reference.B[x[:, 43] - 83]
    selected = reference.gate(z).argmax(-1)
    answer = answer_log_likelihoods(logits, y)
    winner = answer.argmax(-1)
    predicted = logits.argmax(-1)
    prior_answer = predicted.gather(1, selected[:, None]).squeeze(1)
    best_answer = predicted.gather(1, winner[:, None]).squeeze(1)
    eligible = prior_answer.ne(y) & best_answer.eq(y)
    admitted = eligible
    if recur:
        # Exact comparisons use a lossless encoding of the two visible token IDs.
        memory = z
        if arm == 'exact_ab':
            memory = (x[:, 42] - 71) * data.PAIR_WORDS + x[:, 43] - 83
        elif arm == 'any_ab':
            memory = None
        if previous is None:
            old_memory = None if memory is None else torch.zeros_like(memory)
            previous = old_memory, torch.zeros_like(winner), torch.zeros_like(eligible)
        old_memory, old_winner, old_eligible = previous
        if arm == 'any_ab':
            matches = winner[:, None].eq(old_winner) & old_eligible
        elif arm == 'exact_ab':
            matches = memory[:, None].eq(old_memory) & winner[:, None].eq(old_winner) & old_eligible
        else:
            similarities = F.normalize(z, dim=-1) @ F.normalize(old_memory, dim=-1).T
            matches = (similarities >= RECUR_COSINE) & old_eligible
            if arm != 'cosine_ab':
                matches &= winner[:, None].eq(old_winner)
        admitted = eligible & matches.any(-1)
        if arm in SIZE_ARMS:
            count = int(admitted.sum())
            candidates = eligible.nonzero(as_tuple=True)[0] if arm == 'size_ab' else torch.arange(len(x))
            if count:
                order = torch.randperm(len(candidates), generator=size_generator, device='cpu')
                admitted = torch.zeros_like(eligible)
                admitted[candidates[order[:count]]] = True
        previous = memory, winner, eligible
    if objective == 'winner':
        credit = F.one_hot(winner, st.latent.ROUTES).to(answer.dtype)
    else:
        credit = answer.softmax(-1)
        if objective == 'shuffled':
            credit = credit.roll(1, dims=-1)
    return credit, eligible, admitted, previous


def update_repair(model, state, x, y, arm, reference, previous, past_probes, *, size_generator=None):
    _, _, replay, names = REPAIR_METHODS[arm]
    log_gate, logits, _, _ = agg._read(model, x, 'probability', 'k', 'native')
    credit, eligible, admitted, previous = repair_credit(reference, x, y, logits.detach(), arm, previous,
                                                        size_generator=size_generator)
    loss = -(credit * log_gate).sum(-1).masked_fill(~admitted, 0.).mean()
    pairs = ()
    if replay:
        loss = loss + past_probe_loss(model, reference, past_probes, 'replay')
        first, _, keep = past_probes
        pairs = first[keep].tolist()
    apply_condition_update(model, state, loss, names)
    slots = admitted.nonzero(as_tuple=True)[0].tolist()
    return float(loss.detach()), int(eligible.sum()), slots, pairs, previous


def uses_cosine(arm, recur):
    return recur and arm not in ('exact_ab', 'any_ab')


def repair_mac(model, arm):
    recur, _, replay, _ = REPAIR_METHODS[arm]
    router = model.gate.head.weight.numel()
    return dict(reference_gate_mac_per_example=router,
                recurrence_match_mac_per_example=data.BATCH * model.cond_width if uses_cosine(arm, recur) else 0,
                past_replay_mac_per_example=2 * router if replay else 0)


def training_budget(model, arm):
    weights = st.latent._weights(model)
    names = CONDITION_ARMS[arm][1] if arm in CONDITION_ARMS else CONDITION
    trainable = 0 if arm == 'freeze' else sum(weights[name].numel() for name in names)
    if arm in ('all', 'guard'):
        trainable += weights['K'][1:].numel() + weights['V'].numel()
    needs_reference = arm in DISTILL_ARMS or arm in REPAIR_METHODS
    budget = dict(trainable_parameters=trainable,
                  reference_model_elements=sum(t.numel() for t in model.state_dict().values()) if needs_reference else 0,
                  reference_gate_parameters=sum(weights[name].numel() for name in CONDITION) if needs_reference else 0,
                  added_deployed_parameters=0)
    if arm in REPAIR_METHODS:
        recur, _, replay, _ = REPAIR_METHODS[arm]
        slots = data.BATCH if recur else 0
        cosine_slots = slots if uses_cosine(arm, recur) else 0
        budget.update(previous_feature_elements=cosine_slots * model.cond_width,
                      previous_winner_elements=slots, previous_eligibility_elements=slots,
                      temporary_similarity_elements=cosine_slots * data.BATCH,
                      replay_bank_bool_elements=data.PAIR_WORDS ** 2 if replay else 0,
                      **repair_mac(model, arm))
        if arm in TIMING_MATCH:
            budget.update(previous_cue_id_elements=slots if arm == 'exact_ab' else 0,
                          cue_comparisons_per_example=data.BATCH if arm == 'exact_ab' else 0,
                          winner_comparisons_per_example=0 if arm == 'cosine_ab' else data.BATCH)
    return budget


@torch.no_grad()
def evaluate(model, panels):
    for (panel, rule), (words, clean) in panels.items():
        x = torch.from_numpy(words)
        gate, branches, _, _ = agg._read(model, x, 'probability', 'k', 'native')
        hit = branches.argmax(-1).numpy() == clean[:, None]
        logp = branches.log_softmax(-1).gather(
            -1, torch.as_tensor(clean).long()[:, None, None].expand(-1, st.latent.ROUTES, 1)).squeeze(-1)
        best = logp.argmax(-1).numpy()
        priors = gate.exp()
        diagnostic = dict(best_expert_accuracy=float(hit[np.arange(len(clean)), best].mean()),
                          any_expert_accuracy=float(hit.any(1).mean()),
                          public_at_cut=float(priors[:, 0].ge(agg.PUBLIC_WRITE_CUT).double().mean()),
                          **{f'prior_{r}': float(p) for r, p in enumerate(priors.double().mean(0))},
                          **{f'expert_{r}_accuracy': float(acc) for r, acc in enumerate(hit.mean(0))})
        for read in READS:
            logits, _ = agg.predict(model, x, read, 'k')
            scores = logits.double().numpy()
            nll = float(data.expected_nll(scores, clean).mean())
            yield dict(panel=panel, rule=rule, inference=read, n=len(clean), nll=nll, risk=nll - report.ENTROPY,
                       accuracy=float((scores.argmax(-1) == clean).mean()), **diagnostic)


def assert_frozen(model, state, original, adam, arm):
    same = lambda a, b: torch.testing.assert_close(a, b, rtol=0, atol=0)
    same(model.Q, original.Q)
    same(model.K[0], original.K[0])
    for key in ('Q0', 'K0', 'W'):
        same(getattr(model, key), getattr(original, key))
    if arm in (*TEACHERS, 'gate_ce', *CONDITION_ARMS):
        for key in ('K', 'V'):
            same(getattr(model, key), getattr(original, key))
        for key in ('Q_m', 'Q_v', 'K_m', 'K_v', 'V_m', 'V_v', 'qk_steps', 'value_steps'):
            same(getattr(state, key), getattr(adam, key))
        assert state.condition_steps.item() == adam.condition_steps.item() + data.REVIEW
    if arm in CONDITION_ARMS:
        active = CONDITION_ARMS[arm][1]
        current, initial = st.latent._weights(model), st.latent._weights(original)
        for name in CONDITION:
            if name not in active:
                same(current[name], initial[name])
                for suffix in ('_m', '_v'):
                    same(getattr(state, name + suffix), getattr(adam, name + suffix))
    if arm == 'freeze':
        same(model.state_dict(), original.state_dict())
        same(state.state_dict(), adam.state_dict())


def train_world(model, adam, stream, panels, world, arms=ARMS, *, probe_audit=None, past_bank=None,
                repair_study=False, timing_study=False):
    curves, trace = [], []
    baseline = list(evaluate(model, panels))
    router = model.gate.head.weight.numel()
    for arm in arms:
        copy, state = deepcopy(model), deepcopy(adam)
        torch.testing.assert_close(copy.state_dict(), model.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(state.state_dict(), adam.state_dict(), rtol=0, atol=0)
        first = list(evaluate(copy, panels))
        assert first == baseline
        seconds = 0.
        objective = CONDITION_ARMS[arm][0] if arm in CONDITION_ARMS else arm
        uses_teacher = objective in TEACHERS
        if arm in PAST_ARMS or arm in REPAIR_REPLAY:
            generator = torch.Generator(device='cpu').manual_seed(world + PAST_SEED_OFFSET)
        size_generator = (torch.Generator(device='cpu').manual_seed(world + SIZE_SEED_OFFSET)
                          if arm in SIZE_ARMS else None)
        previous = None
        base_mac = (0 if arm == 'freeze' else ar.forward_mac(
            copy, 'probability' if uses_teacher else 'channels', diagnostic=False))
        probe_mac = 2 * router if arm in DISTILL_ARMS else 0
        repair_cost = (repair_mac(copy, arm) if arm in REPAIR_METHODS else
                       dict(reference_gate_mac_per_example=0, recurrence_match_mac_per_example=0,
                            past_replay_mac_per_example=0))
        per_example = base_mac + probe_mac + repair_cost['reference_gate_mac_per_example'] + repair_cost['recurrence_match_mac_per_example']
        teacher_reads = st.latent.ROUTES if uses_teacher else 0
        curves.extend(dict(world=world, arm=arm, update=0, update_seconds=seconds, forward_mac=0, **row) for row in first)
        for step, (x, y) in enumerate(zip(*stream, strict=True), 1):
            pairs, second_ids = (), ()
            base_eligible, slots = None, None
            if arm == 'freeze':
                loss, admitted, elapsed = None, 0, 0.
            else:
                start = perf_counter()
                if arm in REPAIR_METHODS:
                    probes = (past_probe_batch(x, past_bank, generator, 'replay')
                              if arm in REPAIR_REPLAY else None)
                    loss, base_eligible, slots, pairs, previous = update_repair(
                        copy, state, x, y, arm, model, previous, probes, size_generator=size_generator)
                    admitted = len(slots)
                elif arm in PAST_ARMS:
                    probes = past_probe_batch(x, past_bank, generator, arm)
                    loss, admitted, pairs = update_write(copy, state, x, y, arm, model, past_probes=probes)
                    _, second, eligible = probes
                    if second is not None:
                        second_ids = second[eligible].tolist()
                elif arm in WRITE_ARMS:
                    loss, admitted, pairs = update_write(copy, state, x, y, arm, model)
                else:
                    loss, admitted = update(copy, state, x, y, arm)
                elapsed = perf_counter() - start
                assert np.isfinite(loss)
            if probe_audit is not None:
                row = dict(world=world, arm=arm, update=step, probe_count=len(pairs),
                           pair_ids=json.dumps(list(pairs)), probe_mac_per_example=probe_mac)
                if past_bank is not None or repair_study or timing_study:
                    row['second_pair_ids'] = json.dumps(list(second_ids))
                probe_audit.append(row)
            seconds += elapsed
            trace.append(dict(world=world, arm=arm, update=step, source_step=qr.JOINT + step, loss=loss,
                              admitted=admitted, batch=len(x), seconds=elapsed, update_seconds=seconds,
                              teacher_reads_per_example=teacher_reads, forward_mac_per_example=per_example,
                              teacher_branch_mac_per_example=base_mac - router if teacher_reads else 0,
                              condition_steps=int(state.condition_steps.item()), value_steps=int(state.value_steps.item()),
                              **{f'qk_steps_{r}': count for r, count in enumerate(state.qk_steps.tolist())}))
            if timing_study:
                if slots is None:
                    slots = list(range(admitted))  # Timing baselines admit the whole batch or freeze.
                recur = arm in REPAIR_METHODS and REPAIR_METHODS[arm][0]
                trace[-1].update(cue_comparisons_per_example=len(x) if arm == 'exact_ab' else 0,
                                 winner_comparisons_per_example=len(x) if recur and arm != 'cosine_ab' else 0)
            if repair_study or timing_study:
                trace[-1].update(base_eligible=base_eligible, admitted_positions=json.dumps(slots), **repair_cost)
                if timing_study:
                    trace[-1]['past_replay_mac_per_example'] = probe_mac
            if step in MARKS:
                curves.extend(dict(world=world, arm=arm, update=step, update_seconds=seconds,
                                   forward_mac=step * len(x) * per_example, **row) for row in evaluate(copy, panels))
        assert_frozen(copy, state, model, adam, arm)
    return curves, trace


def load_joint(archive, source, dataset, source_cfg, record, item, points, primary):
    u = archive.u
    world = record['world']
    assert record['dir'] == f'w{world}_afree' and item['world'] == world
    cfg = u.read(source.file(f"train/{record['dir']}/config.json"))
    recipe, = (row for row in source_cfg['arms'] if row['label'] == 'afree')
    assert (cfg['world'], cfg['seed'], cfg['warm'], cfg['arm']) == (
        world, world + source_cfg['seed_offset'], source_cfg['warm'], recipe)
    assert cfg['data'] == source_cfg['data'] and cfg['data_manifest_sha256'] == dataset.sha
    assert item['file'] == f'w{world}.npz' and item['sha'] == dataset.manifest['files'][item['file']] == cfg['data_file_sha256']
    path = dataset.file(item['file'])
    training, panels, stream = qr.read_world(path, item['sha'], u)
    assert stream == record['stream_sha256'] == cfg['stream_sha256']
    assert cfg['warm_sha256'] == record['warm_sha256']
    forked, _ = st.load_fork(source, cfg, training)
    with torch.random.fork_rng(devices=[]):
        warm = st.core.Head(recipe['d'], recipe['c'], device='cpu', dtype=torch.float32)
    warm.load_state_dict(torch.load(source.file(cfg['warm_checkpoint']), map_location='cpu', weights_only=True)['model'], strict=True)
    assert qr.weights_hash(warm, canonical=True) == cfg['warm_sha256']
    identity = dict(source=source.root.name, label='afree', data=cfg['data'], world=world, stream_sha256=stream,
                    data_sha256=item['sha'], warm_sha256=cfg['warm_sha256'], prior_sha256=cfg['prior_checkpoint_sha256'])
    folder = f'w{world}/kblend'
    config = u.read(archive.file(folder + '/config.json'))
    model, adam = ar.new_arm(warm, forked, cfg['seed'] + 700000, 'kblend', init='identity')
    expected = dict(identity=identity, source_config=cfg, arm='kblend', training_read='channels', parts='k', value='shared',
                    init='identity', evaluation_reads=list(READS), primary_read='channels', seed=cfg['seed'] + 700000,
                    fork_sha256=qr.weights_hash(model), source_fork_sha256=cfg['fork_weight_sha256'],
                    exact_replay_required=False, write='guard')
    assert config == expected
    for key, value in dict(**identity, arm='kblend', inference='channels', primary=True, train_read='channels',
                           init='identity', parts='k', value='shared', write='guard', fork_sha256=expected['fork_sha256']).items():
        assert primary[key] == str(value), key
    joint_name = folder + '/joint.pt'
    saved = torch.load(archive.file(joint_name), map_location='cpu', weights_only=True)
    assert saved['config'] == config and saved['step'] == saved['data_cursor'] == qr.JOINT
    assert saved['tokens'] == qr.JOINT * data.BATCH
    model.load_state_dict(saved['model'], strict=True)
    adam.load_state_dict(saved['optimizer'], strict=True)
    assert qr.weights_hash(model) == saved['weights_sha256'] == primary['joint_sha256']
    assert qr.weights_hash(model, canonical=True) == saved['canonical_sha256']
    model.verify_base(warm)
    with archive.file(folder + '/updates.csv').open(newline='') as handle:
        trace = [row for row in csv.DictReader(handle) if int(row['step']) == qr.JOINT]
    row, = trace
    assert json.loads(row['qk_steps']) == adam.qk_steps.tolist()
    assert int(row['condition_steps']) == adam.condition_steps.item() and int(row['value_steps']) == adam.value_steps.item()
    assert adam.qk_steps[0].item() == 0
    assert points.keys() == {(read, panel, e) for read in READS for panel in qr.PANELS for e in range(4)}
    for read in READS:
        for name, panel in panels.items():
            metrics, _ = ar.score_panel(model, panel, read, 'k')
            for e, actual in enumerate(metrics):
                archived = points[read, name, e]
                for key, value in identity.items():
                    assert archived[key] == str(value), key
                for key, value in actual.items():
                    assert float(archived[key]) == value, (world, read, name, e, key)
    return model, adam, training, panels, path, archive.used[joint_name]


def process_world(tag, expected, source_cfg, record, item, points, primary, study, arms, timing='regular'):
    import universal as u

    source_tag, dataset_tag = ARCHIVES[tag]
    source, dataset = dose.open_archives(u, 'v5/' + source_tag, 'inputs/' + dataset_tag)
    archive = AnalysisArchive(u, tag)
    assert (archive.sha, source.sha, dataset.sha) == expected
    model, adam, training, panels, path, joint_sha = load_joint(
        archive, source, dataset, source_cfg, record, item, points, primary)
    world = record['world']
    with np.load(path, allow_pickle=False) as raw:
        pair_fields = ('class_a', 'class_b', 'pair_e', 'pair_held', 'pair_perm')
        stream, evaluation, mapping = make_task(training, panels, {key: raw[key] for key in pair_fields},
                                                raw['alias_to_place'], world)
    timing_study = study == 'timing'
    if timing_study:
        stream, mapping, timing_audit = retime_task(stream, evaluation, mapping, world, timing)
    probes = [] if study in ('write', 'past', 'repair', 'timing') else None
    uses_bank = study == 'past' or not set(arms).isdisjoint((*PAST_ARMS, *REPAIR_REPLAY))
    bank = past_pair_bank(training[0]) if uses_bank else None
    curves, trace = train_world(model, adam, stream, evaluation, world, arms, probe_audit=probes,
                                past_bank=bank, repair_study=study == 'repair', timing_study=timing_study)
    maps = []
    for pair, rule in zip(mapping['pairs'], mapping['rules'], strict=True):
        a, b = divmod(int(pair), data.PAIR_WORDS)
        panel = 'new_rare' if rule else 'held_common'
        count = int((data.pair_ids(evaluation[panel, int(rule)][0]) == pair).sum())
        assert count == data.EVAL_ROWS // (2 if rule else 6)
        maps.append(dict(world=world, pair=int(pair), cue_a=a + 71, cue_b=b + 83, rule=int(rule),
                         new_training_count=data.REVIEW if rule else 0, evaluation_count=count))
    slots = mapping['slots']
    pair = mapping['pair'] if timing_study else np.broadcast_to(mapping['pairs'][:len(RULES)], slots.shape)
    rule = mapping['rule'] if timing_study else np.broadcast_to(RULES, slots.shape)
    replacements = [dict(world=world, update=step + 1, slot=int(slots[step, j]),
                         pair=int(pair[step, j]), rule=int(rule[step, j]), clean=int(mapping['clean'][step, j]),
                         observed=int(mapping['observed'][step, j]), redrawn=bool(mapping['noise'][step, j]))
                    for step, j in np.ndindex(slots.shape)]
    if timing_study:
        for (step, j), row in zip(np.ndindex(slots.shape), replacements, strict=True):
            source_step = mapping['source_step'][step, j]
            source_column = mapping['source_column'][step, j]
            row.update(source_update=int(source_step) + 1, source_slot=int(slots[source_step, source_column]))
    audit = dict(world=world, seed=world + SEED_OFFSET, joint_file_sha256=joint_sha,
                 joint_weights_sha256=qr.weights_hash(model), training_sha256=u.digest(*(part.numpy() for part in stream)),
                 evaluation_sha256={f'{panel}/{e}': u.digest(*arrays) for (panel, e), arrays in evaluation.items()},
                 table_disjoint=True, exact_joint_evaluation=True)
    if timing_study:
        audit.update(timing_audit)
    tables = dict(curves=curves, updates=trace, mappings=maps, replacements=replacements)
    if probes is not None:
        tables['probes'] = probes
        audit['parameter_budget'] = {arm: training_budget(model, arm) for arm in arms}
    if bank is not None:
        audit['past_bank_pair_ids'] = bank.nonzero(as_tuple=True)[0].tolist()
    return tables, audit, dict(analysis=archive.finish(), source=source.finish(), dataset=dataset.finish())


def archived_rows(archive, worlds):
    selected = {world: {} for world in worlds}
    primary = {}
    with archive.file('curves.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            world = int(row['world'])
            if world in selected and row['arm'] == 'kblend' and int(row['step']) == qr.JOINT:
                key = row['inference'], row['panel'], int(row['e'])
                assert key not in selected[world] and int(row['tokens']) == qr.JOINT * data.BATCH
                assert row['init'] == 'identity' and row['train_read'] == 'channels'
                selected[world][key] = row
    with archive.file('runs.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            world = int(row['world'])
            if world in selected and row['arm'] == 'kblend' and row['primary'] == 'True':
                assert world not in primary
                primary[world] = row
    assert primary.keys() == selected.keys()
    return selected, primary


def summarize(curves):
    keys = ('arm', 'update', 'panel', 'rule', 'inference')
    groups = defaultdict(list)
    for row in curves:
        groups[tuple(row[key] for key in keys)].append(row)
    for group, rows in groups.items():
        n, = {row['n'] for row in rows}
        metrics = rows[0].keys() - {*keys, 'world', 'n'}
        yield dict(zip(keys, group, strict=True), worlds=len(rows), n_per_world=n,
                   **{key: float(np.mean([row[key] for row in rows])) for key in sorted(metrics)})


def allowed_arms(study):
    return TIMING_ARMS if study == 'timing' else (*ARMS, *STUDY_ARMS[study])


def select_arms(study, requested):
    if requested is None:
        return STUDY_ARMS[study]
    allowed = allowed_arms(study)
    assert len(requested) == len(set(requested)) and set(requested) <= set(allowed)
    return tuple(requested)


def open_joint_study(u, tag, worlds, receipt):
    """Bind the sealed K-blend analysis to its verified source and dataset."""
    name, dataset_tag = ARCHIVES[tag]
    source_rel, dataset_rel = 'v5/' + name, 'inputs/' + dataset_tag
    flags = [part for rel in (source_rel, dataset_rel) for part in ('--asset', u.registry_id(rel))]
    subprocess.run([sys.executable, 'tools/check_assets.py', '--strict', *flags, '--output', str(receipt.resolve())],
                   cwd=u.REPO, check=True)
    receipt_sha = u.sha(receipt)
    source, dataset = dose.open_archives(u, source_rel, dataset_rel)
    archive = AnalysisArchive(u, tag)
    manifest = archive.manifest
    opts = manifest['config']
    assert (opts['name'], opts['source'], opts['label'], opts['operation'], opts['init'], opts['write']) == (
        tag, name, 'afree', 'train', 'identity', 'guard')
    assert 'kblend' in opts['arms'] and opts['worlds'] == manifest['worlds']
    source_cfg = u.read(source.file('config.json'))
    assert source_cfg['data'] == dataset_tag
    settings = u.read(archive.file('settings.json'))
    assert settings == manifest['settings'] and settings['source_config'] == source_cfg and settings['options'] == opts
    assert u.read(archive.file('inputs.json')) == manifest['inputs']
    for role, upstream in (('source', source), ('dataset', dataset)):
        binding = manifest['inputs'][role]
        assert binding['path'] == str(upstream.path) and binding['sha256'] == upstream.sha
        assert all(upstream.manifest['files'][key] == digest for key, digest in binding['files'].items())
    labeled = [row for row in source.manifest['records'] if row['label'] == 'afree']
    records = {row['world']: row for row in labeled}
    items = {row['world']: row for row in dataset.manifest['records']}
    assert len(records) == len(labeled) and len(items) == len(dataset.manifest['records'])
    assert set(worlds) <= records.keys() & items.keys() & set(opts['worlds']) & set(source_cfg['worlds'])
    points, primary = archived_rows(archive, worlds)
    return archive, source, dataset, source_cfg, records, items, points, primary, receipt_sha


def run(args):
    import universal as u
    import util

    assert args.name.isidentifier() and args.name != args.archive
    assert len(args.worlds) == len(set(args.worlds)) and args.workers > 0
    arms = select_arms(args.study, args.arms)
    out = u.ROOT / 'analysis' / args.name
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / 'access.json'
    archive, source, dataset, source_cfg, records, items, points, primary, receipt_sha = open_joint_study(
        u, args.archive, args.worlds, receipt)
    manifest = archive.manifest
    prefix = sys.modules[st.latent.PrefixRouter.__module__]
    paths, hashes = sc.copy_sources(out, u, (sys.modules[__name__], ar, agg, dose, st, qr, report, data,
                                            st.core, st.gain, st.latent, st.prior, prefix, prefix.learn,
                                            sys.modules[st.TopKSAE.__module__], u, util))
    expected = archive.sha, source.sha, dataset.sha
    finished = {}
    with (out / 'progress.jsonl').open('x', buffering=1) as progress, ProcessPoolExecutor(
            max_workers=min(args.workers, len(args.worlds)), mp_context=mp.get_context('spawn'),
            initializer=qr.cpu_setup) as pool:
        jobs = {pool.submit(process_world, args.archive, expected, source_cfg, records[w], items[w],
                            points[w], primary[w], args.study, arms, args.timing): w for w in args.worlds}
        for job in as_completed(jobs):
            world = jobs[job]
            finished[world] = job.result()
            progress.write(json.dumps(dict(world=world, status='complete')) + '\n')
    tables, audits = defaultdict(list), []
    upstream = dict(analysis=archive, source=source, dataset=dataset)
    for world in args.worlds:
        rows, audit, inputs = finished[world]
        audits.append(audit)
        for key, entries in rows.items():
            tables[key].extend(entries)
        for role, checked in inputs.items():
            parent = upstream[role]
            assert (checked['path'], checked['sha256']) == (str(parent.path), parent.sha)
            for key, digest in checked['files'].items():
                assert parent.manifest['files'][key] == digest
                if role != 'analysis':
                    assert manifest['inputs'][role]['files'][key] == digest
                parent.used[key] = digest
    for key, rows in tables.items():
        report.write_csv(out / f'{key}.csv', rows)
    report.write_csv(out / 'summary.csv', list(summarize(tables['curves'])))
    u.save(out / 'world_audit.json', audits)
    inputs = {role: reader.finish() for role, reader in upstream.items()}
    u.save(out / 'inputs.json', inputs)
    settings = dict(archive=args.archive, worlds=args.worlds, arms=arms, updates=MARKS, rates=RATES,
                    seed_offset=SEED_OFFSET, command=[sys.executable, *sys.argv], torch=str(torch.__version__),
                    numpy=np.__version__, device='cpu', deterministic=True, threads_per_worker=1,
                    teacher='All observed targets supervise the gate. Four detached likelihoods omit the prior. Shuffled rolls all four route IDs by +1.',
                    metrics='Clean-label accuracy and expected NLL under original target noise. Best expert selects highest clean-label likelihood. Any expert counts at least one correct expert prediction. Summary weights worlds equally.',
                    separation='New cue IDs are shared across training and evaluation by design. Evidence tables are disjoint. Training updates receive only visible words and observed color targets.',
                    cost='Forward matrix MACs per update exclude backward, scalar ops and evaluation. Teacher arms use one gate and four branch reads. Recorded update seconds exclude evaluation and data construction.')
    if args.study == 'write':
        settings.update(study=args.study, gate_rates=GATE_RATES,
                        write_arms={arm: WRITE_ARMS[arm] for arm in arms if arm in WRITE_ARMS},
                        cost=settings['cost'] + ' Anchor arms additionally run the initial and current gates on every probe slot.',
                        anchor=dict(weight=1., b_roll=PROBE_ROLL, target_example_roll=1,
                                    loss='Mean distillation CE over eligible probes, zero for an empty mask.',
                                    exposure='Recombined pairs that occur in the current real batch are excluded. Same-anchor uses every real slot. Eligible cue identities can overlap evaluation cues and receive unlabeled transductive exposure.',
                                    audit='probes.csv records eligible pair IDs with multiplicity per update in a JSON list. Pair ID is 12*(A-71)+(B-83).',
                                    storage='Anchor arms reuse the immutable initial model already held for cloning, and read only its cue tables and gate. The reference and its optimizer are absent from deployment.'))
    if args.study == 'past':
        settings.update(study=args.study, gate_rates=GATE_RATES,
                        past_arms={arm: PAST_ARMS[arm] for arm in arms if arm in PAST_ARMS},
                        cost=settings['cost'] + ' Each past arm adds two gate projections per slot across all 64 slots.',
                        past=dict(bank_bits=data.PAIR_WORDS ** 2, training_only=True, source_end_step=qr.JOINT,
                                  sampling_seed_offset=PAST_SEED_OFFSET, b_roll=PROBE_ROLL,
                                  soft_weights=SOFT_WEIGHTS, weight=1., target_example_roll=1,
                                  eligibility='Both partners must have appeared before the joint checkpoint and neither may occur anywhere in the current real batch.',
                                  replay='Draw independently and uniformly with replacement from ascending bank IDs. Soft arms mix the two gate input vectors for each reader.',
                                  loss='Mean CE to the frozen joint gate over eligible probes, zero for an empty mask.',
                                  audit='probes.csv lists eligible first and second pair IDs in aligned slot order. Single-pair arms have an empty second list. Pair ID is 12*(A-71)+(B-83).'))
    if args.study in ('repair', 'timing'):
        settings.update(study=args.study, gate_rates=GATE_RATES,
                        repair_arms={arm: REPAIR_METHODS[arm] for arm in arms if arm in REPAIR_METHODS},
                        teacher='Repair uses four detached answer likelihoods without the prior. The winner and admission mask use the original likelihoods. Wrong targets roll the soft teacher across route IDs by +1. Hard targets use the winner.',
                        cost=settings['cost'] + ' Repair adds the frozen joint gate projection on the real batch. Recurrence adds a full 64 by 64 cosine matrix on every step, including the first. Replay adds two gate projections on every probe slot.',
                        repair=dict(cosine_cut=RECUR_COSINE, batch_size=data.BATCH,
                                    eligibility='The joint gate selects a branch that misses the observed answer, and the maximum-likelihood branch predicts that answer.',
                                    recurrence='Require a cosine match to at least one raw eligible example with the same winning branch in the immediately preceding batch. The first batch uses zero features and an empty eligibility mask.',
                                    memory='Training only. Reuse the immutable joint checkpoint as reference. Replace the previous batch features, winner IDs and raw eligibility every step. Store no previous inputs or labels.',
                                    loss='Mean masked teacher CE over all 64 real slots plus the Q34 replay cross-entropy where enabled. The selected Adam block advances on every step with inherited moments.',
                                    replay=dict(seed_offset=PAST_SEED_OFFSET, slots=data.BATCH, source_end_step=qr.JOINT,
                                                bank_bool_elements=data.PAIR_WORDS ** 2,
                                                eligibility='Q34 replay draws from original training inputs through joint and excludes current real pairs.'),
                                    audit='Updates record raw eligible counts and zero-based admitted batch positions. These fields are undefined for legacy controls. Probes list eligible replay pair IDs with multiplicity. No-replay arms have empty lists.'))
    if args.study == 'timing':
        settings.update(timing=args.timing, timing_seed_offset=TIMING_SEED_OFFSET,
                        size_seed_offset=SIZE_SEED_OFFSET, timing_match=TIMING_MATCH,
                        cost=('Forward matrix MACs exclude backward, scalar operations, evaluation and admission bookkeeping. '
                              'Cosine controls pay for a full 64 by 64 comparison including the first step. '
                              'Exact cue and winner comparisons are counted separately. Size controls reuse the recurrence count and add no teacher reads.'),
                        timing_stream=('Regular uses the original order. Shuffle uniformly permutes all inserted examples across designated slots. '
                                       'Gapped alternates two sets of three cue pairs, with two examples per active pair per step. '
                                       'All modes preserve the full inserted multiset, untouched real slots and evaluation panels.'))
        settings['repair'].update(
            recurrence=('Compare with raw eligible examples from the immediately previous batch. Exact uses the visible pair ID and the same winner. '
                        'Any uses the same winner alone. Cosine ignores the winner. Size and anysize draw without replacement from the eligible set '
                        'or full batch, respectively, using the cosine-plus-winner count. The first recurrence batch admits zero.'),
            memory=('Training only. Keep the previous batch eligibility and winner, plus reference features for cosine or pair IDs for exact. '
                    'Keep no previous labels or evidence tables.'),
            audit=('Updates report admission positions and comparison counts. Raw eligibility applies to repair methods. '
                   'Probes list eligible replay pair IDs. Replacement rows record actual destination and original source slots.'))
    u.save(out / 'settings.json', settings)
    sc.verify_sources(out, u, paths, hashes)
    assert u.sha(receipt) == receipt_sha
    u.seal(out, dict(kind='v5_qk_new_pairs', settings=settings, inputs=inputs, sources=hashes, access_sha256=receipt_sha))
    u.check_files(out, u.read(out / 'manifest.json')['files'])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--archive', choices=ARCHIVES, default='q29v0')
    parser.add_argument('--worlds', type=int, nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--study', choices=STUDY_ARMS, default='old')
    parser.add_argument('--arms', nargs='+', choices=(*ARMS, *CONDITION_ARMS))
    parser.add_argument('--timing', choices=TIMINGS, default='regular')
    args = parser.parse_args(argv)
    if args.study != 'timing' and args.timing != 'regular':
        parser.error('nonregular --timing requires --study timing')
    if args.arms is not None and set(args.arms).difference(allowed_arms(args.study)):
        parser.error(f'arm unavailable for --study {args.study}')
    return args


if __name__ == '__main__':
    run(parse_args())
