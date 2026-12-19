from copy import deepcopy

import numpy as np
import pytest
import torch

import qk_new_pairs as study
from test_qk_aggregate import assert_same, set_public_logit, warmed
from test_qk_core import batch


def test_teacher_credit_uses_detached_likelihood_and_rolls_public_too():
    logits = torch.tensor([[[2., 0.], [0., 1.], [-2., 1.], [1., 0.]]], requires_grad=True)
    y = torch.tensor([0])
    likelihoods = logits.detach().softmax(-1)[..., 0]
    expected = likelihoods / likelihoods.sum(-1, keepdim=True)
    for name, target in (('likelihood', expected), ('winner', torch.tensor([[1., 0., 0., 0.]])),
                         ('shuffled', expected[:, [3, 0, 1, 2]])):
        credit = study.teacher_targets(logits, y, name)
        assert not credit.requires_grad
        torch.testing.assert_close(credit, target)


@pytest.mark.parametrize('arm', study.ARMS)
def test_controls_share_fork_and_keep_their_optimizer_blocks(arm):
    model, state = study.agg.fork(warmed(), 19, parts='k')
    x, y = batch()
    study.agg.step(model, state, x, y, rates=study.RATES, read='channels', parts='k')
    set_public_logit(model, 8.)
    copy, adam = deepcopy(model), deepcopy(state)
    for read in study.READS:
        assert_same(study.agg.predict(copy, x, read, 'k'), study.agg.predict(model, x, read, 'k'))
    assert_same(adam.state_dict(), state.state_dict())
    loss, admitted = study.update(copy, adam, x, y.roll(1), arm)
    assert admitted == (0 if arm in ('freeze', 'guard') else len(x))
    assert (loss is None) == (arm == 'freeze')
    assert_same(copy.Q, model.Q)
    assert_same(copy.K[0], model.K[0])
    if arm != 'all':
        assert_same(copy.K, model.K)
        assert_same(adam.K_m, state.K_m)
        assert_same(adam.K_v, state.K_v)
        assert_same(adam.qk_steps, state.qk_steps)
    if arm in ('freeze', 'guard'):
        assert_same(copy.gate.state_dict(), model.gate.state_dict())
        for name in study.st.latent.CONDITION:
            for suffix in ('_m', '_v'):
                assert_same(getattr(adam, name + suffix), getattr(state, name + suffix))
        assert_same(adam.condition_steps, state.condition_steps)
    else:
        assert adam.condition_steps.item() == state.condition_steps.item() + 1
    if arm in (*study.TEACHERS, 'gate_ce', 'freeze'):
        assert_same(copy.V, model.V)
        assert_same(adam.V_m, state.V_m)
        assert_same(adam.V_v, state.V_v)
        assert_same(adam.value_steps, state.value_steps)
    else:
        assert adam.value_steps.item() == state.value_steps.item() + 1


@pytest.mark.parametrize('arm', study.TEACHERS)
def test_teacher_updates_original_adam_with_gate_gradient(arm):
    model, state = study.agg.fork(warmed(), 19, parts='k')
    x, y = batch()
    study.agg.step(model, state, x, y, rates=study.RATES, read='channels', parts='k')
    saved_m = state.gate_bias_m.clone()
    log_gate, logits, _, _ = study.agg._read(model, x, 'probability', 'k', 'native')
    teacher = study.teacher_targets(logits, y, arm)
    expected_loss = -(log_gate * teacher).sum(-1).mean()
    expected_grad, = torch.autograd.grad(expected_loss, model.gate.head.bias)
    loss, _ = study.update(model, state, x, y, arm)
    assert loss == float(expected_loss.detach())
    torch.testing.assert_close(state.gate_bias_m, saved_m.lerp(expected_grad, 1 - study.st.core.BETAS[0]))


def test_write_selection_keeps_old_defaults_and_accepts_explicit_controls():
    command = ['q31test', '--worlds', '173401']
    old = study.parse_args(command)
    assert study.select_arms(old.study, old.arms) == study.ARMS
    write = study.parse_args([*command, '--study', 'write'])
    assert study.select_arms(write.study, write.arms) == tuple(study.WRITE_ARMS)
    mixed = study.parse_args([*command, '--study', 'write', '--archive', 'q30cheap',
                             '--arms', 'likelihood', 'local_ab'])
    assert study.select_arms(mixed.study, mixed.arms) == ('likelihood', 'local_ab')
    assert mixed.archive == 'q30cheap'
    past = study.parse_args([*command, '--study', 'past'])
    assert study.select_arms(past.study, past.arms) == tuple(study.PAST_ARMS)
    explicit = study.parse_args([*command, '--study', 'past', '--arms', 'freeze', 'soft_past'])
    assert study.select_arms(explicit.study, explicit.arms) == ('freeze', 'soft_past')
    with pytest.raises(SystemExit):
        study.parse_args([*command, '--study', 'write', '--arms', 'past'])


@pytest.mark.parametrize('arm', ('local_ab', 'local_a', 'local_b', 'global', 'local_hard', 'local_ce'))
def test_local_updates_match_legacy_on_active_tensors(arm):
    model, state = study.agg.fork(warmed(), 19, parts='k')
    x, y = batch()
    study.agg.step(model, state, x, y, rates=study.RATES, read='channels', parts='k')
    with torch.no_grad():
        model.K[1].fill_(.5)
        model.K[2].fill_(1.5)
        model.K[3].fill_(2.)
        # Give every condition tensor stale momentum, including those frozen by this arm.
        for i, name in enumerate(study.CONDITION, 1):
            getattr(state, name + '_m').fill_(.01 * i)
            getattr(state, name + '_v').fill_(.002 * i)
        _, logits, _, _ = study.agg._read(model, x, 'probability', 'k', 'native')
        credit = study.teacher_targets(logits, y, 'likelihood')
        assert (credit.amax(-1) > credit.amin(-1)).any()
    actual, actual_state = deepcopy(model), deepcopy(state)
    expected, expected_state = deepcopy(model), deepcopy(state)
    base, active = study.WRITE_ARMS[arm]
    assert study.update_write(actual, actual_state, x, y, arm, model) == (
        *study.update(expected, expected_state, x, y, base), ())
    after = study.st.latent._weights(actual)
    for name, initial in study.st.latent._weights(model).items():
        reference, adam = (expected, expected_state) if name in active else (model, state)
        assert_same(after[name], study.st.latent._weights(reference)[name])
        for suffix in ('_m', '_v'):
            assert_same(getattr(actual_state, name + suffix), getattr(adam, name + suffix))
    assert_same(actual_state.condition_steps, expected_state.condition_steps)
    assert_same(actual_state.qk_steps, state.qk_steps)
    assert_same(actual_state.value_steps, state.value_steps)


@pytest.mark.parametrize('arm', study.ANCHORS)
def test_probe_ce_uses_only_visible_pairs_and_eligible_mean(arm):
    original, _ = study.agg.fork(warmed(), 19, parts='k')
    model = deepcopy(original)
    with torch.no_grad():
        original.gate.head.weight[0].fill_(.2)
    # Invalid evidence tokens make this a cue-only test. Three real pair IDs
    # produce both collisions and eligible recombinations in the same batch.
    x = torch.full((study.data.BATCH, 45), -1, dtype=torch.long)
    x[:, 42] = torch.tensor([71, 72, 73, 71]).repeat(16)
    x[:, 43] = torch.tensor([83, 84, 85, 83]).repeat(16)
    loss, pairs = study.probe_loss(model, original, x, arm)
    a, b = x[:, 42] - 71, x[:, 43] - 83
    real = a * 12 + b
    if arm == 'same_anchor':
        assert_same(pairs, real)
    else:
        b = b.roll(17)
        recombined = a * 12 + b
        keep = torch.tensor([pair not in real.tolist() for pair in recombined.tolist()])
        assert 0 < keep.sum() < len(x)
        assert_same(pairs, recombined[keep])
        a, b = a[keep], b[keep]
    target = original.gate(original.A[a] * original.B[b]).detach().softmax(-1)
    if arm == 'wrong_anchor':
        shifted = target.roll(1, dims=0)
        torch.testing.assert_close(target.sum(0), shifted.sum(0))
        target = shifted
    log_gate = model.gate(model.A[a] * model.B[b]).log_softmax(-1)
    expected = -(target * log_gate).sum(-1).mean()
    bias = model.gate.head.bias
    torch.testing.assert_close(loss, expected)
    actual_grad, reference_grad = (torch.autograd.grad(value, bias)[0] for value in (loss, expected))
    torch.testing.assert_close(actual_grad, reference_grad, atol=1e-7, rtol=1e-5)
    assert all(param.grad is None for param in original.parameters())


def test_empty_probe_mask_has_zero_loss_and_gradient():
    model, _ = study.agg.fork(warmed(), 19, parts='k')
    x = torch.zeros((study.data.BATCH, 45), dtype=torch.long)
    x[:, 42:44] = torch.tensor([71, 83])
    loss, pairs = study.probe_loss(model, deepcopy(model), x, 'wrong_anchor')
    assert pairs.numel() == 0 and loss.item() == 0.
    grads = torch.autograd.grad(loss, (model.A, model.B, *model.gate.head.parameters()))
    assert all(grad.count_nonzero() == 0 for grad in grads)


def test_local_anchor_keeps_reference_and_readout_adam_frozen():
    model, state = study.agg.fork(warmed(), 19, parts='k')
    x, y = batch()
    study.agg.step(model, state, x, y, rates=study.RATES, read='channels', parts='k')
    actual, adam = deepcopy(model), deepcopy(state)
    reference = deepcopy(model)
    study.update_write(actual, adam, x, y, 'local_anchor', model)
    assert_same(model.state_dict(), reference.state_dict())
    for name in ('Q', 'K', 'V', 'gate_weight', 'gate_bias'):
        assert_same(study.st.latent._weights(actual)[name], study.st.latent._weights(model)[name])
        for suffix in ('_m', '_v'):
            assert_same(getattr(adam, name + suffix), getattr(state, name + suffix))
    assert_same(adam.qk_steps, state.qk_steps)
    assert_same(adam.value_steps, state.value_steps)
    assert_same(adam.condition_steps, state.condition_steps + 1)


def test_past_bank_uses_only_pairs_before_joint():
    joint = study.qr.JOINT
    x = torch.full((joint + 1, 2, 45), -1, dtype=torch.long)
    x[..., 42:44] = torch.tensor([72, 84])
    x[joint - 1, 1, 42:44] = torch.tensor([71, 83])
    x[joint, :, 42:44] = torch.tensor([73, 85])
    bank = study.past_pair_bank(x)
    assert bank.shape == (144,) and bank.dtype == torch.bool
    assert_same(bank.nonzero(as_tuple=True)[0], torch.tensor([0, 13]))


def test_past_roll_agrees_with_anchor_when_bank_admits_all_eligible_pairs():
    model, _ = study.agg.fork(warmed(), 19, parts='k')
    reference = deepcopy(model)
    x = torch.full((64, 45), -1, dtype=torch.long)
    x[:, 42:44] = torch.tensor([[71, 83], [72, 84]]).repeat(32, 1)
    bank = torch.ones(144, dtype=torch.bool)
    for arm, anchor in (('past', 'anchor'), ('past_wrong', 'wrong_anchor')):
        probes = study.past_probe_batch(x, bank, None, arm)
        first, second, keep = probes
        expected, ids = study.probe_loss(model, reference, x, anchor)
        assert second is None
        assert_same(first[keep], ids)
        assert_same(study.past_probe_loss(model, reference, probes, arm), expected)
    bank[12] = False
    first, _, keep = study.past_probe_batch(x, bank, None, 'past')
    assert_same(first[keep], torch.ones(32, dtype=torch.long))
    bank[1] = False
    probes = study.past_probe_batch(x, bank, None, 'past_wrong')
    loss = study.past_probe_loss(model, reference, probes, 'past_wrong')
    assert not probes[2].any() and loss.item() == 0.
    assert all(grad.count_nonzero() == 0 for grad in torch.autograd.grad(loss, (model.A, model.B)))


@pytest.mark.parametrize('mode', ('replay', 'soft'))
def test_past_sampling_uses_sorted_bank_and_masks_both_partners(mode):
    arm = 'replay' if mode == 'replay' else 'soft_past'
    x = torch.full((64, 45), -1, dtype=torch.long)
    x[:, 42:44] = torch.tensor([71, 83])
    ids = torch.tensor([0, 14, 27])
    bank = torch.zeros(144, dtype=torch.bool)
    bank[ids] = True
    generator = torch.Generator().manual_seed(121835)
    expected = torch.Generator().manual_seed(121835)
    for _ in range(2):
        first, second, keep = study.past_probe_batch(x, bank, generator, arm)
        assert_same(first, ids[torch.randint(3, (64,), generator=expected)])
        eligible = first.ne(0)
        if mode == 'soft':
            assert_same(second, ids[torch.randint(3, (64,), generator=expected)])
            eligible &= second.ne(0)
        else:
            assert second is None
        assert_same(keep, eligible)


@pytest.mark.parametrize('arm', ('soft_past', 'soft_wrong'))
def test_soft_probes_distill_interpolated_gate_inputs(arm):
    reference, _ = study.agg.fork(warmed(), 19, parts='k')
    model = deepcopy(reference)
    with torch.no_grad():
        reference.gate.head.weight[0].fill_(.2)
        model.gate.head.weight[1].fill_(-.3)
    first, second = torch.tensor([1, 25, 38]), torch.tensor([27, 12, 4])
    keep = torch.tensor([True, False, True])

    def scores(reader):
        z1 = reader.A[first // 12] * reader.B[first % 12]
        z2 = reader.A[second // 12] * reader.B[second % 12]
        return reader.gate(.75 * z1 + .25 * z2)

    target = scores(reference).detach().log_softmax(-1).exp()[keep]
    if arm == 'soft_wrong':
        target = target.roll(1, dims=0)
    expected = -(target * scores(model).log_softmax(-1)[keep]).sum(-1).mean()
    actual = study.past_probe_loss(model, reference, (first, second, keep), arm)
    assert_same(actual, expected)
    grads = torch.autograd.grad(actual, (model.A, model.B, reference.A), allow_unused=True)
    assert grads[0].count_nonzero() and grads[1].count_nonzero() and grads[2] is None


@pytest.mark.parametrize('arm', ('local_past', 'local_replay'))
def test_local_past_updates_match_likelihood_when_probe_mask_is_empty(arm):
    model, state = study.agg.fork(warmed(), 19, parts='k')
    x, y = batch()
    with torch.no_grad():
        state.condition_steps.fill_(9)
        for name in study.CONDITION:
            getattr(state, name + '_m').fill_(.03)
            getattr(state, name + '_v').fill_(.004)
    expected, expected_state = deepcopy(model), deepcopy(state)
    actual, actual_state = deepcopy(model), deepcopy(state)
    expected_loss, expected_admitted, expected_pairs = study.update_write(
        expected, expected_state, x, y, 'local_ab', model)
    ids = torch.zeros(len(x), dtype=torch.long)
    probes = (ids, None, ids.bool())
    loss, admitted, pairs = study.update_write(actual, actual_state, x, y, arm, model, past_probes=probes)
    assert (loss, admitted, tuple(pairs)) == (expected_loss, expected_admitted, tuple(expected_pairs))
    assert_same(actual.state_dict(), expected.state_dict())
    assert_same(actual_state.state_dict(), expected_state.state_dict())
    for name in ('gate_weight', 'gate_bias'):
        assert_same(study.st.latent._weights(actual)[name], study.st.latent._weights(model)[name])
        for suffix in ('_m', '_v'):
            assert_same(getattr(actual_state, name + suffix), getattr(state, name + suffix))
    assert_same(actual_state.condition_steps, state.condition_steps + 1)
    assert_same(actual_state.qk_steps, state.qk_steps)
    assert_same(actual_state.value_steps, state.value_steps)


def test_repair_cli_keeps_arms_scoped():
    command = ['repairtest', '--worlds', '173401']
    default = study.parse_args([*command, '--study', 'repair'])
    assert study.select_arms(default.study, default.arms) == tuple(study.REPAIR_ARMS)
    explicit = study.parse_args([*command, '--study', 'repair', '--arms', 'freeze', 'recur_ab'])
    assert study.select_arms(explicit.study, explicit.arms) == ('freeze', 'recur_ab')
    with pytest.raises(SystemExit):
        study.parse_args([*command, '--study', 'past', '--arms', 'recur_ab'])


def repair_fixture():
    reference, state = study.agg.fork(warmed(), 19, parts='k')
    with torch.no_grad():
        reference.A.zero_()
        reference.A[0, 0] = 1.
        reference.A[1, 1] = 1.
        reference.B.fill_(1.)
        reference.gate.head.weight.zero_()
        reference.gate.head.bias.copy_(torch.tensor([2., 0., 0., 0.]))
    x = torch.zeros((64, 45), dtype=torch.long)
    x[:, 42:44] = torch.tensor([71, 83])
    y = torch.zeros(64, dtype=torch.long)
    # Winner 1 corrects row 0. The prior is correct on row 1. Row 2 has
    # a correct branch, but the highest observed-answer likelihood misses.
    logits = torch.tensor([[.10, .85, .05], [.85, .10, .05], [.20, .70, .10], [.30, .60, .10]]).log()
    logits = logits.repeat(64, 1, 1)
    logits[1, 0] = torch.tensor([.60, .30, .10]).log()
    logits[2, 1] = torch.tensor([.40, .31, .29]).log()
    logits[2, 2] = torch.tensor([.45, .50, .05]).log()
    logits[3:, 0] = logits[1, 0]
    return reference, state, x, y, logits


def test_repair_recurrence_uses_raw_previous_eligibility_and_same_winner():
    reference, _, x, y, logits = repair_fixture()
    credit, raw, admitted, previous = study.repair_credit(reference, x, y, logits, 'recur_ab', None)
    assert raw.nonzero().flatten().tolist() == [0]
    assert not admitted.any()
    assert_same(previous[2], raw)
    assert not any(part.requires_grad for part in previous)
    assert_same(credit, study.teacher_targets(logits, y, 'likelihood'))
    for arm, expected in (('recur_wrong', credit.roll(1, dims=-1)),
                          ('recur_hard', study.teacher_targets(logits, y, 'winner'))):
        target, eligible, allowed, _ = study.repair_credit(reference, x, y, logits, arm, previous)
        assert_same(target, expected)
        assert_same(eligible, raw)
        assert_same(allowed, raw)
    other_winner = logits[:, [0, 2, 1, 3]]
    _, eligible, allowed, _ = study.repair_credit(reference, x, y, other_winner, 'recur_ab', previous)
    assert eligible[0] and not allowed.any()
    other = x.clone()
    other[:, 42] = 72
    _, eligible, allowed, previous = study.repair_credit(reference, other, y, logits, 'recur_ab', previous)
    assert_same(eligible, raw)
    assert not allowed.any()
    _, _, allowed, _ = study.repair_credit(reference, x, y, logits, 'recur_ab', previous)
    assert not allowed.any()


@pytest.mark.parametrize('arm', study.REPAIR_ARMS)
def test_repair_update_matches_masked_objective_and_inherited_adam(arm, monkeypatch):
    reference, state, x, y, logits = repair_fixture()
    with torch.no_grad():
        state.condition_steps.fill_(9)
        for name in study.CONDITION:
            getattr(state, name + '_m').fill_(.03)
            getattr(state, name + '_v').fill_(.004)
    actual, expected, saved = deepcopy(reference), deepcopy(reference), deepcopy(reference)
    actual_state, expected_state = deepcopy(state), deepcopy(state)

    def read(model, words, read, parts, action):
        assert (read, parts, action) == ('probability', 'k', 'native')
        assert words is x
        z = model.A[x[:, 42] - 71] * model.B[x[:, 43] - 83]
        return model.gate(z).log_softmax(-1), logits, None, None

    monkeypatch.setattr(study.agg, '_read', read)
    recur, objective, replay, names = study.REPAIR_ARMS[arm]
    ids = torch.full((64,), 12, dtype=torch.long)
    probes = (ids, None, torch.ones(64, dtype=torch.bool)) if replay else None
    target = study.teacher_targets(logits, y, objective)
    _, _, _, previous = study.repair_credit(reference, x, y, logits, 'recur_ab', None)
    for prior in (None, previous):
        log_gate = read(expected, x, 'probability', 'k', 'native')[0]
        has_supervision = not recur or prior is not None
        supervised = -(target[0] * log_gate[0]).sum() / 64 if has_supervision else log_gate.sum() * 0.
        loss = supervised + study.past_probe_loss(expected, reference, probes, 'replay') if replay else supervised
        weights = study.st.latent._weights(expected)
        grads = torch.autograd.grad(loss, tuple(weights[name] for name in names))
        with torch.no_grad():
            expected_state.condition_steps.add_(1)
            for name, grad in zip(names, grads, strict=True):
                weights[name].add_(expected_state.shared_offsets(name, grad, expected_state.condition_steps, .036))
        got_loss, eligible, slots, pairs, _ = study.update_repair(actual, actual_state, x, y, arm, reference, prior, probes)
        assert got_loss == pytest.approx(float(loss.detach()))
        assert eligible == 1 and slots == ([0] if has_supervision else [])
        assert tuple(pairs) == ((12,) * 64 if replay else ())
        assert_same(actual.state_dict(), expected.state_dict())
        assert_same(actual_state.state_dict(), expected_state.state_dict())
    assert_same(reference.state_dict(), saved.state_dict())
    budget = study.training_budget(actual, arm)
    width, router = actual.cond_width, actual.gate.head.weight.numel()
    assert budget['trainable_parameters'] == sum(weights[name].numel() for name in names)
    assert budget['reference_gate_parameters'] == sum(weights[name].numel() for name in study.CONDITION)
    assert budget['added_deployed_parameters'] == 0
    assert budget['reference_gate_mac_per_example'] == router
    assert budget['recurrence_match_mac_per_example'] == (64 * width if recur else 0)
    assert budget['past_replay_mac_per_example'] == (2 * router if replay else 0)
    assert budget['previous_feature_elements'] == (64 * width if recur else 0)
    assert budget['temporary_similarity_elements'] == (64 ** 2 if recur else 0)


def test_repair_world_audit_reuses_past_sampling_and_charges_first_match(monkeypatch):
    reference, state, x, y, logits = repair_fixture()

    def read(model, words, policy, parts, action):
        z = model.A[words[:, 42] - 71] * model.B[words[:, 43] - 83]
        return model.gate(z).log_softmax(-1), logits, None, None

    monkeypatch.setattr(study.agg, '_read', read)
    monkeypatch.setattr(study, 'evaluate', lambda model, panels: ())
    monkeypatch.setattr(study.data, 'REVIEW', 2)
    stream = x.expand(2, -1, -1), y.expand(2, -1)
    bank = torch.zeros(144, dtype=torch.bool)
    bank[[0, 12, 13]] = True
    audit = []
    _, rows = study.train_world(reference, state, stream, {}, 1, ('recur_ab', 'recur_free', 'freeze'),
                                past_bank=bank, probe_audit=audit, repair_study=True)
    generator = torch.Generator(device='cpu').manual_seed(1 + study.PAST_SEED_OFFSET)
    router = reference.gate.head.weight.numel()
    for i, row in enumerate(rows[:2]):
        ids, _, keep = study.past_probe_batch(x, bank, generator, 'replay')
        assert audit[i]['pair_ids'] == study.json.dumps(ids[keep].tolist())
        assert audit[i]['probe_count'] == int(keep.sum())
        assert row['base_eligible'] == 1 and row['admitted'] == i
        assert row['admitted_positions'] == ('[0]' if i else '[]')
        assert row['recurrence_match_mac_per_example'] == 64 * reference.cond_width
        assert row['forward_mac_per_example'] - rows[i + 2]['forward_mac_per_example'] == 2 * router
        assert audit[i + 2]['pair_ids'] == audit[i + 2]['second_pair_ids'] == '[]'
    assert all(row.keys() == rows[0].keys() for row in rows)
    assert rows[-1]['base_eligible'] is None and rows[-1]['admitted'] == 0


def test_timing_cli_keeps_defaults_and_controls_scoped():
    command = ['timingtest', '--worlds', '173401']
    args = study.parse_args([*command, '--study', 'timing'])
    assert args.timing == 'regular'
    assert study.select_arms(args.study, args.arms) == study.TIMING_ARMS
    explicit = study.parse_args([*command, '--study', 'timing', '--timing', 'gapped',
                                 '--arms', 'exact_ab', 'local_replay'])
    assert study.select_arms(explicit.study, explicit.arms) == ('exact_ab', 'local_replay')
    for options in (['--study', 'repair', '--timing', 'shuffle'], ['--study', 'repair', '--arms', 'exact_ab'],
                    ['--study', 'timing', '--arms', 'guard'], ['--study', 'timing', '--arms', 'recur_free']):
        with pytest.raises(SystemExit):
            study.parse_args([*command, *options])


@pytest.mark.parametrize('arm', study.TIMING_MATCH)
def test_timing_admission_controls(arm, monkeypatch):
    model, _, x, y, logits = repair_fixture()
    # The first old cue and the current cue have the same reference representation
    # but distinct visible IDs. The second old cue is orthogonal and has winner 2.
    old = x.clone()
    old[0, 43] = 84
    old[1, 42] = 72
    old_logits = logits.clone()
    old_logits[1] = logits[0, [0, 2, 1, 3]]
    current = x.clone()
    current[1, 42] = 72
    current_logits = logits.clone()
    current_logits[1] = logits[0]
    expected_base = [0, 1]
    generator = torch.Generator(device='cpu').manual_seed(1 + study.SIZE_SEED_OFFSET)
    if arm in ('exact_ab', 'any_ab'):
        def reject_normalize(*args, **kwargs):
            pytest.fail('This arm must not compute cosine similarity')

        monkeypatch.setattr(study.F, 'normalize', reject_normalize)
    _, _, first, previous = study.repair_credit(model, old, y, old_logits, arm, None, size_generator=generator)
    assert not first.any()
    credit, base, admitted, _ = study.repair_credit(model, current, y, current_logits, arm, previous,
                                                     size_generator=generator)
    assert_same(credit, study.teacher_targets(current_logits, y, 'likelihood'))
    assert base.nonzero().flatten().tolist() == expected_base
    if arm in study.SIZE_ARMS:
        pool = torch.tensor(expected_base if arm == 'size_ab' else list(range(len(x))))
        expected_rng = torch.Generator(device='cpu').manual_seed(1 + study.SIZE_SEED_OFFSET)
        expected = pool[torch.randperm(len(pool), generator=expected_rng)[:1]].tolist()
    else:
        expected = {'exact_ab': [], 'any_ab': [0, 1], 'cosine_ab': [0, 1]}[arm]
    assert admitted.nonzero().flatten().tolist() == expected
    if arm == 'exact_ab':
        credit, _, admitted, _ = study.repair_credit(model, old, y, old_logits, arm, previous)
        assert admitted.nonzero().flatten().tolist() == [0, 1]
    budget = study.training_budget(model, arm)
    assert budget['trainable_parameters'] == model.A.numel() + model.B.numel()
    assert budget['recurrence_match_mac_per_example'] == (0 if arm in ('exact_ab', 'any_ab') else 64 * model.cond_width)
    assert budget['cue_comparisons_per_example'] == (64 if arm == 'exact_ab' else 0)


def test_timing_arms_share_replay_and_make_one_teacher_read_per_step(monkeypatch):
    reference, state, x, y, logits = repair_fixture()
    calls = []

    def read(model, words, policy, parts, action):
        calls.append((policy, parts, action))
        z = model.A[words[:, 42] - 71] * model.B[words[:, 43] - 83]
        return model.gate(z).log_softmax(-1), logits, None, None

    monkeypatch.setattr(study.agg, '_read', read)
    monkeypatch.setattr(study, 'evaluate', lambda model, panels: ())
    monkeypatch.setattr(study.data, 'REVIEW', 2)
    bank = torch.zeros(144, dtype=torch.bool)
    bank[[0, 12, 13]] = True
    stream = x.expand(2, -1, -1), y.expand(2, -1)
    arms = ('recur_ab', *study.TIMING_MATCH)
    probes = []
    _, updates = study.train_world(reference, state, stream, {}, 1, arms, past_bank=bank,
                                   probe_audit=probes, timing_study=True)
    assert calls == [('probability', 'k', 'native')] * (2 * len(arms))
    assert len({row['teacher_branch_mac_per_example'] for row in updates}) == 1
    for i in range(0, len(updates), 2):
        assert updates[i]['admitted'] == 0
        assert updates[i]['teacher_reads_per_example'] == 4
        assert [row['pair_ids'] for row in probes[i:i + 2]] == [row['pair_ids'] for row in probes[:2]]
        if updates[i]['arm'] in study.SIZE_ARMS:
            assert updates[i + 1]['admitted'] == updates[1]['admitted']


def task_fixture():
    data = study.data
    pairs = data.make_pairs(np.random.default_rng(4))
    cue = data.pool(pairs, 0, False)[0]
    aliases = np.full(16, 15, dtype=np.uint8)

    def words(shape, first_color):
        x = np.zeros((*shape, 45), dtype=np.int64)
        x[..., 2:32:8] = [15, 16, 15, 16]
        x[..., 4:32:8] = [39, 39, 40, 40]
        x[..., 7:32:8] = np.arange(first_color, first_color + 4)
        x[..., 37], x[..., 40] = 39, 23
        study.set_cues(x, cue)
        return x

    x = words((data.STEPS, data.BATCH), 55)
    y = np.zeros(x.shape[:-1], dtype=np.int64)
    training = tuple(torch.from_numpy(a) for a in (x, y, y.copy()))
    panels = {}
    for name, colors in (('old_seen', 59), ('tail_held', 63)):
        x = words((4, data.EVAL_ROWS), colors)
        pos, target = data.select_rows(x, aliases, np.arange(4)[:, None])
        panels[name] = dict(x=torch.from_numpy(x), pos=pos, y=target)
    return training, panels, pairs, aliases


@pytest.mark.parametrize('timing', study.TIMINGS)
def test_timing_moves_complete_examples_only_within_designated_slots(timing):
    training, panels, pairs, aliases = task_fixture()
    # Give original rows distinct visible query patterns and retain valid task labels.
    train_x = training[0]
    train_x[study.qr.JOINT:, :, 40] = torch.arange(64).remainder(16) + 23
    regular, evaluation, original = study.make_task(training, panels, pairs, aliases, 1)
    saved_evaluation = {key: tuple(part.copy() for part in panel) for key, panel in evaluation.items()}
    saved_stream = tuple(part.clone() for part in regular)
    stream, mapping, audit = study.retime_task(regular, evaluation, original, 1, timing)
    slots = original['slots']
    target = np.arange(128)[:, None], slots
    source_step, source_column = mapping['source_step'], mapping['source_column']
    source = source_step, slots[source_step, source_column]
    assert audit['inserted_examples'] == 768 and set(audit['inserted_pair_counts'].values()) == {128}
    _, _, regular_audit = study.retime_task(regular, evaluation, original, 1, 'regular')
    assert audit['inserted_multiset_sha256'] == regular_audit['inserted_multiset_sha256']
    for part, before, saved in zip(stream, regular, saved_stream, strict=True):
        assert_same(before, saved)
        np.testing.assert_array_equal(part.numpy()[target], before.numpy()[source])
        untouched = np.ones(before.shape[:2], dtype=bool)
        untouched[target] = False
        np.testing.assert_array_equal(part.numpy()[untouched], before.numpy()[untouched])
        if timing == 'regular':
            assert_same(part, before)
    for key in ('clean', 'observed', 'noise'):
        np.testing.assert_array_equal(mapping[key], original[key][source_step, source_column])
    np.testing.assert_array_equal(mapping['pair'], original['pairs'][source_column])
    np.testing.assert_array_equal(mapping['rule'], study.RULES[source_column])
    np.testing.assert_array_equal(mapping['pairs'], original['pairs'])
    for key, (words, labels) in evaluation.items():
        np.testing.assert_array_equal(words, saved_evaluation[key][0])
        np.testing.assert_array_equal(labels, saved_evaluation[key][1])
    if timing == 'shuffle':
        order = np.random.default_rng(1 + study.TIMING_SEED_OFFSET).permutation(768).reshape(128, 6)
        np.testing.assert_array_equal(6 * source_step + source_column, order)
    if timing == 'gapped':
        assert all(set(a).isdisjoint(b) for a, b in zip(mapping['pair'][:-1], mapping['pair'][1:], strict=True))
        np.testing.assert_array_equal(np.sort(mapping['rule'], axis=1), np.tile([1, 1, 2, 2, 3, 3], (128, 1)))


def test_exception_labels_balance_and_train_eval_separation():
    training, panels, pairs, aliases = task_fixture()
    stream, evaluation, map_ = study.make_task(training, panels, pairs, aliases, 1)
    x, y = (part.numpy() for part in stream)
    slots = map_['slots']
    assert slots.shape == (128, 6)
    assert all(len(np.unique(row)) == 6 for row in slots)
    new = map_['pairs'][:6]
    assert np.all(pairs['pair_held'].ravel()[new] & (pairs['pair_e'].ravel()[new] == 0))
    np.testing.assert_array_equal(study.data.pair_ids(x)[np.arange(128)[:, None], slots], np.tile(new, (128, 1)))
    np.testing.assert_array_equal(map_['clean'], np.tile([1, 2, 3, 1, 2, 3], (128, 1)))
    np.testing.assert_array_equal(y[np.arange(128)[:, None], slots], map_['observed'])
    np.testing.assert_array_equal(map_['observed'][~map_['noise']], map_['clean'][~map_['noise']])
    touched = np.zeros(y.shape, dtype=bool)
    touched[np.arange(128)[:, None], slots] = True
    np.testing.assert_array_equal(y[~touched], 0)
    np.testing.assert_array_equal(x[~touched], training[0][study.qr.JOINT:].numpy()[~touched])
    for e in range(1, 4):
        words, labels = evaluation['new_rare', e]
        ids, counts = np.unique(study.data.pair_ids(words), return_counts=True)
        np.testing.assert_array_equal(ids, np.sort(new[study.RULES == e]))
        np.testing.assert_array_equal(counts, [192, 192])
        np.testing.assert_array_equal(labels, panels['tail_held']['y'][e])
    words, _ = evaluation['held_common', 0]
    ids, counts = np.unique(study.data.pair_ids(words), return_counts=True)
    np.testing.assert_array_equal(ids, np.sort(map_['pairs'][6:]))
    np.testing.assert_array_equal(counts, np.full(6, 64))
    # Cue changes may not conceal an overlapping evidence table.
    with pytest.raises(AssertionError):
        study.check_table_disjoint(x, {('overlap', 0): (x[0, :1].copy(), y[0, :1])})
