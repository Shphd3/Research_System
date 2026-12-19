from copy import deepcopy

import pytest
import torch

import qk_drift as d


def examples():
    x = torch.zeros(4, 45, dtype=torch.long)
    x[:, 2:32:8] = torch.tensor([15, 16, 17, 18])
    x[:, 4:32:8] = torch.tensor([39, 40, 41, 42])
    x[:, 7:32:8] = torch.tensor([55, 56, 57, 58])
    x[:, 37], x[:, 40] = 39, 23
    x[:, 42] = torch.tensor([71, 72, 71, 72])
    x[:, 43] = 83
    return x


def arm():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(14)
        warm = d.fb.latent.core.Head(device='cpu', dtype=torch.float32)
    return d.ar.agg.fork(warm, 15, parts='k')


def test_gate_mean_precedes_current_snapshot_and_review_leaves_it_frozen():
    model, _ = arm()
    x = examples()
    correct = torch.tensor([False, True, False, False])
    feedback = d.DriftFeedback(model, 'drift', 123)
    with torch.no_grad():
        model.A.fill_(1.)
        model.B.fill_(1.)
        model.gate.head.weight.zero_()
        model.gate.head.bias.copy_(torch.tensor([2., 0., 0., 0.]))
    assert not feedback.observe(x, correct, 96).any() and feedback.mean.count == 0
    assert not feedback.observe(x, correct, 97).any() and feedback.mean.count == 1
    assert tuple(feedback.mean.sums) == d.smooth.ROUTER
    assert all(t.dtype == torch.float64 and not t.requires_grad for t in feedback.mean.sums.values())
    with torch.no_grad():
        model.gate.head.bias.copy_(torch.tensor([0., 6., 0., 0.]))
    before = deepcopy(model.state_dict())
    with model.gate.register_forward_hook(feedback.capture_gate):
        gate_inputs = torch.ones(len(x), model.cond_width)
        first = model.gate(gate_inputs)
        model.gate(2 * gate_inputs[:1])
        assert feedback.scores.shape == first.shape and not feedback.scores.requires_grad
        d.replay.same(feedback.scores, first.detach())
        d.replay.same(feedback.observe(x, correct, 98), ~correct)
    assert not model.gate._forward_hooks
    assert feedback.event['historical_winners'] == [0, 0, 0]
    assert feedback.event['current_winners'] == [1, 1, 1]
    assert feedback.event['error_rows'] == feedback.event['probe_rows'] == [0, 2, 3]
    assert feedback.event['observer_gate_mac'] == 3 * model.gate.head.weight.numel()
    assert feedback.mean.count == 2
    assert feedback.mean.log_gate(x).argmax(-1).tolist() == [1] * len(x)
    assert not feedback.observe(x, ~correct, d.data.MIX + 1).any()
    assert feedback.mean.count == 2
    d.replay.same(model.state_dict(), before)
    assert all(p.grad is None for p in model.parameters())


def test_shadow_uses_visible_factors_and_policy_controls_keep_error_budget():
    model, _ = arm()
    x = examples()
    with torch.no_grad():
        model.A.zero_()
        model.A[0, 0] = 1.
        model.A[1, 0] = -1.
        model.B.fill_(1.)
        model.gate.head.weight.zero_()
        model.gate.head.weight[1, 0] = 1.
        model.gate.head.bias.zero_()
    mean = d.RouterMean()
    mean.add(d.smooth.router_parameters(model))
    expected = torch.tensor([1, 0, 1, 0])
    d.replay.same(mean.log_gate(x).argmax(-1), expected)
    x[:, 37], x[:, 40] = 40, 24
    x[:, 7:32:8] = 60
    d.replay.same(mean.log_gate(x).argmax(-1), expected)
    drift = torch.tensor([False, True, True, False])
    log_gate = torch.tensor([[0., 0., -1., -2.], [3., 0., 0., 0.],
                             [0., 0., -1., -2.], [0., 0., -1., -2.]]).log_softmax(-1)
    expected = {'drift': [False, True, True, False], 'uncertain': [True, False, True, False],
                'cyclic': [False, False, True, True]}
    for policy, slots in expected.items():
        actual = d.select_errors(policy, drift, log_gate)
        assert actual.tolist() == slots and int(actual.sum()) == int(drift.sum())
        assert not d.select_errors(policy, drift[:0], log_gate[:0]).numel()


@pytest.mark.parametrize(('archive', 'guard', 'world', 'other_world'), [
    ('q58recent', 'q58base', 174201, 174401),
    ('q62recent', 'q62base', 174401, 174201),
])
def test_archive_reference_uses_matching_worlds(archive, guard, world, other_world):
    assert d.GUARD_ONLY.keys() == d.replay.ARCHIVE_WORLDS.keys()
    assert d.GUARD_ONLY[archive] == guard
    assert world in d.replay.validate_worlds(archive, [world])
    with pytest.raises(AssertionError):
        d.replay.validate_worlds(archive, [other_world])


@pytest.mark.parametrize('policy', d.POLICIES)
def test_cpu_update_with_no_errors_and_inactive_prefix(policy):
    model, state = arm()
    x = examples()
    with torch.no_grad():
        logits, _ = d.ar.agg.predict(model, x, 'channels', 'k')
        correct_labels = logits.argmax(-1)
    feedback = d.DriftFeedback(model, policy, 123)
    wrong = torch.zeros_like(correct_labels, dtype=torch.bool)
    d.replay.same(feedback.observe(x, wrong, 96), wrong)
    assert feedback.event is None and feedback.mean.count == 0

    rates = dict(lr_q=(0., 0., 0., 0.), lr_c=0., lr_v=0.)
    for mix_step, labels, count in ((96, (correct_labels + 1) % d.data.COLORS, 0),
                                   (97, correct_labels, 1), (98, correct_labels, 2)):
        step = d.data.WARM + mix_step
        train = x.unsqueeze(0).expand(step, -1, -1), labels.unsqueeze(0).expand(step, -1)
        row, _ = feedback.update(model, state, train, step, rates)
        assert row['step'] == step
        assert row['probed'] == row['recoverable'] == row['extra_forward_mac'] == 0
        assert feedback.mean.count == count
        assert feedback.scores is None and not model.gate._forward_hooks
        if mix_step == 96:
            assert feedback.event is None
        else:
            assert feedback.event['errors'] == feedback.event['observer_gate_mac'] == 0
            assert feedback.event['probe_rows'] == feedback.event['error_rows'] == []


@pytest.mark.parametrize('public_bias', [0., 12.])
def test_gate_teacher_preserves_native_qkv_credit_and_adam(public_bias):
    model, state = arm()
    with torch.no_grad():
        model.gate.head.weight.zero_()
        model.gate.head.bias.copy_(torch.tensor([public_bias, 0., 0., 0.]))
    taught, taught_state = deepcopy(model), deepcopy(state)
    x, y = examples(), torch.zeros(4, dtype=torch.long)
    rates = dict(lr_q=(0., .03, .03, .03), lr_c=.036, lr_v=.004)
    number = d.data.WARM + d.FIRST_PROBE
    empty = d.DriftFeedback(model, 'drift', 0)
    # The guarded update is the same in review and mix at these explicit rates.
    native = d.fb.step(model, state, x, y, rates=rates, number=d.qr.JOINT + 1, feedback=empty)
    teacher = torch.tensor([[0., 1., 0., 0.]], requires_grad=True)
    result = d.fb.step(taught, taught_state, x, y, rates=rates, number=number,
                       teaching=(torch.tensor([0]), teacher, d.fb.probe_metrics(1, 0)))
    assert native['admitted'] == result['admitted'] == (len(x) if public_bias == 0. else 0)
    assert result['feedback']['recoverable'] == 1
    assert result['feedback']['public_rescued'] == int(public_bias > 0.)
    assert teacher.grad is None
    for name in ('Q', 'K', 'V'):
        d.replay.same(getattr(taught, name), getattr(model, name))
        for suffix in ('_m', '_v'):
            d.replay.same(getattr(taught_state, name + suffix), getattr(state, name + suffix))
    d.replay.same(taught_state.qk_steps, state.qk_steps)
    d.replay.same(taught_state.value_steps, state.value_steps)
    assert not torch.equal(taught.gate.head.bias, model.gate.head.bias)
