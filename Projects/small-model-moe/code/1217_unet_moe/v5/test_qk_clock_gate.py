from copy import deepcopy

import numpy as np
import pytest
import torch

import qk_clock_gate as q
from test_qk_drift import examples
from test_qk_smooth import fork


@torch.no_grad()
def test_clock_reads_poststep_and_stops_when_adam_skips():
    model, adam = fork()
    scratch = deepcopy(model)
    saved_adam = deepcopy(adam.state_dict())
    shadows = {key: q.GateShadow(model, alpha) for key, alpha in q.ALPHAS.items()}
    reference = q.online.Shadow(model)
    for shadow in shadows.values():
        q.replay.same(shadow.tensors, q.smooth.router_snapshot(model))
        assert all(t.dtype == torch.float32 and t.data_ptr() != shadow.live[name].data_ptr()
                   for name, t in shadow.tensors.items())
    model.A.add_(4.)
    model.K.add_(3.)
    model.V.add_(2.)
    for shadow in shadows.values():
        expected = shadow.tensors['A'].lerp(model.A, shadow.alpha)
        shadow.advance(0, 1)
        q.replay.same(shadow.tensors['A'], expected)
    reference.advance(q.data.WARM + 1)
    q.replay.same(shadows['event'].tensors['A'], reference.tensors['A'])
    frozen = {key: deepcopy(shadow.tensors) for key, shadow in shadows.items()}
    saved_live = deepcopy(model.state_dict())
    for key, shadow in shadows.items():
        assert shadow.advance(1, 1) == 0.
        assert shadow.updates == 1
        q.replay.same(shadow.tensors, frozen[key])
        q.deploy(scratch, model, shadow)
        for name, tensor in scratch.state_dict().items():
            q.replay.same(tensor, frozen[key][name] if name in q.ROUTER else saved_live[name])
    reference.advance(q.data.WARM + 2)
    assert not torch.equal(reference.tensors['A'], shadows['event'].tensors['A'])
    q.replay.same(model.state_dict(), saved_live)
    q.replay.same(adam.state_dict(), saved_adam)


def test_margin_includes_threshold_ties_and_shift_keeps_own_count():
    gaps = torch.tensor([0., .2, .201, .8])
    assert q.margin_flags(gaps, False).tolist() == [True, True, False, False]
    assert q.margin_flags(gaps, True).tolist() == [False, True, True, False]
    assert not q.margin_flags(gaps[:0], True).numel()
    assert q.gate_gap(torch.zeros(1, 4)).item() == 0.


@pytest.mark.parametrize('strategy', ('none', 'margin', 'all', 'shifted'))
def test_trigger_boundaries_and_wrong_rows_only(strategy):
    feedback = q.TrainingFeedback(strategy, 123)
    logits = torch.tensor([[0., 0., 0., 0.], [0., 0., 0., 0.], [4., 0., 0., 0.], [0., 0., 0., 0.]])
    feedback.capture_gate(None, None, logits)
    feedback.capture_gate(None, None, logits + 10.)
    q.replay.same(feedback.scores, logits)
    correct = torch.tensor([False, True, False, False])
    for step in (0, 1, 96, q.data.MIX + 1):
        assert not feedback.observe(None, correct, step).any()
    expected = {'none': [False, False, False, False], 'margin': [True, False, False, True],
                'all': [True, False, True, True], 'shifted': [True, False, True, False]}
    for step in (97, q.data.MIX):
        assert feedback.observe(None, correct, step).tolist() == expected[strategy]
        assert not feedback.observe(None, torch.ones_like(correct), step).any()


def test_prefix_updates_match_original_and_overlay_does_not_feed_back():
    model, adam = fork()
    x, y = examples(), torch.tensor([0, 1, 2, 3])
    rates = dict(lr_q=(0., .08, .08, .08), lr_c=.036, lr_v=.004)
    runs = {strategy: (deepcopy(model), deepcopy(adam), q.TrainingFeedback(strategy, 123)) for strategy in q.STRATEGIES}
    native = q.fb.RecentFeedback('recent', 'cpu', 123)
    arm = {key: q.GateShadow(parts[0], .1) for key, parts in runs.items()}
    scratch = deepcopy(model)
    for k in (1, 2, 96):
        step = q.data.WARM + k
        train = x.unsqueeze(0).expand(step, -1, -1), y.unsqueeze(0).expand(step, -1)
        expected, _, _ = q.replay.update(model, adam, native, train, step, rates)
        for strategy, (live, state, feedback) in runs.items():
            before = state.condition_steps.item()
            row, _, _, gaps = feedback.update(live, state, train, step, rates)
            assert not gaps and not live.gate._forward_hooks and feedback.scores is None
            assert q.prefix_match(strategy, k - 1) and row == expected
            arm[strategy].advance(before, row['condition_steps'])
            q.deploy(scratch, live, arm[strategy])
            q.replay.same(live.state_dict(), model.state_dict())
            q.replay.same(state.state_dict(), adam.state_dict())
    assert q.prefix_match('recent', 96) and not q.prefix_match('margin', 96)


def test_policy_clock_charges_only_its_write_updates():
    model, _ = fork()
    shadows = {key: q.GateShadow(model, alpha) for key, alpha in q.ALPHAS.items()}
    for name, init, ticks in (('event', 1., (2., 0., 4.)), ('slow', 3., (5., 0., 7.))):
        shadows[name].init_seconds = {'router': init}
        shadows[name].seconds = [{'router': tick} for tick in ticks]
        shadows[name].updates = 2
    trace = [dict(replay_seconds=10., probed=i, recoverable=i > 0, extra_forward_mac=100 * i,
                  gate_write=int(i != 1)) for i in range(3)]
    ledgers = {p: q.costs(p, 2, 3, 500, 100., (7, 80, 120, 5.), np.array([11., 22., 33.]), trace, shadows)
               for p in q.DEPLOYMENTS}
    for policy, at_k, full in (('live', 125., 135.), ('event', 128., 142.), ('slow', 133., 150.)):
        row = ledgers[policy]
        assert (row['seconds_at_k'], row['seconds_full']) == (at_k, full)
        assert row['recent_reference_seconds_at_k'] == 138.
        assert row['forward_mac_at_k'] == 580 + 2 * q.data.BATCH * 3 + 100
        assert row['credits_full'] == 2
        assert row['gate_writes_at_k'] == 1 and row['gate_writes_full'] == 2
        assert row['ema_updates_at_k'] == int(policy != 'live')
    assert ledgers['live']['shadow_bytes'] == 0
    assert ledgers['event']['shadow_bytes'] == ledgers['slow']['shadow_bytes'] == 4 * ledgers['event']['ema_entries']
