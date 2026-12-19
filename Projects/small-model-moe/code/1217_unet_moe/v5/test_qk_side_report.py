import numpy as np
import pytest
import torch

import qk_aggregate as agg
import qk_aggregate_run as ar
import qk_core as core
import qk_data as data
import qk_recombine as rec
import qk_side_report as side


def test_paired_ratio_uses_ratio_of_means_and_keeps_world_pairing():
    left = [dict(world=1, cost=2), dict(world=2, cost=12)]
    right = [dict(world=1, cost=1), dict(world=2, cost=4)]
    draws = {2: np.array([[0, 0], [1, 1], [0, 1]])}
    result = side.paired(left, right, 'cost', draws, ratio=True)
    assert result == pytest.approx(dict(estimate=2.8, lo=2.04, hi=2.99, n=2))
    diff = side.paired(left, right, 'cost', draws)
    assert diff['estimate'] == 4.5 and diff['n'] == 2
    with pytest.raises(AssertionError):
        side.paired(left, right[::-1], 'cost', draws)


def test_side_costs_charge_warm_and_prior_at_censored_k_and_full():
    seconds = np.full(data.MIX + data.REVIEW, .125)
    mix, review = data.MIX * .125, data.REVIEW * .125
    raw = dict(warm_seconds=11., prior_step_seconds=2., prior_targets=24576, prior_forward_mac=1234)
    mac = 3840
    saved = dict(warm_seconds=11., prior_seconds=2., mix_seconds=mix, review_seconds=review,
                 main_seconds=mix + review, logical_seconds_with_prior=13. + mix + review,
                 train_forward_mac_per_example=mac, params=3172, stored_params=3940, forward_mac=1056,
                 mix_forward_mac=mac * data.MIX * data.BATCH,
                 main_forward_mac=mac * (data.MIX + data.REVIEW) * data.BATCH,
                 main_tokens_per_second=data.BATCH / .125, trainable_params=1252,
                 trainable_qk_params=96, trainable_value_params=256, trainable_condition_params=900)
    row = dict(restricted_k=data.MIX, parts='q')
    result = side.side_costs(row, saved, raw, seconds)
    assert result['step_seconds_at_k'] == 13. + mix
    assert result['step_seconds_full'] == 13. + mix + review
    assert result['forward_mac_at_k'] == data.BATCH * (data.WARM * 5312 + data.MIX * mac) + 1234
    assert result['forward_mac_full'] - result['forward_mac_at_k'] == data.BATCH * data.REVIEW * mac
    assert result['reduced_active'] == 3172 - 3 * 56 - 24
    assert result['trainable_qk_params'] == 96


def test_curve_denominator_and_risk_tolerance():
    expected = dict(n=384, accuracy=.75, attn_acc=.75, risk=.1, nll=.5, attn_mass=.9)
    side.check_point(dict(expected, risk=.1 + 5e-8), expected)
    with pytest.raises(AssertionError):
        side.check_point(dict(expected, risk=.1 + 2e-7), expected)
    with pytest.raises(AssertionError):
        side.check_point(dict(expected, n=383), expected)
    assert side.lost_switch_fraction(0, 0) is None
    assert side.lost_switch_fraction(4, 1) == .25


def test_k_recombined_reads_ignore_archived_q_and_track_real_gate_switches():
    warm = core.Head(dtype=torch.float32)
    joint, _ = agg.fork(warm, 41, parts='k')
    final, _ = agg.fork(warm, 41, parts='k')
    with torch.no_grad():
        joint.gate.head.weight.zero_()
        final.gate.head.weight.zero_()
        joint.gate.head.bias.copy_(torch.tensor([3., 0., 0., 0.]))
        final.gate.head.bias.copy_(torch.tensor([0., 3., 0., 0.]))
        final.Q[1:].fill_(37.)
        joint.K[1].fill_(.5)
    x = torch.zeros((4, 2, 45), dtype=torch.long)
    x[..., 40], x[..., 37], x[..., 42], x[..., 43] = 23, 39, 71, 83
    x[..., 2:32:8] = torch.tensor([15, 16, 15, 16])
    x[..., 4:32:8] = torch.tensor([39, 40, 40, 39])
    x[..., 7:32:8] = torch.arange(55, 59)
    baseline_routes = rec.hard_routes(joint, x)
    model, _ = agg.fork(warm, 41, parts='k')
    model.load_state_dict(rec.combine(joint.state_dict(), final.state_dict(), (1, 1, 0)), strict=True)
    y = np.zeros((4, 2), dtype=np.uint8)
    panel = dict(x=x, y=y, pos=y)
    first, hits = ar.score_panel(model, panel, 'hard', 'k')
    routes = rec.hard_routes(model, x)
    assert (routes == 1).all() and (baseline_routes == 0).all()
    with torch.no_grad():
        model.Q.fill_(1.)
    repeated, other_hits = ar.score_panel(model, panel, 'hard', 'k')
    assert first == repeated
    np.testing.assert_array_equal(hits, other_hits)
