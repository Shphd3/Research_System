import numpy as np
import pytest
import torch
from torch.nn import functional as F

import v06_reaggregate as audit
from test_nat_gain import backbone, tokens
from v06 import V06


def test_pre_softmax_scores_and_shared_value_mixture_use_query_weights():
    q = torch.tensor([[[[1.], [1.], [1.]]]])
    keys = [torch.tensor(values).reshape(1, 1, 3, 1) for values in ([0., 0., 0.], [0., 4., 7.], [0., -1., -2.], [0., 2., 4.])]
    value = torch.tensor([[[[0.], [1.], [2.]]]])
    pi = torch.tensor([[[1., 0., 0., 0.], [.5, .5, 0., 0.], [0., 0., 1., 0.]]])
    banks = [(q, key) for key in keys]
    score, attention = audit.mixed_content(banks, value, pi)
    torch.testing.assert_close(score[0, 0, 1, 0], torch.tensor(2.).sigmoid())
    torch.testing.assert_close(attention[0, 0, 1, 0], (.5 + torch.tensor(4.).sigmoid()) / 2)
    assert not torch.allclose(score, attention)
    route = F.scaled_dot_product_attention(q, keys[2], value, is_causal=True)
    for result in (score, attention):
        torch.testing.assert_close(result[..., 2, :], route[..., 2, :])
        torch.testing.assert_close(result[..., 0, :], value[..., 0, :])


@pytest.mark.parametrize('projected', [False, True])
@torch.no_grad()
def test_constant_one_hot_channels_and_ablations_use_the_intended_keys(projected):
    base, x = backbone('fg', 'stack', 'g'), tokens()[:, :8]
    arm = audit.trainer.v07.V07(base, 'learned', site='projected') if projected else V06(base, 'learned')
    arm.delta[:, base.dim:].copy_(torch.linspace(.4, 1.5, 3 * base.dim).reshape(3, base.dim))
    ctx = arm.encode(x)
    value = arm._value(ctx)
    q_gain, k_gain = arm._gains().chunk(2, dim=-1)
    banks = [audit.project_qk(arm, ctx, q, k) for q, k in zip(q_gain, k_gain, strict=True)]
    constant = torch.full_like(x, 2)
    selected = F.scaled_dot_product_attention(*banks[2], value, is_causal=True)
    torch.testing.assert_close(audit.channel_content(arm, ctx, value, F.one_hot(constant, 4).float()), selected)
    route = torch.arange(x.shape[1]).expand_as(x) % 4
    for parts in ('q', 'k'):
        actual = audit.selected_content(banks, value, route, parts=parts)
        for r, (q, k) in enumerate(banks):
            expected = F.scaled_dot_product_attention(q if parts == 'q' else banks[0][0],
                                                       k if parts == 'k' else banks[0][1], value, is_causal=True)
            torch.testing.assert_close(actual.transpose(1, 2)[route == r], expected.transpose(1, 2)[route == r])
    varying = F.one_hot(route, 4).float()
    q, k = audit.project_qk(arm, ctx, q_gain[route], k_gain[route])
    expected = F.scaled_dot_product_attention(q, k, value, is_causal=True)
    torch.testing.assert_close(audit.channel_content(arm, ctx, value, varying), expected)


def test_probability_mix_logit_mix_and_native_ties():
    logits = torch.tensor([[[[0., 0.], [2., 0.], [0., 1.], [0., 4.]]]]).expand(2, 5, -1, -1)
    y = torch.zeros((2, 5), dtype=torch.long)
    gate = torch.full((*y.shape, 4), -np.log(4.))
    actions, mixtures = audit.gate_policies(gate, gate, gate[0])
    result, best = audit.distribution_metrics(logits, y, actions, mixtures)
    reference = audit.v06.scores(dict(logits=logits, log_gate=gate), y)
    for name, key in (('hard', 'top1'), ('mixture', 'mix'), ('uniform', 'uniform'), ('public', 'public'), ('oracle', 'oracle')):
        torch.testing.assert_close(result[name][0], reference[key])
    torch.testing.assert_close(best, reference['best'])
    torch.testing.assert_close(result['marginal'], result['uniform'])
    torch.testing.assert_close(result['mixture'][1], logits.softmax(-1).mean(-2).amax(-1))
    assert not torch.allclose(result['logits'][0], result['mixture'][0])
    torch.testing.assert_close(actions['hard'], torch.arange(5).expand_as(y) % 4)
    torch.testing.assert_close(actions['hard_cycle'], torch.tensor([0, 2, 3, 1, 0]).expand_as(y))


def test_shuffle_is_shared_and_preserves_marginals_by_position():
    gate = torch.arange(7 * 5 * 4).reshape(7, 5, 4).float().log_softmax(-1)
    donor = audit.utility.donor_order(len(gate), audit.DONOR_SEED)
    shuffled = audit.donor_panel(gate, donor)
    assert (donor != torch.arange(len(gate))).all()
    torch.testing.assert_close(shuffled, gate[donor], atol=0, rtol=0)
    torch.testing.assert_close(shuffled.sort(dim=0).values, gate.sort(dim=0).values, atol=0, rtol=0)
    torch.testing.assert_close(donor, audit.utility.donor_order(len(gate), audit.DONOR_SEED))


def test_paired_draws_use_identical_documents_across_models_and_weight_tokens():
    counts = np.tile(np.array([[1], [3], [6]]), (1, len(audit.nr.BUCKETS)))
    sums = np.zeros((4, len(audit.POLICIES), *counts.shape))
    mix = audit.POLICIES.index('mixture')
    sums[:, mix] = np.arange(100, 500, 100)[:, None, None] * counts
    offsets = np.array([1., 4., 9.])[:, None]
    sums[:2, mix] += offsets
    sums[2:, mix] -= offsets
    ref = audit.POLICIES.index('mixture_shuffled')
    sums[:, ref] = np.arange(100, 500, 100)[:, None, None] * counts
    results = list(audit.paired_rows('test', sums, counts, 64))
    row, = [r for r in results if (r['policy'], r['reference'], r['bucket']) == ('mixture', 'mixture_shuffled', 'all')]
    assert row['point'] == row['lower'] == row['upper'] == 0.
    assert row['n_models'] == 4 and row['valid_draws'] == 64 and row['n'] == 10
    assert row['between_model_delta_variance'] == pytest.approx(1.4 ** 2)
