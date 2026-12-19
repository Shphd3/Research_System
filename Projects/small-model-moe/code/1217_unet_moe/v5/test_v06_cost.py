from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from test_nat_gain import backbone, tokens
import v06
import v06_cost as cost
import v06_train as trainer
from ffn_credit import FFNCredit
from v07 import V07
from v08 import V08


def test_counter_separates_forward_and_backward_and_counts_bias_fused_addmm():
    x = torch.ones(2, 3, requires_grad=True)
    w = torch.ones(3, 4, requires_grad=True)
    bias = torch.ones(4, requires_grad=True)
    left, right = torch.ones(2, 3, 4), torch.ones(2, 4, 5)

    def forward():
        return (torch.addmm(bias, x, w).sum() + (x @ w).sum() + torch.bmm(left, right).sum())

    loss, forward_ops = cost.profile_call(forward)
    _, backward_ops = cost.profile_call(loss.backward)
    assert forward_ops['flops'] == 2 * (2 * 3 * 4 + 2 * 3 * 4 + 2 * 2 * 3 * 4 * 5 // 2)
    assert backward_ops['flops'] == 4 * (2 * 2 * 3 * 4)
    assert len(forward_ops['by_operator']) == 3 and len(backward_ops['by_operator']) == 1
    addmm, = (row for row in forward_ops['aten_shapes'] if row['operator'] == 'aten.addmm.default')
    assert addmm['tensor_shapes'] == {'self': (4,), 'mat1': (2, 3), 'mat2': (3, 4)}
    torch.testing.assert_close(bias.grad, torch.full_like(bias, 2.))


def test_budget_conversion_counts_parameters_and_preserves_ratios():
    arm = v06.V06(backbone('gg'), 'learned')
    budget = trainer.budget(arm, 8, None)
    assert budget['trainable'] == arm.delta.numel() + arm.gate.weight.numel() + arm.gate.bias.numel()
    reference = 2 * 16 * budget['all_full_mac_per_document']
    got = cost.forward_comparison({'flops': reference * 3 // 2}, budget, 16)
    assert got == dict(forward_budget_flops=reference, forward_minus_budget_flops=reference // 2,
                       forward_to_budget=1.5)
    totals = cost.training_totals(100, 75, 128, 32)
    assert totals['backward_to_forward'] == .75
    assert totals['mix_updates'] == 128 and totals['total_updates'] == 160
    assert totals['mix_estimated_flops'] == 175 * 128 and totals['total_estimated_flops'] == 175 * 160


def test_first_review_batch_and_cuda_event_units():
    cfg = dict(batch=16, mix=128, review=32, train_start=1000)
    assert cost.replay_span(cfg) == (3048, 3064)
    with pytest.raises(AssertionError):
        cost.replay_span(dict(cfg, mix=129))
    got = cost.timing_stats(list(range(1, 12)), 4096)
    assert got['q1_ms'] == 3.5 and got['median_ms'] == 6 and got['q3_ms'] == 8.5
    assert got['tokens_per_second'] == 4_096_000 / 6


def test_key_cache_charges_all_branches_only_on_private_selection():
    four = {'top1_k_cache_elements_per_document': 4 * 256 * 256}
    one = {'top1_k_cache_elements_per_document': 256 * 256}
    mixed = cost.cache_accounting([4095, 0, 1, 0], True, 16, 256, 256, 4, sealed_budget=four)
    public = cost.cache_accounting([4096, 0, 0, 0], True, 16, 256, 256, 4, sealed_budget=four)
    single = cost.cache_accounting([4096, 0, 0, 0], False, 16, 256, 256, 4, sealed_budget=one)
    assert mixed['selected_k_cache_bytes'] == mixed['full_k_cache_bytes'] == 4 * 16 * 256 * 256 * 4
    assert public['selected_k_cache_bytes'] == public['full_k_cache_bytes'] // 4
    assert mixed['full_k_bytes_per_document'] == 4 * 256 * 256 * 4
    assert single['selected_k_cache_bytes'] == single['full_k_cache_bytes'] == public['selected_k_cache_bytes']
    assert public['selected_public_shortcut'] and not mixed['selected_public_shortcut'] and not single['selected_public_shortcut']


@pytest.mark.parametrize('match,coupling,condition', [('gg', None, None), ('fg', 'stack', 'g')])
@pytest.mark.parametrize('mode', ['uniform', 'learned', 'linear'])
@torch.no_grad()
def test_gathered_top1_matches_causal_sparse_logits_and_shapes(match, coupling, condition, mode):
    arm = v06.V06(backbone(match, coupling, condition), mode).eval()
    x = tokens()[:, :8]
    raw = None
    if mode != 'uniform':
        raw = F.pad(F.one_hot(torch.arange(8).expand_as(x) % 4, 4).float(), (0, 2))
    if mode == 'learned':
        arm.gate.bias.zero_()
        arm.gate.weight[:, :4].copy_(torch.eye(4))
    ctx = arm.encode(x)
    pred = arm.predict(ctx, raw)
    expected, route = cost.gather_top1(pred)
    if mode in v06.INDEPENDENT:
        torch.testing.assert_close(route, torch.arange(8).expand_as(x) % 4)
    else:
        assert not route.any()
    actual, profile = cost.profile_call(lambda: arm.top1(ctx, raw))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
    assert sum(row['query'][-2] * row['query'][0] * row['calls'] for row in profile['sdpa_calls']) == x.numel()
    assert all(row['key'][-2] == x.shape[1] for row in profile['sdpa_calls'])
    if mode in v06.INDEPENDENT:
        assert all(row['mask'] is not None and not row['causal'] for row in profile['sdpa_calls'])
    changed = x.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % arm.model.vocab
    other = arm.top1(arm.encode(changed), raw)
    torch.testing.assert_close(other[:, :5], actual[:, :5], atol=1e-5, rtol=0)


def test_replay_budget_uses_composite_view_and_rejects_any_difference():
    arm = V07(backbone('gg'), 'learned', site='projected')
    encoder = SimpleNamespace(encoder=torch.zeros(20, 8), b_dec=torch.zeros(8), b_enc=torch.zeros(20))
    view = 'prefix+prediction+sae'
    sealed = trainer.budget(arm, 8, encoder, view=view)
    assert cost.verify_budget(arm, 8, view, {'sae': encoder}, sealed) == sealed
    with pytest.raises(AssertionError):
        cost.verify_budget(arm, 8, view, {'sae': encoder}, dict(sealed, trainable=0))


@pytest.mark.parametrize('mode,side,aggregation,banks,reads', [
    ('uniform', 'q', 'native', 1, 1),
    ('fused', 'q', 'content_read', 1, 4),
    ('fused', 'k', 'content_read', 4, 4),
    ('fused', 'k', 'score_read', 4, 0),
])
@torch.no_grad()
def test_cache_banks_are_independent_of_output_count_and_attention_products(mode, side, aggregation, banks, reads):
    arm = V08(backbone('gg'), mode, site='projected', side=side, aggregation=aggregation).eval()
    x = tokens()[:, :8]
    batch, length = x.shape
    ctx = arm.encode(x)
    features = None if mode == 'uniform' else torch.zeros(*x.shape, arm.feature_dim)
    _, routes = cost.gather_top1(arm.predict(ctx, features))
    counts = torch.bincount(routes.flatten(), minlength=v06.ROUTES).tolist()
    sealed = trainer.budget(arm, length, None)
    cache = cost.cache_accounting(counts, mode in v06.INDEPENDENT, batch, length, arm.model.dim, 4,
                                  sealed_budget=sealed)
    assert cache['full_key_banks'] == cache['selected_key_banks'] == banks
    assert not cache['selected_public_shortcut']
    _, ops = cost.profile_call(lambda: arm.top1(ctx, features))
    assert sum(row['calls'] for row in ops['sdpa_calls']) == reads
    if aggregation == 'score_read':
        assert sum(row['calls'] for row in ops['aten_shapes'] if row['operator'] == 'aten.bmm.default'
                   and row['tensor_shapes']['self'][-2:] == (length, arm.model.head_dim)
                   and row['tensor_shapes']['mat2'][-2:] == (arm.model.head_dim, length)) == 4


def test_v07_replay_uses_expected_objective_and_plain_v06_keeps_default():
    base = backbone('gg')
    arm = V07(base, 'learned', credit='expected')
    legacy = v06.V06(base, 'learned')
    x = tokens()[:, :8]
    valid = x.remainder(3) != 0
    features = torch.zeros(*x.shape, arm.feature_dim)
    pred = arm(x, features)
    native = legacy(x, features)
    marginal = v06.objective(native, x, valid, 'learned', .95)
    actual = cost.replay_objective(arm, pred, x, valid, .95)
    torch.testing.assert_close(actual, arm.objective(pred, x, valid, .95))
    assert actual[0] > marginal[0]
    torch.testing.assert_close(cost.replay_objective(legacy, native, x, valid, .95), marginal)


@pytest.mark.parametrize('credit,training_heads', [('exact', 7), ('wrong', 1)])
def test_ffn_replay_profiles_credit_only_during_training(credit, training_heads):
    arm = FFNCredit(backbone('gg'), credit)
    x = tokens()[:, :8]
    valid = x.remainder(3) != 0
    ctx = arm.encode(x)
    head = arm.model.lm_head

    def forward_loss():
        return cost.replay_objective(arm, arm.predict(ctx), x, valid, .95)

    with patch.object(head, 'forward', wraps=head.forward) as projection:
        (loss, stats), _ = cost.profile_call(forward_loss)
        assert projection.call_count == training_heads and stats['admitted'] == valid.sum()
        cost.profile_call(loss.backward)
        assert projection.call_count == training_heads
        projection.reset_mock()
        arm.eval()
        with torch.no_grad():
            (inference_loss, _), _ = cost.profile_call(forward_loss)
        assert projection.call_count == 1
    torch.testing.assert_close(inference_loss, loss.detach(), atol=0, rtol=0)
