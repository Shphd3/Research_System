from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

import e62_meter as meter


def test_operator_whitelist_and_raw_counts():
    raw = {'aten.mm.default': 24, 'aten.bmm': 60, 'aten._scaled_dot_product_flash_attention_backward': 100,
           'aten._efficient_attention_forward': 80, 'aten.index': 11}
    row = meter.operator_summary(raw)
    assert row['by_operator'] == raw and row['flops'] == 275
    assert row['matrix_attention_flops'] == 264 and row['excluded_by_operator'] == {'aten.index': 11}


def test_microbatch_backward_counts_recompute_and_uses_global_denominator():
    class Toy(torch.nn.Module):
        def __init__(self, recompute):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.arange(12, dtype=torch.float32).reshape(3, 4) / 10)
            self.recompute = recompute

        def forward(self, *, input_ids, target_ids):
            def block(x):
                return (x @ self.weight).square()

            logits = checkpoint(block, input_ids, use_reentrant=False) if self.recompute else block(input_ids)
            loss = torch.nn.functional.cross_entropy(logits, target_ids, reduction='sum')
            return SimpleNamespace(lm_loss_sum=loss, lm_tokens=target_ids.ne(-100).sum())

    x = torch.tensor([[1., 2., 3.], [2., 3., 1.]])
    y = torch.tensor([1, -100])
    eager, replay = Toy(False), Toy(True)
    initial = replay.weight.detach().clone()
    direct = meter.profile_micro(eager, x, y, 8, bf16=False)
    actual = meter.profile_micro(replay, x, y, 8, bf16=False)
    assert actual['valid_targets'] == 1 and actual['global_loss_denominator'] == 8
    assert actual['backward_loss'] == actual['lm_loss_sum'] / 8
    assert actual['lm_loss_sum'] == direct['lm_loss_sum']
    expected_mm = 2 * 2 * 3 * 4
    assert direct['forward']['matrix_attention_flops'] == actual['forward']['matrix_attention_flops'] == expected_mm
    assert actual['backward']['matrix_attention_flops'] == direct['backward']['matrix_attention_flops'] + expected_mm
    assert 'aten.mm.default' in actual['forward']['aten_calls_by_operator']
    torch.testing.assert_close(replay.weight.grad, eager.weight.grad)
    expected = torch.nn.functional.cross_entropy((x @ replay.weight).square(), y, reduction='sum') / 8
    torch.testing.assert_close(replay.weight.grad, torch.autograd.grad(expected, replay.weight)[0])
    torch.testing.assert_close(replay.weight, initial, atol=0., rtol=0.)
    with pytest.raises(AssertionError):
        meter.profile_micro(replay, x, y, 0, bf16=False)


def test_batch_hash_coordinates_and_extrapolation_denominator():
    x = torch.ones(2, 3, dtype=torch.long)
    y = x + 1
    ids = [[10, 11], [12, 13]]
    batch = SimpleNamespace(ids=ids, ids_sha256='ids', mask_sha256='mask', count=12, micros=[(x, y), (x, y)])
    row = dict(global_sample_ids=ids, global_sample_mask_sha256='mask', global_sample_id_sha256='ids',
               effective_tokens_per_update=12)
    observed = meter.check_batch(batch, row, micro=2, rows=4, span=3)
    assert observed[0] is x and observed[1] is y
    for bad in (dict(row, global_sample_ids=ids[::-1]), dict(row, global_sample_mask_sha256='other'),
                dict(row, global_sample_id_sha256='other'), dict(row, effective_tokens_per_update=11)):
        with pytest.raises(AssertionError):
            meter.check_batch(batch, bad, micro=2, rows=4, span=3)
    y[0, 0] = -100
    with pytest.raises(AssertionError):
        meter.check_batch(batch, row, micro=2, rows=4, span=3)
    arm = dict(tag='branch', contract=dict(rule='standard'), training_targets=120, original_update_seconds=8.)
    profile = dict(forward=dict(matrix_attention_flops=60), backward=dict(matrix_attention_flops=120),
                   valid_targets=6, global_loss_denominator=12, lm_nll=3., parameters=dict(total=20, nominal_active=10))
    costs = meter.cost_row(arm, profile, profile)
    assert costs['train_flops_per_target'] == 30 and costs['estimated_training_matrix_attention_flops'] == 3600
    assert costs['train_to_standard'] == 1. and costs['original_update_seconds'] == 8.


def test_compare_rejects_duplicate_missing_wrong_rule_and_changed_micro_loss():
    meter.check_tags('meter', ['a', 'b', 'c'])
    for tags in (['a', 'b'], ['a', 'a', 'c'], ['meter', 'b', 'c']):
        with pytest.raises(AssertionError):
            meter.check_tags('meter', tags)
    first = dict(global_sample_ids=[[1]], global_sample_id_sha256='ids', global_sample_mask_sha256='mask', lm_loss=3.)
    arms = [dict(tag=rule, contract=dict(rule=rule), config=dict(evaluate_steps=[1908, 1912, 1916, 1932]),
                 rows=[dict(first)]) for rule in meter.RULES]
    meter.check_arms(arms, lambda *_: {})
    with pytest.raises(AssertionError):
        meter.check_arms(arms[::-1], lambda *_: {})
    with pytest.raises(AssertionError):
        meter.check_arms(arms, lambda *_: {'changed_source': True})
    arms[-1]['rows'][0]['lm_loss'] += .01
    with pytest.raises(AssertionError, match='lm_loss'):
        meter.check_arms(arms, lambda *_: {})
    micro = dict(coordinates=dict(sample_ids=[1]), valid_targets=6, global_loss_denominator=12,
                 lm_loss_sum=18., lm_nll=3., backward_loss=1.5)
    meter.check_micro_match(micro, dict(micro), 'same')
    with pytest.raises(AssertionError, match='lm_loss_sum'):
        meter.check_micro_match(micro, dict(micro, lm_loss_sum=18.001), 'different')
