from unittest.mock import patch

import numpy as np
import pytest
import torch

import e1_model
import e32_replay as replay
import e32_sparse as sparse
from test_e1_model import X, base_model, one_thread


def model_with_gate(switch):
    model = e1_model.E1(base_model(), 'continuous', reuse_gate='ffn_relative_read',
                        ffn_execution='selected').eval()
    with torch.no_grad():
        for layer, gate in zip(model.base.layers, model.adapters, strict=True):
            layer.router.weight.zero_()
            if switch:
                top, _ = e1_model.primary_expert(torch.zeros(layer.experts))
                alternative = next(i for i in range(layer.experts) if i not in top.tolist())
                gate.bias.fill_(-1.)
                gate.bias[alternative] = 1.
    return model


@pytest.mark.parametrize('switch', (False, True))
@pytest.mark.parametrize('bf16', (False, True))
@torch.no_grad()
def test_capture_and_factual_replay_are_exact(switch, bf16):
    model = model_with_gate(switch)
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        expected = sparse.forward(model, X, trace=True)
        factual, slots = replay.capture(model, X)
        restored = replay.replay_logits(model, X, slots, 'factual')
    for actual, target in ((factual, expected['logits']), (restored, factual),
                           (slots.routes, expected['routes']), (slots.weights, expected['weights'])):
        torch.testing.assert_close(actual, target, atol=0., rtol=0.)
    assert torch.equal(slots.routes[..., 0], slots.native_routes[..., 0])
    assert slots.routes[..., 1].ne(slots.native_routes[..., 1]).eq(switch).all()
    if not switch:
        assert torch.equal(slots.weights, slots.native_weights)
    for arm, ids, weights in (('native_partner', slots.native_routes, slots.weights),
                              ('native_weight', slots.routes, slots.native_weights),
                              ('native_both', slots.native_routes, slots.native_weights)):
        actual_ids, actual_weights = slots.for_arm(arm)
        assert actual_ids is ids and actual_weights is weights


@torch.no_grad()
def test_each_intervention_dispatches_frozen_slots_on_recomputed_hidden_states():
    model = model_with_gate(True)
    factual, slots = replay.capture(model, X)
    expected_ffn_inputs = []

    def capture_input(module, args):
        expected_ffn_inputs.append(args[0].clone())

    with model.base.layers[1].norm2.register_forward_pre_hook(capture_input):
        replay.replay_logits(model, X, slots, 'factual')
    for arm in replay.ARMS[1:]:
        expected_ids, _ = slots.for_arm(arm)
        with (patch.object(sparse, 'route_from_primary', side_effect=AssertionError('router called')),
              patch.object(sparse, 'primary_expert', side_effect=AssertionError('primary reselected')),
              patch.object(sparse, 'dispatch', wraps=sparse.dispatch) as dispatch,
              model.base.layers[1].norm2.register_forward_pre_hook(capture_input)):
            measured = replay.replay_logits(model, X, slots, arm)
        assert not torch.equal(measured, factual)
        assert dispatch.call_count == 2 * model.base.depth
        for call, layer, ids in zip(dispatch.call_args_list,
                                    (layer for layer in model.base.layers for _ in range(2)),
                                    expected_ids.transpose(2, 3).transpose(1, 2).flatten(0, 1), strict=True):
            assert call.args[0] is layer
            torch.testing.assert_close(call.args[2], ids.unsqueeze(-1), atol=0., rtol=0.)
    assert all(not torch.equal(expected_ffn_inputs[0], hidden) for hidden in expected_ffn_inputs[1:])


def test_archive_mismatch_stops_before_interventions():
    model = model_with_gate(True)
    x, y = X[:, :-1], X[:, 1:]
    with torch.no_grad():
        logits = sparse.forward(model, x)['logits']
        losses = replay.trainer.per_position_ce(logits.float(), y).numpy()
    masks = {bucket: np.ones(y.shape, dtype=bool) for bucket in replay.nr.BUCKETS}
    archived = replay.nr.document_sums(losses, masks)
    sums, changed, _ = replay.replay_sums(model, X, 1, masks, archived)
    np.testing.assert_array_equal(sums[0], archived)
    assert (changed == y.shape[1]).all()
    archived[0, 0] += 1.
    with patch.object(replay, 'replay_logits', wraps=replay.replay_logits) as forward:
        with pytest.raises(AssertionError, match='factual mix document sums'):
            replay.replay_sums(model, X, 1, masks, archived)
        assert [call.args[-1] for call in forward.call_args_list] == ['factual', 'factual']


def test_tables_use_e32_arms_and_target_counts_for_all_seven_buckets():
    arms = ('factual', 'native_partner', 'native_weight', 'native_both')
    support = {'all': (5, 9), 'common': (1, 3), 'tail': (4, 6), 'tail_first': (1, 2),
               'tail_seen': (3, 4), 'tail_linked': (1, 3), 'tail_separate': (2, 1)}
    buckets = replay.nr.BUCKETS
    assert set(buckets) == set(support)
    counts = np.array([support[bucket] for bucket in buckets]).T
    rates = np.array([[5., 5.], [7., 5.], [5., 4.], [8., 3.]])
    sums = rates[:, :, None] * counts
    rows = replay.tables(dict(run='fixture'), sums, counts, counts[None])

    assert [(row['arm'], row['bucket']) for row in rows['levels']] == [
        (arm, bucket) for arm in arms for bucket in buckets]
    assert [(row['arm'], row['bucket']) for row in rows['paired']] == [
        (arm, bucket) for arm in arms[1:] for bucket in buckets]
    for row in rows['levels']:
        first, second = support[row['bucket']]
        rate_first, rate_second = rates[arms.index(row['arm'])]
        total = first * rate_first + second * rate_second
        assert row['n'] == first + second
        assert row['nll_sum'] == total
        assert row['nll'] == pytest.approx(total / (first + second))
    for row in rows['paired']:
        first, second = support[row['bucket']]
        delta = {'native_partner': 2 * first, 'native_weight': -second,
                 'native_both': 3 * first - 2 * second}[row['arm']]
        assert row['reference'] == 'factual'
        assert row['n'] == first + second
        assert row['point'] == pytest.approx(delta / (first + second))
