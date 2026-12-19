from unittest.mock import patch

import numpy as np
import pytest
import torch

from e1_model import E1
import e32_sparse as sparse
import e50_replay as replay
from test_e1_model import X, base_model, one_thread


def test_align_slots_preserves_common_experts_and_orders_new_members():
    routes = torch.tensor([[[0, 1], [0, 1], [0, 1], [0, 1], [0, 1]]])
    alternative = torch.tensor([[[1, 0], [3, 2], [1, 3], [2, 0], [0, 1]]])
    swapped = replay.align_slots(routes, alternative)
    assert swapped.tolist() == [[[0, 1], [3, 2], [3, 1], [0, 2], [0, 1]]]
    weights = torch.tensor([.75, .25]).expand_as(routes)
    stats = replay.membership_stats(routes[None], swapped[None], weights[None])
    assert [value.tolist() for value in stats] == [[3], [4], [1], [2.]]


@pytest.mark.parametrize('rule, alternate', (('feat_pair', 'feat_fixed'), ('feat_fixed', 'feat_pair')))
@pytest.mark.parametrize('bf16', (False, True))
@torch.no_grad()
def test_capture_identity_replay_and_frozen_swap(rule, alternate, bf16):
    active = E1(base_model(), 'continuous', reuse_gate=rule, ffn_execution='selected').eval()
    for gate in active.adapters:
        gate.weight.fill_(.02)
        gate.bias.copy_(torch.tensor([.05, -.15, .35, -.2]))

    def predict(model, x):
        return model(x)['logits']

    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        full = sparse.forward(active, X, trace=True)
        logits, slots = replay.capture(active, X, alternate, predict)
        replay.trainer.verify_tree((logits, slots.routes, slots.weights),
                                   (full['logits'], full['routes'], full['weights']))
        restored = replay.replay_logits(active, X, slots.routes, slots.weights, predict)
        assert torch.equal(restored.contiguous().view(torch.uint8), logits.contiguous().view(torch.uint8))
        swapped = replay.align_slots(slots.routes, slots.alternative)
        assert swapped.ne(slots.routes).any()
        replay.trainer.verify_tree(swapped.sort(-1).values, slots.alternative.sort(-1).values)
        with (patch.object(sparse, 'primary_expert', side_effect=AssertionError('unexpected reselection')),
              patch.object(sparse, 'dispatch', wraps=sparse.dispatch) as dispatch):
            changed = replay.replay_logits(active, X, swapped, slots.weights, predict)
        assert dispatch.call_count == active.base.depth
        for call, expected in zip(dispatch.call_args_list, swapped, strict=True):
            assert call.kwargs == {'per_slot': True}
            replay.trainer.verify_tree(call.args[2], expected)
    assert not torch.equal(changed, logits)
    assert active.reuse_gate == rule


@torch.no_grad()
def test_measure_uses_held_batch_order_and_stops_on_archive_mismatch():
    active = E1(base_model(), 'continuous', reuse_gate='feat_pair', ffn_execution='selected').eval()
    masks = {key: np.ones((len(X), X.shape[1] - 1), dtype=bool) for key in replay.data.BUCKETS}
    _, archived, _ = replay.trainer.evaluate(active, X, 1, masks)
    (baseline, live, frozen), routing = replay.measure(active, X, 1, masks, archived, 'feat_fixed')
    np.testing.assert_array_equal(baseline, archived)
    np.testing.assert_array_equal(live, archived)
    np.testing.assert_array_equal(frozen, archived)
    assert all(row['n'] == X[:, :-1].numel() and row['changed_n'] == 0 for row in routing)
    with patch.object(replay, 'replay_logits', wraps=replay.replay_logits) as call:
        with pytest.raises(AssertionError, match='factual mix document sums'):
            replay.measure(active, X, 1, masks, archived + 1., 'feat_fixed')
    assert call.call_count == len(X)
