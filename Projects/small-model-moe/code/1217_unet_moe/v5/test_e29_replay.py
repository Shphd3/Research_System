from unittest.mock import patch

import numpy as np
import pytest
import torch

import e1_model
import e29_replay as replay
from test_e1_model import X, base_model, one_thread


def test_pair_change_ignores_order():
    native = torch.tensor([[0, 1], [0, 1], [0, 1]])
    corrected = torch.tensor([[1, 0], [0, 2], [0, 1]])
    assert replay.changed_pair(native, corrected).tolist() == [False, True, False]


@pytest.mark.parametrize('kind, corrected_scores, corrected_pair', [
    ('factual', True, True), ('off', False, False),
    ('weights_only', True, False), ('choice_only', False, True),
])
def test_world_applies_to_each_batch_and_layer(kind, corrected_scores, corrected_pair):
    model = e1_model.E1(base_model(), 'continuous', reuse_gate='ffn_pair_read')
    held = torch.cat((X, (X + 3) % model.base.vocab))
    with torch.no_grad():
        for layer, gate in enumerate(model.adapters):
            gate.weight[1, 0] = .5 + layer
            gate.bias[2] = .75
    original = e1_model.pair_routing
    calls = []
    world = replay.routing_world

    def record(name, native, native_top, scores, top):
        assert name == kind and not torch.is_grad_enabled()
        assert not native.requires_grad and not scores.requires_grad
        actual = world(name, native, native_top, scores, top)
        assert actual[0] is (scores if corrected_scores else native)
        assert actual[1] is (top if corrected_pair else native_top)
        calls.append(replay.changed_pair(native_top, top).numpy())
        return actual

    with patch.object(replay, 'routing_world', record):
        losses, changed = replay.replay_pass(model, held, 2, kind)
    assert losses.shape == (4, X.shape[1] - 1) and len(calls) == 6
    assert any(change.any() for change in calls)
    assert model.training and e1_model.pair_routing is original
    assert all(param.grad is None for param in model.parameters())
    if kind == 'factual':
        np.testing.assert_array_equal(changed, np.concatenate((calls[:3], calls[3:]), axis=1))
        with replay.trainer.evaluating(model):
            expected = [replay.trainer.per_position_ce(replay.trainer.predict(model, words[:, :-1]).float(),
                                                         words[:, 1:]).numpy() for words in held.split(2)]
        np.testing.assert_array_equal(losses, np.concatenate(expected))
    else:
        assert changed is None


def test_archive_mismatch_stops_before_interventions():
    model = e1_model.E1(base_model(), 'continuous', reuse_gate='ffn_pair_read')
    losses, _ = replay.replay_pass(model, X, 2, 'factual')
    masks = {bucket: np.ones(losses.shape, dtype=bool) for bucket in replay.nr.BUCKETS}
    expected = replay.nr.document_sums(losses, masks)
    sums, changed = replay.replay_sums(model, X, 2, masks, expected)
    np.testing.assert_array_equal(sums[0], expected)
    assert not changed.any()
    expected[0, -1] += 1.
    with patch.object(replay, 'replay_pass', wraps=replay.replay_pass) as run:
        with pytest.raises(AssertionError, match='factual mix document sums'):
            replay.replay_sums(model, X, 2, masks, expected)
        assert run.call_count == 1


def test_route_counts_and_single_model_document_bootstrap():
    support = {'all': [2, 4], 'common': [1, 1], 'tail': [1, 3], 'tail_first': [1, 1],
               'tail_seen': [0, 2], 'tail_linked': [0, 1], 'tail_separate': [0, 1]}
    counts = np.array([support[bucket] for bucket in replay.nr.BUCKETS]).T
    changed = np.stack([counts, counts * 0, counts])
    sums = np.stack([5. * counts, 6. * counts, 4. * counts, 5. * counts])
    all_column = replay.nr.BUCKETS.index('all')
    sums[3, :, all_column] += [2., 0.]
    result = replay.tables(dict(run='fixture'), sums, counts, changed)
    rows = {(row['arm'], row['bucket']): row for row in result['paired']}
    assert rows['off', 'all']['point'] == 1.
    assert rows['weights_only', 'all']['point'] == -1.
    choice = rows['choice_only', 'all']
    assert choice['point'] == 2 / 6 and choice['n'] == 6 and choice['n_models'] == 1
    sampled = np.random.default_rng(replay.SEED).integers(2, size=(replay.DRAWS, 2))
    expected = np.array([2., 0.])[sampled].sum(1) / counts[sampled, all_column].sum(1)
    np.testing.assert_allclose([choice['lower'], choice['upper']], np.percentile(expected, [2.5, 97.5]))
    routes = {(row['layer'], row['bucket']): row for row in result['routes']}
    for layer in range(3):
        for bucket in replay.nr.BUCKETS:
            row = routes[layer, bucket]
            assert row['n'] == sum(support[bucket])
            assert row['changed_n'] == (row['n'] if layer != 1 else 0)
            assert row['changed_fraction'] == (1. if layer != 1 else 0.)
