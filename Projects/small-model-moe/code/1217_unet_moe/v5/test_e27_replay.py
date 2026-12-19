from unittest.mock import patch

import numpy as np
import pytest
import torch

import e1_model
import e27_replay as replay
from test_e1_model import X, base_model, one_thread


def fixture():
    model = e1_model.E1(base_model(), 'continuous', reuse_gate='query')
    seed = torch.Generator().manual_seed(71)
    with torch.no_grad():
        for gate in model.adapters:
            gate.weight.copy_(.3 * torch.randn(gate.weight.shape, generator=seed))
    return model, torch.cat((X, (X + 3) % model.base.vocab))


def test_rotation_uses_factual_batch_layer_position_and_head():
    model, held = fixture()
    original = e1_model.scale_reuse_heads
    _, factual = replay.replay_pass(model, held, 2, 'factual')
    assert e1_model.scale_reuse_heads is original and model.training
    assert len(factual) == 2 and all(len(batch) == 3 for batch in factual)
    q_by_pass = {}
    for kind in replay.ARMS:
        with patch.object(e1_model, 'scale_reuse_heads', wraps=original) as observe:
            replay.replay_pass(model, held, 2, kind, factual=None if kind == 'factual' else factual)
            assert e1_model.scale_reuse_heads is observe
            calls = [call.args for call in observe.call_args_list]
        assert len(calls) == 6
        q_by_pass[kind] = []
        for i, (q, applied) in enumerate(calls):
            batch, layer = divmod(i, 3)
            saved = factual[batch][layer]
            assert saved.shape == (2, held.shape[1] - 1, model.base.heads)
            if kind == 'rotate':
                expected = saved[[1, 0]]
                assert not torch.equal(expected, saved)
            elif kind == 'off':
                expected = torch.zeros_like(saved)
            else:
                expected = saved
            torch.testing.assert_close(applied, expected, atol=0., rtol=0.)
            q_by_pass[kind].append(q)
    torch.testing.assert_close(q_by_pass['rotate'][0], q_by_pass['factual'][0], atol=0., rtol=0.)
    assert not torch.equal(q_by_pass['rotate'][1], q_by_pass['factual'][1])
    assert e1_model.scale_reuse_heads is original and model.training


def test_bad_shift_alignment_restores_patch():
    model, held = fixture()
    original = e1_model.scale_reuse_heads
    _, factual = replay.replay_pass(model, held, 2, 'factual')
    broken = ((factual[0][0][:, :-1], *factual[0][1:]), factual[1])
    with pytest.raises(AssertionError):
        replay.replay_pass(model, held, 2, 'rotate', factual=broken)
    assert e1_model.scale_reuse_heads is original and model.training
    with pytest.raises(AssertionError):
        replay.replay_pass(model, held, 2, 'rotate', factual=factual[:1])


def test_factual_mismatch_in_any_bucket_stops_before_intervention():
    model, held = fixture()
    masks = {key: np.ones((len(held), held.shape[1] - 1), dtype=bool) for key in replay.nr.BUCKETS}
    losses, _ = replay.replay_pass(model, held, 2, 'factual')
    expected = replay.nr.document_sums(losses, masks)
    sums = replay.replay_sums(model, held, 2, masks, expected)
    np.testing.assert_array_equal(sums[0], expected)
    expected[0, -1] += .001
    with patch.object(replay, 'replay_pass', wraps=replay.replay_pass) as call:
        with pytest.raises(AssertionError, match='factual mix document sums'):
            replay.replay_sums(model, held, 2, masks, expected)
        assert call.call_count == 1


def test_paired_effects_preserve_direction_and_shared_target_denominator():
    counts = np.tile(np.array([[1], [3]]), (1, len(replay.BUCKETS)))
    panel = np.broadcast_to(5. * counts, (2, 3, *counts.shape)).copy()
    panel[0, 1] += np.array([[1.], [3.]])
    panel[1, 1] += np.array([[3.], [5.]])
    panel[:, 2] -= counts
    rows = {(row['arm'], row['bucket']): row for row in replay.paired_rows(panel, counts)}
    for bucket in replay.BUCKETS:
        off, rotated = rows['off', bucket], rows['rotate', bucket]
        assert off['point'] == 1.5 and off['n'] == 4 and off['n_models'] == 2
        assert rotated['point'] == rotated['lower'] == rotated['upper'] == -1.
    rng = np.random.default_rng(replay.SEED)
    selected = rng.integers(2, size=(replay.DRAWS, 2))
    expected = np.array([2., 4.])[selected].sum(1) / counts[selected, 0].sum(1)
    off = rows['off', 'all']
    np.testing.assert_allclose([off['lower'], off['upper']], np.percentile(expected, [2.5, 97.5]))
