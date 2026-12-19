import numpy as np
import pytest
import torch

import ffn_switch as switch


def test_rank_pairs_and_native_corruption():
    loss = np.arange(6, dtype=np.float32).reshape(1, 1, 6)
    scores = np.array([[[1., 2., 1., 0.]]], dtype=np.float32)
    ranks = np.array([[[1, 2, 0, 3]]], dtype=np.uint8)
    native = np.array([[3]], dtype=np.uint8)
    archived = np.array([[3.]], dtype=np.float32)
    result = switch.rank_losses(loss, scores, ranks, native, archived)
    np.testing.assert_array_equal(result, [[[3, 0, 4, 1, 5, 2]]])
    with pytest.raises(AssertionError, match='Native pair ID'):
        switch.rank_losses(loss, scores, ranks, native - 1, archived)
    with pytest.raises(AssertionError, match='Native pair CE'):
        switch.rank_losses(loss, scores, ranks, native, archived + .1)
    with pytest.raises(AssertionError):
        switch.rank_losses(loss, scores, np.zeros_like(ranks), native, archived)


def test_choice_sign_scope_forced_and_ties():
    raw = torch.tensor([[-2., -1., 3., 1., 3.], [0., 0., -1., -2., -3.], [1., 1., 0., 0., 0.]])
    scores = switch.advantages(raw)
    assert scores.shape == (3, 6)
    assert switch.choose(scores, 3).tolist() == [0, 0, 1]
    assert switch.choose(scores, 6).tolist() == [3, 0, 1]
    assert switch.choose(scores, 3, forced=True).tolist() == [2, 1, 1]
    ce = 10 - scores.numpy()[None]
    actions = {(scope, policy): np.zeros((1, 3), dtype=np.uint8)
               for scope in switch.SCOPES for policy in switch.POLICIES}
    result = switch.add_baselines(actions, ce, ce)
    oracle = switch.POLICIES.index('oracle')
    np.testing.assert_array_equal(result[1, oracle], ce.argmin(-1))
    np.testing.assert_array_equal(np.take_along_axis(ce, result[1, oracle, ..., None], axis=-1)[..., 0], ce.min(-1))


def test_displacement_preserves_each_position_distribution():
    action = np.array([[0, 2], [1, 0], [0, 1]], dtype=np.uint8)
    shifted = switch.displace(action)
    np.testing.assert_array_equal(shifted[0], action[-1])
    np.testing.assert_array_equal(np.sort(shifted, axis=0), np.sort(action, axis=0))


def test_full_additive_projection_and_native_recentering():
    projection = switch.additive_matrix('cpu')
    raw = torch.tensor([[0., 4., -3., 2., 1., 0.]], dtype=torch.float64)
    design = torch.zeros(6, 4, dtype=torch.float64).scatter_(1, torch.tensor(switch.PAIRS), 1.)
    expected = (design @ torch.linalg.lstsq(design, raw.T).solution).T
    projected = switch.additive_advantage(raw, projection)
    torch.testing.assert_close(projected, expected - expected[..., :1])
    assert projected[0, 0] == 0
    torch.testing.assert_close(switch.additive_advantage(projected, projection), projected)


def test_document_reduction_uses_realized_ce_and_strict_signed_switches():
    ce = np.array([[[4, 6], [5, 1], [2, 2], [7, 3]]], dtype=np.float32)
    action = np.array([[1, 1, 1, 0]], dtype=np.uint8)
    masks = {key: np.ones_like(action, dtype=bool) for key in switch.nr.BUCKETS}
    masks['common'] = np.array([[True, False, True, False]])
    sums, loads = switch.document_results(ce, action, masks)
    np.testing.assert_array_equal(sums[0, 0], [16, 3, 1, 1, 2, 4])
    np.testing.assert_array_equal(sums[0, 1], [8, 2, 1, 0, 2, 0])
    np.testing.assert_array_equal(loads[0, 0], [1, 3, 0, 0, 0, 0])


def test_full_policy_tensor_scoring_and_paired_report(monkeypatch):
    monkeypatch.setattr(switch, 'DRAWS', 128)
    ce = np.full((3, 4, 6), 10., dtype=np.float32)
    ce[..., 1] += np.array([[-2, 3, 0, 0], [-4, 0, 0, 0], [1, 0, 0, 0]])
    ce[..., 3] -= 3
    fit_ce = np.full((1, 4, 6), 10., dtype=np.float32)
    fit_ce[..., 2] = 9
    actions = {(scope, policy): np.zeros((3, 4), dtype=np.uint8)
               for scope in switch.SCOPES for policy in switch.POLICIES}
    actions['anchor', 'RX'].fill(1)
    actions['any', 'RX'].fill(3)
    choices = switch.add_baselines(actions, fit_ce, ce)
    assert choices.shape == (2, len(switch.POLICIES), 3, 4)
    oracle = switch.POLICIES.index('oracle')
    fixed = switch.POLICIES.index('fit_best')
    np.testing.assert_array_equal(choices[:, fixed], np.full((2, 3, 4), 2, dtype=np.uint8))
    for s, size in enumerate(switch.SCOPES.values()):
        np.testing.assert_array_equal(choices[s, oracle], ce[..., :size].argmin(-1))

    common = np.arange(4)[None, :] < np.arange(1, 4)[:, None]
    tail = ~common
    masks = dict(all=np.ones((3, 4), dtype=bool), common=common, tail=tail, tail_first=tail,
                 tail_seen=np.zeros_like(tail), tail_linked=np.zeros_like(tail), tail_separate=np.zeros_like(tail))
    counts = np.stack([masks[key].sum(-1) for key in switch.nr.BUCKETS], axis=-1)
    sums, loads = switch.document_results(ce, choices, masks)
    assert sums.shape == (2, len(switch.POLICIES), 3, len(switch.nr.BUCKETS), len(switch.MEASURES))
    assert loads.shape == (*sums.shape[:-1], len(switch.PAIRS))
    np.testing.assert_array_equal(loads.sum(-1), np.broadcast_to(counts, loads.shape[:-1]))
    np.testing.assert_array_equal(sums[:, oracle, :, 0, 0].sum(-1), [114, 83])

    summary = {(row['scope'], row['policy'], row['bucket']): row
               for row in switch.summary_rows({}, 2 * sums, 2 * loads, counts, 2)}
    rx = summary['anchor', 'RX', 'all']
    assert (rx['n'], rx['model_token_count'], rx['chosen_1'], rx['chosen_fraction_1']) == (12, 24, 24, 1.)
    assert (rx['harmful'], rx['beneficial'], rx['harm_total'], rx['win_total']) == (4, 4, 8., 12.)
    assert rx['delta_vs_native'] == pytest.approx(-2 / 12)
    assert summary['anchor', 'RX', 'common']['delta_vs_native'] == pytest.approx(-5 / 6)
    assert summary['any', 'RX', 'all']['delta_vs_native'] == -3.

    paired = {(row['scope'], row['policy'], row['reference_scope'], row['reference'], row['bucket']): row
              for row in switch.paired_rows(np.stack((sums, sums)), counts)}
    row = paired['anchor', 'RX', 'anchor', 'native', 'common']
    assert (row['n'], row['n_models'], row['n_models_negative'], row['valid_draws']) == (6, 2, 2, 128)
    assert row['point'] == pytest.approx(-5 / 6)
    assert paired['any', 'RX', 'anchor', 'RX', 'all']['point'] == pytest.approx(-34 / 12)
    assert paired['any', 'oracle', 'any', 'native', 'all']['point'] == pytest.approx(-37 / 12)
    assert paired['any', 'RX', 'any', 'native', 'tail_seen']['valid_draws'] == 0


def test_ridge_fit_and_selection_never_read_test_outcomes(monkeypatch):
    monkeypatch.setattr(switch.route, 'BATCH', 1)
    x = torch.tensor([[-2., 5.], [-1., 5.], [1., 5.], [2., 5.], [3., 999.], [-3., 999.]], dtype=torch.float64)
    seen = []

    def read(part):
        seen.extend(range(part.start, part.stop))
        return x[part].clone()

    ce = np.full((6, 1, 6), 10., dtype=np.float64)
    ce[..., 1] -= x[:, 0].numpy()[:, None]
    ce[..., 2:] += 1
    fitted, nll, chosen, _ = switch.calibrate(read, 2, ce[:2], ce[2:4], slice(0, 2), slice(2, 4), 'cpu')
    assert set(seen) == {0, 1, 2, 3}
    assert fitted['constant'].tolist() == [False, True]
    assert fitted['intercept'][0] == -1.5
    assert chosen['ridge', 'any'] == nll['ridge', 'any'].argmin() == 0
    seen.clear()
    first = switch.infer(read, fitted, chosen, slice(4, 6), 1, 'R')
    assert seen == [4, 5]
    assert first['any', 'R'].tolist() == [[1], [0]]
    ce[4:] = 90 - ce[4:]
    second = switch.infer(read, fitted, chosen, slice(4, 6), 1, 'R')
    np.testing.assert_array_equal(first['any', 'R'], second['any', 'R'])
