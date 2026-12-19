from types import SimpleNamespace

import numpy as np
import pytest
import torch

import e56_transfer as transfer


def test_w2_copy_matches_rank_one_hidden_and_nonlinear_loss():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        base = SimpleNamespace(final_norm=torch.nn.LayerNorm(3), lm_head=torch.nn.Linear(3, 7))
        w2 = torch.randn(4, 3)
        h_a, h_b = torch.randn(2, 3)
        f_a, f_b = torch.randn(2, 4)
    p_a, p_b = torch.tensor(.73), torch.tensor(.62)
    y_a, y_b = torch.tensor([1]), torch.tensor([4])
    original = w2.clone()
    _, g, _ = transfer.site_gradients(base, h_a.unsqueeze(0), y_a)
    unit_f, unit_g = f_a / f_a.norm(), g[0] / g.norm()
    moved = transfer.moved_hidden(h_b, f_b, p_b, unit_f, unit_g)
    expected = h_b + p_b * (f_b @ (-.01 * torch.outer(unit_f, unit_g)))
    torch.testing.assert_close(moved, expected)
    before = transfer.losses(base, h_b.unsqueeze(0), y_b)
    after = transfer.losses(base, moved.unsqueeze(0), y_b)
    assert abs(float((before - after).detach())) > 1e-6
    check = transfer.check_explicit_update(base, w2, (h_a, f_a, p_a), (h_b, f_b, p_b), y_a, y_b, after)
    assert check['explicit_after'] == pytest.approx(check['analytic_after'], abs=1e-6)
    assert check['frobenius'] == pytest.approx(.01)
    torch.testing.assert_close(w2, original, rtol=0, atol=0)


def test_source_documents_are_distinct_same_group_and_different_ids():
    a = np.array([[doc, pos, 1, 3, 1, 12, 22] for doc in range(8) for pos in (10, 20)])
    b = np.array([100, 11, 1, 3, 1, 13, 23])
    false_matches = np.repeat(a[:1], 5, axis=0)
    false_matches[:, 0] += np.arange(8, 13)
    for i, (key, value) in enumerate(((transfer.EXPERT, 0), (transfer.GROUP, 4), (transfer.TAIL, 0),
                                      (transfer.INPUT, 13), (transfer.TARGET, 23))):
        false_matches[i, key] = value
    rows = np.concatenate((a, false_matches))
    picked, n = transfer.source_candidates(rows, b, np.random.default_rng(56021))
    repeat, _ = transfer.source_candidates(rows, b, np.random.default_rng(56021))
    np.testing.assert_array_equal(picked, repeat)
    assert n == 8 and sorted(rows[picked, transfer.DOC]) == list(range(8))
    assert transfer.source_candidates(rows[rows[:, transfer.DOC] != 7], b, np.random.default_rng(56021)) == (None, 7)


def test_fit_only_standardization_ridge_and_constant_columns():
    features = np.array([[[0., 1.], [1., 1.]], [[2., 1.], [3., 1.]], [[5., 12.], [7., 13.]]])
    fit = np.array([True, True, False])
    gain = np.array([[0., 2.], [4., 6.], [90., 91.]])
    p, receipt = transfer.predict_ridge(features, gain, fit)
    assert receipt['columns'] == [0] and receipt['fit_pairs'] == 4
    np.testing.assert_allclose(p, 3. + (2. * features[..., 0] - 3.) / (1. + transfer.RIDGE))
    gain[~fit] = -1000
    altered = features.copy()
    altered[~fit, :, 1] = -2000
    other, other_receipt = transfer.predict_ridge(altered, gain, fit)
    np.testing.assert_array_equal(p, other)
    assert receipt == other_receipt


def test_held_denominators_use_retained_b_and_random_is_pool_expectation():
    block = np.array([0, 32, 32, 34])
    gain = np.array([[600., 400.], [-1., 3.], [-2., 0.], [4., 1.]])
    scores = {'base': np.broadcast_to([1., 0.], gain.shape), 'plus': np.broadcast_to([0., 1.], gain.shape)}
    _, rows, paired = transfer.held_tables(block, gain, scores)
    random, base, plus = rows
    assert all(row['n_b'] == 3 for row in rows)
    assert random['mean_gain'] == pytest.approx((1 - 1 + 2.5) / 3)
    assert random['positive_fraction'] == pytest.approx(.5)
    assert base['mean_gain'] == pytest.approx(1 / 3) and plus['mean_gain'] == pytest.approx(4 / 3)
    assert paired[0] == dict(block=32, n_b=2, sum_plus_minus_base=6., mean_plus_minus_base=3.)
    assert paired[1] == dict(block=33, n_b=0, sum_plus_minus_base=0., mean_plus_minus_base=None)
    assert paired[2]['sum_plus_minus_base'] == -3.
