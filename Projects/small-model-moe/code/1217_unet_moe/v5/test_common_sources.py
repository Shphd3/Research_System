import numpy as np
import pytest

import common_sources as common


def test_weighted_top_bottom_and_orthogonal_residual():
    amplitude = np.arange(1., 33.)
    seen = np.r_[np.diag(amplitude), -np.diag(amplitude)]
    counts = np.tile(np.arange(1, 33), 2)
    center, singular, axes = common.weighted_axes(seen, counts)
    np.testing.assert_array_equal(center, np.zeros(32))
    expected = 2 * counts[:32] * amplitude**2
    np.testing.assert_allclose(singular**2, expected[::-1])
    np.testing.assert_allclose(np.abs(axes[:, :4]), np.eye(32)[:, -1:-5:-1])
    np.testing.assert_allclose(np.abs(axes[:, -4:]), np.eye(32)[:, 3::-1])
    point = np.arange(32.)
    top = axes[:, :4]
    residual = point - (point @ top) @ top.T
    np.testing.assert_allclose(residual @ top, 0., atol=1e-12)
    np.testing.assert_allclose(residual, np.r_[point[:28], np.zeros(4)])


def test_frequency_is_exposure_weighted_and_low_excludes_zero():
    codes = np.zeros((3, 128))
    codes[0, 40] = 1.
    codes[1:, 41] = 10.
    codes[0, 42] = -5.
    frequency, high, low = common.frequency_units(codes, np.array([12, 2, 3]))
    assert high[:2].tolist() == [40, 41] and len(high) == 16
    assert low.tolist() == [41, 40]
    assert frequency[40] == 12 and frequency[41] == 5 and frequency[42] == 0


def test_unseen_cues_do_not_change_fitted_coordinates_or_units():
    rng = np.random.default_rng(7)
    z = rng.normal(size=(70, 32))
    sae = rng.normal(size=(70, 128))
    counts = np.r_[np.arange(1, 65), np.zeros(6, dtype=int)]
    seen = np.arange(64)
    centerless = z - z[seen].mean(0)
    fixed = centerless, centerless[:, :4], rng.normal(size=(70, 128)), rng.dirichlet(np.ones(4), 70)

    def views(coords, activations, world=173201):
        centered, pca, random_codes, gate = fixed
        return common.causal_views(coords, seen, counts, centered, pca, activations, random_codes, gate, world)

    representations, _, info = views(z, sae)
    modified_z, modified_sae = z.copy(), sae.copy()
    modified_z[64:] = 1e6
    modified_sae[64:] = -1e6
    changed, _, changed_info = views(modified_z, modified_sae)
    assert info == changed_info
    assert len(representations['random4']) == len(representations['sae_random16']) == 8
    for name, reps in representations.items():
        for a, b in zip(reps, changed[name], strict=True):
            np.testing.assert_array_equal(a[seen], b[seen])
    assert not np.array_equal(representations['random4'][0], views(z, sae, 173202)[0]['random4'][0])


def test_ties_are_equal_weighted_per_target_and_ignore_source_order():
    scores = np.array([1., 1. - 5e-13, 1. - 2e-12, 0., 0.])
    targets = np.array([10, 10, 10, 11, 11])
    actual = np.array([2., -4., 50., 3., 5.])
    same = np.array([True, False, False, True, True])
    zero = np.array([False, False, False, True, True])
    result = common.score_selection(scores, actual, same, targets, zero)
    assert result['selected_mean_gain'] == 1.5
    assert result['same_function_probability'] == .75 and result['conflict_fraction'] == .25
    assert result['tie_fraction'] == 1. and result['mean_tie_size'] == 2.
    assert result['selected_zero_fraction'] == .5 and result['nonzero_target_coverage'] == .5
    order = [4, 1, 3, 2, 0]
    assert result == common.score_selection(scores[order], actual[order], same[order], targets[order], zero[order])


def test_causal_scores_ignore_outcome_and_labels_only_restrict_pool():
    vectors = np.array([[1., 0.], [0., 1.], [0., 0.], [1., 0.]])
    sources, targets = np.array([0, 1, 2]), np.array([3, 3, 3])
    scores, zero = common.cosine_scores(vectors, sources, targets)
    np.testing.assert_array_equal(scores, [1., 0., 0.])
    np.testing.assert_array_equal(zero, [False, False, True])
    gains = np.array([-1., 9., 12.])
    same = np.array([False, True, False])
    outcome = common.score_selection(scores, gains, same, targets, zero)
    assert outcome['selected_mean_gain'] == -1. and outcome['selected_mean_gain'] < gains.max()
    # Perturbing the realized outcomes changes the measurement but leaves the chosen source fixed.
    assert common.score_selection(scores, -gains, ~same, targets, zero)['selected_mean_gain'] == 1.
    masks = common.pool_masks(np.array([0, 2, 3]), np.array([2, 2, 2]))
    np.testing.assert_array_equal(masks['rare_rare'], [False, True, True])
    np.testing.assert_array_equal(masks['rare_target'], masks['all'])
    assert common.SUPPORT == {'utility', 'public_utility_proximity', 'gradient'}


def test_random_controls_average_selections_without_combining_scores():
    scores = (np.array([1., 0.]), np.array([0., 1.]))
    actual, same, targets = np.array([-1., 3.]), np.array([True, False]), np.array([4, 4])
    trials = [common.score_selection(s, actual, same, targets, None) for s in scores]
    assert np.mean([t['selected_mean_gain'] for t in trials]) == 1.
    assert np.mean([t['tie_fraction'] for t in trials]) == 0.
    assert common.score_selection(np.mean(scores, axis=0), actual, same, targets, None)['tie_fraction'] == 1.


def test_eligible_pairs_keep_disjoint_tokens_and_equal_nonzero_steps():
    source, target = np.array([0, 13, 26]), np.array([1, 27])
    zero = np.array([False, True, False])
    norms = np.array([.03, 0., .03])
    i, j, counts = common.sr.eligible_pairs(source, target, zero, norms, common.ETA)
    assert list(zip(source[i], target[j])) == [(0, 27), (26, 1)]
    assert counts['zero_sources'] == 1
    with pytest.raises(AssertionError):
        common.sr.eligible_pairs(source, target, zero, np.array([.031, 0., .03]), common.ETA)
