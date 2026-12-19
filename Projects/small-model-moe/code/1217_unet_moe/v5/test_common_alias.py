import numpy as np
import pytest

import common_alias as alias


def test_alias_overlap_is_exhaustive_and_recovers_xor_identity():
    pairs = np.array([(a, b) for a in range(4) for b in range(4) if a != b])
    left = np.repeat(pairs, len(pairs), axis=0)
    right = np.tile(pairs, (len(pairs), 1))
    overlap, _ = alias.alias_masks(left, right)
    np.testing.assert_array_equal(sum(overlap.values()), np.ones(len(left)))
    np.testing.assert_array_equal([flag.sum() for flag in overlap.values()], [12, 12, 24, 96])
    same = (left[:, 0] ^ left[:, 1]) == (right[:, 0] ^ right[:, 1])
    np.testing.assert_array_equal(same, ~overlap['one_common'])
    assert alias.count_fields(np.arange(len(left))[same], same[same])['single_class']
    assert alias.count_fields(np.arange(len(left))[~same], same[~same])['single_class']


def test_same_side_exclusion_keeps_reverse_and_cross_side_matches():
    left = np.tile([0, 1], (6, 1))
    right = np.array([[0, 1], [1, 0], [2, 3], [0, 2], [2, 1], [1, 2]])
    _, masks = alias.alias_masks(left, right)
    np.testing.assert_array_equal(masks['drop_same_order'], [0, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(masks['drop_same_and_reverse'], [0, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(masks['drop_same_side'], [0, 1, 1, 0, 0, 1])


def test_balanced_null_is_ordered_and_has_the_exact_pair_probabilities():
    labels = alias.null_labels(173201)
    np.testing.assert_array_equal(labels, alias.null_labels(173201))
    np.testing.assert_array_equal(np.bincount(labels.ravel()), [4, 4, 4, 4])
    np.testing.assert_array_equal(labels.diagonal(), np.zeros(4))
    rare = labels[~np.eye(4, dtype=bool)]
    same = rare[:, None] == rare
    different_pair = ~np.eye(len(rare), dtype=bool)
    assert same[different_pair].mean() == pytest.approx(3 / 11)
    np.testing.assert_allclose(alias.null_probability(~different_pair)[different_pair], 3 / 11)
    np.testing.assert_array_equal(alias.null_probability(~different_pair).diagonal(), np.ones(12))


def test_tied_winners_keep_one_vote_per_target_and_measure_original_gain():
    target = np.array([5, 5, 5, 7])
    scores = np.array([1., 1. - 5e-13, 1. - 2e-12, 0.])
    overlap = {name: np.arange(4) == i for i, name in enumerate(alias.OVERLAP)}
    same = ~overlap['one_common']
    remapped_same = np.array([True, False, True, False])
    gain = np.array([-2., 4., 100., 3.])
    row = alias.selection(scores, target, same, overlap, remapped_same, gain)
    assert row['same_function_probability'] == .5
    assert row['null_sample_accuracy'] == .25
    assert row['null_expected_accuracy'] == pytest.approx(.25 + .75 * (3 / 11))
    assert row['selected_mean_gain'] == 2.
    assert row['tie_fraction'] == .5
    assert [row[f'chosen_{name}'] for name in alias.OVERLAP] == [.25, .25, 0., .5]
    counts = alias.count_fields(target, same)
    assert (counts['n_positive'], counts['n_candidates'], counts['n_single_class_targets']) == (3, 4, 2)
    assert counts['chance'] == .5 and counts['pair_chance'] == .75 and not counts['single_class']
