import numpy as np
import pytest

import e62_recurrence as recur


def test_adjacent_successor_stale_wrong_hit_and_segment_reset():
    x = np.array([[7, 7, 3, 7, 4, 7, 3, 7], [7, 3, 7, 3, 7, 4, 4, 4]])
    y = np.c_[x[:, 1:], [7, 4]]
    status, same_left = recur.classify(x, y)
    assert status[0].tolist() == [0, 3, 0, 3, 0, 2, 1, 2]
    assert status[1].tolist() == [0, 0, 1, 1, 3, 0, 1, 1]
    assert not same_left[0, 1] and not same_left[1, 2]
    assert same_left[1, 3] and same_left[1, 4]
    for stop in range(1, x.shape[1] + 1):
        cut = recur.classify(x[:, :stop], y[:, :stop])
        np.testing.assert_array_equal(cut[0], status[:, :stop])
        np.testing.assert_array_equal(cut[1], same_left[:, :stop])
    assert recur.classify(np.array([[8, 8]]), np.array([[8, 8]]))[0].tolist() == [[0, 1]]
    with pytest.raises(AssertionError):
        recur.classify(x, y[:, :-1])


def test_most_recent_left_neighbor_and_unseen_future_candidate():
    words = np.array([[9, 2, 5, 9, 2, 6, 9, 2, 5, 2, 8, 7, 2, 8]])
    status, same_left = recur.classify(words[:, :-1], words[:, 1:])
    assert status[0, 4] == 3 and same_left[0, 4]
    assert status[0, 7] == 2 and same_left[0, 7]
    assert status[0, 9] == 3 and not same_left[0, 9]
    assert status[0, 12] == 1 and not same_left[0, 12]


def test_partitions_and_bootstrap_with_empty_groups():
    status = np.array([[0, 1, 2], [0, 3, 3]], dtype=np.uint8)
    same_left = np.array([[0, 1, 0], [0, 1, 0]], dtype=bool)
    whole = np.ones_like(status, dtype=bool)
    buckets = dict(all=whole, common=whole, middle=whole, tail_seen=whole, tail_first=status == 0)
    groups = recur.group_masks(buckets, status, same_left)
    columns = tuple(groups)
    counts = np.stack([mask.sum(axis=1) for mask in groups.values()], axis=1)
    delta = recur.sequence_sums(np.array([[0., 3., 1.], [0., 2., 0.]]), groups)
    recur.check_partition(counts, columns)
    recur.check_partition(delta, columns)
    weights = np.array([[2., 0.], [1., 1.], [0., 2.]])
    rows = list(recur.paired_statistics(delta, counts, columns, weights))
    lookup = {(row['bucket'], row['layer'], row['group']): row for row in rows}
    total = lookup['all', 'total', 'all']
    assert total['delta_nats'] == 1.
    hit = lookup['all', 'suggestion', 'hit']
    assert (hit['n'], hit['bucket_n'], hit['delta_nats'], hit['contribution_nats']) == (1, 6, 3., .5)
    assert hit['mean_lower_95'] == hit['mean_upper_95'] == 3.
    assert hit['mean_zero_denominator_draws'] == 1 and hit['contribution_zero_denominator_draws'] == 0
    np.testing.assert_allclose([hit['contribution_lower_95'], hit['contribution_upper_95']],
                               np.percentile([1., .5, 0.], [2.5, 97.5]))
    empty = lookup['all', 'left', 'hit_diff_or_missing_left']
    assert empty['n'] == 0 and empty['delta_nats'] is empty['mean_lower_95'] is None
    assert empty['mean_zero_denominator_draws'] == 3 and empty['contribution_nats'] == 0.
    archived = {('f', 'h', bucket): dict(n=row['n'], draws=3, zero_denominator_draws=0,
                delta_nats=row['delta_nats'], delta_nats_lower_95=row['mean_lower_95'],
                delta_nats_upper_95=row['mean_upper_95'])
                for bucket in recur.BUCKETS for row in [lookup[bucket, 'total', 'all']]}
    recur.check_panel_pair(rows, archived, 'f', 'h')
    archived['f', 'h', 'all']['delta_nats_upper_95'] += .01
    with pytest.raises(AssertionError):
        recur.check_panel_pair(rows, archived, 'f', 'h')
    with pytest.raises(AssertionError):
        recur.group_masks(dict(buckets, tail_first=whole), status, same_left)
    with pytest.raises(AssertionError):
        recur.sequence_sums(np.ones((1, 3)), groups)
