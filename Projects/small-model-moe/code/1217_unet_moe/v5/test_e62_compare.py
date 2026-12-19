import numpy as np
import pytest

import e62_compare as compare


def test_start_requires_matching_positions_even_if_totals_match():
    loss = np.array([[1., 3.], [2., 4.]], dtype=np.float32)
    compare.check_start(loss, loss.copy(), 'same')
    with pytest.raises(AssertionError, match='max absolute position NLL error.*2.0'):
        compare.check_start(loss, loss[:, ::-1], 'different')


def test_paired_bootstrap_uses_target_count_and_one_shared_draw():
    counts = np.zeros((2, len(compare.BUCKETS)), dtype=np.int64)
    counts[:, 0] = [1, 3]
    counts[:, 1] = [1, 0]
    reference = np.zeros((1, *counts.shape))
    reference[0, :, 0] = [20., 3.]
    actual = reference.copy()
    actual[0, :, 0] += [1., 9.]
    actual[0, 0, 1] = 4.
    weights = np.array([[2., 0.], [1., 1.], [0., 2.]])
    by_bucket = {record['bucket']: record for _, record in
                 compare.paired_statistics(actual, reference, counts, weights)}
    all_targets = by_bucket['all']
    assert (all_targets['n'], all_targets['run_nll'], all_targets['reference_nll']) == (4, 8.25, 5.75)
    assert all_targets['delta_nats'] == 2.5
    np.testing.assert_allclose([all_targets['delta_nats_lower_95'], all_targets['delta_nats_upper_95']],
                               np.percentile([1., 2.5, 3.], [2.5, 97.5]))
    assert by_bucket['common']['zero_denominator_draws'] == 1
    empty = by_bucket['tail']
    assert empty['n'] == empty['valid_draws'] == 0 and empty['zero_denominator_draws'] == 3
    assert empty['delta_nats'] is empty['delta_nats_lower_95'] is empty['run_nll'] is None
    draws = compare.bootstrap_weights(2, 32)
    np.testing.assert_array_equal(draws, compare.bootstrap_weights(2, 32))
    assert (draws.sum(axis=1) == 2).all()


@pytest.mark.parametrize('middle,hits', [([1., 2., 1., 1.], (12, 16)),
                                          ([1., 2., 2., 1.], (16, None)),
                                          ([1., 1., 1., 2.], (None, None)),
                                          ([1., 1., 1., 1.], (4, 8))])
def test_sustained_match_requires_middle_through_final(middle, hits):
    losses = np.ones((4, len(compare.QUALITY)))
    losses[:, compare.QUALITY.index('middle')] = middle
    assert compare.sustained_matches([4, 8, 12, 16], losses, np.ones(len(compare.QUALITY))) == hits


def test_quality_rows_use_absolute_steps_and_measured_costs():
    steps = [1908, 1912, 1916, 1920]
    counts = np.ones((2, len(compare.BUCKETS)), dtype=np.int64)
    base = dict(tag='standard', steps=steps, counts=counts, sums=np.ones((4, *counts.shape)),
                costs=dict(zip(steps, [(500, 0.), (540, 10.), (580, 20.), (620, 30.)], strict=True)))
    arm = dict(base, tag='conditional', sums=base['sums'].copy(),
               costs=dict(zip(steps, [(500, 0.), (540, 7.), (580, 14.), (620, 21.)], strict=True)))
    arm['sums'][1, :, compare.BUCKETS.index('middle')] += .01
    row = list(compare.quality_rows(base, arm))[0]
    assert row['reference_step'] == 1912 and row['first_step'] == 1916 and row['confirm_step'] == 1920
    assert row['first_targets'] == 80 and row['first_targets_savings_fraction'] == -1.
    assert row['first_seconds_savings_fraction'] == pytest.approx(-.4)


def test_update_audit_uses_absolute_step_and_historical_hashes():
    samples = [[10], [11]]
    digest = compare.json_digest(samples)
    history = [[None, 4, 6, .1, 3., None], ['mask', 4, 10, .1, 3., digest],
               ['last_mask', 2, 12, .2, 3., digest]]
    row = dict(optimizer_step=2, tokens_seen=10, global_sample_mask_sha256='mask', global_sample_ids=samples,
               global_sample_id_sha256=digest, effective_tokens_per_update=4, global_eligible_tokens=4,
               learning_rate=.1, learning_rate_next=.2, original_a0=3., step_seconds=2., lm_loss=3.,
               total_loss=3., auxiliary_loss='NOT_APPLICABLE')
    assert compare.update_coordinates([row], history, 1, 6, 2, 4, 3) == {1: (6, 0.), 2: (10, 2.)}
    for bad in (dict(row, optimizer_step=1), dict(row, tokens_seen=11),
                dict(row, global_sample_ids=samples[::-1]), dict(row, learning_rate_next=.1)):
        with pytest.raises(AssertionError):
            compare.update_coordinates([bad], history, 1, 6, 2, 4, 3)
    compare.check_schedule(1908, 1920, [1908, 1909, 1915, 1920])
    with pytest.raises(AssertionError):
        compare.check_schedule(1908, 1920, [0, 4, 8, 12])
