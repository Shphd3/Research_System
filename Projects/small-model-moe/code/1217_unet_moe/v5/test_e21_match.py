import numpy as np
import pytest

import e21_match as match


STEPS = [0, 128, 256, 384, 512, 768, 1024, 1088]


def points(tag, means):
    return {(step, bucket): dict(run=tag, n=10 + i, nll=value, answers=4 * step,
                                 update_wall_seconds=step / 8)
            for step, row in zip(STEPS, means, strict=True)
            for i, (bucket, value) in enumerate(zip(match.BUCKETS, row, strict=True))}


def test_absolute_match_restarts_and_requires_confirmation_before_deadline():
    baseline = points('base', [[2.] * 4] + [[1.] * 4] * 7)
    candidate = points('run', [[2.] * 4, [.9] * 4, [.9, 1.01, .9, .9], [.9, 1.004, .9, .9],
                               [.8, 1., .9, .95], [.7, 1., .8, .9], [.7, 1., .8, .9], [3.] * 4])
    steps = match.check_pair(candidate, baseline)
    identity = match.pair_identity('lm', 6, 4, candidate, baseline)
    rows = {(row['at_step'], row['tol']): row for row in match.match_rows(identity, candidate, baseline, steps)}
    strict = rows[512, 0.]
    assert strict['early_step'] == 512 and strict['confirm_step'] is None
    assert strict['confirm_answers'] is strict['confirm_common_delta_nats'] is None
    loose = rows[512, .005]
    assert (loose['early_step'], loose['confirm_step']) == (384, 512)
    assert loose['early_answers_savings_fraction'] == loose['early_update_wall_seconds_savings_fraction'] == .25
    assert loose['early_common_delta_nats'] == pytest.approx(.004)
    assert loose['early_tail_first_delta_nats'] == pytest.approx(-.1)
    assert rows[768, 0.]['confirm_step'] == 768
    candidate[1024, 'tail_seen']['nll'] = 1.006
    assert all(row['early_step'] is None and row['confirm_step'] is None
               for row in match.match_rows(identity, candidate, baseline, steps))


def test_floor_gaps_compare_each_arms_own_confirmation_and_keep_misses_blank():
    baseline = points('base', [[2.] * 4, [1.99] * 4] + [[1.8] * 4] * 6)
    candidate = points('run', [[2.] * 4] + [[1.75, 1.85, 1.7, 1.8]] * 7)
    identity = match.pair_identity('lm', 6, 4, candidate, baseline)
    confirmed = {('lm', 6, 'run'): 256, ('lm', 4, 'base'): 384}
    row = match.gap_row(identity, candidate, baseline, STEPS, confirmed)
    assert row['run_confirm_step'] == 256 and row['reference_confirm_step'] == 384
    assert row['common_delta_nats'] == pytest.approx(.05)
    assert row['tail_first_delta_nats'] == pytest.approx(-.1)
    for step in STEPS:
        candidate[step, 'common']['nll'] = 2.
    confirmed['lm', 6, 'run'] = None
    miss = match.gap_row(identity, candidate, baseline, STEPS, confirmed)
    assert miss['run_confirm_step'] is miss['common_delta_nats'] is None
    assert miss['reference_confirm_step'] == 384


def test_pair_audit_rejects_changed_support_answers_and_start():
    baseline = points('base', [[2.] * 4] * len(STEPS))
    for change in (dict(n=999), dict(answers=999), dict(nll=99.)):
        candidate = {key: dict(row, run='run') for key, row in baseline.items()}
        candidate[0, 'common'].update(change)
        with pytest.raises(AssertionError):
            match.check_pair(candidate, baseline)
    candidate = baseline.copy()
    del candidate[128, 'all']
    with pytest.raises(AssertionError, match='different evaluation'):
        match.check_pair(candidate, baseline)


def test_choice_bootstrap_averages_starts_then_pairs_documents_with_target_weights():
    counts = np.array([1, 3, 0])
    baseline = np.broadcast_to(counts[None, None, :, None] * np.array([1., 2., 4., 7.]), (2, 2, 3, 4)).copy()
    actual = baseline.copy()
    actual[:, 0, :2, 2] += [[0., -2.], [2., -4.]]
    actual[:, 1, :2, 2] += [[0., -4.], [0., -4.]]
    actual[..., 3] = actual[..., :3].sum(-1)
    rows = {(row['effect'], row['metric']): row for row in match.choice_statistics(actual, baseline, counts)}
    mix = rows['mix', 'choice_nll']
    assert mix['n'] == 4 and mix['n_documents'] == 3 and mix['reference_nll'] == 4.
    assert mix['run_nll'] == 3.5 and mix['delta_nats'] == -.5
    assert rows['final', 'choice_nll']['delta_nats'] == -1.
    assert rows['final_minus_mix', 'choice_nll']['delta_nats'] == -.5
    assert rows['mix', 'nll']['delta_nats'] == -.5 and rows['mix', 'group_nll']['delta_nats'] == 0.
    sampled = np.random.default_rng(match.joint.SEED).integers(3, size=(match.joint.DRAWS, 3))
    denominators = counts[sampled].sum(axis=1)
    valid = denominators > 0
    values = np.array([1., -3., 0.])[sampled[valid]].sum(axis=1) / denominators[valid]
    assert mix['zero_denominator_draws'] == int((~valid).sum())
    np.testing.assert_allclose([mix['lower_95'], mix['upper_95']], np.percentile(values, (2.5, 97.5)))
