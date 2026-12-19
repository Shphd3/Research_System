import numpy as np
import pytest

import e19_joint as joint


def test_measurements_use_all_bucket_wall_time_for_levels_and_milestones(tmp_path):
    steps = [0, 8, 16]
    buckets = joint.report.nr.BUCKETS
    counts = np.array([4, 1, 3, 1, 2, 1, 1])
    means = np.array([1., .875, .875])
    sums = means[:, None, None] * counts[None, None, :]
    np.savez(tmp_path / 'document_sums.npz', steps=steps, buckets=buckets, counts=counts[None, :],
             sums=sums, line=[0], index=[0])
    rows = [dict(step=step, bucket=bucket, n=int(n), nll_sum=float(mean * n), nll=float(mean),
                 answers=32 * step, update_wall_seconds=step / 2, wall_seconds=1. + step + j * 1e-6)
            for step, mean in zip(steps, means, strict=True)
            for j, (bucket, n) in enumerate(zip(buckets, counts, strict=True))]
    path = tmp_path / 'curves.csv'
    joint.report.nr.write_csv(path, rows)
    arm = dict(tag='fixture', root=tmp_path, cfg=dict(eval_steps=steps, mix=16))
    _, _, levels, costs = joint.read_measurements(arm)
    for row in levels:
        assert row['wall_seconds'] == costs[row['step']]['wall_seconds'] == 1. + row['step']
    limits, _ = joint.milestones(arm, levels, costs, [.125], 'fixture', None)
    assert all(row['confirm_step'] == 16 and row['wall_seconds'] == 17. for row in limits)

    for invalid in (dict(wall_seconds=.999999), dict(wall_seconds=float('inf')),
                    dict(answers=1), dict(update_wall_seconds=1e-6)):
        altered = [dict(row, **invalid) if row['step'] == 0 and row['bucket'] == 'common' else row
                   for row in rows]
        path.unlink()  # Only the temporary fixture. The CSV writer opens exclusively.
        joint.report.nr.write_csv(path, altered)
        with pytest.raises(AssertionError):
            joint.read_measurements(arm)


def test_confirmation_restarts_after_joint_failure_and_requires_two_mix_points():
    steps = [0, 16, 40, 64, 96, 128, 144]
    nll = {bucket: dict.fromkeys(steps, .5) for bucket in joint.BUCKETS}
    for bucket in joint.BUCKETS:
        nll[bucket][0] = 1.
    nll['common'][64] = .98
    nll['common'][144] = 1.
    thresholds = {**joint.JOINT_FIXED, 'tail_first': .05}
    assert joint.confirmation(steps, 128, nll, thresholds) == 128
    assert joint.confirmation(steps, 128, nll, {'tail_first': .05}) == 40
    nll['all'][96] = .97
    assert joint.confirmation(steps, 128, nll, thresholds) is None
    nll['tail_first'][128] = 1. - .05
    assert joint.confirmation(steps, 128, nll, {'tail_first': .05}) == 40


def test_milestone_costs_use_each_arms_own_confirmation():
    steps = [0, 2, 5, 9, 11]
    base = dict(tag='base', cfg=dict(eval_steps=steps, mix=9))
    treatment = dict(base, tag='treatment')
    levels = [dict(bucket=bucket, step=step, nll=1. if step < 5 else .875)
              for step in steps for bucket in joint.BUCKETS]
    candidate = [dict(row, nll=.875) if row['step'] == 2 else row for row in levels]
    costs = {step: dict(answers=32 * step, update_wall_seconds=2. * step, wall_seconds=3. * step)
             for step in steps}
    _, reference = joint.milestones(base, levels, costs, [.125, .25], 'base', None)
    rows, _ = joint.milestones(treatment, candidate, costs, [.125, .25], 'base', reference)
    hit = rows[0]
    assert hit['criterion'] == 'joint' and hit['confirm_step'] == 5 and hit['answers'] == 160
    assert hit['answers_savings_fraction'] == pytest.approx(1. - 5 / 9)
    assert hit['wall_seconds_savings_fraction'] == hit['update_wall_seconds_savings_fraction']
    assert rows[2]['confirm_step'] is rows[2]['answers'] is rows[2]['answers_savings_fraction'] is None


def test_document_effects_use_only_last_three_mix_points_and_final_review():
    sums = np.array([40., 24., 21., 12., 6., 8., 9.]).reshape(-1, 1, 1)
    actual = joint.document_effects(sums, mix_index=4)
    np.testing.assert_array_equal(actual[0, :, 0], [13., 6., 3., 9.])


def test_pairing_weights_by_targets_and_counts_zero_denominator_draws():
    counts = np.array([[1, 1, 0, 0], [3, 1, 1, 0]])
    baseline = np.repeat((5. * counts)[:, None, :], len(joint.EFFECTS), axis=1)
    actual = baseline.copy()
    actual[:, 0, 0] += [1., -3.]
    actual[:, 0, 2] += [0., -2.]
    draws, seed = 65, 13
    rows = {(r['effect'], r['bucket']): r for r in joint.paired_statistics(actual, baseline, counts,
                                                                         draws=draws, seed=seed)}
    overall = rows['last_three_mix', 'all']
    assert overall['n'] == 4 and overall['run_nll'] == 4.5 and overall['reference_nll'] == 5.
    assert overall['delta_nats'] == -.5
    picked = np.random.default_rng(seed).integers(2, size=(draws, 2))
    samples = np.array([1., -3.])[picked].sum(axis=1) / counts[picked, 0].sum(axis=1)
    np.testing.assert_allclose([overall['lower_95'], overall['upper_95']], np.percentile(samples, (2.5, 97.5)))
    sparse = rows['last_three_mix', 'tail_first']
    assert sparse['zero_denominator_draws'] == int((picked == 0).all(axis=1).sum()) > 0
    assert sparse['valid_draws'] + sparse['zero_denominator_draws'] == draws
    assert sparse['delta_nats'] == sparse['lower_95'] == sparse['upper_95'] == -2.
    empty = rows['last_three_mix', 'tail_seen']
    assert empty['zero_denominator_draws'] == draws and empty['valid_draws'] == 0
    assert empty['delta_nats'] is empty['lower_95'] is empty['upper_95'] is None
