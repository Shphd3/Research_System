import numpy as np
import pandas as pd
import pytest

import meeting_confirm as meeting


def learning_fixture():
    qr = meeting.qr
    steps = sorted({qr.WARM, qr.JOINT, qr.END, *qr.REVIEW_GRID, *(qr.WARM + k for k in qr.MIX_GRID)})
    rows = pd.MultiIndex.from_product((meeting.m.LEARNING_METHODS, meeting.WORLDS, steps, range(4)),
                                      names=['policy', 'world', 'step', 'e']).to_frame(index=False)
    rare = rows['e'].ne(0)
    start = rows['step'].eq(qr.WARM)
    passes = rows['world'].ne(meeting.WORLDS[-1]) & ~start
    rows['accuracy'] = np.where(rare & ~passes, .75, .99)
    rows['risk'] = np.where(rare & ~passes, .2, .04)
    return rows.assign(n=384, tokens=rows['step'] * qr.BATCH, panel='old_seen', source='synthetic')


def test_learning_recounts_all_worlds_and_labels_denominator():
    frame = learning_fixture()
    tables = meeting.learning_tables(frame)
    assert tables['points']['worlds'].eq(160).all()
    assert tables['outcomes']['hit'].sum() == 159 * len(meeting.m.LEARNING_METHODS)
    last = tables['confirmed']['updates'].eq(meeting.qr.MIX_GRID[-1])
    assert tables['confirmed'].loc[last, 'confirmed_pct'].eq(100 * 159 / 160).all()
    end = tables['points']['step'].eq(meeting.qr.END)
    np.testing.assert_allclose(tables['points'].loc[end, 'rare_risk'], (159 * .04 + .2) / 160)
    fig = meeting.plot_learning(tables)
    assert sum('160 paired synthetic worlds' in artist.get_text() for artist in fig.texts) == 1
    meeting.mf.plt.close(fig)
    with pytest.raises(AssertionError, match='learning worlds'):
        meeting.learning_tables(frame.loc[frame['world'].ne(meeting.WORLDS[-1])])


def cost_fixture():
    mix = meeting.qr.JOINT - meeting.qr.WARM
    rows = []
    for run, arm, policy in meeting.METHODS:
        for i, world in enumerate(meeting.WORLDS):
            recent = (run, arm, policy) == meeting.RECENT
            hit = i >= (1 if recent else 2)
            k = 240 if recent else 312
            rows.append(dict(run=run, arm=arm, policy=policy, world=world, stream=f's{i}', warm_sha256=f'w{i}',
                             data_sha256=f'd{i}', fork_sha256=f'f{i}', prior_sha256=f'p{i}', feedback='synthetic',
                             hit=hit, strict=hit, warm_ok=True, confirm_k=k if hit else None,
                             restricted_k=k if hit else mix, total_supervision_events_at_k=20_000 + i - 500 * recent,
                             train_matmul_mac_at_k=500_000_000 + i, seconds_at_k=2. + i / 100,
                             infer_mac_per_example=42, trainable_params=8, aux_targets=64,
                             total_supervision_events_full=30_000, forward_mac_full=600_000_000,
                             train_matmul_mac_full=1_800_000_000, seconds_full=10., probes_full=20,
                             feedback_credits_full=4))
    return pd.DataFrame(rows).sample(frac=1, random_state=9)


def test_frontier_paired_counts_and_means():
    frame = cost_fixture()
    tables = meeting.frontier_tables(frame, draws=301)
    assert len(tables['worlds']) == len(meeting.METHODS) * 160
    means = tables['means'].set_index('method')
    assert means.loc['Recent errors', 'strict_n'] == 159 and means.loc['Shared QK', 'strict_n'] == 158
    assert means.loc['Recent errors', 'infer_mac_per_example_mean'] == 42
    assert means.loc['Recent errors', 'train_matmul_mac_full_mean'] == 1_800_000_000
    pair = tables['paired'].set_index(['method', 'metric']).loc['Shared QK']
    supervision = pair.loc['total_supervision_events_at_k']
    np.testing.assert_array_equal(supervision[['point', 'lower', 'upper']].astype(float), [-500.] * 3)
    assert pair.loc['restricted_k', 'point'] < 0
    strict = pair.loc['strict']
    assert (strict.point, strict.recent_only, strict.other_only, strict.mcnemar_p) == (1, 1, 0, 1.)
    assert meeting.mcnemar(7, 1) == 18 / 256 and meeting.mcnemar(0, 0) == 1
    fig = meeting.plot_frontier(tables['means'])
    assert len(fig.axes) == 4
    meeting.mf.plt.close(fig)


def test_frontier_rejects_incomplete_worlds_and_wrong_alignment():
    frame = cost_fixture()
    with pytest.raises(AssertionError, match='Incomplete Q58 cost worlds'):
        meeting.matched_worlds(frame.iloc[1:])
    wrong = frame.copy()
    wrong.loc[wrong.index[0], 'stream'] = 'wrong'
    with pytest.raises(AssertionError, match='stream'):
        meeting.matched_worlds(wrong)


def test_shared_resampling_matches_direct_draws():
    values = np.arange(30, dtype=float).reshape(10, 3)
    index = np.random.default_rng(meeting.SEED).integers(len(values), size=(301, len(values)))
    np.testing.assert_allclose(meeting.resampled_means(values, 301), values[index].mean(axis=1))


def test_direction_keeps_seven_buckets_and_exact_support():
    counts = dict(all=131072, common=100000, tail=31072, tail_first=11072,
                  tail_seen=20000, tail_linked=16000, tail_separate=4000)
    frame = pd.DataFrame([dict(scope='anchor', reference='native', policy=p, bucket=b, n=n,
                               point=-.002, lower=-.003, upper=.001, n_models_negative=3)
                          for p in meeting.DIRECTION for b, n in counts.items()])
    estimates = meeting.direction_estimates(frame)
    assert len(estimates) == 42 and estimates['diagnostic'].sum() == 21 and estimates['plotted'].sum() == 18
    assert estimates['point_millinats'].eq(-2).all()
    fig = meeting.plot_direction(estimates)
    assert len(fig.axes) == 3
    meeting.mf.plt.close(fig)
    with pytest.raises(AssertionError, match='Incomplete F07'):
        meeting.direction_estimates(frame.iloc[1:])
    frame.loc[0, 'n'] -= 1
    with pytest.raises(AssertionError):
        meeting.direction_estimates(frame)
