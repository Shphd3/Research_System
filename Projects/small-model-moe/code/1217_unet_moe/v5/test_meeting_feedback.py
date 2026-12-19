from itertools import product

import numpy as np
import pandas as pd
import pytest

import meeting_feedback as feedback


def test_replay_counts_paired_transitions_and_requires_all_three_functions():
    rows = []
    for policy, world, e in product(feedback.REPLAY, (1, 2), (1, 2, 3)):
        base = 18 if e == 2 else 20
        gain = 2 if policy == 'primary' and e == 2 else 0
        loss = int(policy == 'primary' and e == 1)
        correct = base + gain - loss
        risk = .11 if world == 2 and e == 3 else .10
        nll = feedback.ENTROPY + risk
        rows.append(dict(policy=policy, world=world, e=e, panel='old_seen', n=20, correct=correct,
                         accuracy=correct / 20, risk=risk, nll=nll, nll_sum=20 * nll, nondeployable=False,
                         correct_to_wrong=loss, wrong_to_correct=gain))
    frame = pd.DataFrame(rows)
    tables = feedback.replay_endpoints(frame, worlds=(1, 2), panel_n=20)
    summary = tables['summary'].set_index('policy')
    assert summary.loc['primary', ['passes', 'corrected', 'damaged', 'n']].tolist() == [1, 4, 2, 120]
    assert summary.loc['native_channels', 'passes'] == 0
    frame.loc[frame['policy'].eq('primary') & frame['e'].eq(2), 'wrong_to_correct'] = 1
    with pytest.raises(AssertionError):
        feedback.replay_endpoints(frame, worlds=(1, 2), panel_n=20)


def online_fixture():
    n = 4
    baseline = pd.DataFrame({field: ['same'] * n for field in feedback.START}, index=pd.Index(range(n), name='world'))
    baseline = baseline.assign(added_mix_mac=0, mix_forward_mac=100, restricted_k=[12, 96, 288, 384], strict=True)
    for field in feedback.DELTA_FIELDS[2:]:
        baseline[field] = .1
    changed = baseline.assign(restricted_k=baseline['restricted_k'] + 12, added_mix_mac=[1, 2, 3, 4])
    return baseline, changed


def test_bootstrap_pairs_by_world_and_has_exact_zero_for_equal_runs():
    baseline, changed = online_fixture()
    tables = feedback.online_estimates({'none': baseline, 'rescue': changed, 'cycle': baseline.copy()})
    estimates = tables['summary'].set_index('mode')
    assert estimates.loc['rescue', 'extra_mix_pct'] == 2.5
    assert estimates.loc['rescue', 'bootstrap_draws'] == 10_000
    np.testing.assert_allclose(estimates.loc['rescue', ['lower', 'upper']].astype(float),
                               estimates.loc['none', ['lower', 'upper']].astype(float) + 12)
    paired = tables['paired'].set_index(['mode', 'metric'])
    assert paired.loc[('rescue', 'restricted_k'), ['point', 'lower', 'upper']].tolist() == [12] * 3
    assert paired.loc['cycle', ['point', 'lower', 'upper']].eq(0).all().all()


@pytest.mark.parametrize('field', ['stream_sha256', 'fork_sha256', 'e0_warm_risk'])
def test_pairing_rejects_a_misaligned_start(field):
    baseline, changed = online_fixture()
    changed.loc[1, field] = 'different'
    with pytest.raises(AssertionError):
        feedback.online_estimates({'none': baseline, 'rescue': changed})
    with pytest.raises(AssertionError, match='Worlds'):
        feedback.online_estimates({'none': baseline, 'rescue': baseline.iloc[::-1]})


def test_figure_columns_keep_labels_clear_at_scale_limits():
    online = pd.DataFrame(dict(method=list(feedback.ONLINE.values()), worlds=40,
                               strict_passes=[0, 40, 20, 38, 4], extra_mix_pct=[0., .01, 2., 5., 99.99],
                               mean_restricted_k=[0, 384, 192, 200, 96], lower=[0, 374, 180, 180, 90],
                               upper=[12, 384, 203, 220, 100]))
    example = pd.DataFrame(dict(expert=[2, 3, 2, 3], credit=['With old gate'] * 2 + ['Answer only'] * 2,
                                credit_sum=[0., 32., 32., 0.], correct=[16, 0, 16, 0], evaluation_n=16,
                                world=173905, pair=82, prior=[0., 1., 0., 1.]))
    replay = online.rename(columns={'strict_passes': 'passes'}).assign(
        method=list(feedback.REPLAY.values()), corrected=46080, damaged=46080)
    for fig, marker_axis in ((feedback.plot_online(online), 1), (feedback.plot_replay(example, replay), 2)):
        try:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            axis = fig.axes[marker_axis]
            labels = [text for ax in fig.axes[marker_axis:] for text in ax.texts]
            boxes = [text.get_window_extent(renderer) for text in labels]
            max_dot_x = axis.transData.transform((40, 0))[0]
            assert all(box.x0 > max_dot_x and box.x1 < fig.bbox.x1 for box in boxes)
            assert all(not a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1:])
        finally:
            feedback.mf.plt.close(fig)
