import numpy as np
import pandas as pd
import pytest

import meeting_history as h


def worlds_fixture():
    worlds = (101, 102, 103, 104)
    passing = {'unedited': {101, 102}, 'success_displaced': {101}, 'all_equal': {101, 103, 104},
               'success_equal': {101, 103, 104}, 'success_euclidean': {101, 102, 104}}
    rows = []
    for world in worlds:
        for policy in h.METHODS:
            for read in h.READS:
                passed = world in passing[policy]
                endpoint = 'counts' if policy == 'success_equal' else h.METHODS[policy][0].lower()
                metrics = dict.fromkeys(h.METRICS, 0.)
                metrics.update(strict=passed, hit=passed, restricted_k=240 if passed else 384)
                rows.append(dict(world=world, policy=policy, inference=read, **metrics,
                                 **{name: f'{name}/{world}' for name in h.START},
                                 **{name: f'{name}/{world}/{endpoint}' for name in h.ENDPOINTS}))
    return worlds, pd.DataFrame(rows).sample(frac=1, random_state=7)


def check_bounds(fig):
    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer())
    width, height = fig.get_size_inches()
    assert 0 <= bounds.x0 < bounds.x1 <= width
    assert 0 <= bounds.y0 < bounds.y1 <= height


def test_pairing_summary_p_and_history_bounds():
    worlds, frame = worlds_fixture()
    paired = h.paired_worlds(frame, worlds)
    original = frame.loc[frame['policy'].eq('unedited')].drop(columns='policy')
    h.verify_unedited(paired, original)
    tables = h.history_tables(paired, worlds, draws=200)
    hard = tables['summary'].set_index(['inference', 'policy']).loc['hard']
    assert hard.index.tolist() == list(h.METHODS)
    assert tuple(hard.loc['success_equal', ['strict_passes', 'gained_vs_original', 'lost_vs_original']]) == (3, 2, 1)
    comparison = tables['paired'].set_index(['inference', 'reference', 'metric'])
    counts = comparison.loc['hard', 'all_equal', 'strict']
    assert (counts.point, counts.lower, counts.upper, counts.mcnemar_p) == (0., 0., 0., 1.)
    native = comparison.loc['hard', 'unedited', 'strict']
    assert (native.point, native.success_only, native.other_only, native.mcnemar_p) == (1., 2, 1, 1.)
    assert tables['checkpoint_matches']['equal_both'].eq(len(worlds)).all()
    assert h.confirm.mcnemar(7, 1) == h.confirm.mcnemar(1, 7) == 18 / 256
    assert h.confirm.mcnemar(0, 0) == 1.
    fig = h.plot_history(tables, 'development')
    assert [label.get_text() for label in fig.axes[0].get_yticklabels()] == [label for label, _ in h.METHODS.values()]
    assert [text.get_text() for text in fig.axes[1].texts[:2]] == ['0', '0']
    check_bounds(fig)
    h.mf.plt.close(fig)
    with pytest.raises(AssertionError, match='Incomplete world'):
        h.paired_worlds(frame.iloc[1:], worlds)
    with pytest.raises(AssertionError, match='Unpaired starts'):
        h.paired_worlds(frame.assign(stream_sha256=frame['stream_sha256'].mask(frame.index == 0, 'other')), worlds)
    with pytest.raises(AssertionError):
        h.verify_unedited(paired, original.assign(restricted_k=1))


def test_vote_plan_compares_cue_and_route_at_two_thirds():
    counts, success = np.zeros((2, 144, 4), dtype=int)
    counts[10, :2] = [2, 4]
    counts[20, :2] = [3, 5]
    success[10, 1] = 3

    def edit(cues):
        routes = [0] * 144
        for cue in cues:
            routes[cue] = 1
        return dict(correction_cues=cues, targets=[1] * len(cues), routes=routes,
                    planned=len(cues), correction_count=len(cues))

    mix = dict(votes_all=counts.tolist(), votes_success=success.tolist())
    edits = dict(success_equal=edit([10]), all_equal=edit([10, 20]))
    audit = h.vote_plan(mix, edits)
    assert audit['filtered_counts_plan_equals_success'] and not audit['counts_plan_equals_success']
    edits['all_equal']['targets'][0] = 0
    with pytest.raises(AssertionError):
        h.vote_plan(mix, edits)


def test_ffn_additivity_methods_and_plot_bounds():
    counts = dict(all=131072, common=100000, tail=31072, tail_first=11072,
                  tail_seen=20000, tail_linked=16000, tail_separate=4000)
    effects = dict(nll=-.002, group_nll=-.003, within_nll=.001, within_acc=-.0001)
    frame = pd.DataFrame([dict(scope='anchor', reference_scope='anchor', policy=policy, reference=reference,
                               bucket=bucket, metric=metric, point=point, lower=point - .001, upper=point + .001,
                               n=n, n_models=4, n_models_negative=2)
                          for policy in h.FFN_METHODS for reference in ('native', policy + '_placebo')
                          for bucket, n in counts.items() for metric, point in effects.items()])
    rows = h.frequency_estimates(frame)
    assert len(rows) == 112 and rows['plotted'].sum() == 10
    assert rows.loc[rows['metric'].eq('within_acc'), 'point_millinats'].isna().all()
    assert rows.loc[rows['metric'].eq('group_nll'), 'point_millinats'].eq(-3).all()
    fig = h.plot_frequency(rows)
    check_bounds(fig)
    h.mf.plt.close(fig)
    frame.loc[frame.index[0], 'point'] += .01
    with pytest.raises(AssertionError, match='NLL components'):
        h.frequency_estimates(frame)
