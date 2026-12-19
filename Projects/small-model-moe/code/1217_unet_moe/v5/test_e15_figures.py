import numpy as np
import pandas as pd
import pytest

import e15_figures as figures


STEPS = (0, 128, 256, 768, 896, 1024, *figures.REVIEW)


def learning_rows(prefixes):
    rows = []
    for i, prefix in enumerate(prefixes):
        for j, (run, mode) in enumerate(figures.run_modes((prefix,)).items()):
            for step in STEPS:
                for b, bucket in enumerate(figures.e6.BUCKETS):
                    value = 3. + b / 10
                    if step and bucket == 'common':
                        value += (0., .006, .005)[i]
                    if step and bucket == 'tail_first':
                        value -= (.030, .060, .020)[i] + .002 * j
                    inputs = 4096 * step
                    answers = 4096 * min(step, figures.MIX_END) + 3072 * max(0, step - figures.MIX_END)
                    rows.append(dict(run=run, mode=mode, lm=figures.LM, n_models=1, step=step, bucket=bucket,
                                     n=100 + b, nll=value, inputs=inputs, answers=answers,
                                     update_wall_seconds=step / 8, source='fixture/learning.csv'))
    return pd.DataFrame(rows)


def test_rate_selection_and_same_rate_deltas():
    frame = learning_rows(figures.RATES)
    pooled = frame.iloc[:1].assign(run='pooled', nll=99.)
    panel = figures.learning_panel(pd.concat([frame, pooled]), figures.RATES, expected_steps=len(STEPS))
    selection = figures.select_rates(panel)
    assert selection.loc[selection['selected'], 'run'].tolist() == list(figures.run_modes((figures.BASE,)))
    assert selection.loc[selection['rate_id'].eq('e14d3'), 'eligible'].all()
    assert not selection.loc[selection['rate_id'].eq('e14d2'), 'eligible'].any()
    raw, delta = figures.long_values(panel, selection)
    assert raw['step'].unique().tolist() == list(STEPS[:6])
    assert set(raw['learning_rate']) == set(figures.RATES.values())
    assert delta.loc[delta['step'].eq(0), 'delta_mnat'].eq(0.).all()
    first = delta.loc[delta['step'].eq(1024) & delta['bucket'].eq('tail_first')]
    assert first['reference_run'].eq('e14d1st').all()
    np.testing.assert_allclose(first['delta_mnat'], [0., -2., -4.], atol=1e-10)
    assert first['labels_million'].eq(4.194304).all()


@pytest.mark.parametrize('common_nll, expected', [
    ((3.1, 3.09, 3.1), 'e14d2st'),
    ((3.1, 3.1, 3.1), 'e14d1st'),
])
def test_rate_selection_breaks_ties_by_common_then_learning_rate(monkeypatch, common_nll, expected):
    frame = learning_rows(figures.RATES)
    shortlist = frame['step'].isin(figures.SHORTLIST)
    for prefix, common in zip(figures.RATES, common_nll, strict=True):
        run_steps = shortlist & frame['run'].eq(prefix + 'st')
        frame.loc[run_steps & frame['bucket'].eq('tail_first'), 'nll'] = 3.25
        frame.loc[run_steps & frame['bucket'].eq('common'), 'nll'] = common
    panel = figures.learning_panel(frame, figures.RATES)
    monkeypatch.setattr(figures, 'RATES', dict(reversed(tuple(figures.RATES.items()))))
    selection = figures.select_rates(panel)
    standard = selection.loc[selection['mode'].eq('standard')]
    assert standard['eligible'].all()
    assert standard.loc[standard['selected'], 'run'].tolist() == [expected]


@pytest.mark.parametrize('column, value', [('n', 7), ('nll', 9.), ('answers', 1)])
def test_learning_panel_audits_counts_and_common_start(column, value):
    frame = learning_rows(figures.RATES)
    frame.loc[0, column] = value
    with pytest.raises(AssertionError):
        figures.learning_panel(frame, figures.RATES)


def test_confirmation_boundary_and_later_sustained_pair():
    steps = np.array(STEPS)
    common = np.array([3., 3.005, 3.005, 3.006, 3.005, 3., 3., 3., 3.])
    nll = np.array([4., 3.95, 3.95, 3.94, 3.95, 3.95, 3.95, 3.95, 3.951])
    assert figures.confirmations(steps, nll, common, .05) == [(256, False), (1024, False)]
    nll[-1] = 3.95
    assert figures.confirmations(steps, nll, common, .05) == [(256, False), (1024, True)]
    assert figures.confirmations(steps, nll, common, .07) == [(None, None), (None, None)]
    # A first passing point at the mix endpoint cannot pair across into review.
    lone = np.array([4., 4., 4., 4., 4., 3.95, 3.95, 3.95, 3.95])
    assert figures.confirmations(steps, lone, common, .05) == [(None, None), (None, None)]


def test_matched_differences_and_endpoint_decomposition():
    values = pd.DataFrame({'nll': [5., 6., 7., 5.01, 5.98, 7.03, 5., 6., 7., 5., 6., 7.]},
                          index=figures.run_modes(figures.MATCHED))
    differences = figures.matched_differences(values)
    first = differences.loc[differences['objective'].eq('Within tail')]
    assert first['reference_run'].tolist() == ['e14d1st', 'e14d1co', 'e14d1sp']
    np.testing.assert_allclose(first['delta_mnat'], [10., -20., 30.], atol=1e-10)

    frame = learning_rows(figures.RATES).loc[lambda rows: rows['run'].str.startswith(figures.BASE)]
    extras = [frame.assign(run=frame['mode'].map({mode: prefix + suffix for mode, suffix in figures.MODES.items()}))
              for prefix in figures.OBJECTIVES]
    panel = figures.learning_panel(pd.concat([frame, *extras]), figures.MATCHED)
    endpoint = panel.xs((1024, 'tail_first'), level=('step', 'bucket')).reset_index()
    endpoint = endpoint.assign(stage='mix', step=1024, bucket='tail_first', group_nll=1., status_nll=.25,
                               choice_nll=endpoint['nll'] - 1.25, source='fixture/novelty.csv')
    changed = endpoint['run'].eq('e15aco')
    endpoint.loc[changed, 'group_nll'] += .01
    endpoint.loc[changed, 'status_nll'] -= .02
    endpoint.loc[changed, 'choice_nll'] += .01
    original = endpoint.loc[endpoint['run'].str.startswith(figures.BASE)]
    unselected = [original.assign(run=prefix + original['mode'].map(figures.MODES))
                  for prefix in ('e14d2', 'e14d3')]
    with_unselected = pd.concat([endpoint, *unselected], ignore_index=True)
    result = figures.novelty_values(with_unselected, panel)
    pd.testing.assert_frame_equal(result, figures.novelty_values(endpoint, panel))
    np.testing.assert_allclose(result.loc[result['run'].eq('e15aco'), 'delta_mnat'], [0., 10., -20., 10.], atol=1e-10)
    target = with_unselected['run'].eq('e15aco')
    with pytest.raises(AssertionError):
        figures.novelty_values(with_unselected.loc[~target], panel)
    with pytest.raises(ValueError, match='duplicate'):
        figures.novelty_values(pd.concat([with_unselected, with_unselected.loc[target]]), panel)
    endpoint.loc[changed, 'choice_nll'] += .001
    with pytest.raises(AssertionError):
        figures.novelty_values(endpoint, panel)


def test_milestone_csv_fields_use_real_labels_times_and_run_cost():
    rows = learning_rows(figures.RATES).loc[lambda frame: frame['run'].str.startswith(figures.BASE)]
    extras = [rows.assign(run=rows['mode'].map({mode: prefix + suffix for mode, suffix in figures.MODES.items()}))
              for prefix in figures.OBJECTIVES]
    panel = figures.learning_panel(pd.concat([rows, *extras]), figures.MATCHED)
    costs = pd.DataFrame([dict(run=run, phase='mix', inputs=4096 * 1024, flops_per_input=17.25 + i,
                               source='fixture/phases.csv') for i, run in enumerate(figures.run_modes(figures.MATCHED))])
    table = figures.milestone_values(panel, costs)
    assert len(table) == 12 * 4 * 5
    row = table.set_index(['run', 'bucket', 'reduction_nat']).loc['e15tco', 'tail_first', .02]
    assert row['first_step'] == row['sustained_step'] == 256
    assert row['first_answers'] == 4096 * 256
    assert row['first_update_wall_seconds'] == 32.
    assert row['first_estimated_matrix_attention_flops'] == row['mix_flops_per_input'] * 4096 * 256
    assert row['first_held_through_review'] and row['sustained_held_through_review']
    miss = table.loc[table['bucket'].eq('all')]
    assert miss[['first_step', 'sustained_step', 'first_answers', 'first_update_wall_seconds',
                 'first_estimated_matrix_attention_flops', 'first_held_through_review']].isna().all().all()
