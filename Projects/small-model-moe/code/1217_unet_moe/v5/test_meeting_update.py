import pandas as pd
import pytest

import meeting_update as update


@pytest.fixture(params=['q69cert', 'q72cert'])
def evidence(request):
    worlds, methods, fourth, _ = update.DESIGNS[request.param]
    report = update.report
    first = report.MIX_GRID[report.STREAK - 1]
    rows = pd.DataFrame([
        dict(arm=arm, world=world, label=arm.split('/')[0], policy=arm.split('/')[1], inference='hard',
             hit=world == worlds.start, confirm_k=first if world == worlds.start else None,
             restricted_k=first if world == worlds.start else update.LIMIT, terminal_review=False,
             terminal_mix_k=first, terminal_review_k=update.LIMIT, strict=world == worlds.start,
             stable_first=False, **{key: f'{key}-{world}' for key in update.cert.IDENTITY},
             **{f'old_seen_tail_{stage}_mean_nll': 3. for stage in ('joint', 'post', 'review_grid')})
        for arm in methods for world in worlds
    ])
    curves = pd.DataFrame([
        dict(arm=arm, step=step, panel=panel, e=e, worlds=len(worlds), eval_examples_per_world=report.EVAL_ROWS,
             elapsed_examples=step * report.BATCH, nll=(1., 1., 2., 6.)[e])
        for arm in methods for step in report.OLD_STEPS
        for panel in (update.cert.PANELS if step in report.BOUNDARIES else ('old_seen',)) for e in range(4)
    ])
    return worlds, methods, fourth, rows, curves


def test_timing_counts_and_loss_use_full_cohort_and_equal_rare_functions(evidence):
    worlds, methods, fourth, rows, curves = evidence
    archive = update.cert.arm_table(rows)
    aligned, summary = update.audit_worlds(rows.iloc[::-1], archive, methods, worlds)
    assert summary['arm'].tolist() == list(methods)
    assert summary['worlds'].eq(160).all() and summary['strict_count'].eq(1).all()
    assert summary['stable_first_count'].eq(0).all()
    first = update.report.MIX_GRID[update.report.STREAK - 1]
    assert summary['restricted_k_mean'].eq((first + 159 * update.LIMIT) / 160).all()
    assert summary['terminal_review_k_mean'].eq(update.LIMIT).all()
    losses = update.audit_learning(curves, aligned, methods, 160)
    assert losses['panel'].eq('old_seen').all()
    points = update.loss_points(losses, (*update.LOSS_ARMS, fourth))
    assert set(points['arm']) == {*update.LOSS_ARMS, fourth}
    assert points.loc[points['function'].eq('Rare functions'), 'nll'].eq(3.).all()
    assert points.loc[points['function'].eq('Common function'), 'nll'].eq(1.).all()
    assert points.loc[points['step'].eq(update.report.JOINT), 'phase'].eq('Mixed training').all()
    assert points.loc[points['step'].eq(update.report.END), 'phase'].eq('Common-only review').all()


def test_world_audit_rejects_missing_world_identity_and_inconsistent_summary(evidence):
    worlds, methods, _, rows, _ = evidence
    archive = update.cert.arm_table(rows)
    with pytest.raises(AssertionError, match='Incomplete held-world cohort'):
        update.audit_worlds(rows.iloc[1:], archive, methods, worlds)
    wrong = rows.copy()
    wrong.loc[0, 'data_sha256'] = 'other stream data'
    with pytest.raises(AssertionError, match='Unpaired worlds'):
        update.audit_worlds(wrong, archive, methods, worlds)
    with pytest.raises(AssertionError):
        update.audit_worlds(rows, archive.assign(strict_count=2), methods, worlds)
    wrong = rows.copy()
    wrong.loc[1, 'terminal_review_k'] = update.report.MIX_GRID[-2]
    with pytest.raises(AssertionError):
        update.audit_worlds(wrong, archive, methods, worlds)


def test_loss_audit_rejects_missing_cells_denominators_and_changed_nll(evidence):
    _, methods, _, rows, curves = evidence
    with pytest.raises(AssertionError, match='Incomplete scheduled loss grid'):
        update.audit_learning(curves.iloc[1:], rows, methods, 160)
    with pytest.raises(AssertionError):
        update.audit_learning(curves.assign(worlds=159), rows, methods, 160)
    wrong = curves.copy()
    cell = wrong['step'].eq(update.report.JOINT) & wrong['panel'].eq('old_seen') & wrong['e'].eq(1)
    wrong.loc[cell, 'nll'] += .5
    with pytest.raises(AssertionError, match='joint'):
        update.audit_learning(wrong, rows, methods, 160)


def test_stability_uses_one_legend_between_subtitle_and_panels(evidence):
    worlds, methods, _, rows, _ = evidence
    _, summary = update.audit_worlds(rows, update.cert.arm_table(rows), methods, worlds)
    tag, = (name for name, (cohort, _, _, _) in update.DESIGNS.items() if cohort == worlds)
    fig = update.plot_stability(summary, methods, tag)
    try:
        legend, = fig.legends
        assert [text.get_text() for text in legend.get_texts()] == [
            'First confirmation', 'Retained through review', 'Strict', 'Stable from confirmation',
        ]
        assert all(ax.get_legend() is None for ax in fig.axes)
        legend_top = legend.get_bbox_to_anchor().transformed(fig.transFigure.inverted()).y1
        assert max(ax.get_position().y1 for ax in fig.axes) + .07 < legend_top < fig.texts[1].get_position()[1]
        assert [text.get_text() for text in fig.axes[1].texts] == ['1'] * len(methods) + ['0'] * len(methods)
    finally:
        update.mf.plt.close(fig)
