import numpy as np
import pandas as pd
import pytest

import meeting_split as split
from meeting_figures import plt


WORLDS = (3, 7)


def tables(method, shift=0):
    _, arm, read, write, *_ = split.METHODS[method]
    rows, points = [], []
    for i, world in enumerate(WORLDS):
        identity = dict(world=world, source='toy', data='toy_evidence', label='afree',
                        init='identity', arm=arm, train_read='probability' if read == 'hard' else read,
                        **{key: f'{key}-{world}' for key in split.IDENTITIES})
        k = (48 if i == 0 else 384) + (shift if i == 0 else 0)
        rows.append(dict(**identity, inference=read, write=write, primary=True, parts='k', value='shared',
                         fork_sha256=f'fork-{world}', restricted_k=k, confirm_k=k if i == 0 else np.nan,
                         hit=i == 0, warm_ok=True, gate_mix=True, gate_post=True, tail_post_ok=True,
                         tail_joint_worst_risk=.02, tail_joint_worst_accuracy=.98, joint_ok=True, strict=i == 0,
                         tail_review_n=1152, tail_review_before_correct=1000,
                         tail_review_correct_to_wrong=20 + shift))
        for step in split.mm.OLD_STEPS:
            for e in range(4):
                points.append(dict(**identity, inference=read, panel='old_seen', step=step, e=e, n=384,
                                   tokens=64 * step, accuracy=(.99 if e == 0 else .55 + .10 * e)
                                   - (shift / 1000 if e and step == split.mm.END else 0),
                                   risk=.03 + (.002 if e == 0 and step == split.mm.END else 0)))
    return pd.DataFrame(rows), pd.DataFrame(points)


def test_primary_filter_and_curve_grid():
    runs, curves = tables('blend')
    secondary = runs.assign(inference='hard', primary=False)
    selected, points = split.select_method(pd.concat([secondary, runs]), curves, 'blend', WORLDS)
    assert len(selected) == 2 and selected['inference'].eq('channels').all()
    assert len(split.mm.OLD_STEPS) == 43 and len(points) == 2 * 43 * 4
    assert (points['update'].min(), points['update'].max()) == (0, 512)
    with pytest.raises(AssertionError):
        split.select_method(pd.concat([secondary.assign(primary=True), runs]), curves, 'blend', WORLDS)
    with pytest.raises(AssertionError):
        split.select_method(runs, curves.iloc[1:], 'blend', WORLDS)
    with pytest.raises(AssertionError):
        split.select_method(runs, curves.assign(n=383), 'blend', WORLDS)
    with pytest.raises(AssertionError):
        split.select_method(runs, curves.assign(stream_sha256='wrong'), 'blend', WORLDS)
    with pytest.raises(AssertionError):
        split.select_method(runs.assign(confirm_k=runs['restricted_k']), curves, 'blend', WORLDS)


def test_pairing_keeps_uncapped_hits_and_caps_misses_and_averages_rare_within_world():
    runs, curves = zip(*(split.select_method(*tables(method, shift=12 if method == 'guard' else 0),
                                           method, WORLDS) for method in split.METHODS), strict=True)
    result = split.summarize(pd.concat(runs), pd.concat(curves), WORLDS)
    pair = result['paired'].set_index(['contrast', 'metric']).loc['guard_minus_blend', 'restricted_k']
    assert pair['point'] == 6 and pair['n_worlds'] == 2
    assert pair['lower'] == 0 and pair['upper'] == 12
    assert pair['bootstrap_seed'] == 121829 and pair['bootstrap_draws'] == 20_000
    means = result['curve_means'].set_index(['method', 'population', 'update'])
    assert means.loc[('guard', 'rare', 512), 'accuracy'] == pytest.approx(.738)
    assert means.loc[('guard', 'common', 512), 'accuracy'] == pytest.approx(.99)
    summary = result['summary'].set_index('method')
    assert summary.loc['guard', 'strict_sum'] == 1
    assert summary.loc['guard', f'{split.LOST}_sum'] == 64
    assert summary.loc['guard', 'lost_fraction_of_joint_correct'] == pytest.approx(64 / 2000)

    fig = split.plot_write(result, WORLDS)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert len(fig.axes) == 5
    upper, lower = fig.axes[:2], fig.axes[2:]
    assert upper[0].get_ylabel() == r'Excess NLL ($10^{-3}$ nats)'
    assert upper[1].get_ylabel() == 'Accuracy (%)'
    common = means.loc[('blend', 'common'), :].sort_index()
    np.testing.assert_allclose(common['excess_nll_millinats'], 1_000 * common['risk'])
    np.testing.assert_allclose(upper[0].lines[1].get_ydata(), common['excess_nll_millinats'])
    assert upper[0].lines[1].get_ydata()[-1] == pytest.approx(32)
    assert upper[1].lines[1].get_ydata()[-1] == pytest.approx(75)
    assert min(ax.get_tightbbox(renderer).y0 for ax in upper) > max(ax.get_tightbbox(renderer).y1 for ax in lower)
    caption_top = fig.texts[-1].get_window_extent(renderer).y1
    assert min(ax.xaxis.label.get_window_extent(renderer).y0 for ax in lower) > caption_top
    assert all(text.get_window_extent(renderer).x0 > 0 for text in lower[0].get_yticklabels())
    assert all(ax.get_title(loc='left') for ax in fig.axes)
    plt.close(fig)


def test_diagram_math_and_architecture_only_exports(tmp_path):
    fig, tables = split.architecture()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    left, right = [text.get_window_extent(renderer) for text in fig.axes[0].texts
                   if text.get_text().startswith(('A   Independent', 'B   Blended'))]
    assert left.x1 < right.x0
    assert any(text.get_text() == r'One softmax over  $(fW) (k_j \odot \bar{g})^T$'
               for text in fig.axes[0].texts)
    assert '0.95' in fig.texts[-1].get_text()
    assert {'Posterior credit', 'Top-1 deployment', 'Blended loss', 'Guard'} <= set(tables['formulas']['component'])
    plt.close(fig)
    root, out = tmp_path / 'missing_execution_root', tmp_path / 'figures'
    split.render(root, out, architecture_only=True)
    assert {path.name for path in out.iterdir()} == {
        '14_split.pdf', '14_split.png', '14_split.svg', '14_split_formulas.csv', '14_split_hashes.csv'}
    assert pd.read_csv(out / '14_split_hashes.csv')['kind'].eq('plot_source').all()
    with pytest.raises(FileExistsError):
        split.render(root, out, architecture_only=True)
