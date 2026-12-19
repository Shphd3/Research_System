import numpy as np
import pandas as pd
import pytest

import e9_figures as figures


def test_synthetic_recounts_matched_worlds_and_preserves_interval_direction():
    four, one = figures.ARMS
    records, summaries = [], []
    for arm, first, final, stable, terminal in (
        (four, 102.675, 138.675, 132, 151), (one, 145.8, 165.825, 140, 149),
    ):
        def updates(mean):
            remaining = round(mean * 160) - (160 - terminal) * 384
            whole, extra = divmod(remaining, terminal)
            return [whole + (i < extra) for i in range(terminal)] + [384] * (160 - terminal)

        for i, (a, b) in enumerate(zip(updates(first), updates(final), strict=True)):
            records.append(dict(arm=arm, world=i, restricted_k=a, terminal_review_k=b,
                                stable_first=i < stable, terminal_review=i < terminal))
        summaries.append(dict(arm=arm, restricted_k_mean=first, terminal_review_k_mean=final,
                              stable_first_count=stable, terminal_review_count=terminal))
    world = pd.DataFrame(records[::-1])
    arms = pd.DataFrame(summaries)
    row = dict(a=four, b=one, metric='terminal_review_k', statistic='delta', estimate=-27.15,
               lower_bonferroni3=-48.475625, upper_bonferroni3=-5.10)
    pairs = pd.DataFrame([dict(row, a=one, b=four, estimate=27.15), row])
    _, result, interval, deltas = figures.synthetic_values(world, arms, pairs)
    assert result['stable_first_count'].tolist() == [132, 140]
    assert interval['a'].tolist() == [four]
    assert deltas['terminal_review_k_delta'].mean() == pytest.approx(-27.15)
    broken_worlds = world.assign(world=world['world'].where(world['arm'].eq(four), world['world'] + 1))
    with pytest.raises(AssertionError):
        figures.synthetic_values(broken_worlds, arms, pairs)
    with pytest.raises(AssertionError):
        figures.synthetic_values(world, arms.assign(stable_first_count=1), pairs)


def test_recognition_uses_only_mix_and_counts_gate_decisions():
    rows = []
    for phase, counts, hits, null_hits in (
        ('mix', [1, 2, 3, 4], [3, 3, 6, 0], [1, 2, 3, 4]),
        ('mix', [3, 2, 1, 4], [0, 3, 3, 12], [3, 2, 1, 4]),
        ('review', [100] * 4, [300] * 4, [300] * 4),
    ):
        fields = {f'task_{key}_{i}': value for key, values in
                  (('count', counts), ('hit', hits), ('null_hit', null_hits)) for i, value in enumerate(values)}
        rows.append(dict(phase=phase, task_depth=3 if phase == 'mix' else 0, **fields))
    actual = figures.recognition_values(pd.DataFrame(rows))
    assert actual['denominator'].tolist() == [12, 12, 12, 24]
    np.testing.assert_allclose(actual['hit_rate'], [.25, .5, .75, .5])
    np.testing.assert_allclose(actual['null_hit_rate'], [1 / 3] * 4)


def test_learning_filters_unselected_runs_and_keeps_actual_checkpoints():
    def checkpoints(run, offset):
        return [dict(run=run, step=step, bucket='tail_first', n=19,
                     nll=5. - step * .01 + (offset if step else 0), answers=4000 * step)
                for step in (0, 37, 128, 160)]

    frames = {
        'analysis/e8sel/learning.csv': pd.DataFrame(checkpoints('e83sp', -.005) + checkpoints('e1d5st', 0.)
                                                  + checkpoints('e84sp', 90.) + checkpoints('pooled', 90.)),
        'analysis/e9aout/learning.csv': pd.DataFrame(checkpoints('e9asp', -.01)),
        'analysis/e9zout/learning.csv': pd.DataFrame(checkpoints('e9zsp', .003)),
    }

    class MockSources:
        def csv(self, path):
            return frames[path]

    rows = figures.learning_values(MockSources())
    assert set(rows['run']) == {'e83sp', 'e9asp', 'e9zsp'}
    for _, run in rows.groupby('run'):
        assert run['step'].tolist() == [0, 37, 128]
        assert run['answers_thousands'].tolist() == [0., 148., 512.]
    np.testing.assert_allclose(rows.loc[rows['step'].eq(37), 'vs_standard_mnat'], [-5., -10., 3.])
    frames['analysis/e9zout/learning.csv'].loc[1, 'answers'] += 1
    with pytest.raises(AssertionError):
        figures.learning_values(MockSources())


def test_cli_refuses_a_prefix_collision_before_reading_inputs(tmp_path):
    root, out = tmp_path / 'experiment', tmp_path / 'figures'
    out.mkdir()
    existing = out / '05_task_previous.svg'
    existing.write_text('existing figure', encoding='utf-8')
    with pytest.raises(SystemExit) as error:
        figures.main(['--root', str(root), '--out', str(out)])
    assert error.value.code == 2
    assert existing.read_text(encoding='utf-8') == 'existing figure'
    assert list(out.iterdir()) == [existing]


def test_architecture_exports_editable_svg_and_schematic_records(tmp_path, monkeypatch):
    def export(fig, out, name, **tables):
        assert fig.get_size_inches().tolist() == [16., 9.]
        assert tables['previous_experts']['active'].tolist() == [True, True, False, False]
        assert tables['routes']['rank'].tolist() == [0, 4, 4, 4]
        fig.savefig(out / f'{name}.svg')
        figures.plt.close(fig)

    monkeypatch.setattr(figures.mf, 'export', export)
    figures.architecture(tmp_path)
    svg = (tmp_path / '06_architecture.svg').read_text(encoding='utf-8')
    assert '<text ' in svg and 'E11 only' in svg and 'One Softmax' in svg
