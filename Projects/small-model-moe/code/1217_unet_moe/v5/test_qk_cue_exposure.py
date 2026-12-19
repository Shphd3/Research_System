import numpy as np
import pytest

import qk_cue_exposure as exposure


r = exposure.r


def example_support():
    marks = np.asarray(r.MARKS)
    count = np.column_stack((marks, marks, [0, 0, 0, 0, 0, 2, 6, 14, 16],
                             [0, 0, 0, 0, 0, 2, 6, 14, 16], marks * 0, marks * 0, marks * 3))
    total = np.zeros((2, *count.shape, 4))
    total[0, ..., 0] = count
    total[1, ..., 1] = count * .75
    total[1, ..., 2] = count * .25
    return count, total, ((0, 1), (2, 3), (4, 5))


def test_support_grid_exact_prefixes_and_shared_background():
    count, total, cues = example_support()
    counts, totals, marks = exposure.support_grid(count, total, cues)
    assert len(exposure.DOSES) == len(set(exposure.DOSES)) == 28
    for i, (a, b) in enumerate(exposure.DOSES):
        np.testing.assert_array_equal(counts[i], [a, a, b, b, 0, 0, 384])
        for kind, pair_ids in enumerate(cues[:2]):
            for group, pair in enumerate(pair_ids):
                old_mark = r.MARKS.index(marks[i, kind, group])
                np.testing.assert_array_equal(totals[:, i, pair], total[:, old_mark, pair])
        np.testing.assert_array_equal(totals[:, i, 4:], total[:, -1, 4:])
    np.testing.assert_array_equal(totals[:, exposure.FULL_DOSE], total[:, -1])


def test_missing_exposure_and_first_available_mark():
    count, total, cues = example_support()
    assert exposure.first_mark(np.array([[0], [2], [2], [4]]), 0, 2) == 1
    count[5, 2] = 1
    with pytest.raises(AssertionError, match='Missing exposure 2 for cue 2'):
        exposure.support_grid(count, total, cues)


def test_score_grid_padding_equivalence(monkeypatch):
    monkeypatch.setattr(r, 'M', 3)
    count = np.arange(10).reshape(5, 2)
    total = 100 + count[None, ..., None]
    fields = dict(pi=np.array([.5, .5]), count=count, total=total)
    calls = []

    def mock_score(support, fitted):
        assert support.keys() == fields.keys() and len(support['count']) == 3
        np.testing.assert_array_equal(support['total'][0, ..., 0], 100 + support['count'])
        calls.append(support['count'][:, 0].tolist())
        return (support['count'][None, None] * fitted).astype(np.uint8)

    monkeypatch.setattr(r, 'route_decisions', mock_score)
    result = exposure.score_grid(fields, 2)
    assert calls == [[0, 2, 4], [6, 8, 8]]
    np.testing.assert_array_equal(result[0, 0], count * 2)


def test_reference_requires_exact_full_dose():
    n = np.array([3, 5])
    arrays = dict(n=n, routes=np.ones((1, 2, len(exposure.DOSES), 2), dtype=np.uint8),
                  correct=np.full((1, 2, len(exposure.DOSES), 2), 2.),
                  nll_sum=np.full((1, 2, len(exposure.DOSES), 2), .25))
    reference = {key: np.repeat(value[:, :, exposure.FULL_DOSE:exposure.FULL_DOSE + 1], r.M, axis=2)
                 for key, value in arrays.items() if key != 'n'}
    reference['n'] = n.copy()
    exposure.check_reference(arrays, reference)
    reference['nll_sum'][0, 0, -1, 0] = np.nextafter(.25, 1.)
    with pytest.raises(AssertionError, match='nll_sum'):
        exposure.check_reference(arrays, reference)


def test_summary_pools_the_correct_group_and_all_old_tail_slots(monkeypatch):
    monkeypatch.setattr(r, 'ARMS', ('learned',))
    monkeypatch.setattr(exposure, 'DOSES', ((2, 6),))
    n = 100 + np.arange(r.L)
    correct = np.zeros((1, r.C, 1, r.L))
    for c, (_, first, second) in enumerate(r.CONDITIONS):
        correct[0, c, 0, 4:6] = (first == 'both', 3 * (second == 'both'))
        correct[0, c, 0, 7:10] = [2, 3, 4]
    rows = {(row['panel'], row['status']): row for row in exposure.summary_rows(correct, 2 * correct, n, 1)}
    test = rows['test', 'both']
    assert (test['correct'], test['n'], test['nll_sum']) == (32, 8 * (n[4] + n[5]), 64)
    assert test['accuracy'] == 32 / test['n']
    assert rows['test', 'witness']['correct'] == 0
    tail = rows['old_tail', 'overall']
    assert (tail['correct'], tail['n']) == (r.C * 9, r.C * n[7:].sum())


def test_strict_counts_worlds_and_requires_every_cell(monkeypatch):
    monkeypatch.setattr(r, 'ARMS', ('learned',))
    monkeypatch.setattr(exposure, 'DOSES', ((128, 16),))
    n = np.full((2, r.L), 100)
    correct = np.full((2, 1, r.C, 1, r.L), 95.)
    correct[1, 0, 0, 0, :2] = [94., 90.]
    first, second, pooled = exposure.strict_rows(correct, n, [20, 21])
    assert (first['worlds_passing'], first['min_accuracy']) == (1, .95)
    assert (second['worlds_passing'], second['min_accuracy']) == (0, .90)
    assert second['conditions_passing'] == r.C - 1
    assert second['cells_passing'] == r.C * r.L - 2
    assert (pooled['worlds_passing'], pooled['worlds'], pooled['min_accuracy']) == (1, 2, .90)
