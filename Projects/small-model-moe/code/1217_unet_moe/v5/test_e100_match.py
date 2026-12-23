import numpy as np
import pytest
import torch

import e100_match as match
from test_e99_fork import X, fixture, one_thread


def documents():
    groups = np.full(8192, 2)
    groups[:9] = 0
    rows = []
    for x in range(1, 9):
        for y in range(20, 30):
            a = np.zeros(257, dtype=np.uint16)
            c = a.copy()
            a[[1, 16, 17]] = [x, x, y]
            c[[1, 2, 17, 18]] = [x, y, x, y]
            rows.extend((a, c))
    words = np.stack(rows)
    return words, np.arange(len(words)) + 1000, groups


def test_strict_uses_exact_counts_bins_and_disjoint_documents():
    words, index, groups = documents()
    panel, audit = match.select_panel(words, index, groups, first_row=200, mode='strict', quotas=(5, 3))
    assert audit['selected'] == audit['max_observed_balanced_pairs'] == 5
    assert audit['distinct_y_by_fold'] == [5, 5]
    assert np.unique(panel['window_row']).size == 20
    np.testing.assert_array_equal(panel['stream_row'], panel['window_row'] + 200)
    np.testing.assert_array_equal(panel['index'], index[panel['window_row']])
    np.testing.assert_array_equal(panel['nx'], np.ones((4, 5)))
    np.testing.assert_array_equal(panel['ny'], np.broadcast_to(np.arange(4)[:, None] % 2, (4, 5)))
    np.testing.assert_array_equal(panel['nxy'], panel['ny'])
    assert not panel['position_bin'].any()
    occurrence = np.bincount(words[:, :-1].ravel(), minlength=len(groups))
    top = np.lexsort((np.arange(9), -occurrence[:9]))[:2]
    assert len(np.unique(panel['vocabulary_fold'][top])) == 2
    repeated, _ = match.select_panel(words, index, groups, first_row=200, mode='strict', quotas=(5, 3))
    for key in panel:
        np.testing.assert_array_equal(panel[key], repeated[key])


def test_strict_rejects_wrong_opportunities_and_obeys_position_edges():
    groups = np.full(8192, 2)
    groups[:3] = 0
    words = np.zeros((7, 257), dtype=np.uint16)
    # Only documents 0 and 1 form an eligible pair. Their common position bin is 3.
    words[0, [1, 255, 256]] = [1, 1, 21]
    words[1, [1, 2, 254, 255]] = [1, 21, 1, 21]
    words[2, [1, 2, 3, 254, 255]] = [1, 21, 21, 1, 21]  # ny=2
    words[3, [1, 2, 3, 254, 255]] = [1, 21, 1, 1, 21]   # nx=2
    words[4, [1, 2, 190, 191]] = [1, 21, 1, 21]          # another bin
    words[5, [1, 2, 15, 16]] = [1, 21, 1, 21]            # before position 16
    words[6, [1, 2, 254, 255]] = [22, 21, 22, 21]        # tail x
    (a, c), = match.strict_cells(words, groups)[8192 + 21]
    np.testing.assert_array_equal(np.column_stack((a >> 8, a & 255)), [[0, 255]])
    np.testing.assert_array_equal(np.column_stack((c >> 8, c & 255)), [[1, 254]])
    assert match.signal.training_window(512, 'rolling', rows=match.WINDOW_ROWS) == slice(0, 16384)
    assert match.signal.training_window(1024, 'rolling', rows=match.WINDOW_ROWS) == slice(16384, 32768)
    with pytest.raises(AssertionError):
        match.signal.training_window(511, 'rolling', rows=match.WINDOW_ROWS)


def test_strict_fallback_and_inadequate_coverage_are_explicit():
    words, index, groups = documents()
    # At most 80 matched xy are available in total, so 41 per fold cannot be reached.
    panel, audit = match.select_panel(words, index, groups, first_row=0, mode='strict', quotas=(41, 4))
    assert audit['selected'] == 4 and 4 <= audit['max_observed_balanced_pairs'] <= 40
    assert panel['position'].shape == (4, 4)
    absent, audit = match.select_panel(words[:2], index[:2], groups, first_row=0, mode='strict', quotas=(4, 2))
    assert absent is None and audit['selected'] == audit['max_observed_balanced_pairs'] == 0


def test_weighted_chunks_match_full_qk_gradient_geometry_without_extra_forwards(monkeypatch):
    model, _ = fixture()
    x = torch.stack((X, X.roll(1, 1), X.roll(2, 1), X.roll(3, 1)))
    pos = torch.tensor([[1, 3], [2, 4], [4, 5], [3, 1]])
    y = torch.tensor([[3, 2], [5, 4], [2, 8], [1, 3]])
    # Unequal chunks and a split after the first three pair columns.
    x, pos, y = x.repeat(1, 3, 1), pos.repeat(1, 3), y.repeat(1, 3)
    y[:, -1] = (y[:, -1] + 1) % model.vocab
    panel = dict(token_rows=torch.cat((x, x[..., :1]), dim=-1).numpy(), position=pos.numpy(), target=y.numpy())
    original = match.signal.projection_gradients
    calls = []

    def measured(model, x, pos, y, *, layers):
        calls.append(x.shape[1])
        return original(model, x, pos, y, layers=layers)

    monkeypatch.setattr(match, 'SMALL', 3)
    monkeypatch.setattr(match.signal, 'projection_gradients', measured)
    rows = match.measure_panel(model, panel, block=2)
    assert calls == [2, 1, 2, 1] and sum(calls) == x.shape[1]
    assert {(r['layer'], r['part']) for r in rows} == {(i, p) for i in (5, 6) for p in ('Q', 'K', 'QK')}
    for scale, size in (('first24', 3), ('full', 6)):
        grad = original(model, x[:, :size], pos[:, :size], y[:, :size], layers=(4, 5))
        assert all(grad[layer, 'k'].norm() > 0 for layer in (4, 5))
        exact = match.signal.geometry(grad)
        for actual, expected in zip((r for r in rows if r['scale'] == scale), exact, strict=True):
            assert actual['pairs'] == size
            for key, value in expected.items():
                if isinstance(value, float):
                    assert actual[key] == pytest.approx(value, abs=2e-6, rel=3e-5)
                else:
                    assert actual[key] == value
