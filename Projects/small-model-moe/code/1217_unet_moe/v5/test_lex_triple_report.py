import numpy as np

import lex_triple_report as report


def test_nine_cells_directed_gains_and_primary_contrast():
    g = np.array([[5., 3., 1.], [4., 9., 0.], [2., 6., 12.]])
    effect = report.decomposition(g)
    assert effect['g01'] == 3 and effect['g10'] == 4
    assert effect['gain0_vs1_on0'] == 1 and effect['gain1_vs0_on1'] == 6
    assert effect['D01'] == 3.5 and effect['D02'] == 7 and effect['D12'] == 7.5
    assert effect['D12_minus_D01'] == 4
    transposed = report.decomposition(g.T)
    assert transposed['g01'] == 4 and transposed['gain0_vs1_on0'] == 2
    assert transposed['D12_minus_D01'] == effect['D12_minus_D01']


def test_off_diagonal_and_jackknife_delete_both_block_endpoints():
    total = np.zeros((3, 3, 3, 3))
    contrast = np.array([[100., 1., 2.], [4., 200., 7.], [8., 11., 300.]])
    total[:, :, 2, 2] = 2 * contrast
    count = np.ones((3, 3), dtype=int)
    row, values, retained = report.block_effect(total, count, 'different')
    assert row['D12_minus_D01'] == 5.5 and row['target_positions_per_cell'] == 6
    np.testing.assert_array_equal(values[:, -1], [9., 5., 2.5])
    np.testing.assert_array_equal(retained, [2, 2, 2])
    assert row['D12_minus_D01_lo'] < 5.5 < row['D12_minus_D01_hi']
    diagonal, _, _ = report.block_effect(total, count, 'same')
    assert diagonal['D12_minus_D01'] == 200


def test_matched_position_mask_applies_to_every_direction_and_kind():
    pos = np.array([[[24, 49], [48, 48], [48, 48]], [[25, 24], [50, 49], [48, 48]]])
    previous_y = np.array([[[-1, -1], [1, 1], [33, 34]], [[-1, -1], [1, 3], [20, 20]]])
    keep = report.matched_positions(dict(pos=pos.ravel(), previous_y=previous_y.ravel()), 2, 2)
    # First example passes both exact boundaries. Second misses distance by one.
    np.testing.assert_array_equal(keep, [[True, False], [False, False]])
    change = np.full((2, 3, 2, 3, 2), 999.)
    wanted = np.arange(18).reshape(2, 3, 3)
    change[:, :, 0, :, 0] = wanted
    total, count = report.directed_sums(change.reshape(6, 12), keep)
    np.testing.assert_array_equal(count, [[1, 0], [1, 0]])
    np.testing.assert_array_equal(total[:, 0], wanted)
    row, values, retained = report.block_effect(total, count, 'different')
    assert row['g12'] == wanted[1, 1, 2] and row['target_positions_per_cell'] == 1
    assert row['jackknife_supported'] == 0 and row['D12_minus_D01_lo'] is None
    assert not retained.any() and np.isnan(values).all()
    empty, _, _ = report.block_effect(total, np.zeros_like(count), 'different')
    assert empty['support'] == 'no_support' and empty['g00'] is None


def test_sensitivity_weights_actual_retained_positions():
    keep = np.array([[True, True, True], [True, False, False]])
    change = np.zeros((2, 3, 2, 3, 3))
    change[0, :, 1] = 4.
    change[1, :, 0] = 12.
    total, count = report.directed_sums(change.reshape(6, 18), keep)
    row, _, _ = report.block_effect(total, count, 'different')
    assert row['target_positions_per_cell'] == 4
    assert row['g00'] == 10.
