import numpy as np
import pytest

import lex_report as report


def test_four_cells_share_the_no_switch_denominator_and_sign():
    change = np.broadcast_to(np.array([[4., 1.], [2., 7.]])[None, :, None, :, None], (3, 2, 3, 2, 4)).copy()
    switches = np.zeros_like(change, dtype=bool)
    change[0, 0, 1, 0, 1] = 100
    switches[0, 1, 1, 0, 1] = True
    cells, count, first, repeat, d = report.four_cells(change, switches, True)
    np.testing.assert_array_equal(count[0, 1], [3, 4])
    np.testing.assert_array_equal(cells[0, :, 1], [[4, 1], [2, 7]])
    np.testing.assert_array_equal(first, np.full((3, 3), 2.))
    np.testing.assert_array_equal(repeat, np.full((3, 3), 6.))
    np.testing.assert_array_equal(d, np.full((3, 3), 4.))
    main = next(report.effect_rows(cells, count, first, repeat, d))
    assert main['block_pairs'] == 6 and main['first_positions'] == 23
    assert main['D_lo'] == main['D_hi'] == 4
    switches[0, 1, 1, 0] = True
    _, count, first, _, d = report.four_cells(change, switches, True)
    assert count[0, 1, 0] == 0 and np.isnan(first[0, 1]) and np.isnan(d[0, 1])


def test_directed_folds_and_pca_exclude_both_endpoint_folds():
    b, n = 12, 3
    rng = np.random.default_rng(3)
    shape = (2 * b * n, 20)
    fit = {key: rng.normal(size=shape) for key in ('F', 'G')}
    fit.update({key: np.zeros(shape[0]) for key in ('pos', 'nll', 'target_count', 'token_count', 'token_repeated')})
    fit.update(sae_values=np.zeros((shape[0], 16)), pair_nll=np.zeros((shape[0], 6)))
    views = dict(hidden=fit['G'], scores=fit['F'], sae=fit['F'], random=fit['G'])
    directional = rng.normal(size=(2 * b, 2 * b))
    group = dict(fit_cosine=np.eye(2 * b), source_fit_cosine=directional, fit_grad_norm=np.ones(2 * b))
    design, names, _, centers, bases, train, test = report.transfer_design(fit, views, group, 'G', b, n)
    np.testing.assert_array_equal(test.sum(0), ~np.eye(b, dtype=bool))
    assert len(train) == 21
    for k, (a, c, _, _) in enumerate(report.blocks(b)):
        held = np.isin(np.arange(b) % 6, [a, c])
        assert not train[k][held].any() and not train[k][:, held].any()
        expected = fit['G'][np.repeat(~held, 2 * n)]
        np.testing.assert_allclose(centers[k], expected.mean(0))
        np.testing.assert_allclose(bases[k].T @ bases[k], np.eye(16), atol=1e-12)
    np.testing.assert_allclose(design[0, ..., names.index('source_fit')], report.contrast(directional, b))


def test_transfer_oof_recovers_sign_and_rejects_overlapping_test_folds():
    b = 12
    rng = np.random.default_rng(3)
    signal = rng.normal(size=(b, b, 2))
    splits = list(report.blocks(b))
    train, test = (np.stack([split[k] for split in splits]) for k in (2, 3))
    design = np.broadcast_to(np.stack((signal, np.ones_like(signal)), axis=-1), (len(train), b, b, 2, 2))
    models = dict(simple=[1], signal=[0, 1])
    pred, active = report.transfer_oof(design, 2 * signal, models, train, test)
    metrics = {row['predictor']: row for row in report.transfer_metrics(2 * signal, pred)}
    assert metrics['signal']['delta_r2_simple'] > .9 and metrics['signal']['sign_hit'] > .95
    assert metrics['signal']['gain'] > 0 and (active[:, 1] == 1).all()
    test[1] |= test[0]
    with pytest.raises(AssertionError):
        report.transfer_oof(design, 2 * signal, models, train, test)


def test_prefix_classification_uses_only_visible_inputs_and_generalizes():
    b, n = 12, 4
    labels = np.tile(np.repeat([-1, 1], n), b)
    hidden = np.zeros((len(labels), 16))
    hidden[:, 0] = labels
    scores = np.column_stack((labels, -labels))
    rows = dict(F=hidden, scores=scores, pos=np.full(len(labels), 16), token_count=np.ones(len(labels)),
                token_repeated=labels > 0)
    for key in ('sae', 'random'):
        rows[key + '_idx'] = np.tile([0, 1], (len(labels), 1))
        rows[key + '_values'] = np.column_stack((labels > 0, labels < 0)).astype(float)
    fit = report.prefix_views(rows, 'F')
    hidden_target = hidden.copy()
    hidden_target[:, 0] *= 2
    target = report.prefix_views(dict(rows, F=hidden_target, target=np.arange(len(labels)), nll=-labels), 'F')
    pred, fold, centers, _ = report.prefix_oof(fit, target, labels, labels, b, n)
    results = {x['predictor']: x for x in report.classification_metrics(labels, pred, b, n)}
    assert results['hidden']['accuracy'] == results['pca']['auc'] == results['simple_sae']['pair_accuracy'] == 1
    np.testing.assert_array_equal(fold, np.repeat(np.arange(b) % 6, 2 * n))
    np.testing.assert_array_equal(centers, np.zeros_like(centers))


def test_constant_half_correlation_is_undefined_and_uses_common_pair_indices():
    change = np.ones((6, 2, 6, 2, 5))
    stats, order, residual = report.half_reliability(change, 19)
    assert len(stats) == 100 and all(row['pearson'] is None for row in stats)
    assert all((row['first_half'], row['second_half']) == (2, 3) for row in stats)
    np.testing.assert_array_equal(np.sort(order, axis=-1), np.broadcast_to(np.arange(5), order.shape))
    assert not residual.any()
