import numpy as np
import pytest
import torch

import review_mass as mass


def test_decomposition_and_lowest_index_group_ties():
    logits = torch.tensor([[2., 3., 2., 3.], [0., 1., -2., 2.], [2., 5., 2., -2.]], dtype=torch.float64)
    target = torch.tensor([2, 3, 0])
    common = torch.tensor([0, 2])
    tail = torch.tensor([1, 3])
    actual = mass.token_metrics(logits, target, common, tail, torch.tensor([True, False, True]))
    prob = logits.softmax(-1)
    group = torch.stack((prob[0, common].sum(), prob[1, tail].sum(), prob[2, common].sum()))
    answer = prob[torch.arange(len(target)), target]
    torch.testing.assert_close(actual[0], -answer.log())
    torch.testing.assert_close(actual[1], -group.log())
    torch.testing.assert_close(actual[2], -(answer / group).log())
    torch.testing.assert_close(actual[3], torch.tensor([0., 1., 1.], dtype=logits.dtype))
    torch.testing.assert_close(actual[0], actual[1] + actual[2])


def test_extreme_logits_preserve_conditional_loss():
    logits = torch.tensor([[10000., -10000., -10000., -10000.], [1e30, 1e30, 1e30, 1e30]], dtype=torch.float64)
    actual = mass.token_metrics(logits, torch.tensor([1, 1]), torch.tensor([0, 2]), torch.tensor([1, 3]),
                                torch.tensor([False, False]))
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual[2], torch.full((2,), np.log(2), dtype=torch.float64))
    torch.testing.assert_close(actual[1], torch.tensor([20000. - np.log(2), np.log(2)], dtype=torch.float64))
    torch.testing.assert_close(actual[0], actual[1] + actual[2])


def test_score_panel_keeps_fp32_replay_separate_from_fp64_decomposition():
    held = np.array([[0, 1]], dtype=np.uint16)
    groups = np.array([0, 2, 1, 3])
    masks = mass.nt.data.test_masks(held, groups)
    logits = torch.tensor([[[10000., -10000., 10000., -10000.]]], dtype=torch.float32)
    sums, replay_nll = mass.score_panel(lambda _: logits, held, masks, groups, torch.device('cpu'))
    archived = -logits.log_softmax(-1)[..., 1].numpy()
    np.testing.assert_array_equal(replay_nll, mass.nr.document_sums(archived, masks))
    np.testing.assert_allclose(sums[0], sums[1] + sums[2], rtol=1e-12, atol=1e-10)
    assert abs(sums[0, 0, 0] - replay_nll[0, 0]) > mass.REPLAY_ATOL


def test_top1_check_rejects_cancelling_document_errors_and_csv_mismatch():
    counts = np.repeat(np.array([[1], [4]]), len(mass.nr.BUCKETS), axis=1)
    counts[:, -1] = 0
    archived = counts * 2.
    logged = {}
    for j, bucket in enumerate(mass.nr.BUCKETS):
        n = int(counts[:, j].sum())
        row = dict(n=str(n), documents='2' if n else '0', top1_nll_sum=str(2 * n),
                   top1_nll='2' if n else '', gate_agreement='1' if n else '')
        for i in range(4):
            row[f'route_available_{i}'] = str(i == 0)
            row[f'route_count_{i}'] = row[f'best_count_{i}'] = str(n if i == 0 else 0)
            row[f'prior_mean_{i}'] = row[f'posterior_mean_{i}'] = '1' if n and i == 0 else ''
            row[f'route_ce_mean_{i}'] = '2' if n and i == 0 else ''
        logged['a', 3, bucket] = row
    audit = mass.verify_top1(archived + 4e-6 * counts, archived, counts, logged, 'a', 3, 1)
    assert audit['max_abs_document_bucket_mean_error'] == pytest.approx(4e-6)
    assert mass.nr.BUCKETS[-1] not in audit['bucket_mean_errors']
    wrong = archived.copy()
    wrong[:, 0] += [6e-6, -6e-6]
    with pytest.raises(AssertionError):
        mass.verify_top1(wrong, archived, counts, logged, 'a', 3, 1)
    with pytest.raises(AssertionError):
        mass.verify_top1(archived, archived, counts, logged, 'a', 3, 4)
    logged['a', 3, 'all']['top1_nll_sum'] = '11'
    with pytest.raises(AssertionError):
        mass.verify_top1(archived, archived, counts, logged, 'a', 3, 1)


def test_pooled_weighting_and_paired_draws_match_manual_recount():
    counts = np.repeat(np.array([[1], [4], [0]]), len(mass.nr.BUCKETS), axis=1)
    counts[:, -1] = 0
    shape = (4, len(mass.METRICS), *counts.shape)
    zero = np.zeros(shape)
    final = zero.copy()
    final[:, 0, 0, 0] = [1, 3, 5, 7]
    final[:, 0, 1, 0] = 8
    other = final / 2
    panels = {('native', 'native'): zero, ('a', 'mix'): zero, ('a', 'final'): final,
              ('b', 'mix'): zero, ('b', 'final'): other}
    pooled = {key: values.mean(0) for key, values in panels.items()}
    rows = mass.summary_rows(dict(model='pooled', n_models=4), pooled, counts, dict(native=0, mix=1, final=2))
    selected, = (r for r in rows if (r['arm'], r['stage'], r['bucket']) == ('a', 'final', 'all'))
    assert (selected['n'], selected['documents'], selected['nll']) == (5, 2, 12 / 5)
    draws = 97
    sampled = np.random.default_rng(mass.nr.SEED).integers(3, size=(draws, 3))
    expected = [np.array([4., 8., 0.])[ids].sum() / counts[ids, 0].sum()
                for ids in sampled if counts[ids, 0].sum()]
    rows = list(mass.paired_rows(panels, ['a', 'b'], [('a', 'b'), ('b', 'a')], counts, draws))
    selected = {r['arm']: r for r in rows if r['base'] and r['contrast'] == 'final_minus_mix'
                and r['metric'] == 'nll' and r['bucket'] == 'all'}
    for arm, scale in (('a', .5), ('b', -.5)):
        row = selected[arm]
        assert row['point'] == pytest.approx(scale * 12 / 5) and row['valid_draws'] == len(expected)
        np.testing.assert_allclose([row['lower'], row['upper']], np.percentile(scale * np.array(expected), [2.5, 97.5]))
    assert all(r['point'] is None and r['valid_draws'] == 0 for r in rows if r['bucket'] == mass.nr.BUCKETS[-1])
