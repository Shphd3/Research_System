import math

import numpy as np
import pytest
import torch

import e1_retention as retention


def score(logits, target):
    common = torch.tensor([True, True, False, False])
    classes = tuple(mask.nonzero(as_tuple=True)[0] for mask in (common, ~common))
    values = retention.decompose(logits, target, common, classes)
    retention.check_components(values.numpy())
    return values


def test_decomposition_matches_direct_group_and_conditional_nll():
    logits = torch.tensor([[[0., 1., 1.5, -1.], [2., 0., 3., 1.]]])
    targets = torch.tensor([[0, 3]])
    values = score(logits, targets)
    probs = logits.softmax(-1)
    common = probs[..., :2].sum(-1)
    chosen = torch.stack((common[0, 0], probs[0, 1, 2:].sum()))[None]
    gold = probs.gather(-1, targets[..., None]).squeeze(-1)
    torch.testing.assert_close(values, torch.stack((-gold.log(), -chosen.log(), -(gold / chosen).log(), common)))
    torch.testing.assert_close(values[0], values[1] + values[2])


def test_extreme_tail_mass_keeps_the_conditional_prediction():
    logits = torch.tensor([[[1000., 999., -1000., -1001.], [0., 0., -1e8, -1e8]]])
    values = score(logits, torch.tensor([[3, 2]]))
    torch.testing.assert_close(values[2, 0], torch.tensor([math.log1p(math.exp(1.)), math.log(2.)]))
    assert torch.isfinite(values).all() and (values[1, 0] > 1900).all()
    assert values[3, 0].tolist() == [1., 1.]


def test_mass_only_change_and_paired_denominator():
    targets = torch.tensor([[2, 3]])
    baseline = torch.tensor([[[.3, .3, .3, .1], [.3, .3, .3, .1]]]).log()
    review = torch.tensor([[[.4, .4, .15, .05], [.4, .4, .15, .05]]]).log()
    start, final = (score(z, targets).numpy() for z in (baseline, review))
    np.testing.assert_allclose(final[2], start[2], atol=1e-7, rtol=0.)
    np.testing.assert_allclose(final[0] - start[0], math.log(2.), atol=2e-7, rtol=0.)
    np.testing.assert_allclose(final[1] - start[1], math.log(2.), atol=2e-7, rtol=0.)
    full = np.ones((1, 2), dtype=bool)
    masks = {key: full if key in ('all', 'tail', 'tail_first') else ~full for key in retention.nr.BUCKETS}
    counts = np.stack([masks[key].sum(-1) for key in retention.nr.BUCKETS], axis=-1)
    sums = np.stack([retention.nr.document_sums(block, masks) for block in (start, start, final)])
    rows = {(r['contrast'], r['metric'], r['bucket']): r
            for r in retention.paired_rows({}, sums, counts, np.zeros_like(counts), draws=16)}
    tail = rows['final_minus_mix', 'group_nll', 'tail']
    assert tail['n'] == 2 and tail['valid_draws'] == 16 and tail['common_target_fraction'] == 0.
    assert tail['point'] == tail['lower'] == tail['upper'] == pytest.approx(math.log(2.))
    assert rows['final_minus_mix', 'within_nll', 'tail']['point'] == pytest.approx(0., abs=1e-7)
    assert rows['mix_minus_start', 'nll', 'tail']['point'] == 0.
    empty = rows['final_minus_mix', 'nll', 'common']
    assert empty['point'] is None and empty['valid_draws'] == 0


def test_native_nll_archive_check_rejects_document_and_bucket_drift():
    shape = (2, len(retention.nr.BUCKETS))
    measured = np.ones(shape)
    counts = np.ones(shape, dtype=np.int64)
    levels = {(0, b): dict(n=2, nll_sum=2., nll=1.) for b in retention.nr.BUCKETS}
    assert retention.verify_nll(measured, measured.copy(), counts, levels, 0)['max_document_nll_sum_error'] == 0.
    shuffled = measured.copy()
    shuffled[:, 0] = [.9, 1.1]
    with pytest.raises(AssertionError):
        retention.verify_nll(measured, shuffled, counts, levels, 0)
    levels[0, 'all']['nll'] += .1
    with pytest.raises(AssertionError):
        retention.verify_nll(measured, measured, counts, levels, 0)
