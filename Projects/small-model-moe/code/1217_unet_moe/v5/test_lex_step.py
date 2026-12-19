from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import lex_pairs
import lex_step
from sae_step import Cache, Stepper
from test_lex_pairs import fixture


def test_frozen_six_cells_keep_rows_and_hide_labels_and_future():
    train, index, groups, counts, assignment = fixture()
    lines = np.arange(len(train))
    records = lex_pairs.candidate_records(train, lines, groups, 60)
    cells = lex_pairs.candidate_cells(records, assignment)
    picked, _ = lex_pairs.sample_sextuples(records, cells, 2, 1, len(train), np.random.default_rng(8))
    splits = lex_pairs.make_splits(picked, train, index, groups, counts, 60)
    lex_pairs.verify_samples(splits, train, index, groups, counts, lines, assignment, 2, 1, 60)
    for fold, name in enumerate(lex_pairs.SPLITS):
        split = splits[name]
        np.testing.assert_array_equal(split['line'], picked[:, 0, fold, :].reshape(-1) >> 8)
        np.testing.assert_array_equal(split['index'], index[split['line']])
        np.testing.assert_array_equal(2 * split['block'] + split['repeated'], np.arange(4))
        original = train[split['line']]
        words, pos, target = lex_step.prefix_batch(original, split['pos'], 'cpu')
        np.testing.assert_array_equal(target.numpy(), split['target'])
        changed = original.copy()
        for i, p in enumerate(pos.tolist()):
            np.testing.assert_array_equal(words[i, :p + 1], original[i, :p + 1])
            changed[i, p + 1:] = 713
        other_words, other_pos, other_target = lex_step.prefix_batch(changed, split['pos'], 'cpu')
        torch.testing.assert_close(words, other_words, atol=0, rtol=0)
        torch.testing.assert_close(pos, other_pos, atol=0, rtol=0)
        assert not torch.equal(target, other_target)

        def cache(seen, positions):
            torch.testing.assert_close(seen, words, atol=0, rtol=0)
            value = seen[:, :1].float()
            placeholder = seen[torch.arange(len(positions)), positions + 1]
            return Cache(value, value, value, None, positions, placeholder, value, value, value)

        stepper = SimpleNamespace(cache=cache)
        kept = lex_step.lexical_cache(stepper, words, pos, target)
        relabeled = lex_step.lexical_cache(stepper, other_words, other_pos, other_target)
        torch.testing.assert_close(kept.q, relabeled.q, atol=0, rtol=0)
        torch.testing.assert_close(kept.target, target, atol=0, rtol=0)
        torch.testing.assert_close(relabeled.target, other_target, atol=0, rtol=0)


class BinaryRead(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2), requires_grad=False)

    def forward(self, rows):
        score = rows[:, :2] @ self.weight
        logits = torch.stack((score, torch.zeros_like(score)), dim=-1)
        nll = F.cross_entropy(logits, rows[:, 2].long(), reduction='none')
        return dict(nll=nll, pair=(score > 0).long(), margin=score.abs())


def test_directed_mean_gradients_and_real_update_scalars():
    stepper = object.__new__(Stepper)
    stepper._last = BinaryRead()
    stepper.device = torch.device('cpu')
    stepper.groups = {'qk': ('weight',)}
    fit = torch.tensor([[1., 0., 0.], [3., 0., 0.], [0., 1., 0.], [0., 3., 0.]])
    source = fit[:, [1, 0, 2]].clone()
    source[2:, 2] = 1
    target = torch.tensor([[1., 0., 0.], [1., 0., 1.], [0., 1., 0.], [0., 1., 1.]])
    etas = (0., .03, .2)
    result = lex_step.measure_group(stepper, fit, source, target, 'qk', 2, 2, etas)
    np.testing.assert_allclose(result['fit_grad_norm'], [1., 1.])
    np.testing.assert_allclose(result['source_grad_norm'], [1., 1.])
    np.testing.assert_allclose(result['fit_cosine'], np.eye(2))
    np.testing.assert_allclose(result['source_fit_cosine'], [[0., 1.], [-1., 0.]])
    np.testing.assert_allclose(result['applied_norm'], [etas, etas])
    np.testing.assert_array_equal(result['improvement'][:, 0], np.zeros((2, 4)))
    np.testing.assert_array_equal(result['switched'][:, 0], np.zeros((2, 4), dtype=bool))
    for i, unit in enumerate(torch.tensor([[0., 1.], [-1., 0.]])):
        for j, eta in enumerate(etas):
            reference = BinaryRead()
            with torch.no_grad():
                reference.weight.copy_(eta * unit)
            native = reference(target)
            own = reference(source[2 * i:2 * i + 2])
            baseline = stepper._last(target)
            np.testing.assert_allclose(result['improvement'][i, j], baseline['nll'] - native['nll'])
            np.testing.assert_array_equal(result['pair'][i, j], native['pair'])
            np.testing.assert_array_equal(result['switched'][i, j], baseline['pair'] != native['pair'])
            np.testing.assert_allclose(result['source_self_improvement'][i, j], np.log(2.) - own['nll'])
    np.testing.assert_array_equal(result['parameter_names'], ['weight'])
    assert result['parameter_count'] == 2 and result['parameter_norm'] == 0.
    torch.testing.assert_close(stepper._last.weight, torch.zeros(2), atol=0, rtol=0)


def test_cosines_renormalize_524288_dimensional_directions_and_keep_zero_rows():
    width = 524288
    even = torch.ones(width, dtype=torch.float32)
    alternating = even.clone()
    alternating[1::2] = -1
    zero = torch.zeros_like(even)
    fit = torch.stack((even / width**.5, alternating / width**.5, zero))
    # Introduce a known radial error in the stored direction.
    fit[0].mul_(1.0001)
    source = torch.stack(((even - 2 * alternating) / (5 * width)**.5, zero, -even / width**.5))
    before = fit.clone(), source.clone()
    actual = lex_step.direction_cosines(fit, source)
    torch.testing.assert_close(actual['fit_cosine_fp32'], fit @ fit.T, atol=0, rtol=0)
    torch.testing.assert_close(actual['source_fit_cosine_fp32'], source @ fit.T, atol=0, rtol=0)
    torch.testing.assert_close(actual['fit_cosine'].diag(), torch.tensor([1., 1., 0.], dtype=torch.float64),
                               atol=3e-6, rtol=0)

    def reference(rows):
        data = rows.numpy().astype(np.float64)
        norms = np.sqrt(np.square(data).sum(axis=1))
        unit = data.copy()
        nonzero = norms != 0
        unit[nonzero] /= norms[nonzero, None]
        return unit, norms

    fit_unit, fit_norm = reference(fit)
    assert fit_norm[0] ** 2 - 1 > 3e-6
    source_unit, source_norm = reference(source)
    for key, expected in (('fit_cosine', fit_unit @ fit_unit.T),
                          ('source_fit_cosine', source_unit @ fit_unit.T),
                          ('fit_direction_norm_fp64', fit_norm), ('source_direction_norm_fp64', source_norm)):
        assert actual[key].dtype == torch.float64
        np.testing.assert_allclose(actual[key].numpy(), expected, atol=1e-10, rtol=0)
    assert not actual['fit_cosine'][2].any()
    assert not actual['source_fit_cosine'][1].any() and not actual['source_fit_cosine'][:, 2].any()
    torch.testing.assert_close((fit, source), before, atol=0, rtol=0)
