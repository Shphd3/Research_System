import numpy as np
import pytest
import torch

import v15_function as q


@pytest.mark.parametrize(('rows', 'rank', 'expected'), [
    ([], 0, [2., 3., 4.]),
    ([[0., 0., 0.]], 0, [2., 3., 4.]),
    ([[1., 0., 0.], [4., 0., 0.]], 1, [0., 3., 4.]),
    ([[1., 0., 0.], [1., 1., 0.]], 2, [0., 0., 4.]),
])
def test_projection_zero_collinear_and_independent(rows, rank, expected):
    basis, spectrum = q.orthonormal_rows(torch.tensor(rows, dtype=torch.float64).reshape(-1, 3))
    assert len(basis) == rank and len(spectrum) == len(rows)
    params = (torch.nn.Parameter(torch.tensor([2., 3.])), torch.nn.Parameter(torch.tensor([4.])))
    norms = q.project_write(params, torch.zeros(3, dtype=torch.float64), basis)
    torch.testing.assert_close(q.flatten(params), torch.tensor(expected, dtype=torch.float64), rtol=0, atol=1e-12)
    assert norms[-1] <= 1e-12


def test_gradient_counts_shuffle_and_conditional_rare_loss():
    weight = torch.nn.Parameter(torch.tensor([[.3, -.1, .2, -.3], [.2, .1, -.2, .3]], dtype=torch.float64))
    x = torch.arange(12, dtype=torch.float64).reshape(6, 2) / 10
    y = torch.tensor([[2, 0, 3, 1, 3, 0]])
    cluster = torch.tensor([[0, 3, 0, 1, 2, 2]])
    tail = torch.tensor([False, False, True, True])
    rare = tail[y.flatten()]
    rng = lambda: torch.Generator().manual_seed(15)
    shuffled, common = q.sample_controls(rare, cluster.flatten(), rng())
    assert shuffled.bincount(minlength=4).tolist() == [2, 0, 1, 0]
    assert len(common.unique()) == 3 and not rare[common].any()
    grads, counts, calls = q.batch_gradients((x @ weight).unsqueeze(0), y, cluster, tail, (weight,), rng())
    assert counts == dict(old_ffn=[2, 0, 1, 0], shuffled=[2, 0, 1, 0], pooled=[3], common_random=[3], rare_within=[3])
    assert calls == dict(old_ffn=[1, 0, 1, 0], shuffled=[1, 0, 1, 0], pooled=[0], common_random=[1], rare_within=[1])
    def gradient(loss):
        return torch.autograd.grad(loss, weight)[0].flatten()
    logits = x @ weight
    torch.testing.assert_close(grads['pooled'][0], gradient(torch.nn.functional.cross_entropy(logits[rare], y.flatten()[rare], reduction='sum')))
    torch.testing.assert_close(grads['shuffled'].sum(0), grads['pooled'][0])
    logits = x @ weight
    torch.testing.assert_close(grads['common_random'][0], gradient(torch.nn.functional.cross_entropy(logits[common], y.flatten()[common], reduction='sum')))
    logits = x[rare] @ weight
    within = torch.nn.functional.cross_entropy(logits[:, 2:], y.flatten()[rare] - 2, reduction='sum')
    torch.testing.assert_close(grads['rare_within'][0], gradient(within))
    assert weight.grad is None


def test_projection_changes_parameter_write_without_touching_adam():
    param = torch.nn.Parameter(torch.tensor([1., 2.]))
    optimizer = torch.optim.AdamW([param], lr=.05, weight_decay=0.)
    before = q.flatten((param,))
    param.square().sum().backward()
    optimizer.step()
    state = {key: val.clone() for key, val in optimizer.state[param].items()}
    ordinary = param.detach().clone()
    q.project_write((param,), before, torch.tensor([[1., 0.]], dtype=torch.float64))
    assert param[0] == 1. and param[1] == ordinary[1] and param[0] != ordinary[0]
    torch.testing.assert_close(optimizer.state[param], state, atol=0, rtol=0)


def test_brackets_and_paired_excess_differences():
    counts = np.ones((4, len(q.nr.BUCKETS)), dtype=np.int64)
    base = np.full((4, *counts.shape), 10.)
    rates = [base - rate for rate in q.match.RATES]
    candidates = [base - value for value in (.375, .625, .5, -.25, .5)]
    panel = np.stack(rates + candidates, axis=1)
    matches = q.fit_matches(panel[:, :, :2], counts[:2])
    assert matches['old_ffn']['right_weight'] == .5
    assert not matches['common_random']['matched']
    panel[:, q.POLICIES.index('old_ffn'), 2:] -= .25
    panel[:, q.POLICIES.index('shuffled'), 2:] -= .125
    assert q.fit_matches(panel[:, :, :2], counts[:2]) == matches
    rows = {(r['policy'], r['reference'], r['contrast'], r['bucket']): r
            for r in q.paired_rows(panel[:, :, 2:], counts[2:], matches, draws=16)}
    for bucket in q.nr.BUCKETS:
        row = rows['old_ffn', 'shuffled', 'matched_excess_difference', bucket]
        assert (row['point'], row['lower'], row['upper'], row['n']) == (-.125, -.125, -.125, 2)
        assert rows['old_ffn', 'pooled', 'matched_excess_difference', bucket]['point'] == -.25
        assert ('common_random', 'interpolated_ordinary', 'nll_difference', bucket) not in rows
