from contextlib import nullcontext

import pytest
import torch
from torch.nn import functional as F

from e16_nested import NESTED_MODES, delta_weights, nested_read


def fixture(dtype):
    rng = torch.Generator().manual_seed(121816)
    tensors = [torch.randn(2, 2, 6, 4, generator=rng, dtype=dtype) for _ in range(4)]
    groups = torch.randint(4, (2, 6), generator=rng)
    groups[0] = torch.tensor([0, 0, 1, 1, 0, 2])
    return *tensors, groups


def reference(q, k0, k1, groups, mode):
    """Compute the final distribution directly on each short causal prefix."""
    batches = []
    for b in range(q.shape[0]):
        heads = []
        for h in range(q.shape[1]):
            rows = []
            for t in range(q.shape[2]):
                group = groups[b, :t + 1]
                scores = [(key[b, h, :t + 1] @ q[b, h, t]) / q.shape[-1] ** .5 for key in (k0, k1)]
                p0, p1 = (score.softmax(0) for score in scores)
                if mode == 'free':
                    final = p1
                else:
                    mass, within = (p0, scores[1]) if mode == 'within' else (p1, scores[0])
                    entries = []
                    for s in range(t + 1):
                        same = group == group[s]
                        conditional = (within[s] - within[same].logsumexp(0)).exp()
                        entries.append(mass[same].sum() * conditional)
                    final = torch.stack(entries)
                rows.append(F.pad(final - p0, (0, q.shape[2] - t - 1)))
            heads.append(torch.stack(rows))
        batches.append(torch.stack(heads))
    return torch.stack(batches)


@pytest.mark.parametrize('mode', NESTED_MODES)
def test_double_values_and_backward_match_independent_prefix_reference(mode):
    q, k0, k1, v, groups = fixture(torch.float64)
    leaves = [x.requires_grad_() for x in (q, k0, k1, v)]
    expected = reference(q, k0, k1, groups, mode)
    actual = delta_weights(q, k0, k1, groups, mode)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(actual.sum(-1), torch.zeros_like(actual[..., 0]), atol=1e-12, rtol=0.)
    assert not actual.triu(diagonal=1).any()
    base = F.scaled_dot_product_attention(q, k0, v, is_causal=True)
    target = base + expected @ v
    observed = nested_read(q, k0, k1, v, groups, mode)
    torch.testing.assert_close(observed, target, atol=1e-12, rtol=1e-12)
    observed_grad = torch.autograd.grad((observed * v.detach()).sum(), leaves)
    expected_grad = torch.autograd.grad((target * v.detach()).sum(), leaves)
    for gradient, direct in zip(observed_grad, expected_grad, strict=True):
        assert torch.isfinite(gradient).all() and gradient.count_nonzero()
        torch.testing.assert_close(gradient, direct, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize('mode', NESTED_MODES)
@pytest.mark.parametrize('precision', ('float32', 'bfloat16', 'autocast'))
def test_zero_correction_is_native_and_keeps_private_gradient(mode, precision):
    q, k0, _, v, groups = fixture(torch.bfloat16 if precision == 'bfloat16' else torch.float32)
    k1 = k0.clone().requires_grad_()
    context = torch.autocast('cpu', dtype=torch.bfloat16) if precision == 'autocast' else nullcontext()
    with context:
        delta = delta_weights(q, k0, k1, groups, mode)
        assert delta.dtype == torch.float32 and not delta.any()
        expected = F.scaled_dot_product_attention(q, k0, v, is_causal=True)
        actual = nested_read(q, k0, k1, v, groups, mode)
    torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
    gradient, = torch.autograd.grad(actual.float().square().sum(), k1)
    assert torch.isfinite(gradient).all() and gradient.count_nonzero()


@pytest.mark.parametrize('mode', ('within', 'between'))
def test_populated_groups_survive_global_underflow_and_empty_groups_are_finite(mode):
    q = torch.ones(1, 1, 4, 1, requires_grad=True)
    groups = torch.tensor([[0, 0, 2, 2]])
    high = [0., 0., -1000., -1001.]
    low = [-1000., -1000., 0., -4.]
    native, changed = (low, high) if mode == 'within' else (high, low)
    k0, k1 = (torch.tensor(values).reshape_as(q).requires_grad_() for values in (native, changed))
    delta = delta_weights(q, k0, k1, groups, mode)
    expected = reference(q.double(), k0.double(), k1.double(), groups, mode).float()
    torch.testing.assert_close(delta, expected, atol=2e-7, rtol=1e-6)
    p0 = (q[0, 0, -1] @ k0[0, 0].T).softmax(-1)
    final = p0 + delta[0, 0, -1]
    torch.testing.assert_close(final[2:], torch.tensor([0., -1.]).softmax(0), atol=2e-7, rtol=0.)
    gradients = torch.autograd.grad((delta * torch.arange(4)).sum(), (q, k0, k1))
    assert all(torch.isfinite(g).all() for g in gradients)
    assert gradients[2 if mode == 'within' else 1].count_nonzero()


@pytest.mark.parametrize('mode', NESTED_MODES)
def test_future_values_and_new_future_group_do_not_change_prefix(mode):
    q, k0, k1, v, groups = fixture(torch.float64)
    prefix = 3
    output = nested_read(q, k0, k1, v, groups, mode)
    changed = [tensor.clone() for tensor in (q, k0, k1, v)]
    for tensor in changed:
        tensor[..., prefix:, :] += 50.
    changed_groups = groups.clone()
    changed_groups[:, prefix:] = 3
    changed_output = nested_read(*changed, changed_groups, mode)
    short = nested_read(*(tensor[..., :prefix, :] for tensor in (q, k0, k1, v)), groups[:, :prefix], mode)
    for actual in (changed_output[..., :prefix, :], short):
        torch.testing.assert_close(actual, output[..., :prefix, :], atol=1e-12, rtol=1e-12)


def test_within_is_invariant_to_group_shifts_and_leaves_singletons_unchanged():
    q = torch.ones(1, 1, 4, 1, dtype=torch.float64)
    k0 = torch.tensor([1., 0., -1., 2.], dtype=q.dtype).reshape_as(q)
    k1 = torch.tensor([2., -1., 3., -2.], dtype=q.dtype).reshape_as(q)
    groups = torch.tensor([[0, 1, 0, 2]])
    shift = torch.tensor([1000., -1000., 1000., 500.], dtype=q.dtype).reshape_as(q)
    delta = delta_weights(q, k0, k1, groups, 'within')
    shifted = delta_weights(q, k0, k1 + shift, groups, 'within')
    torch.testing.assert_close(delta, shifted, atol=1e-13, rtol=1e-13)
    assert not delta[..., [1, 3]].any()
    assert delta[..., [0, 2]].count_nonzero()
    torch.testing.assert_close(delta[..., 0], -delta[..., 2], atol=1e-13, rtol=1e-13)
