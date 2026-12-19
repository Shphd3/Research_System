"""CPU unit tests for expert_spectrum.reshape_contrast."""
from __future__ import annotations

import math

import pytest
import torch

from expert_spectrum import reshape_contrast

ALL_MODES = ("white", "boost", "row", "identity")


def _ref_reshape_contrast(
    grad: torch.Tensor,
    axis: int,
    mode: str,
    ridge: float = 0.03,
    steps: int = 6,
) -> torch.Tensor:
    ax = axis + grad.ndim if axis < 0 else axis
    if mode == "identity":
        return grad.detach().clone()

    moved = grad.detach().movedim(ax, 0)
    shape = moved.shape
    e = shape[0]
    g = moved.reshape(e, -1).to(torch.float64)
    m = g.mean(dim=0, keepdim=True)
    d = g - m
    h = d @ d.T
    s = torch.trace(h)
    eye = torch.eye(e, dtype=torch.float64)
    t = h / max(float(s.item()), 1e-30) + (ridge / e) * eye

    if mode == "white":
        a = t / torch.trace(t)
        y = a.clone()
        z = eye.clone()
        for _ in range(steps):
            w = 0.5 * (3.0 * eye - z @ y)
            y = y @ w
            z = w @ z
        dt = z @ d
    elif mode == "boost":
        dt = t @ d
    elif mode == "row":
        dt = d / torch.sqrt(torch.diag(t)).unsqueeze(1)
    else:
        raise ValueError(mode)

    d_out = dt - dt.mean(dim=0, keepdim=True)
    out_e = d_out.square().sum()
    scale = math.sqrt(float(s.item()) / max(float(out_e.item()), 1e-30))
    out = m + d_out * scale
    return out.reshape(shape).movedim(0, ax).to(dtype=grad.dtype)


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize(
    "shape,axis",
    [
        ((4, 16), 0),
        ((3, 4, 10), 1),
        ((2, 5, 6, 4), -1),
        ((2, 6, 5), -2),
        ((4,), 0),
    ],
)
def test_reference_match_axes_mean_and_energy_preservation(
    mode: str, shape: tuple[int, ...], axis: int
) -> None:
    gen = torch.Generator().manual_seed(101 + len(shape) * 13 + axis)
    grad = torch.randn(shape, generator=gen, dtype=torch.float32) * 2.0 + 0.5
    grad_orig = grad.clone()

    out = reshape_contrast(grad, axis=axis, mode=mode, ridge=0.03, steps=6)
    ref = _ref_reshape_contrast(grad, axis=axis, mode=mode, ridge=0.03, steps=6)

    assert out.shape == grad.shape
    assert out.dtype == grad.dtype
    assert out.device == grad.device
    assert not out.requires_grad
    assert torch.equal(grad, grad_orig), "Input must not be mutated"
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)

    # Exact preservation of expert mean M, difference Frobenius norm, and total Frobenius norm.
    ax = axis + grad.ndim if axis < 0 else axis
    m_in = grad.mean(dim=ax, keepdim=True)
    m_out = out.mean(dim=ax, keepdim=True)
    assert torch.allclose(m_out, m_in, atol=1e-5)
    d_in = grad - m_in
    d_out = out - m_out
    assert torch.allclose(d_out.norm(), d_in.norm(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(out.norm(), grad.norm(), atol=1e-5, rtol=1e-5)


def test_white_newton_schulz_matches_eigh_and_spectral_direction_ordering() -> None:
    # Construct E=4, N=32 with two orthogonal difference directions: strong (sigma=10) vs weak (sigma=1).
    e, n = 4, 32
    gen = torch.Generator().manual_seed(202)
    # Orthonormal basis in R^4 orthogonal to 1: u1, u2.
    u1 = torch.tensor([1.0, -1.0, 0.0, 0.0]) / math.sqrt(2.0)
    u2 = torch.tensor([0.0, 0.0, 1.0, -1.0]) / math.sqrt(2.0)
    q_n, _ = torch.linalg.qr(torch.randn(n, 3, generator=gen))
    v_mean, v1, v2 = q_n[:, 0], q_n[:, 1], q_n[:, 2]

    sigma1, sigma2 = 10.0, 1.0
    m_vec = 3.0 * v_mean.unsqueeze(0)
    d_mat = sigma1 * torch.outer(u1, v1) + sigma2 * torch.outer(u2, v2)
    grad = m_vec + d_mat

    def weak_share(x: torch.Tensor) -> float:
        d = x - x.mean(dim=0, keepdim=True)
        e_weak = (d @ v2).square().sum().item()
        e_total = d.square().sum().item()
        return e_weak / e_total

    orig_share = weak_share(grad)
    out_id = reshape_contrast(grad, axis=0, mode="identity")
    out_white = reshape_contrast(grad, axis=0, mode="white", ridge=0.03, steps=6)
    out_boost = reshape_contrast(grad, axis=0, mode="boost", ridge=0.03, steps=6)

    white_share = weak_share(out_white)
    boost_share = weak_share(out_boost)
    assert math.isclose(weak_share(out_id), orig_share, rel_tol=1e-6)
    # white boosts weak spectral direction; boost suppresses it.
    assert white_share > orig_share * 5.0
    assert boost_share < orig_share * 0.1
    assert boost_share < orig_share < white_share

    # With sufficient steps, Newton-Schulz white matches exact eigh T^{-1/2} D.
    out_white_hi = reshape_contrast(grad, axis=0, mode="white", ridge=0.03, steps=16)
    h = d_mat.double() @ d_mat.double().T
    s = torch.trace(h)
    t = h / s + (0.03 / e) * torch.eye(e, dtype=torch.float64)
    evals, evecs = torch.linalg.eigh(t)
    t_inv_sqrt = (evecs * evals.rsqrt().unsqueeze(0)) @ evecs.T
    d_eigh = t_inv_sqrt @ d_mat.double()
    d_eigh = d_eigh - d_eigh.mean(dim=0, keepdim=True)
    d_eigh = d_eigh * math.sqrt(float(s.item()) / float(d_eigh.square().sum().item()))
    g_eigh = (m_vec.double() + d_eigh).float()
    assert torch.allclose(out_white_hi, g_eigh, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("mode", ALL_MODES)
def test_permutation_equivariance_along_expert_axis(mode: str) -> None:
    gen = torch.Generator().manual_seed(303)
    grad = torch.randn(2, 5, 12, generator=gen)
    perm = torch.tensor([3, 0, 4, 1, 2])

    out = reshape_contrast(grad, axis=1, mode=mode, ridge=0.05, steps=6)
    out_perm = reshape_contrast(grad[:, perm, :], axis=1, mode=mode, ridge=0.05, steps=6)
    assert torch.allclose(out_perm, out[:, perm, :], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mode", ALL_MODES)
def test_zero_and_identical_expert_gradients_and_no_autograd(mode: str) -> None:
    # 1. All zeros.
    zeros = torch.zeros(4, 16, requires_grad=True)
    out_z = reshape_contrast(zeros, axis=0, mode=mode)
    assert not out_z.requires_grad
    assert torch.isfinite(out_z).all() and torch.equal(out_z, torch.zeros(4, 16))

    # 2. Identical gradients across all experts -> preserved exactly (D == 0).
    base = torch.randn(1, 16, generator=torch.Generator().manual_seed(404))
    ident = base.expand(4, 16).clone().requires_grad_(True)
    out_i = reshape_contrast(ident, axis=0, mode=mode)
    assert not out_i.requires_grad
    assert torch.isfinite(out_i).all()
    assert torch.allclose(out_i, ident.detach(), atol=1e-6)

    # 3. Normal grad with requires_grad=True still returns detached non-differentiable tensor.
    g_req = torch.randn(4, 16, generator=torch.Generator().manual_seed(405), requires_grad=True)
    out_r = reshape_contrast(g_req, axis=0, mode=mode)
    assert not out_r.requires_grad and out_r.grad_fn is None
    # Mutating output does not mutate input (including identity).
    g_snap = g_req.detach().clone()
    out_r.zero_()
    assert torch.equal(g_req.detach(), g_snap)


@pytest.mark.parametrize("mode", ALL_MODES)
def test_non_contiguous_bf16_and_autocast(mode: str) -> None:
    gen = torch.Generator().manual_seed(505)
    raw = torch.randn(8, 4, 12, generator=gen)
    # Non-contiguous transposed + strided view with expert axis at dim=1 (length 4).
    view = raw.transpose(0, 2)[::2, :, 1::2]
    assert not view.is_contiguous()
    view_orig = view.clone()

    out_nc = reshape_contrast(view, axis=1, mode=mode, ridge=0.03, steps=6)
    out_c = reshape_contrast(view.contiguous(), axis=1, mode=mode, ridge=0.03, steps=6)
    assert torch.equal(view, view_orig)
    assert out_nc.shape == view.shape and out_nc.dtype == view.dtype
    assert torch.allclose(out_nc, out_c, atol=1e-6)

    # BF16 input under CPU BF16 autocast preserves dtype, finiteness, and FP32 accuracy.
    bf_in = view.to(torch.bfloat16)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf = reshape_contrast(bf_in, axis=1, mode=mode, ridge=0.03, steps=6)
    assert out_bf.dtype == torch.bfloat16 and out_bf.shape == bf_in.shape
    assert torch.isfinite(out_bf).all()
    ref_bf = _ref_reshape_contrast(bf_in, axis=1, mode=mode, ridge=0.03, steps=6)
    assert torch.allclose(out_bf.float(), ref_bf.float(), atol=5e-2, rtol=5e-2)

    # FP16 and FP64 round-trip dtypes.
    for dt in (torch.float16, torch.float64):
        x = raw.to(dt)
        y = reshape_contrast(x, axis=1, mode=mode)
        assert y.dtype == dt and y.shape == x.shape and torch.isfinite(y).all()


def test_validation_errors() -> None:
    g = torch.randn(4, 8)
    with pytest.raises(TypeError):
        reshape_contrast([[1.0, 2.0], [3.0, 4.0]], axis=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        reshape_contrast(torch.ones(4, 8, dtype=torch.int64), axis=0)
    with pytest.raises(ValueError):
        reshape_contrast(torch.tensor(1.0), axis=0)
    with pytest.raises(TypeError):
        reshape_contrast(g, axis=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        reshape_contrast(g, axis=2)
    with pytest.raises(ValueError):
        reshape_contrast(g, axis=-3)
    with pytest.raises(ValueError):
        reshape_contrast(torch.randn(1, 8), axis=0)  # E < 2
    with pytest.raises(ValueError):
        reshape_contrast(g, axis=0, mode="unknown")
    for bad_ridge in (0.0, -0.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            reshape_contrast(g, axis=0, ridge=bad_ridge)  # type: ignore[arg-type]
    for bad_steps in (0, -2, True, 2.5):
        with pytest.raises(ValueError):
            reshape_contrast(g, axis=0, steps=bad_steps)  # type: ignore[arg-type]
