from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from stream_metric import dual_key, inverse_metric


def _unit_rows(batch, dim, dtype, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((batch, dim), generator=g, dtype=dtype)
    return F.normalize(x, p=2.0, dim=-1)


@pytest.mark.parametrize(
    "damping,steps,rel_tol",
    [
        (0.005, 14, 1e-12),
        (0.001, 14, 1e-6),
        (0.0005, 14, 1e-3),
        (0.0005, 16, 1e-12),
    ],
)
def test_inverse_metric_float64_matches_linalg_inv(damping, steps, rel_tol):
    d = 32
    x = _unit_rows(24, d, torch.float64, 101)
    cov = (x.T @ x) / x.shape[0]
    cov_before = cov.clone()

    p = inverse_metric(cov, damping=damping, steps=steps)
    ref = torch.linalg.inv(cov + damping * torch.eye(d, dtype=torch.float64))

    assert p.dtype == torch.float64
    assert p.shape == (d, d)
    assert torch.equal(cov, cov_before)
    assert torch.equal(p, p.T)

    rel_err = torch.linalg.norm(p - ref) / torch.linalg.norm(ref)
    assert rel_err.item() < rel_tol


def test_inverse_metric_float64_boundary_traces():
    d = 16
    # Zero covariance (trace = 0)
    cov_zero = torch.zeros((d, d), dtype=torch.float64)
    p_zero = inverse_metric(cov_zero, damping=0.001, steps=14)
    ref_zero = torch.eye(d, dtype=torch.float64) / 0.001
    rel_zero = torch.linalg.norm(p_zero - ref_zero) / torch.linalg.norm(ref_zero)
    assert rel_zero.item() < 1e-6

    # Rank-1 covariance at trace = 1.001
    v = _unit_rows(1, d, torch.float64, 102)
    cov_max = 1.001 * (v.T @ v)
    p_max = inverse_metric(cov_max, damping=0.001, steps=14)
    ref_max = torch.linalg.inv(cov_max + 0.001 * torch.eye(d, dtype=torch.float64))
    rel_max = torch.linalg.norm(p_max - ref_max) / torch.linalg.norm(ref_max)
    assert rel_max.item() < 1e-6


@pytest.mark.parametrize("damping,rel_tol", [(0.005, 1e-3), (0.001, 1e-3), (0.0005, 2e-3)])
def test_inverse_metric_float32_usable_accuracy(damping, rel_tol):
    d = 32
    x = _unit_rows(20, d, torch.float32, 201)
    cov = (x.T @ x) / x.shape[0]
    cov_before = cov.clone()

    p = inverse_metric(cov, damping=damping, steps=14)
    ref64 = torch.linalg.inv(
        cov.to(torch.float64) + damping * torch.eye(d, dtype=torch.float64)
    )

    assert p.dtype == torch.float32
    assert torch.isfinite(p).all()
    assert torch.equal(cov, cov_before)
    assert torch.equal(p, p.T)

    rel_err = torch.linalg.norm(p.to(torch.float64) - ref64) / torch.linalg.norm(ref64)
    assert rel_err.item() < rel_tol

    a = cov + damping * torch.eye(d, dtype=torch.float32)
    res_err = (a @ p - torch.eye(d, dtype=torch.float32)).abs().max().item()
    assert res_err < 2e-3


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("rate", [0.125, 1.0])
def test_dual_key_unit_self_response_and_no_inplace_mutation(dtype, rate):
    d = 24
    x = _unit_rows(10, d, dtype, 301).requires_grad_(True)
    x_prior = _unit_rows(8, d, dtype, 302)
    cov = (x_prior.T @ x_prior) / x_prior.shape[0]

    x_before = x.detach().clone()
    cov_before = cov.clone()

    u, new_cov = dual_key(x, cov, rate=rate, damping=0.001, steps=14)

    assert torch.equal(x.detach(), x_before)
    assert torch.equal(cov, cov_before)
    assert not u.requires_grad
    assert not new_cov.requires_grad
    assert u.shape == x.shape and u.dtype == dtype and u.device == x.device
    assert new_cov.shape == cov.shape and new_cov.dtype == dtype and new_cov.device == cov.device

    expected_cov = (1.0 - rate) * cov_before + rate * (x_before.T @ x_before) / x.shape[0]
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    assert torch.allclose(new_cov, expected_cov, atol=tol, rtol=tol)
    assert torch.equal(new_cov, new_cov.T)

    self_resp = (x_before * u).sum(dim=-1)
    assert torch.allclose(self_resp, torch.ones(x.shape[0], dtype=dtype), atol=tol, rtol=tol)

    if dtype == torch.float64:
        r_exact = torch.linalg.inv(new_cov + 0.001 * torch.eye(d, dtype=torch.float64))
        rx_exact = x_before @ r_exact
        u_exact = rx_exact / (x_before * rx_exact).sum(dim=-1, keepdim=True)
        assert torch.allclose(u, u_exact, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dual_key_reduces_cross_write_interference(dtype):
    d = 32
    b = 8
    g = torch.Generator(device="cpu").manual_seed(401)
    shared = torch.randn((1, d), generator=g, dtype=dtype)
    noise = torch.randn((b, d), generator=g, dtype=dtype)
    x = F.normalize(shared + 0.45 * noise, p=2.0, dim=-1)
    cov0 = torch.zeros((d, d), dtype=dtype)

    u1, cov1 = dual_key(x, cov0, rate=0.125, damping=0.001, steps=14)
    u2, _ = dual_key(x, cov1, rate=0.125, damping=0.001, steps=14)

    off_diag = ~torch.eye(b, dtype=torch.bool)
    raw_cross = (x @ x.T)[off_diag].abs()
    dual_cross_1 = (x @ u1.T)[off_diag].abs()
    dual_cross_2 = (x @ u2.T)[off_diag].abs()

    tol = 1e-12 if dtype == torch.float64 else 1e-5
    assert torch.allclose(torch.diag(x @ u1.T), torch.ones(b, dtype=dtype), atol=tol, rtol=tol)
    assert torch.allclose(torch.diag(x @ u2.T), torch.ones(b, dtype=dtype), atol=tol, rtol=tol)

    assert raw_cross.mean().item() > 0.7
    assert dual_cross_1.mean().item() < 0.25 * raw_cross.mean().item()
    assert dual_cross_1.max().item() < 0.4 * raw_cross.max().item()
    assert dual_cross_2.mean().item() < dual_cross_1.mean().item()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dual_key_all_zeros_and_mixed_rows_stable(dtype):
    d = 16
    cov0 = torch.zeros((d, d), dtype=dtype)
    x_zero = torch.zeros((4, d), dtype=dtype)

    u_zero, cov_after = dual_key(x_zero, cov0, rate=0.125, damping=0.001, steps=14)
    assert torch.equal(u_zero, torch.zeros_like(x_zero))
    assert torch.equal(cov_after, cov0)
    assert not torch.isnan(u_zero).any()

    # Mixed batch: rows 0, 2 all zeros; rows 1, 3 unit norm
    unit = _unit_rows(2, d, dtype, 501)
    x_mixed = torch.stack([torch.zeros(d, dtype=dtype), unit[0], torch.zeros(d, dtype=dtype), unit[1]])
    u_mixed, cov_mixed = dual_key(x_mixed, cov0, rate=0.125, damping=0.001, steps=14)

    assert torch.isfinite(u_mixed).all()
    assert torch.isfinite(cov_mixed).all()
    assert torch.equal(u_mixed[0], torch.zeros(d, dtype=dtype))
    assert torch.equal(u_mixed[2], torch.zeros(d, dtype=dtype))

    tol = 1e-12 if dtype == torch.float64 else 1e-5
    assert torch.allclose((x_mixed[1] * u_mixed[1]).sum(), torch.ones((), dtype=dtype), atol=tol, rtol=tol)
    assert torch.allclose((x_mixed[3] * u_mixed[3]).sum(), torch.ones((), dtype=dtype), atol=tol, rtol=tol)


def test_invalid_arguments():
    d = 8
    cov = torch.zeros((d, d), dtype=torch.float32)
    x = _unit_rows(3, d, torch.float32, 601)

    # inverse_metric invalid inputs
    with pytest.raises(TypeError):
        inverse_metric([[1.0]])
    with pytest.raises(ValueError):
        inverse_metric(torch.zeros((d,), dtype=torch.float32))
    with pytest.raises(ValueError):
        inverse_metric(torch.zeros((d, d + 1), dtype=torch.float32))
    with pytest.raises(ValueError):
        inverse_metric(torch.zeros((0, 0), dtype=torch.float32))
    with pytest.raises(ValueError):
        inverse_metric(torch.zeros((d, d), dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        inverse_metric(torch.zeros((d, d), dtype=torch.int64))
    with pytest.raises(ValueError):
        inverse_metric(cov, damping=0.0)
    with pytest.raises(ValueError):
        inverse_metric(cov, damping=-0.001)
    with pytest.raises(ValueError):
        inverse_metric(cov, damping=float("nan"))
    with pytest.raises(ValueError):
        inverse_metric(cov, damping=float("inf"))
    with pytest.raises(TypeError):
        inverse_metric(cov, damping=True)
    with pytest.raises(ValueError):
        inverse_metric(cov, steps=0)
    with pytest.raises(ValueError):
        inverse_metric(cov, steps=-3)
    with pytest.raises(TypeError):
        inverse_metric(cov, steps=True)
    with pytest.raises(TypeError):
        inverse_metric(cov, steps=14.0)

    # dual_key invalid inputs
    with pytest.raises(TypeError):
        dual_key([[1.0] * d], cov)
    with pytest.raises(TypeError):
        dual_key(x, [[0.0] * d] * d)
    with pytest.raises(ValueError):
        dual_key(torch.zeros((d,), dtype=torch.float32), cov)
    with pytest.raises(ValueError):
        dual_key(torch.zeros((0, d), dtype=torch.float32), cov)
    with pytest.raises(ValueError):
        dual_key(torch.zeros((3, 0), dtype=torch.float32), torch.zeros((0, 0), dtype=torch.float32))
    with pytest.raises(ValueError):
        dual_key(x, torch.zeros((d + 1, d + 1), dtype=torch.float32))
    with pytest.raises(ValueError):
        dual_key(x, cov.to(torch.float64))
    with pytest.raises(ValueError):
        dual_key(x.to(torch.float16), cov.to(torch.float16))
    with pytest.raises(ValueError):
        dual_key(x, cov, rate=0.0)
    with pytest.raises(ValueError):
        dual_key(x, cov, rate=-0.1)
    with pytest.raises(ValueError):
        dual_key(x, cov, rate=1.01)
    with pytest.raises(ValueError):
        dual_key(x, cov, rate=float("nan"))
    with pytest.raises(TypeError):
        dual_key(x, cov, rate=True)
    with pytest.raises(ValueError):
        dual_key(x, cov, damping=0.0)
    with pytest.raises(ValueError):
        dual_key(x, cov, steps=0)
