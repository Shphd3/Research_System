import math
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from read_condition import MODES, conditional_hidden


def _randn(shape, dtype, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=dtype)


def _manual_per_expert(x, context, evidence, w1, mode):
    B, T, D = x.shape
    E, _, H = w1.shape
    half = H // 2
    quarter = H // 4
    x_flat = x.reshape(B * T, D)
    c_flat = context.reshape(B * T, D)
    e_flat = evidence.reshape(B * T, D)

    outs = []
    for e in range(E):
        we = w1[e]
        if mode == "native":
            outs.append(F.gelu(x_flat @ we))
        elif mode == "self":
            p = x_flat @ we
            z = p[:, :half]
            u = p[:, half : half + quarter]
            v = p[:, half + quarter :]
            outs.append(
                torch.cat((F.gelu(z), F.gelu(u), F.gelu(v) * (2.0 * torch.sigmoid(u))), dim=-1)
            )
        elif mode == "split":
            z = x_flat @ we[:, :half]
            u = c_flat @ we[:, half : half + quarter]
            v = e_flat @ we[:, half + quarter :]
            outs.append(torch.cat((F.gelu(z), F.gelu(u), F.gelu(v)), dim=-1))
        elif mode == "condition":
            z = x_flat @ we[:, :half]
            u = c_flat @ we[:, half : half + quarter]
            v = e_flat @ we[:, half + quarter :]
            outs.append(
                torch.cat((F.gelu(z), F.gelu(u), F.gelu(v) * (2.0 * torch.sigmoid(u))), dim=-1)
            )
        else:
            raise AssertionError(mode)
    return torch.stack(outs, dim=0)


@pytest.mark.parametrize("mode", MODES)
def test_fp64_per_expert_forward_and_grads(mode):
    B, T, D, E, H = 2, 5, 6, 4, 12
    x1 = _randn((B, T, D), torch.float64, 101).requires_grad_(True)
    c1 = _randn((B, T, D), torch.float64, 102).requires_grad_(True)
    e1 = _randn((B, T, D), torch.float64, 103).requires_grad_(True)
    w1 = _randn((E, D, H), torch.float64, 104).requires_grad_(True)

    x2 = x1.detach().clone().requires_grad_(True)
    c2 = c1.detach().clone().requires_grad_(True)
    e2 = e1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)

    out = conditional_hidden(x1, c1, e1, w1, mode)
    ref = _manual_per_expert(x2, c2, e2, w2, mode)

    assert out.shape == (E, B * T, H)
    assert out.dtype == torch.float64
    assert torch.allclose(out, ref, atol=1e-12, rtol=1e-12)

    grad_w = _randn((E, B * T, H), torch.float64, 105)
    (out * grad_w).sum().backward()
    (ref * grad_w).sum().backward()

    assert torch.allclose(x1.grad, x2.grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(w1.grad, w2.grad, atol=1e-12, rtol=1e-12)
    if mode in ("native", "self"):
        assert c1.grad is None and c2.grad is None
        assert e1.grad is None and e2.grad is None
    else:
        assert torch.allclose(c1.grad, c2.grad, atol=1e-12, rtol=1e-12)
        assert torch.allclose(e1.grad, e2.grad, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("mode", MODES)
def test_fp64_gradcheck(mode):
    B, T, D, E, H = 2, 3, 4, 2, 8
    x = _randn((B, T, D), torch.float64, 151).requires_grad_(True)
    c = _randn((B, T, D), torch.float64, 152).requires_grad_(True)
    e = _randn((B, T, D), torch.float64, 153).requires_grad_(True)
    w1 = _randn((E, D, H), torch.float64, 154).requires_grad_(True)

    if mode in ("native", "self"):
        assert torch.autograd.gradcheck(
            lambda x_, w_: conditional_hidden(x_, c.detach(), e.detach(), w_, mode),
            (x, w1),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
    else:
        assert torch.autograd.gradcheck(
            lambda x_, c_, e_, w_: conditional_hidden(x_, c_, e_, w_, mode),
            (x, c, e, w1),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_native_bitwise_matches_per_layer_formula(dtype):
    B, T, D, E, H = 3, 7, 8, 4, 16
    x = _randn((B, T, D), dtype, 201)
    c = _randn((B, T, D), dtype, 202)
    e = _randn((B, T, D), dtype, 203)
    w1 = _randn((E, D, H), dtype, 204)

    out = conditional_hidden(x, c, e, w1, "native")
    expected = F.gelu(torch.bmm(x.reshape(B * T, D).unsqueeze(0).expand(E, B * T, D), w1))
    assert torch.equal(out, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_equal_inputs_split_matches_native_and_condition_matches_self(dtype):
    B, T, D, E, H = 2, 6, 8, 4, 16
    atol, rtol = (1e-12, 1e-12) if dtype == torch.float64 else (3e-6, 2e-6)
    x0 = _randn((B, T, D), dtype, 301)
    w0 = _randn((E, D, H), dtype, 302)
    gw = _randn((E, B * T, H), dtype, 303)

    # split == native when X == G == A
    x_n, w_n = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    out_native = conditional_hidden(x_n, x_n, x_n, w_n, "native")
    (out_native * gw).sum().backward()

    x_s, c_s, e_s, w_s = (
        x0.clone().requires_grad_(True),
        x0.clone().requires_grad_(True),
        x0.clone().requires_grad_(True),
        w0.clone().requires_grad_(True),
    )
    out_split = conditional_hidden(x_s, c_s, e_s, w_s, "split")
    (out_split * gw).sum().backward()

    assert torch.allclose(out_split, out_native, atol=atol, rtol=rtol)
    assert torch.allclose(w_s.grad, w_n.grad, atol=atol, rtol=rtol)
    assert torch.allclose(x_s.grad + c_s.grad + e_s.grad, x_n.grad, atol=atol, rtol=rtol)

    # condition == self when X == G == A
    x_sf, w_sf = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    out_self = conditional_hidden(x_sf, x_sf, x_sf, w_sf, "self")
    (out_self * gw).sum().backward()

    x_c, c_c, e_c, w_c = (
        x0.clone().requires_grad_(True),
        x0.clone().requires_grad_(True),
        x0.clone().requires_grad_(True),
        w0.clone().requires_grad_(True),
    )
    out_cond = conditional_hidden(x_c, c_c, e_c, w_c, "condition")
    (out_cond * gw).sum().backward()

    assert torch.allclose(out_cond, out_self, atol=atol, rtol=rtol)
    assert torch.allclose(w_c.grad, w_sf.grad, atol=atol, rtol=rtol)
    assert torch.allclose(x_c.grad + c_c.grad + e_c.grad, x_sf.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_zero_u_no_modulation(dtype):
    B, T, D, E, H = 2, 5, 8, 3, 16
    half = H // 2
    quarter = H // 4
    x = _randn((B, T, D), dtype, 401)
    e = _randn((B, T, D), dtype, 402)
    w1 = _randn((E, D, H), dtype, 403)
    zero_ctx = torch.zeros_like(x)

    # context == 0 => u == 0 => 2*sigmoid(0) == 1 => condition == split
    out_split = conditional_hidden(x, zero_ctx, e, w1, "split")
    out_cond = conditional_hidden(x, zero_ctx, e, w1, "condition")
    assert torch.equal(out_cond, out_split)

    # Zero u-slice weights => u == 0 => self == native (sliced vs full GELU)
    w1_zero_u = w1.clone()
    w1_zero_u[:, :, half : half + quarter] = 0.0
    out_native = conditional_hidden(x, x, x, w1_zero_u, "native")
    out_self = conditional_hidden(x, x, x, w1_zero_u, "self")
    atol, rtol = (1e-12, 1e-12) if dtype == torch.float64 else (3e-6, 2e-6)
    assert torch.allclose(out_self, out_native, atol=atol, rtol=rtol)


@pytest.mark.parametrize("mode", MODES)
def test_causality_future_perturbation_and_gradients(mode):
    B, T, D, E, H = 2, 8, 6, 3, 12
    cut = 5
    x1 = _randn((B, T, D), torch.float64, 501)
    c1 = _randn((B, T, D), torch.float64, 502)
    e1 = _randn((B, T, D), torch.float64, 503)
    w1 = _randn((E, D, H), torch.float64, 504)

    x2 = x1.clone()
    c2 = c1.clone()
    e2 = e1.clone()
    x2[:, cut:, :] = _randn((B, T - cut, D), torch.float64, 505)
    c2[:, cut:, :] = _randn((B, T - cut, D), torch.float64, 506)
    e2[:, cut:, :] = _randn((B, T - cut, D), torch.float64, 507)

    out1 = conditional_hidden(x1, c1, e1, w1, mode).reshape(E, B, T, H)
    out2 = conditional_hidden(x2, c2, e2, w1, mode).reshape(E, B, T, H)
    assert torch.equal(out1[:, :, :cut, :], out2[:, :, :cut, :])

    # Past-only loss must produce exact zero gradients on future tokens
    xg = x1.clone().requires_grad_(True)
    cg = c1.clone().requires_grad_(True)
    eg = e1.clone().requires_grad_(True)
    out_g = conditional_hidden(xg, cg, eg, w1, mode).reshape(E, B, T, H)
    gw = _randn((E, B, cut, H), torch.float64, 508)
    (out_g[:, :, :cut, :] * gw).sum().backward()

    assert torch.equal(xg.grad[:, cut:, :], torch.zeros((B, T - cut, D), dtype=torch.float64))
    if mode in ("split", "condition"):
        assert torch.equal(cg.grad[:, cut:, :], torch.zeros((B, T - cut, D), dtype=torch.float64))
        assert torch.equal(eg.grad[:, cut:, :], torch.zeros((B, T - cut, D), dtype=torch.float64))


@pytest.mark.parametrize("mode", ["split", "condition"])
def test_no_full_h_projection_and_matched_macs(monkeypatch, mode):
    B, T, D, E, H = 2, 5, 8, 4, 16
    x = _randn((B, T, D), torch.float32, 601)
    c = _randn((B, T, D), torch.float32, 602)
    e = _randn((B, T, D), torch.float32, 603)
    w1 = _randn((E, D, H), torch.float32, 604)

    real_bmm = torch.bmm
    calls = []

    def spy_bmm(a, b, *args, **kwargs):
        calls.append((tuple(a.shape), tuple(b.shape)))
        return real_bmm(a, b, *args, **kwargs)

    monkeypatch.setattr(torch, "bmm", spy_bmm)
    conditional_hidden(x, c, e, w1, mode)

    assert len(calls) == 3
    widths = [b_shape[2] for _, b_shape in calls]
    assert widths == [H // 2, H // 4, H // 4]
    assert all(w < H for w in widths)

    total_macs = sum(a[0] * a[1] * a[2] * b[2] for a, b in calls)
    assert total_macs == E * B * T * D * H

    # Channel isolation: NaN in context must not touch z; NaN in evidence must not touch z or u
    nan_t = torch.full_like(x, float("nan"))
    out_nan_c = conditional_hidden(x, nan_t, e, w1, mode)
    assert torch.isfinite(out_nan_c[:, :, : H // 2]).all()
    if mode == "split":
        assert torch.isfinite(out_nan_c[:, :, (3 * H) // 4 :]).all()

    out_nan_e = conditional_hidden(x, c, nan_t, w1, mode)
    assert torch.isfinite(out_nan_e[:, :, : (3 * H) // 4]).all()


@pytest.mark.parametrize("mode", MODES)
def test_non_contiguous_inputs_and_no_inplace_mutation(mode):
    B, T, D, E, H = 2, 5, 6, 3, 12
    x_nc = _randn((T * 2, B, D), torch.float64, 701).transpose(0, 1)[:, ::2, :]
    c_nc = _randn((T * 2, B, D), torch.float64, 702).transpose(0, 1)[:, ::2, :]
    e_nc = _randn((T * 2, B, D), torch.float64, 703).transpose(0, 1)[:, ::2, :]
    w_nc = _randn((D, E, H * 2), torch.float64, 704).transpose(0, 1)[:, :, ::2]

    assert not x_nc.is_contiguous()
    assert not c_nc.is_contiguous()
    assert not e_nc.is_contiguous()
    assert not w_nc.is_contiguous()

    x_snap = x_nc.clone()
    c_snap = c_nc.clone()
    e_snap = e_nc.clone()
    w_snap = w_nc.clone()

    out_nc = conditional_hidden(x_nc, c_nc, e_nc, w_nc, mode)
    out_c = conditional_hidden(
        x_nc.contiguous(), c_nc.contiguous(), e_nc.contiguous(), w_nc.contiguous(), mode
    )

    assert torch.allclose(out_nc, out_c, atol=1e-12, rtol=1e-12)
    assert torch.equal(x_nc, x_snap)
    assert torch.equal(c_nc, c_snap)
    assert torch.equal(e_nc, e_snap)
    assert torch.equal(w_nc, w_snap)


@pytest.mark.parametrize("mode", MODES)
def test_cpu_autocast_bfloat16(mode):
    B, T, D, E, H = 2, 5, 8, 4, 16
    x = _randn((B, T, D), torch.float32, 801).requires_grad_(True)
    c = _randn((B, T, D), torch.float32, 802).requires_grad_(True)
    e = _randn((B, T, D), torch.float32, 803).requires_grad_(True)
    w1 = (_randn((E, D, H), torch.float32, 804) / math.sqrt(D)).requires_grad_(True)

    ref = conditional_hidden(x.detach(), c.detach(), e.detach(), w1.detach(), mode)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = conditional_hidden(x, c, e, w1, mode)

    assert out.dtype == torch.bfloat16
    assert out.shape == (E, B * T, H)
    assert torch.isfinite(out).all()
    assert torch.allclose(out.float(), ref, atol=5e-2, rtol=5e-2)

    out.float().sum().backward()
    assert x.grad is not None and x.grad.dtype == torch.float32 and torch.isfinite(x.grad).all()
    assert w1.grad is not None and w1.grad.dtype == torch.float32 and torch.isfinite(w1.grad).all()
    if mode in ("split", "condition"):
        assert c.grad is not None and c.grad.dtype == torch.float32 and torch.isfinite(c.grad).all()
        assert e.grad is not None and e.grad.dtype == torch.float32 and torch.isfinite(e.grad).all()

    # Mixed bf16 activations + fp32 weight inside autocast
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_mix = conditional_hidden(
            x.detach().to(torch.bfloat16),
            c.detach().to(torch.bfloat16),
            e.detach().to(torch.bfloat16),
            w1.detach(),
            mode,
        )
    assert out_mix.dtype == torch.bfloat16
    assert torch.isfinite(out_mix).all()


def test_invalid_inputs():
    B, T, D, E, H = 2, 4, 6, 3, 12
    x = torch.randn(B, T, D)
    c = torch.randn(B, T, D)
    e = torch.randn(B, T, D)
    w1 = torch.randn(E, D, H)

    with pytest.raises(TypeError):
        conditional_hidden(x.tolist(), c, e, w1, "native")
    with pytest.raises(ValueError):
        conditional_hidden(torch.randint(0, 5, (B, T, D)), c, e, w1, "native")
    with pytest.raises(ValueError):
        conditional_hidden(torch.randn(B, D), c, e, w1, "native")
    with pytest.raises(ValueError):
        conditional_hidden(x, torch.randn(B, T + 1, D), e, w1, "condition")
    with pytest.raises(ValueError):
        conditional_hidden(x, c, torch.randn(B, T, D + 1), w1, "condition")
    with pytest.raises(ValueError):
        conditional_hidden(x, c, e, torch.randn(E, D + 1, H), "condition")
    with pytest.raises(ValueError):
        conditional_hidden(x, c, e, torch.randn(E, D, 10), "condition")  # H % 4 != 0
    with pytest.raises(ValueError):
        conditional_hidden(x, c, e, torch.randn(E, D, 0), "condition")  # H == 0
    with pytest.raises(ValueError):
        conditional_hidden(x, c, e, torch.randn(E, D), "condition")  # w1 2D
    with pytest.raises(ValueError):
        conditional_hidden(x, c.to(torch.float64), e, w1, "condition")
    with pytest.raises(ValueError):
        conditional_hidden(x, c, e, w1.to(torch.float64), "native")
    with pytest.raises(ValueError):
        conditional_hidden(x, c, e, w1, "unknown")
    with pytest.raises(ValueError):
        conditional_hidden(x, c, e, w1, 123)
