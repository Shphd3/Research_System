from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import torch

try:
    from .separate_read import separate_latent
except ImportError:
    try:
        from separate_read import separate_latent
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from separate_read import separate_latent

_ALL_MODES = (
    "add",
    "protect",
    "prev",
    "joint",
    "split",
    "event",
    "context",
    "separate",
)
_EPS = 1e-5


def _assert_raises(exc_types, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_types:
        return
    raise AssertionError(f"Expected {exc_types} to be raised, but nothing was raised")


def _ref_pointwise_1d(
    ev: List[float],
    ctx: List[float],
    a_val: float,
    b_val: float,
    mode: str,
) -> List[float]:
    K = len(ev)
    if mode == "add" or mode == "separate":
        return [a_val * ev[k] + b_val * ctx[k] for k in range(K)]
    if mode == "protect" or mode == "joint":
        dot_ec = sum(ev[k] * ctx[k] for k in range(K))
        dot_ee = sum(ev[k] * ev[k] for k in range(K))
        scale = dot_ec / (dot_ee + _EPS)
        return [
            a_val * ev[k] + b_val * (ctx[k] - ev[k] * scale) for k in range(K)
        ]
    if mode == "prev":
        dot_ce = sum(ctx[k] * ev[k] for k in range(K))
        dot_cc = sum(ctx[k] * ctx[k] for k in range(K))
        scale = dot_ce / (dot_cc + _EPS)
        return [
            b_val * ctx[k] + a_val * (ev[k] - ctx[k] * scale) for k in range(K)
        ]
    if mode == "split":
        half = K // 2
        return [
            2.0 * a_val * ev[k] if k < half else 2.0 * b_val * ctx[k]
            for k in range(K)
        ]
    if mode == "event":
        return [a_val * ev[k] for k in range(K)]
    if mode == "context":
        return [b_val * ctx[k] for k in range(K)]
    raise AssertionError(f"Unexpected mode {mode}")


def _ref_separate_latent(
    event: torch.Tensor,
    context: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Explicit pointwise double-precision CPU loop reference."""
    out_dtype = (
        torch.float64
        if (
            event.dtype == torch.float64
            and context.dtype == torch.float64
            and a.dtype == torch.float64
            and b.dtype == torch.float64
        )
        else torch.float32
    )
    ev_l = event.detach().to(dtype=torch.float64, device="cpu").tolist()
    ctx_l = context.detach().to(dtype=torch.float64, device="cpu").tolist()
    a_l = a.detach().to(dtype=torch.float64, device="cpu").tolist()
    b_l = b.detach().to(dtype=torch.float64, device="cpu").tolist()

    if event.ndim == 2:
        N, _ = event.shape
        out = [
            _ref_pointwise_1d(ev_l[n], ctx_l[n], a_l[n][0], b_l[n][0], mode)
            for n in range(N)
        ]
        return torch.tensor(out, dtype=out_dtype)

    B, T, _ = event.shape
    out_3d = [
        [
            _ref_pointwise_1d(
                ev_l[b_i][t_i],
                ctx_l[b_i][t_i],
                a_l[b_i][t_i][0],
                b_l[b_i][t_i][0],
                mode,
            )
            for t_i in range(T)
        ]
        for b_i in range(B)
    ]
    return torch.tensor(out_3d, dtype=out_dtype)


def test_pointwise_double_reference_2d_and_3d():
    torch.manual_seed(7)
    for shape in ((5, 6), (2, 4, 6), (2, 3, 2)):
        coeff_shape = (*shape[:-1], 1)
        for dtype in (torch.float64, torch.float32):
            tol = 1e-12 if dtype == torch.float64 else 1e-5
            ev = torch.randn(shape, dtype=dtype)
            ctx = torch.randn(shape, dtype=dtype)
            a = torch.randn(coeff_shape, dtype=dtype)
            b = torch.randn(coeff_shape, dtype=dtype)

            # Default mode is 'add'
            val_default = separate_latent(ev, ctx, a, b)
            ref_add = _ref_separate_latent(ev, ctx, a, b, "add")
            assert val_default.shape == ev.shape
            assert val_default.dtype == dtype
            torch.testing.assert_close(val_default, ref_add, rtol=tol, atol=tol)

            for mode in _ALL_MODES:
                val = separate_latent(ev, ctx, a, b, mode=mode)
                ref = _ref_separate_latent(ev, ctx, a, b, mode)
                assert val.shape == ev.shape
                assert val.dtype == dtype
                torch.testing.assert_close(val, ref, rtol=tol, atol=tol)

    # K = 1 works for all non-split modes
    ev1 = torch.randn(2, 3, 1, dtype=torch.float64)
    ctx1 = torch.randn(2, 3, 1, dtype=torch.float64)
    a1 = torch.randn(2, 3, 1, dtype=torch.float64)
    b1 = torch.randn(2, 3, 1, dtype=torch.float64)
    for mode in _ALL_MODES:
        if mode == "split":
            continue
        val = separate_latent(ev1, ctx1, a1, b1, mode=mode)
        ref = _ref_separate_latent(ev1, ctx1, a1, b1, mode)
        torch.testing.assert_close(val, ref, rtol=1e-12, atol=1e-12)


def test_double_gradcheck_and_analytical_gradients():
    torch.manual_seed(13)
    for shape in ((3, 4), (2, 2, 4)):
        coeff_shape = (*shape[:-1], 1)
        ev = torch.randn(shape, dtype=torch.float64, requires_grad=True)
        ctx = torch.randn(shape, dtype=torch.float64, requires_grad=True)
        a = torch.randn(coeff_shape, dtype=torch.float64, requires_grad=True)
        b = torch.randn(coeff_shape, dtype=torch.float64, requires_grad=True)

        # Full 4-input gradcheck for all non-detach modes
        for mode in ("add", "joint", "split", "event", "context"):
            assert torch.autograd.gradcheck(
                lambda e_, c_, a_, b_: separate_latent(e_, c_, a_, b_, mode=mode),
                (ev, ctx, a, b),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )

        # Non-detached inputs gradcheck for detach modes
        ev_const = ev.detach()
        ctx_const = ctx.detach()
        assert torch.autograd.gradcheck(
            lambda c_, a_, b_: separate_latent(ev_const, c_, a_, b_, mode="protect"),
            (ctx, a, b),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
        assert torch.autograd.gradcheck(
            lambda e_, a_, b_: separate_latent(e_, ctx_const, a_, b_, mode="prev"),
            (ev, a, b),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )
        assert torch.autograd.gradcheck(
            lambda e_, a_, b_: separate_latent(e_, ctx_const, a_, b_, mode="separate"),
            (ev, a, b),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

    # Explicit analytical checks for unused-branch zero gradients and split halves
    torch.manual_seed(17)
    ev = torch.randn(2, 3, 6, dtype=torch.float64, requires_grad=True)
    ctx = torch.randn(2, 3, 6, dtype=torch.float64, requires_grad=True)
    a = torch.randn(2, 3, 1, dtype=torch.float64, requires_grad=True)
    b = torch.randn(2, 3, 1, dtype=torch.float64, requires_grad=True)
    g = torch.randn(2, 3, 6, dtype=torch.float64)

    # mode='event': context and b remain in graph with exact zero gradients
    y_ev = separate_latent(ev, ctx, a, b, mode="event")
    g_ev, g_ctx, g_a, g_b = torch.autograd.grad(
        (y_ev * g).sum(), (ev, ctx, a, b), allow_unused=False
    )
    torch.testing.assert_close(g_ev, a * g, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        g_a, (ev * g).sum(dim=-1, keepdim=True), rtol=1e-12, atol=1e-12
    )
    assert torch.equal(g_ctx, torch.zeros_like(ctx))
    assert torch.equal(g_b, torch.zeros_like(b))

    # mode='context': event and a remain in graph with exact zero gradients
    y_ctx = separate_latent(ev, ctx, a, b, mode="context")
    g_ev, g_ctx, g_a, g_b = torch.autograd.grad(
        (y_ctx * g).sum(), (ev, ctx, a, b), allow_unused=False
    )
    torch.testing.assert_close(g_ctx, b * g, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        g_b, (ctx * g).sum(dim=-1, keepdim=True), rtol=1e-12, atol=1e-12
    )
    assert torch.equal(g_ev, torch.zeros_like(ev))
    assert torch.equal(g_a, torch.zeros_like(a))

    # mode='split': half gradients active, other half strictly zero
    y_sp = separate_latent(ev, ctx, a, b, mode="split")
    g_ev, g_ctx, g_a, g_b = torch.autograd.grad(
        (y_sp * g).sum(), (ev, ctx, a, b), allow_unused=False
    )
    torch.testing.assert_close(g_ev[..., :3], 2.0 * a * g[..., :3], rtol=1e-12, atol=1e-12)
    assert torch.equal(g_ev[..., 3:], torch.zeros_like(ev[..., 3:]))
    assert torch.equal(g_ctx[..., :3], torch.zeros_like(ctx[..., :3]))
    torch.testing.assert_close(g_ctx[..., 3:], 2.0 * b * g[..., 3:], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        g_a, (2.0 * ev[..., :3] * g[..., :3]).sum(dim=-1, keepdim=True), rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        g_b, (2.0 * ctx[..., 3:] * g[..., 3:]).sum(dim=-1, keepdim=True), rtol=1e-12, atol=1e-12
    )


def test_detach_behaviors_protect_prev_joint_separate():
    torch.manual_seed(29)
    ev0 = torch.randn(2, 3, 5, dtype=torch.float64)
    ctx0 = torch.randn(2, 3, 5, dtype=torch.float64)
    a0 = torch.randn(2, 3, 1, dtype=torch.float64)
    b0 = torch.randn(2, 3, 1, dtype=torch.float64)
    g = torch.randn(2, 3, 5, dtype=torch.float64)

    # 1) protect vs joint: identical forward, identical ctx/a/b grads, different event grad
    ev_p = ev0.clone().requires_grad_(True)
    ctx_p = ctx0.clone().requires_grad_(True)
    a_p = a0.clone().requires_grad_(True)
    b_p = b0.clone().requires_grad_(True)
    y_p = separate_latent(ev_p, ctx_p, a_p, b_p, mode="protect")
    (y_p * g).sum().backward()

    ev_j = ev0.clone().requires_grad_(True)
    ctx_j = ctx0.clone().requires_grad_(True)
    a_j = a0.clone().requires_grad_(True)
    b_j = b0.clone().requires_grad_(True)
    y_j = separate_latent(ev_j, ctx_j, a_j, b_j, mode="joint")
    (y_j * g).sum().backward()

    torch.testing.assert_close(y_p, y_j, rtol=0.0, atol=0.0)
    torch.testing.assert_close(ctx_p.grad, ctx_j.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(a_p.grad, a_j.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(b_p.grad, b_j.grad, rtol=1e-12, atol=1e-12)
    # protect sends zero projection gradient to event: event.grad == a * g strictly
    torch.testing.assert_close(ev_p.grad, a0 * g, rtol=1e-12, atol=1e-12)
    assert not torch.allclose(ev_p.grad, ev_j.grad)

    # With a == 0, protect gives strictly zero event grad while joint gives non-zero event grad
    ev_p0 = ev0.clone().requires_grad_(True)
    ev_j0 = ev0.clone().requires_grad_(True)
    a_zero = torch.zeros_like(a0)
    (separate_latent(ev_p0, ctx0, a_zero, b0, mode="protect") * g).sum().backward()
    (separate_latent(ev_j0, ctx0, a_zero, b0, mode="joint") * g).sum().backward()
    assert torch.equal(ev_p0.grad, torch.zeros_like(ev0))
    assert ev_j0.grad.abs().max().item() > 1e-3

    # 2) prev is symmetric to protect with (event, a) <-> (context, b)
    ev_r = ev0.clone().requires_grad_(True)
    ctx_r = ctx0.clone().requires_grad_(True)
    a_r = a0.clone().requires_grad_(True)
    b_r = b0.clone().requires_grad_(True)
    y_r = separate_latent(ev_r, ctx_r, a_r, b_r, mode="prev")
    (y_r * g).sum().backward()

    ev_s = ctx0.clone().requires_grad_(True)
    ctx_s = ev0.clone().requires_grad_(True)
    a_s = b0.clone().requires_grad_(True)
    b_s = a0.clone().requires_grad_(True)
    y_s = separate_latent(ev_s, ctx_s, a_s, b_s, mode="protect")
    (y_s * g).sum().backward()

    torch.testing.assert_close(y_r, y_s, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(ctx_r.grad, b0 * g, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(ev_r.grad, ctx_s.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(a_r.grad, b_s.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(b_r.grad, a_s.grad, rtol=1e-12, atol=1e-12)

    ctx_r0 = ctx0.clone().requires_grad_(True)
    (separate_latent(ev0, ctx_r0, a0, torch.zeros_like(b0), mode="prev") * g).sum().backward()
    assert torch.equal(ctx_r0.grad, torch.zeros_like(ctx0))

    # 3) separate: learns b, detaches context (context.grad is None)
    ev_sep = ev0.clone().requires_grad_(True)
    ctx_sep = ctx0.clone().requires_grad_(True)
    a_sep = a0.clone().requires_grad_(True)
    b_sep = b0.clone().requires_grad_(True)
    y_sep = separate_latent(ev_sep, ctx_sep, a_sep, b_sep, mode="separate")
    (y_sep * g).sum().backward()

    assert ctx_sep.grad is None
    torch.testing.assert_close(ev_sep.grad, a0 * g, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        a_sep.grad, (ev0 * g).sum(dim=-1, keepdim=True), rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        b_sep.grad, (ctx0 * g).sum(dim=-1, keepdim=True), rtol=1e-12, atol=1e-12
    )
    assert b_sep.grad.abs().max().item() > 1e-3


def test_near_zero_and_large_bias():
    torch.manual_seed(37)
    B, T, K = 2, 3, 6
    a = torch.randn(B, T, 1, dtype=torch.float64)
    b = torch.randn(B, T, 1, dtype=torch.float64)
    g = torch.randn(B, T, K, dtype=torch.float64)

    # 1) Exact zero and near-zero event/context (no NaN/Inf, exact match to reference)
    for scale in (0.0, 1e-6, 1e-4):
        ev = (torch.randn(B, T, K, dtype=torch.float64) * scale).requires_grad_(True)
        ctx = (torch.randn(B, T, K, dtype=torch.float64) * scale).requires_grad_(True)
        a_g = a.clone().requires_grad_(True)
        b_g = b.clone().requires_grad_(True)
        for mode in _ALL_MODES:
            ev_i = ev.detach().clone().requires_grad_(True)
            ctx_i = ctx.detach().clone().requires_grad_(True)
            a_i = a_g.detach().clone().requires_grad_(True)
            b_i = b_g.detach().clone().requires_grad_(True)
            y = separate_latent(ev_i, ctx_i, a_i, b_i, mode=mode)
            ref = _ref_separate_latent(ev_i, ctx_i, a_i, b_i, mode)
            assert torch.isfinite(y).all()
            torch.testing.assert_close(y, ref, rtol=1e-12, atol=1e-12)
            (y * g).sum().backward()
            for grad_t in (ev_i.grad, a_i.grad, b_i.grad):
                assert grad_t is not None and torch.isfinite(grad_t).all()
            if mode == "separate":
                assert ctx_i.grad is None
            else:
                assert ctx_i.grad is not None and torch.isfinite(ctx_i.grad).all()

        # gradcheck in 'joint' at exact zero and near-zero
        assert torch.autograd.gradcheck(
            lambda e_, c_, a_, b_: separate_latent(e_, c_, a_, b_, mode="joint"),
            (ev, ctx, a_g, b_g),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

    # 2) Large constant bias / offset (fp64 and fp32)
    for dtype, bias_val, tol in ((torch.float64, 1e4, 1e-8), (torch.float32, 1e3, 1e-2)):
        ev_big = (torch.randn(B, T, K, dtype=dtype) + bias_val).requires_grad_(True)
        ctx_big = (torch.randn(B, T, K, dtype=dtype) + bias_val).requires_grad_(True)
        a_big = a.to(dtype=dtype).clone().requires_grad_(True)
        b_big = b.to(dtype=dtype).clone().requires_grad_(True)
        g_big = g.to(dtype=dtype)

        for mode in _ALL_MODES:
            ev_i = ev_big.detach().clone().requires_grad_(True)
            ctx_i = ctx_big.detach().clone().requires_grad_(True)
            a_i = a_big.detach().clone().requires_grad_(True)
            b_i = b_big.detach().clone().requires_grad_(True)
            y = separate_latent(ev_i, ctx_i, a_i, b_i, mode=mode)
            ref = _ref_separate_latent(ev_i, ctx_i, a_i, b_i, mode)
            assert torch.isfinite(y).all()
            torch.testing.assert_close(y, ref, rtol=tol, atol=tol)
            (y * g_big).sum().backward()
            for grad_t in (ev_i.grad, a_i.grad, b_i.grad):
                assert grad_t is not None and torch.isfinite(grad_t).all()
            if mode != "separate":
                assert ctx_i.grad is not None and torch.isfinite(ctx_i.grad).all()

    # Collinear large bias: protect removes parallel component almost completely
    ev_col = torch.full((1, 1, K), 1e3, dtype=torch.float64)
    ortho = torch.tensor([[[1.0, -1.0, 1.0, -1.0, 1.0, -1.0]]], dtype=torch.float64)
    ctx_col = 5.0 * ev_col + ortho
    y_col = separate_latent(
        ev_col,
        ctx_col,
        torch.zeros(1, 1, 1, dtype=torch.float64),
        torch.ones(1, 1, 1, dtype=torch.float64),
        mode="protect",
    )
    torch.testing.assert_close(y_col, ortho, rtol=1e-7, atol=1e-7)


def test_mixed_precision_and_autocast_disabled():
    torch.manual_seed(43)
    B, T, K = 2, 4, 6

    for mode in _ALL_MODES:
        ev = torch.randn(B, T, K, dtype=torch.bfloat16, requires_grad=True)
        ctx = torch.randn(B, T, K, dtype=torch.float16, requires_grad=True)
        a = torch.randn(B, T, 1, dtype=torch.float32, requires_grad=True)
        b = torch.randn(B, T, 1, dtype=torch.bfloat16, requires_grad=True)

        y = separate_latent(ev, ctx, a, b, mode=mode)
        assert y.dtype == torch.float32
        assert y.shape == (B, T, K)

        y.square().sum().backward()
        assert ev.grad is not None and ev.grad.dtype == torch.bfloat16 and torch.isfinite(ev.grad).all()
        assert a.grad is not None and a.grad.dtype == torch.float32 and torch.isfinite(a.grad).all()
        assert b.grad is not None and b.grad.dtype == torch.bfloat16 and torch.isfinite(b.grad).all()
        if mode == "separate":
            assert ctx.grad is None
        else:
            assert ctx.grad is not None and ctx.grad.dtype == torch.float16 and torch.isfinite(ctx.grad).all()

    # Partial float64 (not all four double) must compute and return float32
    ev64 = torch.randn(B, T, K, dtype=torch.float64)
    ctx64 = torch.randn(B, T, K, dtype=torch.float64)
    a64 = torch.randn(B, T, 1, dtype=torch.float64)
    b32 = torch.randn(B, T, 1, dtype=torch.float32)
    y_partial = separate_latent(ev64, ctx64, a64, b32, mode="protect")
    assert y_partial.dtype == torch.float32

    # All four float64 -> float64
    b64 = b32.to(torch.float64)
    y64 = separate_latent(ev64, ctx64, a64, b64, mode="protect")
    assert y64.dtype == torch.float64

    # Autocast must be disabled inside separate_latent
    ev32 = ev64.to(torch.float32)
    ctx32 = ctx64.to(torch.float32)
    a32 = a64.to(torch.float32)
    for mode in _ALL_MODES:
        ref32 = separate_latent(ev32, ctx32, a32, b32, mode=mode)
        ref64 = separate_latent(ev64, ctx64, a64, b64, mode=mode)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            ac32 = separate_latent(ev32, ctx32, a32, b32, mode=mode)
            ac64 = separate_latent(ev64, ctx64, a64, b64, mode=mode)
        assert ac32.dtype == torch.float32
        assert ac64.dtype == torch.float64
        torch.testing.assert_close(ac32, ref32, rtol=0.0, atol=0.0)
        torch.testing.assert_close(ac64, ref64, rtol=0.0, atol=0.0)


def test_truncation_position_independence_and_non_contiguous():
    torch.manual_seed(59)
    B, T, K = 2, 6, 6
    ev = torch.randn(B, T, K, dtype=torch.float64)
    ctx = torch.randn(B, T, K, dtype=torch.float64)
    a = torch.randn(B, T, 1, dtype=torch.float64)
    b = torch.randn(B, T, 1, dtype=torch.float64)

    for mode in _ALL_MODES:
        y_full = separate_latent(ev, ctx, a, b, mode=mode)

        # 3D <-> 2D flattening equivalence
        y_2d = separate_latent(
            ev.reshape(B * T, K),
            ctx.reshape(B * T, K),
            a.reshape(B * T, 1),
            b.reshape(B * T, 1),
            mode=mode,
        )
        torch.testing.assert_close(y_2d.reshape(B, T, K), y_full, rtol=1e-12, atol=1e-12)

        # 2D row truncation
        y_2d_pre = separate_latent(
            ev.reshape(B * T, K)[:5],
            ctx.reshape(B * T, K)[:5],
            a.reshape(B * T, 1)[:5],
            b.reshape(B * T, 1)[:5],
            mode=mode,
        )
        torch.testing.assert_close(y_2d_pre, y_2d[:5], rtol=1e-12, atol=1e-12)

        for t1 in (1, 3, 5):
            # 1) Sequence prefix truncation
            y_pre = separate_latent(
                ev[:, :t1], ctx[:, :t1], a[:, :t1], b[:, :t1], mode=mode
            )
            torch.testing.assert_close(y_pre, y_full[:, :t1], rtol=1e-12, atol=1e-12)

            # 2) Future perturbation does not alter prefix
            ev_p = ev.clone()
            ctx_p = ctx.clone()
            a_p = a.clone()
            b_p = b.clone()
            ev_p[:, t1:] = torch.randn_like(ev_p[:, t1:]) * 20.0
            ctx_p[:, t1:] = torch.randn_like(ctx_p[:, t1:]) * 20.0
            a_p[:, t1:] = torch.randn_like(a_p[:, t1:]) * 20.0
            b_p[:, t1:] = torch.randn_like(b_p[:, t1:]) * 20.0
            y_p = separate_latent(ev_p, ctx_p, a_p, b_p, mode=mode)
            torch.testing.assert_close(y_p[:, :t1], y_full[:, :t1], rtol=1e-12, atol=1e-12)

            # 3) Backward from prefix-only loss produces zero gradient on future tokens
            ev_g = ev.clone().requires_grad_(True)
            ctx_g = ctx.clone().requires_grad_(True)
            a_g = a.clone().requires_grad_(True)
            b_g = b.clone().requires_grad_(True)
            y_g = separate_latent(ev_g, ctx_g, a_g, b_g, mode=mode)
            y_g[:, :t1].square().sum().backward()
            assert torch.equal(ev_g.grad[:, t1:], torch.zeros_like(ev_g.grad[:, t1:]))
            assert torch.equal(a_g.grad[:, t1:], torch.zeros_like(a_g.grad[:, t1:]))
            assert torch.equal(b_g.grad[:, t1:], torch.zeros_like(b_g.grad[:, t1:]))
            if mode == "separate":
                assert ctx_g.grad is None
            else:
                assert torch.equal(
                    ctx_g.grad[:, t1:], torch.zeros_like(ctx_g.grad[:, t1:])
                )

        # Non-contiguous transposed inputs match contiguous
        ev_nc = ev.transpose(0, 1).contiguous().transpose(0, 1)
        ctx_nc = ctx.transpose(0, 1).contiguous().transpose(0, 1)
        a_nc = a.transpose(0, 1).contiguous().transpose(0, 1)
        b_nc = b.transpose(0, 1).contiguous().transpose(0, 1)
        assert not ev_nc.is_contiguous()
        y_nc = separate_latent(ev_nc, ctx_nc, a_nc, b_nc, mode=mode)
        torch.testing.assert_close(y_nc, y_full, rtol=1e-12, atol=1e-12)


def test_validation_errors():
    ev = torch.randn(2, 3, 4)
    ctx = torch.randn(2, 3, 4)
    a = torch.randn(2, 3, 1)
    b = torch.randn(2, 3, 1)

    ev2 = torch.randn(4, 6)
    ctx2 = torch.randn(4, 6)
    a2 = torch.randn(4, 1)
    b2 = torch.randn(4, 1)

    # Invalid ranks
    _assert_raises(ValueError, separate_latent, torch.randn(4), torch.randn(4), torch.randn(1), torch.randn(1))
    _assert_raises(ValueError, separate_latent, torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 1), torch.randn(1, 2, 3, 1))
    _assert_raises(ValueError, separate_latent, torch.tensor(1.0), torch.tensor(1.0), torch.tensor(1.0), torch.tensor(1.0))

    # Mismatched / broadcastable context shapes rejected
    _assert_raises(ValueError, separate_latent, ev, torch.randn(1, 3, 4), a, b)
    _assert_raises(ValueError, separate_latent, ev, torch.randn(2, 1, 4), a, b)
    _assert_raises(ValueError, separate_latent, ev, torch.randn(2, 3, 1), a, b)
    _assert_raises(ValueError, separate_latent, ev, torch.randn(3, 4), a, b)
    _assert_raises(ValueError, separate_latent, ev2, torch.randn(1, 6), a2, b2)

    # Mismatched / broadcastable a, b shapes rejected
    for bad_coeff in (
        torch.tensor(1.0),
        torch.randn(1),
        torch.randn(2, 3),
        torch.randn(2, 3, 4),
        torch.randn(1, 3, 1),
        torch.randn(2, 1, 1),
        torch.randn(1, 1, 1),
        torch.randn(3, 1),
    ):
        _assert_raises(ValueError, separate_latent, ev, ctx, bad_coeff, b)
        _assert_raises(ValueError, separate_latent, ev, ctx, a, bad_coeff)

    for bad_coeff2 in (torch.randn(4), torch.randn(1, 1), torch.randn(4, 6), torch.randn(1, 4, 1)):
        _assert_raises(ValueError, separate_latent, ev2, ctx2, bad_coeff2, b2)
        _assert_raises(ValueError, separate_latent, ev2, ctx2, a2, bad_coeff2)

    # Empty tensors rejected
    _assert_raises(ValueError, separate_latent, torch.empty(0, 3, 4), torch.empty(0, 3, 4), torch.empty(0, 3, 1), torch.empty(0, 3, 1))
    _assert_raises(ValueError, separate_latent, torch.empty(2, 0, 4), torch.empty(2, 0, 4), torch.empty(2, 0, 1), torch.empty(2, 0, 1))
    _assert_raises(ValueError, separate_latent, torch.empty(2, 3, 0), torch.empty(2, 3, 0), torch.empty(2, 3, 1), torch.empty(2, 3, 1))
    _assert_raises(ValueError, separate_latent, torch.empty(0, 4), torch.empty(0, 4), torch.empty(0, 1), torch.empty(0, 1))
    _assert_raises(ValueError, separate_latent, torch.empty(4, 0), torch.empty(4, 0), torch.empty(4, 1), torch.empty(4, 1))

    # split requires positive even K
    _assert_raises(
        ValueError,
        separate_latent,
        torch.randn(2, 3, 3),
        torch.randn(2, 3, 3),
        a,
        b,
        mode="split",
    )
    _assert_raises(
        ValueError,
        separate_latent,
        torch.randn(4, 1),
        torch.randn(4, 1),
        a2,
        b2,
        mode="split",
    )

    # Invalid mode
    _assert_raises(ValueError, separate_latent, ev, ctx, a, b, mode="unknown")
    _assert_raises(ValueError, separate_latent, ev, ctx, a, b, mode="ADD")
    _assert_raises(ValueError, separate_latent, ev, ctx, a, b, mode="")
    _assert_raises(TypeError, separate_latent, ev, ctx, a, b, mode=None)
    _assert_raises(TypeError, separate_latent, ev, ctx, a, b, mode=123)
    _assert_raises(TypeError, separate_latent, ev, ctx, a, b, mode=True)

    # Non-floating / non-tensor inputs rejected
    _assert_raises(TypeError, separate_latent, ev.to(torch.int64), ctx, a, b)
    _assert_raises(TypeError, separate_latent, ev, ctx > 0, a, b)
    _assert_raises(TypeError, separate_latent, ev, ctx, a.to(torch.int32), b)
    _assert_raises(TypeError, separate_latent, ev, ctx, a, b > 0)
    _assert_raises(TypeError, separate_latent, ev.to(torch.complex64), ctx, a, b)
    _assert_raises(TypeError, separate_latent, ev.tolist(), ctx, a, b)
    _assert_raises(TypeError, separate_latent, ev, ctx, 1.0, b)
    _assert_raises(TypeError, separate_latent, ev, ctx, a, 1.0)

    # Device mismatch (CPU vs meta)
    _assert_raises(ValueError, separate_latent, ev, torch.empty(2, 3, 4, device="meta"), a, b)
    _assert_raises(ValueError, separate_latent, ev, ctx, torch.empty(2, 3, 1, device="meta"), b)
    _assert_raises(ValueError, separate_latent, ev, ctx, a, torch.empty(2, 3, 1, device="meta"))


if __name__ == "__main__":
    test_pointwise_double_reference_2d_and_3d()
    test_double_gradcheck_and_analytical_gradients()
    test_detach_behaviors_protect_prev_joint_separate()
    test_near_zero_and_large_bias()
    test_mixed_precision_and_autocast_disabled()
    test_truncation_position_independence_and_non_contiguous()
    test_validation_errors()
    print("All separate_read tests passed.")
