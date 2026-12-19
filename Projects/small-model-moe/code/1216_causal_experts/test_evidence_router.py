from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List, Tuple

import torch

try:
    from .evidence_router import evidence_keys, feature_residual
except ImportError:
    try:
        from evidence_router import evidence_keys, feature_residual
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from evidence_router import evidence_keys, feature_residual

_FEATURE_MODES = ("dense", "signed", "positive", "fixed")
_EVIDENCE_MODES = (
    "posterior",
    "rotate",
    "opposite",
    "stop",
    "residual",
    "prior",
    "only",
)


def _assert_raises(exc_types, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_types:
        return
    raise AssertionError(f"Expected {exc_types} to be raised, but nothing was raised")


def _softmax_list(xs: List[float]) -> List[float]:
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [v / s for v in exps]


def _ref_feature_residual(
    error: torch.Tensor,
    basis: torch.Tensor,
    k: int,
    mode: str,
) -> torch.Tensor:
    """Explicit double-precision scalar-loop reference for feature_residual."""
    out_dtype = (
        torch.float64
        if (error.dtype == torch.float64 and basis.dtype == torch.float64)
        else torch.float32
    )
    err_l = error.detach().to(dtype=torch.float64, device="cpu").tolist()
    bas_l = basis.detach().to(dtype=torch.float64, device="cpu").tolist()

    B, T, K = error.shape
    H = basis.shape[0]
    out = [[[0.0] * H for _ in range(T)] for _ in range(B)]

    for b in range(B):
        for t in range(T):
            z = [
                sum(err_l[b][t][j] * bas_l[h][j] for j in range(K))
                for h in range(H)
            ]
            if mode == "dense":
                out[b][t] = z
            elif mode in ("signed", "fixed"):
                ranked = sorted(range(H), key=lambda h: abs(z[h]), reverse=True)
                keep = set(ranked[:k])
                out[b][t] = [z[h] if h in keep else 0.0 for h in range(H)]
            elif mode == "positive":
                rz = [z[h] if z[h] > 0.0 else 0.0 for h in range(H)]
                ranked = sorted(range(H), key=lambda h: rz[h], reverse=True)
                keep = set(ranked[:k])
                out[b][t] = [rz[h] if h in keep else 0.0 for h in range(H)]
            else:
                raise AssertionError(f"Unexpected mode {mode}")

    return torch.tensor(out, dtype=out_dtype)


def _ref_evidence_keys(
    prior: torch.Tensor,
    evidence: torch.Tensor,
    mode: str = "posterior",
    gain: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Explicit double-precision scalar-loop reference for evidence_keys."""
    out_dtype = (
        torch.float64
        if (prior.dtype == torch.float64 and evidence.dtype == torch.float64)
        else torch.float32
    )
    pr_l = prior.detach().to(dtype=torch.float64, device="cpu").tolist()
    ev_l = evidence.detach().to(dtype=torch.float64, device="cpu").tolist()

    B, T, E = prior.shape
    keys_out = [[[0.0] * E for _ in range(T)] for _ in range(B)]
    p0_out = [[[0.0] * E for _ in range(T)] for _ in range(B)]
    post_out = [[[0.0] * E for _ in range(T)] for _ in range(B)]

    for b in range(B):
        for t in range(T):
            L = [0.0] * E if t == 0 else list(pr_l[b][t - 1])
            if mode == "rotate":
                F_ev = [ev_l[b][t][(e - 1) % E] for e in range(E)]
            elif mode == "opposite":
                F_ev = [-ev_l[b][t][e] for e in range(E)]
            else:
                F_ev = list(ev_l[b][t])

            p0 = _softmax_list(L)
            post = _softmax_list([L[e] + gain * F_ev[e] for e in range(E)])
            p0_out[b][t] = p0
            post_out[b][t] = post

            if mode in ("posterior", "rotate", "opposite", "stop"):
                keys_out[b][t] = [E * post[e] for e in range(E)]
            elif mode == "residual":
                keys_out[b][t] = [E * (post[e] - p0[e]) for e in range(E)]
            elif mode == "prior":
                keys_out[b][t] = [E * p0[e] for e in range(E)]
            elif mode == "only":
                only_p = _softmax_list([gain * F_ev[e] for e in range(E)])
                keys_out[b][t] = [E * only_p[e] for e in range(E)]
            else:
                raise AssertionError(f"Unexpected mode {mode}")

    return (
        torch.tensor(keys_out, dtype=out_dtype),
        torch.tensor(p0_out, dtype=out_dtype),
        torch.tensor(post_out, dtype=out_dtype),
    )


def test_feature_residual_double_reference_all_modes_and_ties():
    torch.manual_seed(7)
    B, T, K, H = 2, 4, 5, 6

    for dtype in (torch.float64, torch.float32):
        tol = 1e-12 if dtype == torch.float64 else 1e-5
        error = torch.randn(B, T, K, dtype=dtype)
        basis = torch.randn(H, K, dtype=dtype)

        for mode in _FEATURE_MODES:
            for k in (1, 3, H):
                code = feature_residual(error, basis, k, mode)
                ref = _ref_feature_residual(error, basis, k, mode)
                assert code.shape == (B, T, H)
                assert code.dtype == dtype
                torch.testing.assert_close(code, ref, rtol=tol, atol=tol)
                if mode != "dense":
                    nnz = (code != 0).sum(dim=-1)
                    assert (nnz <= k).all().item()

    # Tie-handling: strictly at most k non-zeros even when all entries have identical magnitude
    err_tie = torch.ones(2, 3, 2, dtype=torch.float64)
    bas_pos_tie = torch.ones(5, 2, dtype=torch.float64)  # z = [2, 2, 2, 2, 2]
    bas_signed_tie = torch.tensor(
        [[1.0, 1.0], [-1.0, -1.0], [1.0, 1.0], [-1.0, -1.0], [1.0, 1.0]],
        dtype=torch.float64,
    )
    for k in (1, 2, 4):
        code_s = feature_residual(err_tie, bas_signed_tie, k, "signed")
        code_f = feature_residual(err_tie, bas_signed_tie, k, "fixed")
        code_p = feature_residual(err_tie, bas_pos_tie, k, "positive")
        assert torch.equal((code_s != 0).sum(dim=-1), torch.full((2, 3), k, dtype=torch.int64))
        assert torch.equal((code_f != 0).sum(dim=-1), torch.full((2, 3), k, dtype=torch.int64))
        assert torch.equal((code_p != 0).sum(dim=-1), torch.full((2, 3), k, dtype=torch.int64))
        torch.testing.assert_close(
            code_s.abs().sum(dim=-1),
            torch.full((2, 3), 2.0 * k, dtype=torch.float64),
            rtol=1e-12,
            atol=1e-12,
        )

    # All-negative inputs in positive mode yield all zeros
    code_neg = feature_residual(err_tie, -bas_pos_tie, 3, "positive")
    assert torch.equal(code_neg, torch.zeros(2, 3, 5, dtype=torch.float64))

    # Single timestep T=1 and H=1, K=1
    err1 = torch.randn(1, 1, 1, dtype=torch.float64)
    bas1 = torch.randn(1, 1, dtype=torch.float64)
    for mode in _FEATURE_MODES:
        c1 = feature_residual(err1, bas1, 1, mode)
        r1 = _ref_feature_residual(err1, bas1, 1, mode)
        torch.testing.assert_close(c1, r1, rtol=1e-12, atol=1e-12)


def test_evidence_keys_double_reference_all_modes_and_single_step():
    torch.manual_seed(11)
    B, T, E = 2, 5, 4

    for dtype in (torch.float64, torch.float32):
        tol = 1e-12 if dtype == torch.float64 else 1e-5
        prior = torch.randn(B, T, E, dtype=dtype)
        evidence = torch.randn(B, T, E, dtype=dtype)

        # Default arguments: mode='posterior', gain=1.0
        k_def, p0_def, post_def = evidence_keys(prior, evidence)
        k_ref, p0_ref, post_ref = _ref_evidence_keys(prior, evidence, "posterior", 1.0)
        torch.testing.assert_close(k_def, k_ref, rtol=tol, atol=tol)
        torch.testing.assert_close(p0_def, p0_ref, rtol=tol, atol=tol)
        torch.testing.assert_close(post_def, post_ref, rtol=tol, atol=tol)

        for mode in _EVIDENCE_MODES:
            for gain in (0.0, 0.75, 2.5):
                keys, p0, post = evidence_keys(prior, evidence, mode=mode, gain=gain)
                k_r, p0_r, post_r = _ref_evidence_keys(
                    prior, evidence, mode=mode, gain=gain
                )
                assert keys.dtype == dtype and p0.dtype == dtype and post.dtype == dtype
                assert keys.shape == (B, T, E)
                torch.testing.assert_close(keys, k_r, rtol=tol, atol=tol)
                torch.testing.assert_close(p0, p0_r, rtol=tol, atol=tol)
                torch.testing.assert_close(post, post_r, rtol=tol, atol=tol)

                # At t = 0, p0 is strictly uniform 1/E
                torch.testing.assert_close(
                    p0[:, 0, :],
                    torch.full((B, E), 1.0 / E, dtype=dtype),
                    rtol=tol,
                    atol=tol,
                )

    # Single time step T = 1: L[:, 0] == 0, prior never used
    prior1 = torch.randn(2, 1, 3, dtype=torch.float64)
    ev1 = torch.randn(2, 1, 3, dtype=torch.float64)
    for mode in _EVIDENCE_MODES:
        keys, p0, post = evidence_keys(prior1, ev1, mode=mode, gain=1.3)
        k_r, p0_r, post_r = _ref_evidence_keys(prior1, ev1, mode=mode, gain=1.3)
        torch.testing.assert_close(keys, k_r, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(p0, p0_r, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(post, post_r, rtol=1e-12, atol=1e-12)


def test_gradients_and_detach_cutoffs():
    # 1) feature_residual gradcheck with deterministic well-separated z values
    err = torch.tensor(
        [[[1.0, 0.5, -0.4], [-0.8, 1.2, 0.3]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    basis = torch.tensor(
        [
            [2.0, 0.3, -0.1],
            [-0.2, 1.8, 0.4],
            [-1.5, -0.7, 0.2],
            [0.1, -0.2, 0.6],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )

    for mode in ("dense", "signed", "positive"):
        for k in (1, 2, 4):
            assert torch.autograd.gradcheck(
                lambda e_, b_: feature_residual(e_, b_, k, mode),
                (err, basis),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )

    # 'fixed' matches 'signed' forward and error.grad, while detaching basis (basis.grad is None)
    basis_const = basis.detach()
    for k in (1, 2):
        assert torch.autograd.gradcheck(
            lambda e_: feature_residual(e_, basis_const, k, "fixed"),
            (err,),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

        e_s = err.detach().clone().requires_grad_(True)
        b_s = basis.detach().clone().requires_grad_(True)
        e_f = err.detach().clone().requires_grad_(True)
        b_f = basis.detach().clone().requires_grad_(True)
        g = torch.randn(1, 2, 4, dtype=torch.float64)

        y_s = feature_residual(e_s, b_s, k, "signed")
        y_f = feature_residual(e_f, b_f, k, "fixed")
        torch.testing.assert_close(y_f, y_s, rtol=0.0, atol=0.0)

        (y_s * g).sum().backward()
        (y_f * g).sum().backward()
        torch.testing.assert_close(e_f.grad, e_s.grad, rtol=1e-12, atol=1e-12)
        assert b_s.grad is not None and b_s.grad.abs().max().item() > 1e-3
        assert b_f.grad is None

    # 2) evidence_keys gradcheck across all modes (T = 4 and T = 1)
    torch.manual_seed(19)
    for T in (4, 1):
        prior = torch.randn(2, T, 3, dtype=torch.float64, requires_grad=True)
        ev = torch.randn(2, T, 3, dtype=torch.float64, requires_grad=True)

        for mode in ("posterior", "rotate", "opposite", "residual", "prior", "only"):
            assert torch.autograd.gradcheck(
                lambda p_, e_: evidence_keys(p_, e_, mode=mode, gain=1.2),
                (prior, ev),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )

        # 'stop' mode: gradcheck w.r.t. evidence on (keys, post)
        prior_const = prior.detach()
        assert torch.autograd.gradcheck(
            lambda e_: evidence_keys(prior_const, e_, mode="stop", gain=1.2)[0::2],
            (ev,),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

    # Verify 'stop' completely cuts gradient to prior (even through p0 and post)
    # while preserving exact forward and evidence.grad of 'posterior'
    prior0 = torch.randn(2, 4, 3, dtype=torch.float64)
    ev0 = torch.randn(2, 4, 3, dtype=torch.float64)
    g1 = torch.randn(2, 4, 3, dtype=torch.float64)
    g2 = torch.randn(2, 4, 3, dtype=torch.float64)
    g3 = torch.randn(2, 4, 3, dtype=torch.float64)

    p_post = prior0.clone().requires_grad_(True)
    e_post = ev0.clone().requires_grad_(True)
    k_p, p0_p, post_p = evidence_keys(p_post, e_post, mode="posterior", gain=1.4)
    (k_p * g1 + p0_p * g2 + post_p * g3).sum().backward()

    p_stop = prior0.clone().requires_grad_(True)
    e_stop = ev0.clone().requires_grad_(True)
    k_s, p0_s, post_s = evidence_keys(p_stop, e_stop, mode="stop", gain=1.4)
    (k_s * g1 + p0_s * g2 + post_s * g3).sum().backward()

    torch.testing.assert_close(k_s, k_p, rtol=0.0, atol=0.0)
    torch.testing.assert_close(p0_s, p0_p, rtol=0.0, atol=0.0)
    torch.testing.assert_close(post_s, post_p, rtol=0.0, atol=0.0)
    assert p_post.grad is not None and p_post.grad[:, :-1].abs().max().item() > 1e-3
    assert p_stop.grad is None
    torch.testing.assert_close(e_stop.grad, e_post.grad, rtol=1e-12, atol=1e-12)


def test_no_future_or_current_prior_leakage():
    torch.manual_seed(29)
    B, T, K, H, E = 2, 6, 4, 5, 4

    # 1) feature_residual position independence & prefix truncation
    err = torch.randn(B, T, K, dtype=torch.float64)
    bas = torch.randn(H, K, dtype=torch.float64)
    for mode in _FEATURE_MODES:
        c_full = feature_residual(err, bas, 2, mode)
        for t1 in (1, 3, 5):
            c_pre = feature_residual(err[:, :t1], bas, 2, mode)
            torch.testing.assert_close(c_pre, c_full[:, :t1], rtol=1e-12, atol=1e-12)

            err_p = err.clone()
            err_p[:, t1:] = torch.randn_like(err_p[:, t1:]) * 25.0
            c_p = feature_residual(err_p, bas, 2, mode)
            torch.testing.assert_close(c_p[:, :t1], c_full[:, :t1], rtol=1e-12, atol=1e-12)

            err_g = err.clone().requires_grad_(True)
            feature_residual(err_g, bas, 2, mode)[:, :t1].square().sum().backward()
            assert torch.equal(err_g.grad[:, t1:], torch.zeros_like(err_g.grad[:, t1:]))

    # 2) evidence_keys strict prior lag (cannot see prior[:, t:] or evidence[:, t+1:])
    prior = torch.randn(B, T, E, dtype=torch.float64)
    ev = torch.randn(B, T, E, dtype=torch.float64)
    for mode in _EVIDENCE_MODES:
        k_full, p0_full, post_full = evidence_keys(prior, ev, mode=mode, gain=1.1)

        for t1 in (1, 3, 5):
            # Prefix truncation
            k_pre, p0_pre, post_pre = evidence_keys(
                prior[:, :t1], ev[:, :t1], mode=mode, gain=1.1
            )
            torch.testing.assert_close(k_pre, k_full[:, :t1], rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(p0_pre, p0_full[:, :t1], rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(post_pre, post_full[:, :t1], rtol=1e-12, atol=1e-12)

            # Perturbing prior[:, t1 - 1:] (including current prior at t1 - 1!) and ev[:, t1:]
            # must not alter outputs at [:, :t1].
            prior_p = prior.clone()
            prior_p[:, t1 - 1 :] = torch.randn_like(prior_p[:, t1 - 1 :]) * 25.0
            ev_p = ev.clone()
            ev_p[:, t1:] = torch.randn_like(ev_p[:, t1:]) * 25.0
            k_p, p0_p, post_p = evidence_keys(prior_p, ev_p, mode=mode, gain=1.1)
            torch.testing.assert_close(k_p[:, :t1], k_full[:, :t1], rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(p0_p[:, :t1], p0_full[:, :t1], rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(post_p[:, :t1], post_full[:, :t1], rtol=1e-12, atol=1e-12)

            # Backward from prefix [:, :t1] gives zero gradient on prior[:, t1 - 1:] and ev[:, t1:]
            p_g = prior.clone().requires_grad_(True)
            e_g = ev.clone().requires_grad_(True)
            k_g, p0_g, post_g = evidence_keys(p_g, e_g, mode=mode, gain=1.1)
            loss = (
                k_g[:, :t1].square().sum()
                + p0_g[:, :t1].square().sum()
                + post_g[:, :t1].square().sum()
            )
            loss.backward()
            if mode == "stop":
                assert p_g.grad is None
            else:
                assert p_g.grad is not None
                assert torch.equal(
                    p_g.grad[:, t1 - 1 :], torch.zeros_like(p_g.grad[:, t1 - 1 :])
                )
            assert e_g.grad is not None
            assert torch.equal(e_g.grad[:, t1:], torch.zeros_like(e_g.grad[:, t1:]))


def test_mixed_precision_non_contiguous_and_cpu_autocast():
    torch.manual_seed(43)
    B, T, K, H, E = 2, 4, 5, 6, 4

    # 1) Mixed precision feature_residual
    err_bf = torch.randn(B, T, K, dtype=torch.bfloat16, requires_grad=True)
    bas_fp16 = torch.randn(H, K, dtype=torch.float16, requires_grad=True)
    code_mix = feature_residual(err_bf, bas_fp16, 3, "signed")
    assert code_mix.dtype == torch.float32
    code_mix.square().sum().backward()
    assert err_bf.grad is not None and err_bf.grad.dtype == torch.bfloat16 and torch.isfinite(err_bf.grad).all()
    assert bas_fp16.grad is not None and bas_fp16.grad.dtype == torch.float16 and torch.isfinite(bas_fp16.grad).all()

    # Partial float64 -> float32; all float64 -> float64
    err64 = torch.randn(B, T, K, dtype=torch.float64)
    bas64 = torch.randn(H, K, dtype=torch.float64)
    assert feature_residual(err64, bas64.to(torch.float32), 2, "dense").dtype == torch.float32
    code64 = feature_residual(err64, bas64, 2, "signed")
    assert code64.dtype == torch.float64

    # 2) Mixed precision evidence_keys
    pr_bf = torch.randn(B, T, E, dtype=torch.bfloat16, requires_grad=True)
    ev_fp16 = torch.randn(B, T, E, dtype=torch.float16, requires_grad=True)
    k_mix, p0_mix, post_mix = evidence_keys(pr_bf, ev_fp16, mode="residual", gain=1.5)
    assert k_mix.dtype == torch.float32 and p0_mix.dtype == torch.float32 and post_mix.dtype == torch.float32
    (k_mix.square().sum() + post_mix.square().sum()).backward()
    assert pr_bf.grad is not None and pr_bf.grad.dtype == torch.bfloat16 and torch.isfinite(pr_bf.grad).all()
    assert ev_fp16.grad is not None and ev_fp16.grad.dtype == torch.float16 and torch.isfinite(ev_fp16.grad).all()

    pr64 = torch.randn(B, T, E, dtype=torch.float64)
    ev64 = torch.randn(B, T, E, dtype=torch.float64)
    k_part, p0_part, post_part = evidence_keys(pr64, ev64.to(torch.float32))
    assert k_part.dtype == torch.float32 and p0_part.dtype == torch.float32 and post_part.dtype == torch.float32
    k64, p064, post64 = evidence_keys(pr64, ev64, mode="posterior", gain=1.2)
    assert k64.dtype == torch.float64 and p064.dtype == torch.float64 and post64.dtype == torch.float64

    # 3) CPU autocast must be disabled in both functions
    err32 = err64.to(torch.float32)
    bas32 = bas64.to(torch.float32)
    pr32 = pr64.to(torch.float32)
    ev32 = ev64.to(torch.float32)

    ref_code32 = feature_residual(err32, bas32, 2, "signed")
    ref_k32, ref_p032, ref_post32 = evidence_keys(pr32, ev32, mode="posterior", gain=1.2)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        ac_code32 = feature_residual(err32, bas32, 2, "signed")
        ac_code64 = feature_residual(err64, bas64, 2, "signed")
        ac_k32, ac_p032, ac_post32 = evidence_keys(pr32, ev32, mode="posterior", gain=1.2)
        ac_k64, ac_p064, ac_post64 = evidence_keys(pr64, ev64, mode="posterior", gain=1.2)

    assert ac_code32.dtype == torch.float32 and ac_code64.dtype == torch.float64
    torch.testing.assert_close(ac_code32, ref_code32, rtol=0.0, atol=0.0)
    torch.testing.assert_close(ac_code64, code64, rtol=0.0, atol=0.0)

    assert ac_k32.dtype == torch.float32 and ac_p032.dtype == torch.float32 and ac_post32.dtype == torch.float32
    assert ac_k64.dtype == torch.float64 and ac_p064.dtype == torch.float64 and ac_post64.dtype == torch.float64
    torch.testing.assert_close(ac_k32, ref_k32, rtol=0.0, atol=0.0)
    torch.testing.assert_close(ac_p032, ref_p032, rtol=0.0, atol=0.0)
    torch.testing.assert_close(ac_post32, ref_post32, rtol=0.0, atol=0.0)
    torch.testing.assert_close(ac_k64, k64, rtol=0.0, atol=0.0)
    torch.testing.assert_close(ac_p064, p064, rtol=0.0, atol=0.0)
    torch.testing.assert_close(ac_post64, post64, rtol=0.0, atol=0.0)

    # 4) Non-contiguous inputs match contiguous outputs
    err_nc = err64.transpose(0, 1).contiguous().transpose(0, 1)
    bas_nc = bas64.transpose(0, 1).contiguous().transpose(0, 1)
    pr_nc = pr64.transpose(0, 1).contiguous().transpose(0, 1)
    ev_nc = ev64.transpose(0, 1).contiguous().transpose(0, 1)
    for t_nc in (err_nc, bas_nc, pr_nc, ev_nc):
        assert not t_nc.is_contiguous()

    torch.testing.assert_close(
        feature_residual(err_nc, bas_nc, 2, "signed"), code64, rtol=1e-12, atol=1e-12
    )
    k_nc, p0_nc, post_nc = evidence_keys(pr_nc, ev_nc, mode="posterior", gain=1.2)
    torch.testing.assert_close(k_nc, k64, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(p0_nc, p064, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(post_nc, post64, rtol=1e-12, atol=1e-12)


def test_validation_errors():
    err = torch.randn(2, 3, 4)
    bas = torch.randn(5, 4)
    pr = torch.randn(2, 3, 4)
    ev = torch.randn(2, 3, 4)

    # feature_residual invalid inputs
    _assert_raises(TypeError, feature_residual, err.to(torch.int64), bas, 2, "signed")
    _assert_raises(TypeError, feature_residual, err > 0, bas, 2, "signed")
    _assert_raises(TypeError, feature_residual, err, bas.to(torch.complex64), 2, "signed")
    _assert_raises(TypeError, feature_residual, err.tolist(), bas, 2, "signed")
    _assert_raises(ValueError, feature_residual, torch.randn(2, 4), bas, 2, "signed")
    _assert_raises(ValueError, feature_residual, err, torch.randn(5, 4, 1), 2, "signed")
    _assert_raises(ValueError, feature_residual, err, torch.randn(5, 3), 2, "signed")
    _assert_raises(ValueError, feature_residual, torch.empty(0, 3, 4), bas, 2, "signed")
    _assert_raises(ValueError, feature_residual, torch.empty(2, 0, 4), bas, 2, "signed")
    _assert_raises(ValueError, feature_residual, torch.empty(2, 3, 0), torch.empty(5, 0), 2, "signed")
    _assert_raises(ValueError, feature_residual, err, torch.empty(0, 4), 1, "signed")
    _assert_raises(TypeError, feature_residual, err, bas, True, "signed")
    _assert_raises(TypeError, feature_residual, err, bas, False, "signed")
    _assert_raises(TypeError, feature_residual, err, bas, 2.0, "signed")
    _assert_raises(ValueError, feature_residual, err, bas, 0, "signed")
    _assert_raises(ValueError, feature_residual, err, bas, -1, "signed")
    _assert_raises(ValueError, feature_residual, err, bas, 6, "signed")
    _assert_raises(ValueError, feature_residual, err, bas, 0, "dense")
    _assert_raises(TypeError, feature_residual, err, bas, 2, None)
    _assert_raises(ValueError, feature_residual, err, bas, 2, "unknown")
    _assert_raises(ValueError, feature_residual, err, torch.empty(5, 4, device="meta"), 2, "signed")

    # evidence_keys invalid inputs
    _assert_raises(TypeError, evidence_keys, pr.to(torch.int64), ev)
    _assert_raises(TypeError, evidence_keys, pr > 0, ev)
    _assert_raises(TypeError, evidence_keys, pr, ev.to(torch.complex64))
    _assert_raises(TypeError, evidence_keys, pr, ev.tolist())
    _assert_raises(ValueError, evidence_keys, torch.randn(2, 4), torch.randn(2, 4))
    _assert_raises(ValueError, evidence_keys, pr, torch.randn(2, 3, 4, 1))
    _assert_raises(ValueError, evidence_keys, pr, torch.randn(1, 3, 4))
    _assert_raises(ValueError, evidence_keys, pr, torch.randn(2, 1, 4))
    _assert_raises(ValueError, evidence_keys, pr, torch.randn(2, 3, 1))
    _assert_raises(ValueError, evidence_keys, torch.empty(0, 3, 4), torch.empty(0, 3, 4))
    _assert_raises(ValueError, evidence_keys, torch.empty(2, 0, 4), torch.empty(2, 0, 4))
    _assert_raises(ValueError, evidence_keys, torch.randn(2, 3, 1), torch.randn(2, 3, 1))
    _assert_raises(TypeError, evidence_keys, pr, ev, mode=123)
    _assert_raises(ValueError, evidence_keys, pr, ev, mode="unknown")
    _assert_raises(TypeError, evidence_keys, pr, ev, gain=True)
    _assert_raises(TypeError, evidence_keys, pr, ev, gain=False)
    _assert_raises(TypeError, evidence_keys, pr, ev, gain=1 + 0j)
    _assert_raises(TypeError, evidence_keys, pr, ev, gain=torch.tensor(1.0))
    _assert_raises(ValueError, evidence_keys, pr, ev, gain=-0.1)
    _assert_raises(ValueError, evidence_keys, pr, ev, gain=float("nan"))
    _assert_raises(ValueError, evidence_keys, pr, ev, gain=float("inf"))
    _assert_raises(ValueError, evidence_keys, pr, ev, gain=float("-inf"))
    _assert_raises(ValueError, evidence_keys, pr, torch.empty(2, 3, 4, device="meta"))


if __name__ == "__main__":
    test_feature_residual_double_reference_all_modes_and_ties()
    test_evidence_keys_double_reference_all_modes_and_single_step()
    test_gradients_and_detach_cutoffs()
    test_no_future_or_current_prior_leakage()
    test_mixed_precision_non_contiguous_and_cpu_autocast()
    test_validation_errors()
    print("All evidence_router tests passed.")
