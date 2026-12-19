from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F

try:
    from .channel_read import channel_queries, channel_values
except ImportError:
    try:
        from channel_read import channel_queries, channel_values
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from channel_read import channel_queries, channel_values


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


def _ref_channel_queries(
    h: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    groups: int,
    mode: str,
    alpha: float,
    active: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent scalar-loop reference implementation on CPU."""
    dtype = (
        torch.float64
        if (
            h.dtype == torch.float64
            and weight.dtype == torch.float64
            and bias.dtype == torch.float64
        )
        else torch.float32
    )
    h_list = h.detach().to(dtype=dtype, device="cpu").tolist()
    w_list = weight.detach().to(dtype=dtype, device="cpu").tolist()
    b_list = bias.detach().to(dtype=dtype, device="cpu").tolist()

    B, T, D = h.shape
    E = weight.shape[0]
    G = groups
    d_g = D // G
    sqrt_g = math.sqrt(G)
    denom = math.sqrt(1.0 + (alpha * alpha) * (1.0 - 1.0 / G))

    q_out = [[[[0.0] * E for _ in range(G)] for _ in range(T)] for _ in range(B)]
    s_out = [[[0.0] * E for _ in range(T)] for _ in range(B)]
    sel_out = [[[True] * G for _ in range(T)] for _ in range(B)]

    for b in range(B):
        for t in range(T):
            z = [[0.0] * E for _ in range(G)]
            for g in range(G):
                start = g * d_g
                for e in range(E):
                    dot = 0.0
                    for j in range(d_g):
                        dot += h_list[b][t][start + j] * w_list[e][start + j]
                    z[g][e] = dot

            l = [0.0] * E
            for e in range(E):
                acc = 0.0
                for g in range(G):
                    acc += z[g][e]
                l[e] = acc

            S = _softmax_list([l[e] + b_list[e] for e in range(E)])
            s_out[b][t] = S

            if mode == "base":
                for g in range(G):
                    q_out[b][t][g] = list(S)
                continue

            if mode == "local":
                for g in range(G):
                    q_out[b][t][g] = _softmax_list(
                        [sqrt_g * z[g][e] + b_list[e] for e in range(E)]
                    )
                continue

            L = [
                [sqrt_g * (z[g][e] - l[e] / G) for e in range(E)]
                for g in range(G)
            ]
            R = [
                _softmax_list(
                    [(l[e] + alpha * L[g][e]) / denom + b_list[e] for e in range(E)]
                )
                for g in range(G)
            ]

            if active > 0:
                scores = []
                for g in range(G):
                    mean_l = sum(L[g]) / E
                    sc = sum((L[g][e] - mean_l) ** 2 for e in range(E))
                    scores.append(sc)
                ranked = sorted(range(G), key=lambda g: (-scores[g], g))
                chosen = set(ranked[:active])
                sel_out[b][t] = [g in chosen for g in range(G)]
                R_eff = [list(R[g]) if g in chosen else list(S) for g in range(G)]
            else:
                R_eff = R

            if mode == "joint":
                q_out[b][t] = R_eff
            elif mode == "mean":
                mean_r = [
                    sum(R_eff[g][e] for g in range(G)) / G for e in range(E)
                ]
                for g in range(G):
                    q_out[b][t][g] = list(mean_r)
            elif mode == "position":
                for g in range(G):
                    src_g = (g + t + 1) % G
                    q_out[b][t][g] = list(R_eff[src_g])
            else:
                raise AssertionError(f"Unexpected mode {mode}")

    return (
        torch.tensor(q_out, dtype=dtype),
        torch.tensor(s_out, dtype=dtype),
        torch.tensor(sel_out, dtype=torch.bool),
    )


def _ref_channel_values(q: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Independent scalar-loop reference implementation on CPU."""
    dtype = (
        torch.float64
        if (q.dtype == torch.float64 and values.dtype == torch.float64)
        else torch.float32
    )
    q_list = q.detach().to(dtype=dtype, device="cpu").tolist()
    v_list = values.detach().to(dtype=dtype, device="cpu").tolist()

    B, T, G, E = q.shape
    K = values.shape[3]
    k_g = K // G

    out = [[[0.0] * K for _ in range(T)] for _ in range(B)]
    for b in range(B):
        for t in range(T):
            for g in range(G):
                start = g * k_g
                for j in range(k_g):
                    acc = 0.0
                    for e in range(E):
                        acc += q_list[b][t][g][e] * v_list[b][t][e][start + j]
                    out[b][t][start + j] = acc

    return torch.tensor(out, dtype=dtype)


def test_elementwise_reference_dense_and_sparse():
    torch.manual_seed(7)
    B, T, D, E, G, K = 2, 5, 12, 4, 3, 9

    for dtype in (torch.float32, torch.float64):
        tol = 1e-5 if dtype == torch.float32 else 1e-12
        h = torch.randn(B, T, D, dtype=dtype)
        weight = torch.randn(E, D, dtype=dtype)
        bias = torch.randn(E, dtype=dtype)
        values = torch.randn(B, T, E, K, dtype=dtype)

        for mode in ("joint", "base", "mean", "local", "position"):
            for alpha in (0.0, 1.35):
                q, shared, selected = channel_queries(
                    h, weight, bias, G, mode, alpha, active=0
                )
                q_ref, s_ref, sel_ref = _ref_channel_queries(
                    h, weight, bias, G, mode, alpha, active=0
                )
                assert q.dtype == dtype
                assert shared.dtype == dtype
                assert selected.dtype == torch.bool
                torch.testing.assert_close(q, q_ref, rtol=tol, atol=tol)
                torch.testing.assert_close(shared, s_ref, rtol=tol, atol=tol)
                assert torch.equal(selected, sel_ref)
                assert selected.all().item()

                mixed = channel_values(q, values)
                mixed_ref = _ref_channel_values(q, values)
                assert mixed.dtype == dtype
                torch.testing.assert_close(mixed, mixed_ref, rtol=tol, atol=tol)

        for mode in ("joint", "position", "mean"):
            for active in (1, 2, G):
                q, shared, selected = channel_queries(
                    h, weight, bias, G, mode, alpha=0.85, active=active
                )
                q_ref, s_ref, sel_ref = _ref_channel_queries(
                    h, weight, bias, G, mode, alpha=0.85, active=active
                )
                torch.testing.assert_close(q, q_ref, rtol=tol, atol=tol)
                torch.testing.assert_close(shared, s_ref, rtol=tol, atol=tol)
                assert torch.equal(selected, sel_ref)
                assert torch.equal(
                    selected.sum(dim=-1),
                    torch.full((B, T), active, dtype=torch.int64),
                )

                mixed = channel_values(q, values)
                mixed_ref = _ref_channel_values(q, values)
                torch.testing.assert_close(mixed, mixed_ref, rtol=tol, atol=tol)


def test_sparse_and_dense_identities():
    torch.manual_seed(11)
    B, T, D, E, G = 2, 4, 12, 5, 4
    h = torch.randn(B, T, D, dtype=torch.float64)
    weight = torch.randn(E, D, dtype=torch.float64)
    bias = torch.randn(E, dtype=torch.float64)

    # active == G equals active == 0
    for mode in ("joint", "position", "mean"):
        q0, s0, sel0 = channel_queries(h, weight, bias, G, mode, alpha=1.2, active=0)
        qg, sg, selg = channel_queries(h, weight, bias, G, mode, alpha=1.2, active=G)
        torch.testing.assert_close(qg, q0, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(sg, s0, rtol=1e-12, atol=1e-12)
        assert torch.equal(selg, sel0)

    # alpha == 0 makes joint, mean, position match base
    q_base, s_base, _ = channel_queries(h, weight, bias, G, "base", alpha=0.0, active=0)
    for mode in ("joint", "mean", "position"):
        for active in (0, 2):
            q_m, s_m, _ = channel_queries(
                h, weight, bias, G, mode, alpha=0.0, active=active
            )
            torch.testing.assert_close(q_m, q_base, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(s_m, s_base, rtol=1e-12, atol=1e-12)

    # selected is computed before shift/mean, so joint/position/mean share the exact same mask
    q_j, _, sel_j = channel_queries(h, weight, bias, G, "joint", alpha=1.1, active=2)
    q_m, _, sel_m = channel_queries(h, weight, bias, G, "mean", alpha=1.1, active=2)
    q_p, _, sel_p = channel_queries(h, weight, bias, G, "position", alpha=1.1, active=2)
    assert torch.equal(sel_j, sel_m)
    assert torch.equal(sel_j, sel_p)
    torch.testing.assert_close(
        q_m, q_j.mean(dim=-2, keepdim=True).expand_as(q_j), rtol=1e-12, atol=1e-12
    )
    for t in range(T):
        for g in range(G):
            torch.testing.assert_close(
                q_p[:, t, g], q_j[:, t, (g + t + 1) % G], rtol=1e-12, atol=1e-12
            )

    # Distributions sum to 1 along expert axis
    for q_tensor in (q_base, q_j, q_m, q_p):
        torch.testing.assert_close(
            q_tensor.sum(dim=-1),
            torch.ones(B, T, G, dtype=torch.float64),
            rtol=1e-12,
            atol=1e-12,
        )


def test_linear_shared_equivalence():
    torch.manual_seed(19)
    B, T, D, E, G, K = 3, 4, 16, 5, 4, 12

    for dtype in (torch.float32, torch.float64):
        tol = 1e-6 if dtype == torch.float32 else 1e-12
        h = torch.randn(B, T, D, dtype=dtype)
        weight = torch.randn(E, D, dtype=dtype)
        bias = torch.randn(E, dtype=dtype)
        values = torch.randn(B, T, E, K, dtype=dtype)

        expected_shared = F.linear(h, weight, bias).softmax(dim=-1)
        for mode in ("joint", "base", "mean", "local", "position"):
            q, shared, _ = channel_queries(h, weight, bias, G, mode, alpha=0.9, active=0)
            torch.testing.assert_close(shared, expected_shared, rtol=tol, atol=tol)
            if mode == "base":
                mixed = channel_values(q, values)
                expected_mixed = torch.matmul(shared.unsqueeze(-2), values).squeeze(-2)
                torch.testing.assert_close(mixed, expected_mixed, rtol=tol, atol=tol)


def test_double_gradcheck_queries_values_and_composed():
    # Deterministic inputs with well-separated group scores so sparse masks do not flip under eps=1e-6.
    h = torch.tensor(
        [[
            [2.5, -1.3, 0.8, 0.4, 0.1, -0.05],
            [-1.8, 2.2, 1.2, -0.9, 0.05, 0.1],
            [0.2, -0.1, 2.4, -1.7, 0.9, 0.6],
        ]],
        dtype=torch.float64,
        requires_grad=True,
    )
    weight = torch.tensor(
        [
            [1.1, -0.6, 0.9, 0.5, 0.7, -0.8],
            [-0.7, 1.3, -0.4, 0.8, -0.5, 0.9],
            [0.3, 0.4, -1.0, -0.6, 0.6, 0.2],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    bias = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64, requires_grad=True)
    G = 3

    for mode in ("joint", "base", "mean", "local", "position"):
        assert torch.autograd.gradcheck(
            lambda h_, w_, b_: channel_queries(h_, w_, b_, G, mode, 0.8, active=0)[:2],
            (h, weight, bias),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

    for mode in ("joint", "position", "mean"):
        for active in (1, 2):
            assert torch.autograd.gradcheck(
                lambda h_, w_, b_: channel_queries(
                    h_, w_, b_, G, mode, 0.8, active=active
                )[:2],
                (h, weight, bias),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )

    torch.manual_seed(23)
    q_in = torch.randn(1, 3, G, 3, dtype=torch.float64).softmax(dim=-1).requires_grad_(True)
    values = torch.randn(1, 3, 3, 6, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        channel_values,
        (q_in, values),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    assert torch.autograd.gradcheck(
        lambda h_, w_, b_, v_: channel_values(
            channel_queries(h_, w_, b_, G, "position", 0.8, active=2)[0], v_
        ),
        (h, weight, bias, values),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_tie_breaking_prefers_smaller_indices():
    # Case 1: All groups strictly tied (score == 0 for all groups).
    G, E, D = 4, 3, 8
    h_zero = torch.zeros(2, 3, D, dtype=torch.float64)
    weight_rand = torch.randn(E, D, dtype=torch.float64)
    bias = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64)

    for mode in ("joint", "position", "mean"):
        for active in (1, 2, 3):
            _, _, sel = channel_queries(
                h_zero, weight_rand, bias, G, mode, alpha=1.0, active=active
            )
            expected = torch.zeros(2, 3, G, dtype=torch.bool)
            expected[..., :active] = True
            assert torch.equal(sel, expected)

    # Case 2: Exact partial tie: scores == [0.0, 8.0, 8.0, 8.0] for groups 0, 1, 2, 3.
    h_tie = torch.ones(1, 2, 4, dtype=torch.float64)
    w_tie = torch.tensor(
        [
            [0.0, 1.0, 0.0, -1.0],
            [0.0, -1.0, 1.0, 0.0],
            [0.0, 0.0, -1.0, 1.0],
        ],
        dtype=torch.float64,
    )
    b_tie = torch.zeros(3, dtype=torch.float64)

    expected_masks = {
        1: [False, True, False, False],
        2: [False, True, True, False],
        3: [False, True, True, True],
    }
    for mode in ("joint", "position", "mean"):
        for active, mask_list in expected_masks.items():
            q, shared, sel = channel_queries(
                h_tie, w_tie, b_tie, 4, mode, alpha=1.0, active=active
            )
            expected = torch.tensor(mask_list, dtype=torch.bool).view(1, 1, 4).expand(1, 2, 4)
            assert torch.equal(sel, expected)
            if mode == "position" and active == 1:
                # Only original group 1 is selected. At t=0, (g+0+1)%4 == 1 only for g=0.
                q_j, _, _ = channel_queries(
                    h_tie, w_tie, b_tie, 4, "joint", alpha=1.0, active=1
                )
                torch.testing.assert_close(q[0, 0, 0], q_j[0, 0, 1], rtol=1e-12, atol=1e-12)
                for g in (1, 2, 3):
                    torch.testing.assert_close(
                        q[0, 0, g], shared[0, 0], rtol=1e-12, atol=1e-12
                    )


def test_truncation_and_future_causality():
    torch.manual_seed(31)
    B, T, D, E, G, K = 2, 6, 8, 3, 4, 8
    h = torch.randn(B, T, D, dtype=torch.float64)
    weight = torch.randn(E, D, dtype=torch.float64)
    bias = torch.randn(E, dtype=torch.float64)
    values = torch.randn(B, T, E, K, dtype=torch.float64)

    configs = [
        ("joint", 0),
        ("base", 0),
        ("mean", 0),
        ("local", 0),
        ("position", 0),
        ("joint", 2),
        ("mean", 2),
        ("position", 2),
    ]

    for mode, active in configs:
        q_full, s_full, sel_full = channel_queries(
            h, weight, bias, G, mode, alpha=1.1, active=active
        )
        m_full = channel_values(q_full, values)

        for t1 in (1, 3, 5):
            # 1) Prefix truncation produces identical prefix outputs.
            q_pre, s_pre, sel_pre = channel_queries(
                h[:, :t1], weight, bias, G, mode, alpha=1.1, active=active
            )
            m_pre = channel_values(q_pre, values[:, :t1])
            torch.testing.assert_close(q_pre, q_full[:, :t1], rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(s_pre, s_full[:, :t1], rtol=1e-12, atol=1e-12)
            assert torch.equal(sel_pre, sel_full[:, :t1])
            torch.testing.assert_close(m_pre, m_full[:, :t1], rtol=1e-12, atol=1e-12)

            # 2) Perturbing future tokens does not alter prefix outputs.
            h_pert = h.clone()
            h_pert[:, t1:] = torch.randn_like(h_pert[:, t1:]) * 10.0 + 5.0
            v_pert = values.clone()
            v_pert[:, t1:] = torch.randn_like(v_pert[:, t1:]) * 10.0 - 5.0
            q_p, s_p, sel_p = channel_queries(
                h_pert, weight, bias, G, mode, alpha=1.1, active=active
            )
            m_p = channel_values(q_p, v_pert)
            torch.testing.assert_close(q_p[:, :t1], q_full[:, :t1], rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(s_p[:, :t1], s_full[:, :t1], rtol=1e-12, atol=1e-12)
            assert torch.equal(sel_p[:, :t1], sel_full[:, :t1])
            torch.testing.assert_close(m_p[:, :t1], m_full[:, :t1], rtol=1e-12, atol=1e-12)

            # 3) Backward pass from prefix-only loss has zero gradient on future tokens.
            h_g = h.clone().detach().requires_grad_(True)
            v_g = values.clone().detach().requires_grad_(True)
            q_g, s_g, _ = channel_queries(
                h_g, weight, bias, G, mode, alpha=1.1, active=active
            )
            m_g = channel_values(q_g, v_g)
            loss = (
                m_g[:, :t1].square().sum()
                + q_g[:, :t1].square().sum()
                + s_g[:, :t1].square().sum()
            )
            loss.backward()
            assert torch.equal(h_g.grad[:, t1:], torch.zeros_like(h_g.grad[:, t1:]))
            assert torch.equal(v_g.grad[:, t1:], torch.zeros_like(v_g.grad[:, t1:]))


def test_mixed_precision_and_autocast_disabled():
    torch.manual_seed(41)
    B, T, D, E, G, K = 2, 4, 8, 3, 4, 8

    # Mixed fp16 / bf16 / fp32 computes in fp32 and stays fully differentiable.
    h = torch.randn(B, T, D, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(E, D, dtype=torch.float32, requires_grad=True)
    b = torch.randn(E, dtype=torch.float16, requires_grad=True)
    v = torch.randn(B, T, E, K, dtype=torch.bfloat16, requires_grad=True)

    q, shared, sel = channel_queries(h, w, b, G, "position", alpha=0.7, active=2)
    mixed = channel_values(q, v)
    assert q.dtype == torch.float32
    assert shared.dtype == torch.float32
    assert sel.dtype == torch.bool
    assert mixed.dtype == torch.float32

    (mixed.sum() + shared.sum()).backward()
    assert h.grad is not None and h.grad.dtype == torch.bfloat16 and torch.isfinite(h.grad).all()
    assert w.grad is not None and w.grad.dtype == torch.float32 and torch.isfinite(w.grad).all()
    assert b.grad is not None and b.grad.dtype == torch.float16 and torch.isfinite(b.grad).all()
    assert v.grad is not None and v.grad.dtype == torch.bfloat16 and torch.isfinite(v.grad).all()

    # Partial float64 (not all double) must compute in float32.
    h64 = torch.randn(B, T, D, dtype=torch.float64)
    w32 = torch.randn(E, D, dtype=torch.float32)
    b64 = torch.randn(E, dtype=torch.float64)
    q_mix, s_mix, _ = channel_queries(h64, w32, b64, G, "joint", alpha=1.0, active=0)
    assert q_mix.dtype == torch.float32
    assert s_mix.dtype == torch.float32

    v64 = torch.randn(B, T, E, K, dtype=torch.float64)
    m_mix = channel_values(q_mix, v64)
    assert m_mix.dtype == torch.float32

    # All float64 computes in float64.
    w64 = w32.to(torch.float64)
    q64, s64, _ = channel_queries(h64, w64, b64, G, "joint", alpha=1.0, active=0)
    m64 = channel_values(q64, v64)
    assert q64.dtype == torch.float64
    assert s64.dtype == torch.float64
    assert m64.dtype == torch.float64

    # Autocast must be disabled inside both functions.
    h32 = h64.to(torch.float32)
    b32 = b64.to(torch.float32)
    v32 = v64.to(torch.float32)
    q_ref32, s_ref32, sel_ref32 = channel_queries(
        h32, w32, b32, G, "joint", alpha=1.0, active=2
    )
    m_ref32 = channel_values(q_ref32, v32)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        q_ac32, s_ac32, sel_ac32 = channel_queries(
            h32, w32, b32, G, "joint", alpha=1.0, active=2
        )
        m_ac32 = channel_values(q_ac32, v32)
        q_ac64, s_ac64, _ = channel_queries(
            h64, w64, b64, G, "joint", alpha=1.0, active=0
        )
        m_ac64 = channel_values(q_ac64, v64)

    assert q_ac32.dtype == torch.float32
    assert s_ac32.dtype == torch.float32
    assert m_ac32.dtype == torch.float32
    torch.testing.assert_close(q_ac32, q_ref32, rtol=0.0, atol=0.0)
    torch.testing.assert_close(s_ac32, s_ref32, rtol=0.0, atol=0.0)
    assert torch.equal(sel_ac32, sel_ref32)
    torch.testing.assert_close(m_ac32, m_ref32, rtol=0.0, atol=0.0)

    assert q_ac64.dtype == torch.float64
    assert s_ac64.dtype == torch.float64
    assert m_ac64.dtype == torch.float64
    torch.testing.assert_close(q_ac64, q64, rtol=0.0, atol=0.0)
    torch.testing.assert_close(s_ac64, s64, rtol=0.0, atol=0.0)
    torch.testing.assert_close(m_ac64, m64, rtol=0.0, atol=0.0)


def test_non_contiguous_and_empty_batch_time():
    torch.manual_seed(53)
    B, T, D, E, G, K = 2, 4, 8, 3, 4, 8
    h_t = torch.randn(T, B, D, dtype=torch.float32).transpose(0, 1)
    w_t = torch.randn(D, E, dtype=torch.float32).transpose(0, 1)
    b = torch.randn(E * 2, dtype=torch.float32)[::2]
    v_t = torch.randn(B, T, K, E, dtype=torch.float32).transpose(2, 3)

    assert not h_t.is_contiguous()
    assert not w_t.is_contiguous()
    assert not b.is_contiguous()
    assert not v_t.is_contiguous()

    q_nc, s_nc, sel_nc = channel_queries(h_t, w_t, b, G, "position", alpha=0.9, active=2)
    m_nc = channel_values(q_nc, v_t)

    q_c, s_c, sel_c = channel_queries(
        h_t.contiguous(), w_t.contiguous(), b.contiguous(), G, "position", alpha=0.9, active=2
    )
    m_c = channel_values(q_c, v_t.contiguous())

    torch.testing.assert_close(q_nc, q_c, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(s_nc, s_c, rtol=1e-6, atol=1e-6)
    assert torch.equal(sel_nc, sel_c)
    torch.testing.assert_close(m_nc, m_c, rtol=1e-6, atol=1e-6)

    # Empty batch / sequence length
    for b_sz, t_sz in ((0, 3), (2, 0)):
        h_e = torch.empty(b_sz, t_sz, D, dtype=torch.float32)
        v_e = torch.empty(b_sz, t_sz, E, K, dtype=torch.float32)
        q_e, s_e, sel_e = channel_queries(
            h_e, w_t.contiguous(), b.contiguous(), G, "position", alpha=0.5, active=1
        )
        m_e = channel_values(q_e, v_e)
        assert q_e.shape == (b_sz, t_sz, G, E)
        assert s_e.shape == (b_sz, t_sz, E)
        assert sel_e.shape == (b_sz, t_sz, G)
        assert m_e.shape == (b_sz, t_sz, K)


def test_validation_errors():
    h = torch.randn(2, 3, 8)
    w = torch.randn(4, 8)
    b = torch.randn(4)
    q = torch.randn(2, 3, 2, 4).softmax(dim=-1)
    v = torch.randn(2, 3, 4, 6)

    # Invalid tensor ranks & shape mismatches
    _assert_raises(ValueError, channel_queries, torch.randn(2, 8), w, b, 2, "joint", 1.0)
    _assert_raises(ValueError, channel_queries, h, torch.randn(4, 2, 4), b, 2, "joint", 1.0)
    _assert_raises(ValueError, channel_queries, h, w, torch.randn(4, 1), 2, "joint", 1.0)
    _assert_raises(ValueError, channel_queries, h, torch.randn(4, 6), b, 2, "joint", 1.0)
    _assert_raises(ValueError, channel_queries, h, w, torch.randn(3), 2, "joint", 1.0)
    _assert_raises(ValueError, channel_queries, h, torch.randn(1, 8), torch.randn(1), 2, "joint", 1.0)
    _assert_raises(ValueError, channel_queries, torch.empty(2, 3, 0), torch.empty(4, 0), b, 2, "joint", 1.0)

    # Invalid groups / divisibility
    _assert_raises(ValueError, channel_queries, h, w, b, 1, "joint", 1.0)
    _assert_raises(ValueError, channel_queries, h, w, b, 0, "joint", 1.0)
    _assert_raises(ValueError, channel_queries, h, w, b, -2, "joint", 1.0)
    _assert_raises(ValueError, channel_queries, h, w, b, 3, "joint", 1.0)
    _assert_raises(TypeError, channel_queries, h, w, b, True, "joint", 1.0)
    _assert_raises(TypeError, channel_queries, h, w, b, 2.0, "joint", 1.0)

    # Invalid mode
    _assert_raises(ValueError, channel_queries, h, w, b, 2, "unknown", 1.0)
    _assert_raises(TypeError, channel_queries, h, w, b, 2, 123, 1.0)

    # Invalid alpha
    _assert_raises(ValueError, channel_queries, h, w, b, 2, "joint", -0.1)
    _assert_raises(ValueError, channel_queries, h, w, b, 2, "joint", float("nan"))
    _assert_raises(ValueError, channel_queries, h, w, b, 2, "joint", float("inf"))
    _assert_raises(ValueError, channel_queries, h, w, b, 2, "joint", float("-inf"))
    _assert_raises(TypeError, channel_queries, h, w, b, 2, "joint", True)
    _assert_raises(TypeError, channel_queries, h, w, b, 2, "joint", False)
    _assert_raises(TypeError, channel_queries, h, w, b, 2, "joint", 1 + 0j)
    _assert_raises(TypeError, channel_queries, h, w, b, 2, "joint", torch.tensor(1.0))

    # Invalid active
    _assert_raises(ValueError, channel_queries, h, w, b, 2, "joint", 1.0, active=-1)
    _assert_raises(ValueError, channel_queries, h, w, b, 2, "joint", 1.0, active=3)
    _assert_raises(ValueError, channel_queries, h, w, b, 2, "base", 1.0, active=1)
    _assert_raises(ValueError, channel_queries, h, w, b, 2, "local", 1.0, active=1)
    _assert_raises(TypeError, channel_queries, h, w, b, 2, "joint", 1.0, active=True)
    _assert_raises(TypeError, channel_queries, h, w, b, 2, "joint", 1.0, active=False)
    _assert_raises(TypeError, channel_queries, h, w, b, 2, "joint", 1.0, active=1.0)

    # Reject bool / int / complex / non-tensor inputs for channel_queries
    _assert_raises(TypeError, channel_queries, h.to(torch.int64), w, b, 2, "joint", 1.0)
    _assert_raises(TypeError, channel_queries, h > 0, w, b, 2, "joint", 1.0)
    _assert_raises(TypeError, channel_queries, h, w.to(torch.int32), b, 2, "joint", 1.0)
    _assert_raises(TypeError, channel_queries, h, w, b > 0, 2, "joint", 1.0)
    _assert_raises(TypeError, channel_queries, h.to(torch.complex64), w, b, 2, "joint", 1.0)
    _assert_raises(TypeError, channel_queries, h.tolist(), w, b, 2, "joint", 1.0)

    # Device mismatch (CPU vs meta)
    _assert_raises(
        ValueError,
        channel_queries,
        h,
        torch.empty(4, 8, device="meta"),
        b,
        2,
        "joint",
        1.0,
    )
    _assert_raises(
        ValueError,
        channel_queries,
        h,
        w,
        torch.empty(4, device="meta"),
        2,
        "joint",
        1.0,
    )

    # channel_values validation
    _assert_raises(ValueError, channel_values, torch.randn(2, 3, 4), v)
    _assert_raises(ValueError, channel_values, q, torch.randn(2, 3, 4))
    _assert_raises(ValueError, channel_values, q, torch.randn(1, 3, 4, 6))
    _assert_raises(ValueError, channel_values, q, torch.randn(2, 2, 4, 6))
    _assert_raises(ValueError, channel_values, q, torch.randn(2, 3, 5, 6))
    _assert_raises(ValueError, channel_values, q, torch.randn(2, 3, 4, 5))
    _assert_raises(ValueError, channel_values, q, torch.empty(2, 3, 4, 0))
    _assert_raises(ValueError, channel_values, torch.randn(2, 3, 1, 4), torch.randn(2, 3, 4, 6))
    _assert_raises(ValueError, channel_values, torch.randn(2, 3, 2, 1), torch.randn(2, 3, 1, 6))
    _assert_raises(TypeError, channel_values, q > 0, v)
    _assert_raises(TypeError, channel_values, q.to(torch.int64), v)
    _assert_raises(TypeError, channel_values, q, v.to(torch.int32))
    _assert_raises(TypeError, channel_values, q, v > 0)
    _assert_raises(TypeError, channel_values, q, v.to(torch.complex64))
    _assert_raises(TypeError, channel_values, q.tolist(), v)
    _assert_raises(ValueError, channel_values, q, torch.empty(2, 3, 4, 6, device="meta"))


if __name__ == "__main__":
    test_elementwise_reference_dense_and_sparse()
    test_sparse_and_dense_identities()
    test_linear_shared_equivalence()
    test_double_gradcheck_queries_values_and_composed()
    test_tie_breaking_prefers_smaller_indices()
    test_truncation_and_future_causality()
    test_mixed_precision_and_autocast_disabled()
    test_non_contiguous_and_empty_batch_time()
    test_validation_errors()
    print("All channel_read tests passed.")
