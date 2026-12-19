from __future__ import annotations

import sys
from pathlib import Path

import torch

try:
    from .diagonal_slots import diagonal_slots
except ImportError:
    try:
        from diagonal_slots import diagonal_slots
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from diagonal_slots import diagonal_slots


def _assert_raises(exc_types, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_types:
        return
    raise AssertionError(f"Expected {exc_types} to be raised, but nothing was raised")


def _ref_diagonal_slots(
    tokens: torch.Tensor,
    units: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    query: torch.Tensor,
    scale: torch.Tensor,
    operators: torch.Tensor,
) -> torch.Tensor:
    """Independent pure-Python scalar-loop double-precision reference."""
    out_dtype = (
        torch.float64
        if all(
            t.dtype == torch.float64
            for t in (units, weights, keys, query, scale, operators)
        )
        else torch.float32
    )
    tok_l = tokens.detach().to(device="cpu").tolist()
    u_l = units.detach().to(dtype=torch.float64, device="cpu").tolist()
    w_l = weights.detach().to(dtype=torch.float64, device="cpu").tolist()
    k_l = keys.detach().to(dtype=torch.float64, device="cpu").tolist()
    q_l = query.detach().to(dtype=torch.float64, device="cpu").tolist()
    s_l = scale.detach().to(dtype=torch.float64, device="cpu").tolist()
    op_l = operators.detach().to(dtype=torch.float64, device="cpu").tolist()

    B, T = tokens.shape
    K = units.shape[2]
    E = keys.shape[2]

    out = [[[0.0] * T for _ in range(T)] for _ in range(B)]

    for b in range(B):
        first_seen = {}
        is_first = [False] * T
        for j in range(T):
            tid = tok_l[b][j]
            if tid not in first_seen:
                first_seen[tid] = j
                is_first[j] = True

        # Precompute U[b, i]^T A[e] U[b, i] independently for each (i, e)
        diag = [[0.0] * E for _ in range(T)]
        for i in range(T):
            for e in range(E):
                acc = 0.0
                for p in range(K):
                    au_p = 0.0
                    for q_idx in range(K):
                        au_p += op_l[e][p][q_idx] * u_l[b][i][q_idx]
                    acc += u_l[b][i][p] * au_p
                diag[i][e] = acc

        for t in range(T):
            m_t = [0.0] * E
            for e in range(E):
                m_t[e] = sum(k_l[b][i][e] for i in range(t + 1)) / (t + 1)

            for j in range(T):
                if j > t or not is_first[j]:
                    out[b][t][j] = 0.0
                    continue
                target_tok = tok_l[b][j]
                total = 0.0
                for i in range(t + 1):
                    if tok_l[b][i] != target_tok:
                        continue
                    slot_sum = 0.0
                    for e in range(E):
                        slot_sum += (
                            q_l[b][t][e] * (k_l[b][i][e] - m_t[e]) * diag[i][e]
                        )
                    total += w_l[b][i] * slot_sum
                out[b][t][j] = s_l[b][t] * total

    return torch.tensor(out, dtype=out_dtype)


def _make_asymmetric_operators(E: int, K: int, dtype: torch.dtype) -> torch.Tensor:
    op = torch.randn(E, K, K, dtype=dtype)
    if K >= 2:
        # Force strong asymmetry: A[e] != A[e]^T
        tri = torch.triu(torch.ones(K, K, dtype=dtype), diagonal=1)
        op = op + 3.5 * tri.unsqueeze(0) - 1.7 * tri.t().unsqueeze(0)
    return op


def test_independent_loop_repeats_arbitrary_ids_and_asymmetric_operators():
    torch.manual_seed(7)
    B, T, E, K = 2, 7, 3, 4
    tokens = torch.tensor(
        [
            [-5, 10**12, -5, 0, 10**12, -5, 7],
            [42, 42, 42, -999, 42, -999, 13],
        ],
        dtype=torch.int64,
    )

    for dtype in (torch.float64, torch.float32):
        tol = 1e-12 if dtype == torch.float64 else 1e-4
        # Distinct U[b, i] at every timestamp even when tokens repeat
        units = torch.randn(B, T, K, dtype=dtype)
        weights = torch.randn(B, T, dtype=dtype)
        keys = torch.randn(B, T, E, dtype=dtype)
        query = torch.randn(B, T, E, dtype=dtype)
        scale = torch.randn(B, T, dtype=dtype)
        operators = _make_asymmetric_operators(E, K, dtype)
        assert not torch.allclose(operators, operators.transpose(-1, -2))

        got = diagonal_slots(tokens, units, weights, keys, query, scale, operators)
        ref = _ref_diagonal_slots(tokens, units, weights, keys, query, scale, operators)
        assert got.shape == (B, T, T)
        assert got.dtype == dtype
        torch.testing.assert_close(got, ref, rtol=tol, atol=tol)

        # Strictly upper-triangular j > t entries are zero
        upper = torch.triu(got, diagonal=1)
        assert torch.equal(upper, torch.zeros_like(upper))

        # Non-first-occurrence columns are zero everywhere
        # Row 0: non-first at j in {2, 4, 5}; Row 1: non-first at j in {1, 2, 4, 5}
        for j in (2, 4, 5):
            assert torch.equal(got[0, :, j], torch.zeros(T, dtype=dtype))
        for j in (1, 2, 4, 5):
            assert torch.equal(got[1, :, j], torch.zeros(T, dtype=dtype))

        # Quadratic form u^T A u == u^T A^T u
        got_t = diagonal_slots(
            tokens, units, weights, keys, query, scale, operators.transpose(-1, -2)
        )
        torch.testing.assert_close(got, got_t, rtol=tol, atol=tol)


def test_equal_keys_single_slot_and_single_time():
    torch.manual_seed(17)

    # 1) Constant / equal keys along T (including non-dyadic 0.3 and large 1e5)
    B, T, E, K = 2, 5, 3, 4
    tokens = torch.tensor([[1, 2, 1, 3, 2], [9, 9, 8, 9, 8]], dtype=torch.int64)
    for dtype in (torch.float64, torch.float32):
        units = torch.randn(B, T, K, dtype=dtype)
        weights = torch.randn(B, T, dtype=dtype)
        query = torch.randn(B, T, E, dtype=dtype)
        scale = torch.randn(B, T, dtype=dtype)
        operators = _make_asymmetric_operators(E, K, dtype)
        for const_val in (0.0, 0.3, 1e5):
            keys = torch.full((B, T, E), const_val, dtype=dtype)
            # Also vary constant value across (b, e) while keeping constant along T
            keys = keys + torch.arange(B * E, dtype=dtype).reshape(B, 1, E) * 7.0
            got = diagonal_slots(tokens, units, weights, keys, query, scale, operators)
            assert torch.equal(got, torch.zeros(B, T, T, dtype=dtype))

    # 2) Single slot (E = 1)
    for dtype in (torch.float64, torch.float32):
        tol = 1e-12 if dtype == torch.float64 else 1e-4
        units = torch.randn(B, T, K, dtype=dtype)
        weights = torch.randn(B, T, dtype=dtype)
        keys = torch.randn(B, T, 1, dtype=dtype)
        query = torch.randn(B, T, 1, dtype=dtype)
        scale = torch.randn(B, T, dtype=dtype)
        operators = _make_asymmetric_operators(1, K, dtype)
        got = diagonal_slots(tokens, units, weights, keys, query, scale, operators)
        ref = _ref_diagonal_slots(tokens, units, weights, keys, query, scale, operators)
        torch.testing.assert_close(got, ref, rtol=tol, atol=tol)

    # 3) Single time step (T = 1) and minimal (B=1, T=1, E=1, K=1)
    for b_sz, e_sz, k_sz in ((2, 3, 4), (1, 1, 1)):
        tok1 = torch.randint(-10, 10, (b_sz, 1), dtype=torch.int64)
        u1 = torch.randn(b_sz, 1, k_sz, dtype=torch.float64)
        w1 = torch.randn(b_sz, 1, dtype=torch.float64)
        k1 = torch.randn(b_sz, 1, e_sz, dtype=torch.float64)
        q1 = torch.randn(b_sz, 1, e_sz, dtype=torch.float64)
        s1 = torch.randn(b_sz, 1, dtype=torch.float64)
        op1 = _make_asymmetric_operators(e_sz, k_sz, torch.float64)
        got1 = diagonal_slots(tok1, u1, w1, k1, q1, s1, op1)
        ref1 = _ref_diagonal_slots(tok1, u1, w1, k1, q1, s1, op1)
        assert got1.shape == (b_sz, 1, 1)
        assert torch.equal(got1, torch.zeros(b_sz, 1, 1, dtype=torch.float64))
        torch.testing.assert_close(got1, ref1, rtol=1e-12, atol=1e-12)


def test_double_gradcheck_general_asymmetric_single_slot_single_time_and_equal_keys():
    torch.manual_seed(23)

    cases = [
        # General with repeated tokens and asymmetric operators
        (
            torch.tensor([[1, 2, 1, 3], [5, 5, -2, 5]], dtype=torch.int64),
            3,
            3,
            False,
        ),
        # Single slot E = 1
        (
            torch.tensor([[4, 4, 7, 4]], dtype=torch.int64),
            1,
            3,
            False,
        ),
        # Single time T = 1
        (
            torch.tensor([[11], [22]], dtype=torch.int64),
            2,
            2,
            False,
        ),
        # Equal keys along T (forward is 0, grad w.r.t. keys is non-trivial)
        (
            torch.tensor([[0, 1, 0, 1]], dtype=torch.int64),
            2,
            2,
            True,
        ),
    ]

    for tokens, E, K, equal_keys in cases:
        B, T = tokens.shape
        units = torch.randn(B, T, K, dtype=torch.float64, requires_grad=True)
        weights = torch.randn(B, T, dtype=torch.float64, requires_grad=True)
        if equal_keys:
            keys = torch.full((B, T, E), 2.5, dtype=torch.float64, requires_grad=True)
        else:
            keys = torch.randn(B, T, E, dtype=torch.float64, requires_grad=True)
        query = torch.randn(B, T, E, dtype=torch.float64, requires_grad=True)
        scale = torch.randn(B, T, dtype=torch.float64, requires_grad=True)
        operators = _make_asymmetric_operators(E, K, torch.float64).requires_grad_(True)

        assert torch.autograd.gradcheck(
            lambda u_, w_, k_, q_, s_, op_: diagonal_slots(
                tokens, u_, w_, k_, q_, s_, op_
            ),
            (units, weights, keys, query, scale, operators),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )


def test_variable_length_truncation_and_causality():
    torch.manual_seed(31)
    B, T, E, K = 2, 6, 3, 4
    tokens = torch.tensor(
        [[10, 20, 10, 30, 20, 10], [7, 7, 8, 9, 8, 7]], dtype=torch.int64
    )
    units = torch.randn(B, T, K, dtype=torch.float64)
    weights = torch.randn(B, T, dtype=torch.float64)
    keys = torch.randn(B, T, E, dtype=torch.float64)
    query = torch.randn(B, T, E, dtype=torch.float64)
    scale = torch.randn(B, T, dtype=torch.float64)
    operators = _make_asymmetric_operators(E, K, torch.float64)

    g_full = diagonal_slots(tokens, units, weights, keys, query, scale, operators)

    for t1 in (1, 2, 4, 5):
        # 1) Variable-length prefix truncation
        g_pre = diagonal_slots(
            tokens[:, :t1],
            units[:, :t1],
            weights[:, :t1],
            keys[:, :t1],
            query[:, :t1],
            scale[:, :t1],
            operators,
        )
        torch.testing.assert_close(g_pre, g_full[:, :t1, :t1], rtol=1e-12, atol=1e-12)

        # 2) Perturbing future tokens and features cannot affect prefix
        tok_p = tokens.clone()
        tok_p[:, t1:] = torch.tensor(999, dtype=torch.int64)
        u_p = units.clone()
        u_p[:, t1:] = torch.randn_like(u_p[:, t1:]) * 15.0
        w_p = weights.clone()
        w_p[:, t1:] = torch.randn_like(w_p[:, t1:]) * 15.0
        k_p = keys.clone()
        k_p[:, t1:] = torch.randn_like(k_p[:, t1:]) * 15.0
        q_p = query.clone()
        q_p[:, t1:] = torch.randn_like(q_p[:, t1:]) * 15.0
        s_p = scale.clone()
        s_p[:, t1:] = torch.randn_like(s_p[:, t1:]) * 15.0

        g_p = diagonal_slots(tok_p, u_p, w_p, k_p, q_p, s_p, operators)
        torch.testing.assert_close(
            g_p[:, :t1, :t1], g_full[:, :t1, :t1], rtol=1e-12, atol=1e-12
        )
        assert torch.equal(
            g_p[:, :t1, t1:], torch.zeros(B, t1, T - t1, dtype=torch.float64)
        )

        # 3) Backward from prefix-only loss gives zero gradient on future inputs
        u_g = units.clone().requires_grad_(True)
        w_g = weights.clone().requires_grad_(True)
        k_g = keys.clone().requires_grad_(True)
        q_g = query.clone().requires_grad_(True)
        s_g = scale.clone().requires_grad_(True)
        op_g = operators.clone().requires_grad_(True)

        g_out = diagonal_slots(tokens, u_g, w_g, k_g, q_g, s_g, op_g)
        g_out[:, :t1, :].square().sum().backward()
        for grad_t in (u_g.grad, w_g.grad, k_g.grad, q_g.grad, s_g.grad):
            assert grad_t is not None
            assert torch.equal(grad_t[:, t1:], torch.zeros_like(grad_t[:, t1:]))


def test_mixed_precision_autocast_non_contiguous_and_immutability():
    torch.manual_seed(41)
    B, T, E, K = 2, 5, 3, 4
    tokens = torch.tensor([[3, 1, 3, 2, 1], [8, 9, 8, 8, 7]], dtype=torch.int64)

    # 1) Mixed precision inputs compute/return float32 and are differentiable
    u = torch.randn(B, T, K, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(B, T, dtype=torch.float16, requires_grad=True)
    k = torch.randn(B, T, E, dtype=torch.float32, requires_grad=True)
    q = torch.randn(B, T, E, dtype=torch.bfloat16, requires_grad=True)
    s = torch.randn(B, T, dtype=torch.float16, requires_grad=True)
    op = _make_asymmetric_operators(E, K, torch.float32).requires_grad_(True)

    # Snapshot originals to confirm no in-place mutation
    snaps = (
        tokens.clone(),
        u.detach().clone(),
        w.detach().clone(),
        k.detach().clone(),
        q.detach().clone(),
        s.detach().clone(),
        op.detach().clone(),
    )

    g_mix = diagonal_slots(tokens, u, w, k, q, s, op)
    assert g_mix.dtype == torch.float32
    assert g_mix.shape == (B, T, T)
    g_mix.square().sum().backward()
    for t_in, expected_dt in (
        (u, torch.bfloat16),
        (w, torch.float16),
        (k, torch.float32),
        (q, torch.bfloat16),
        (s, torch.float16),
        (op, torch.float32),
    ):
        assert t_in.grad is not None
        assert t_in.grad.dtype == expected_dt
        assert torch.isfinite(t_in.grad).all()

    for orig, cur in zip(snaps, (tokens, u, w, k, q, s, op)):
        assert torch.equal(orig, cur.detach())

    # 2) Partial float64 -> float32; all six float64 -> float64
    u64 = torch.randn(B, T, K, dtype=torch.float64)
    w64 = torch.randn(B, T, dtype=torch.float64)
    k64 = torch.randn(B, T, E, dtype=torch.float64)
    q64 = torch.randn(B, T, E, dtype=torch.float64)
    s64 = torch.randn(B, T, dtype=torch.float64)
    op64 = _make_asymmetric_operators(E, K, torch.float64)

    g_partial = diagonal_slots(
        tokens, u64, w64, k64, q64, s64.to(torch.float32), op64
    )
    assert g_partial.dtype == torch.float32

    g64 = diagonal_slots(tokens, u64, w64, k64, q64, s64, op64)
    assert g64.dtype == torch.float64

    # 3) Autocast disabled inside diagonal_slots
    u32 = u64.to(torch.float32)
    w32 = w64.to(torch.float32)
    k32 = k64.to(torch.float32)
    q32 = q64.to(torch.float32)
    s32 = s64.to(torch.float32)
    op32 = op64.to(torch.float32)
    ref32 = diagonal_slots(tokens, u32, w32, k32, q32, s32, op32)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        ac32 = diagonal_slots(tokens, u32, w32, k32, q32, s32, op32)
        ac64 = diagonal_slots(tokens, u64, w64, k64, q64, s64, op64)
    assert ac32.dtype == torch.float32
    assert ac64.dtype == torch.float64
    torch.testing.assert_close(ac32, ref32, rtol=0.0, atol=0.0)
    torch.testing.assert_close(ac64, g64, rtol=0.0, atol=0.0)

    # 4) Non-contiguous inputs match contiguous outputs
    tok_nc = tokens.transpose(0, 1).contiguous().transpose(0, 1)
    u_nc = u64.transpose(0, 1).contiguous().transpose(0, 1)
    w_nc = w64.transpose(0, 1).contiguous().transpose(0, 1)
    k_nc = k64.transpose(0, 1).contiguous().transpose(0, 1)
    q_nc = q64.transpose(0, 1).contiguous().transpose(0, 1)
    s_nc = s64.transpose(0, 1).contiguous().transpose(0, 1)
    op_nc = op64.permute(2, 0, 1).contiguous().permute(1, 2, 0)
    for t_nc in (tok_nc, u_nc, w_nc, k_nc, q_nc, s_nc, op_nc):
        assert not t_nc.is_contiguous()
    g_nc = diagonal_slots(tok_nc, u_nc, w_nc, k_nc, q_nc, s_nc, op_nc)
    torch.testing.assert_close(g_nc, g64, rtol=1e-12, atol=1e-12)


def test_validation_errors():
    B, T, E, K = 2, 4, 3, 5
    tok = torch.randint(0, 5, (B, T), dtype=torch.int64)
    u = torch.randn(B, T, K)
    w = torch.randn(B, T)
    k = torch.randn(B, T, E)
    q = torch.randn(B, T, E)
    s = torch.randn(B, T)
    op = torch.randn(E, K, K)

    # tokens must be int64 tensor
    _assert_raises(TypeError, diagonal_slots, tok.to(torch.int32), u, w, k, q, s, op)
    _assert_raises(TypeError, diagonal_slots, tok > 0, u, w, k, q, s, op)
    _assert_raises(TypeError, diagonal_slots, tok.to(torch.float32), u, w, k, q, s, op)
    _assert_raises(TypeError, diagonal_slots, tok.tolist(), u, w, k, q, s, op)

    # Floating inputs reject int, bool, complex, non-tensor
    _assert_raises(TypeError, diagonal_slots, tok, u.to(torch.int64), w, k, q, s, op)
    _assert_raises(TypeError, diagonal_slots, tok, u, w > 0, k, q, s, op)
    _assert_raises(TypeError, diagonal_slots, tok, u, w, k.to(torch.complex64), q, s, op)
    _assert_raises(TypeError, diagonal_slots, tok, u, w, k, q.to(torch.int32), s, op)
    _assert_raises(TypeError, diagonal_slots, tok, u, w, k, q, s.to(torch.complex128), op)
    _assert_raises(TypeError, diagonal_slots, tok, u, w, k, q, s, op.tolist())

    # Wrong ranks
    _assert_raises(ValueError, diagonal_slots, tok.reshape(-1), u, w, k, q, s, op)
    _assert_raises(ValueError, diagonal_slots, tok, torch.randn(B, K), w, k, q, s, op)
    _assert_raises(ValueError, diagonal_slots, tok, u, torch.randn(B, T, 1), k, q, s, op)
    _assert_raises(ValueError, diagonal_slots, tok, u, w, torch.randn(B, E), q, s, op)
    _assert_raises(ValueError, diagonal_slots, tok, u, w, k, torch.randn(B, T, E, 1), s, op)
    _assert_raises(ValueError, diagonal_slots, tok, u, w, k, q, torch.randn(B, T, 1), op)
    _assert_raises(ValueError, diagonal_slots, tok, u, w, k, q, s, torch.randn(K, K))

    # Broadcastable / mismatched shapes rejected
    _assert_raises(ValueError, diagonal_slots, tok, torch.randn(1, T, K), w, k, q, s, op)
    _assert_raises(ValueError, diagonal_slots, tok, u, torch.randn(1, T), k, q, s, op)
    _assert_raises(ValueError, diagonal_slots, tok, u, torch.randn(B, 1), k, q, s, op)
    _assert_raises(ValueError, diagonal_slots, tok, u, w, torch.randn(B, 1, E), q, s, op)
    _assert_raises(ValueError, diagonal_slots, tok, u, w, k, torch.randn(B, T, 1), s, op)
    _assert_raises(ValueError, diagonal_slots, tok, u, w, k, q, torch.randn(1, 1), op)
    _assert_raises(ValueError, diagonal_slots, tok, u, w, k, q, s, torch.randn(1, K, K))
    _assert_raises(ValueError, diagonal_slots, tok, u, w, k, q, s, torch.randn(E, K, K + 1))
    _assert_raises(ValueError, diagonal_slots, tok, u, w, k, q, s, torch.randn(E, K + 1, K))

    # Zero dimensions rejected
    _assert_raises(
        ValueError,
        diagonal_slots,
        torch.empty(0, T, dtype=torch.int64),
        torch.empty(0, T, K),
        torch.empty(0, T),
        torch.empty(0, T, E),
        torch.empty(0, T, E),
        torch.empty(0, T),
        op,
    )
    _assert_raises(
        ValueError,
        diagonal_slots,
        torch.empty(B, 0, dtype=torch.int64),
        torch.empty(B, 0, K),
        torch.empty(B, 0),
        torch.empty(B, 0, E),
        torch.empty(B, 0, E),
        torch.empty(B, 0),
        op,
    )
    _assert_raises(
        ValueError,
        diagonal_slots,
        tok,
        torch.empty(B, T, 0),
        w,
        k,
        q,
        s,
        torch.empty(E, 0, 0),
    )
    _assert_raises(
        ValueError,
        diagonal_slots,
        tok,
        u,
        w,
        torch.empty(B, T, 0),
        torch.empty(B, T, 0),
        s,
        torch.empty(0, K, K),
    )

    # Device mismatch (CPU vs meta)
    _assert_raises(
        ValueError,
        diagonal_slots,
        torch.empty(B, T, dtype=torch.int64, device="meta"),
        u,
        w,
        k,
        q,
        s,
        op,
    )
    _assert_raises(
        ValueError,
        diagonal_slots,
        tok,
        u,
        w,
        k,
        q,
        s,
        torch.empty(E, K, K, device="meta"),
    )


if __name__ == "__main__":
    test_independent_loop_repeats_arbitrary_ids_and_asymmetric_operators()
    test_equal_keys_single_slot_and_single_time()
    test_double_gradcheck_general_asymmetric_single_slot_single_time_and_equal_keys()
    test_variable_length_truncation_and_causality()
    test_mixed_precision_autocast_non_contiguous_and_immutability()
    test_validation_errors()
    print("All diagonal_slots tests passed.")
