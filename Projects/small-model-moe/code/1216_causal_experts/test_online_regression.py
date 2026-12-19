"""CPU unit tests for online_regression.prefix_fit."""
from __future__ import annotations

import pytest
import torch

from online_regression import prefix_fit

ALL_MODES = ("joint", "diag", "reverse", "plain", "misaligned")


def _ref_prefix_fit(
    keys: torch.Tensor,
    queries: torch.Tensor,
    errors: torch.Tensor,
    mode: str = "joint",
    ridge: float = 1.0,
    steps: int = 5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent per-prefix explicit-centering FP64 reference."""
    bsz, seq_len, num_e = keys.shape
    dim_k = errors.shape[2]
    k_d = keys.detach().to(torch.float64)
    q_d = queries.detach().to(torch.float64)
    e_d = errors.detach().to(torch.float64)

    c_out = torch.empty((bsz, seq_len, num_e, dim_k), dtype=torch.float64)
    r_out = torch.empty((bsz, seq_len, num_e), dtype=torch.float64)
    eye = torch.eye(num_e, dtype=torch.float64)

    for b in range(bsz):
        for t in range(seq_len):
            kp = k_d[b, : t + 1]
            ep = e_d[b, : t + 1]
            kc = kp - kp.mean(dim=0, keepdim=True)
            ec = ep - ep.mean(dim=0, keepdim=True)
            c_t = kc.T @ ec
            s_t = kc.T @ kc
            c_out[b, t] = c_t

            q_t = q_d[b, t]
            if mode == "plain":
                r_out[b, t] = q_t
                continue

            tr = max(float(torch.trace(s_t).item()), 0.0)
            m_t = s_t + (ridge + 0.03 * tr / num_e) * eye
            m_norm = float(m_t.abs().sum(dim=-1).max().item())
            a_t = m_t / m_norm

            if mode == "reverse":
                r_out[b, t] = a_t @ q_t
                continue

            if mode == "diag":
                a_use = torch.diag(torch.diag(a_t))
            elif mode == "misaligned":
                a_use = torch.roll(a_t, shifts=(1, 1), dims=(-2, -1))
            else:
                a_use = a_t

            r = q_t.clone()
            for _ in range(steps):
                r = r + q_t - a_use @ r
            r_out[b, t] = r

    return c_out.to(torch.float32), r_out.to(torch.float32)


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("steps", [1, 5, 12])
def test_explicit_centered_prefix_reference_all_modes(mode: str, steps: int) -> None:
    gen = torch.Generator().manual_seed(101 + steps * 7)
    keys = torch.randn(3, 8, 4, generator=gen) * 1.4
    queries = torch.randn(3, 8, 4, generator=gen) * 0.35
    errors = torch.randn(3, 8, 6, generator=gen) * 2.0

    k0, q0, e0 = keys.clone(), queries.clone(), errors.clone()
    c, coeff = prefix_fit(keys, queries, errors, mode=mode, ridge=0.75, steps=steps)
    c_ref, coeff_ref = _ref_prefix_fit(keys, queries, errors, mode=mode, ridge=0.75, steps=steps)

    assert c.dtype == torch.float32 and coeff.dtype == torch.float32
    assert c.shape == (3, 8, 4, 6) and coeff.shape == (3, 8, 4)
    assert torch.equal(keys, k0) and torch.equal(queries, q0) and torch.equal(errors, e0)
    assert torch.allclose(c, c_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(coeff, coeff_ref, atol=1e-5, rtol=1e-5)


def test_hand_computed_single_step_and_t0() -> None:
    keys = torch.tensor([[[1.0, -1.0], [-1.0, 1.0]]])
    errors = torch.tensor([[[2.0, 0.0], [0.0, 4.0]]])
    queries = torch.tensor([[[3.0, -1.0], [1.0, 2.0]]])

    expected_c0 = torch.zeros(2, 2)
    expected_c1 = torch.tensor([[2.0, -4.0], [-2.0, 4.0]])
    # At t=1: S=[[2,-2],[-2,2]], trace=4, reg=1+0.03*4/2=1.06,
    # M=[[3.06,-2],[-2,3.06]], m=5.06, A=M/5.06.
    a1 = torch.tensor([[3.06, -2.0], [-2.0, 3.06]]) / 5.06
    q0 = queries[0, 0]
    q1 = queries[0, 1]

    expected_r1 = {
        "joint": 2.0 * q1 - a1 @ q1,
        "diag": 2.0 * q1 - (3.06 / 5.06) * q1,
        "reverse": a1 @ q1,
        "plain": q1,
        "misaligned": 2.0 * q1 - torch.roll(a1, shifts=(1, 1), dims=(0, 1)) @ q1,
    }
    for mode, r1_exp in expected_r1.items():
        c, coeff = prefix_fit(keys, queries, errors, mode=mode, ridge=1.0, steps=1)
        assert torch.allclose(c[0, 0], expected_c0, atol=1e-6)
        assert torch.allclose(c[0, 1], expected_c1, atol=1e-6)
        assert torch.allclose(coeff[0, 0], q0, atol=1e-6)
        assert torch.allclose(coeff[0, 1], r1_exp, atol=1e-6)


def test_orthogonal_keys_diag_equals_joint_misaligned_equivariance_and_convergence() -> None:
    # 4 time steps whose centered expert columns are mutually orthogonal (Hadamard-like rows).
    # Distinct per-expert amplitudes ensure S is diagonal with unequal entries.
    hadamard = torch.tensor(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ]
    )
    scales = torch.tensor([1.0, 2.0, 3.0])
    keys = (hadamard * scales).unsqueeze(0)  # [1, 4, 3], zero-mean orthogonal columns at t=3
    queries = torch.tensor([0.5, -1.0, 0.25]).view(1, 1, 3).expand(1, 4, 3).clone()
    errors = torch.randn(1, 4, 2, generator=torch.Generator().manual_seed(77))

    _, r_joint = prefix_fit(keys, queries, errors, mode="joint", ridge=0.5, steps=6)
    _, r_diag = prefix_fit(keys, queries, errors, mode="diag", ridge=0.5, steps=6)
    # At t=3 all off-diagonals of S are exactly zero -> diag == joint!
    assert torch.allclose(r_diag[0, 3], r_joint[0, 3], atol=1e-6)

    # Misaligned rolls both rows & cols of A by 1 -> exact cyclic permutation equivariance:
    # misaligned(k, roll(q, 1)) == roll(joint(k, q), 1).
    gen = torch.Generator().manual_seed(88)
    k_rand = torch.randn(2, 6, 4, generator=gen)
    q_rand = torch.randn(2, 6, 4, generator=gen)
    e_rand = torch.randn(2, 6, 3, generator=gen)
    _, r_j = prefix_fit(k_rand, q_rand, e_rand, mode="joint", ridge=0.5, steps=5)
    _, r_m = prefix_fit(
        k_rand, torch.roll(q_rand, shifts=1, dims=-1), e_rand, mode="misaligned", ridge=0.5, steps=5
    )
    assert torch.allclose(r_m, torch.roll(r_j, shifts=1, dims=-1), atol=1e-5)

    # Higher steps in joint moves monotonically closer to exact m * M^{-1} q.
    ridge_conv = 4.0
    _, r_s1 = prefix_fit(k_rand, q_rand, e_rand, mode="joint", ridge=ridge_conv, steps=1)
    _, r_s5 = prefix_fit(k_rand, q_rand, e_rand, mode="joint", ridge=ridge_conv, steps=5)
    _, r_s16 = prefix_fit(k_rand, q_rand, e_rand, mode="joint", ridge=ridge_conv, steps=16)
    kc = k_rand[0] - k_rand[0].mean(dim=0, keepdim=True)
    s_last = kc.T @ kc
    m_last = s_last + (ridge_conv + 0.03 * torch.trace(s_last) / 4.0) * torch.eye(4)
    m_norm = m_last.abs().sum(dim=-1).max()
    exact_r = m_norm * torch.linalg.solve(m_last, q_rand[0, -1])
    err_1 = (r_s1[0, -1] - exact_r).norm().item()
    err_5 = (r_s5[0, -1] - exact_r).norm().item()
    err_16 = (r_s16[0, -1] - exact_r).norm().item()
    assert err_16 < err_5 < err_1
    assert err_16 < 0.05 * err_1


@pytest.mark.parametrize("mode", ALL_MODES)
def test_gradients_all_three_inputs_match_finite_differences(mode: str) -> None:
    gen = torch.Generator().manual_seed(202)
    keys = (torch.randn(2, 4, 3, generator=gen) * 0.8).requires_grad_(True)
    queries = (torch.randn(2, 4, 3, generator=gen) * 0.7).requires_grad_(True)
    errors = (torch.randn(2, 4, 2, generator=gen) * 0.9).requires_grad_(True)
    wc = torch.randn(2, 4, 3, 2, generator=gen)
    wr = torch.randn(2, 4, 3, generator=gen)

    c, coeff = prefix_fit(keys, queries, errors, mode=mode, ridge=1.0, steps=4)
    loss = (c * wc).sum() + (coeff * wr).sum()
    loss.backward()

    for name, t in (("keys", keys), ("queries", queries), ("errors", errors)):
        assert t.grad is not None and torch.isfinite(t.grad).all(), f"Bad grad on {name}"

    eps = 1e-3
    with torch.no_grad():
        for idx, base in enumerate((keys.detach().clone(), queries.detach().clone(), errors.detach().clone())):
            num_g = torch.zeros_like(base)
            flat_base = base.reshape(-1)
            flat_num = num_g.reshape(-1)
            for pos in range(flat_base.numel()):
                tp = base.clone()
                tm = base.clone()
                tp.reshape(-1)[pos] += eps
                tm.reshape(-1)[pos] -= eps
                args_p = [keys.detach(), queries.detach(), errors.detach()]
                args_m = [keys.detach(), queries.detach(), errors.detach()]
                args_p[idx] = tp
                args_m[idx] = tm
                cp, rp = prefix_fit(*args_p, mode=mode, ridge=1.0, steps=4)
                cm, rm = prefix_fit(*args_m, mode=mode, ridge=1.0, steps=4)
                lp = (cp * wc).sum() + (rp * wr).sum()
                lm = (cm * wc).sum() + (rm * wr).sum()
                flat_num[pos] = (lp - lm) / (2.0 * eps)
            target_grad = (keys.grad, queries.grad, errors.grad)[idx]
            assert target_grad is not None
            assert torch.allclose(target_grad, num_g, atol=2e-3, rtol=2e-2)


@pytest.mark.parametrize("mode", ALL_MODES)
def test_prefix_causality_shift_equal_keys_and_scaling(mode: str) -> None:
    gen = torch.Generator().manual_seed(303)
    keys = torch.randn(2, 9, 4, generator=gen)
    queries = torch.randn(2, 9, 4, generator=gen)
    errors = torch.randn(2, 9, 5, generator=gen)

    # 1. Prefix causality: mutating suffix >= cut cannot affect outputs < cut.
    cut = 5
    k_mut, q_mut, e_mut = keys.clone(), queries.clone(), errors.clone()
    k_mut[:, cut:] += 7.0
    q_mut[:, cut:] -= 5.0
    e_mut[:, cut:] *= -3.0

    c_full, r_full = prefix_fit(keys, queries, errors, mode=mode, ridge=0.8, steps=5)
    c_mut, r_mut = prefix_fit(k_mut, q_mut, e_mut, mode=mode, ridge=0.8, steps=5)
    c_pref, r_pref = prefix_fit(
        keys[:, :cut], queries[:, :cut], errors[:, :cut], mode=mode, ridge=0.8, steps=5
    )
    assert torch.allclose(c_full[:, :cut], c_mut[:, :cut], atol=1e-6)
    assert torch.allclose(r_full[:, :cut], r_mut[:, :cut], atol=1e-6)
    assert torch.allclose(c_full[:, :cut], c_pref, atol=1e-6)
    assert torch.allclose(r_full[:, :cut], r_pref, atol=1e-6)

    # 2. Per-sequence constant shift invariance on keys and errors.
    k_shift = keys + torch.randn(2, 1, 4, generator=gen) * 2.0
    e_shift = errors + torch.randn(2, 1, 5, generator=gen) * 2.0
    c_sh, r_sh = prefix_fit(k_shift, queries, e_shift, mode=mode, ridge=0.8, steps=5)
    assert torch.allclose(c_sh, c_full, atol=1e-4)
    assert torch.allclose(r_sh, r_full, atol=1e-4)

    # 3. Equal keys across time -> C == 0, S == 0, A == I -> coefficients == queries, finite grads.
    k_eq = torch.tensor([1.0, -0.5, 0.25, -0.75]).view(1, 1, 4).expand(2, 6, 4).clone().requires_grad_(True)
    q_eq = queries[:, :6].clone().requires_grad_(True)
    e_eq = errors[:, :6].clone().requires_grad_(True)
    c_eq, r_eq = prefix_fit(k_eq, q_eq, e_eq, mode=mode, ridge=0.8, steps=5)
    assert torch.allclose(c_eq, torch.zeros_like(c_eq), atol=1e-6)
    assert torch.allclose(r_eq, q_eq.detach(), atol=1e-6)
    (c_eq.pow(2).sum() + r_eq.pow(2).sum()).backward()
    assert k_eq.grad is not None and torch.isfinite(k_eq.grad).all()
    assert q_eq.grad is not None and torch.isfinite(q_eq.grad).all()
    assert e_eq.grad is not None and torch.isfinite(e_eq.grad).all()

    # 4. Scaling laws: linear in queries & errors; invariant in coeff under (gamma*k, gamma^2*ridge).
    c_q, r_q = prefix_fit(keys, 3.5 * queries, errors, mode=mode, ridge=0.8, steps=5)
    assert torch.allclose(c_q, c_full, atol=1e-5)
    assert torch.allclose(r_q, 3.5 * r_full, atol=1e-5)

    c_e, r_e = prefix_fit(keys, queries, -2.5 * errors, mode=mode, ridge=0.8, steps=5)
    assert torch.allclose(c_e, -2.5 * c_full, atol=1e-5)
    assert torch.allclose(r_e, r_full, atol=1e-5)

    gamma = 2.0
    c_g, r_g = prefix_fit(gamma * keys, queries, errors, mode=mode, ridge=0.8 * gamma * gamma, steps=5)
    assert torch.allclose(c_g, gamma * c_full, atol=1e-5)
    assert torch.allclose(r_g, r_full, atol=1e-5)


@pytest.mark.parametrize("mode", ALL_MODES)
def test_empty_shapes_bf16_non_contiguous_and_autocast(mode: str) -> None:
    # 1. Empty B or T shapes.
    for b, t in ((0, 4), (2, 0), (0, 0)):
        k = torch.empty((b, t, 3), dtype=torch.float32, requires_grad=True)
        q = torch.empty((b, t, 3), dtype=torch.float32, requires_grad=True)
        e = torch.empty((b, t, 5), dtype=torch.float32, requires_grad=True)
        c, r = prefix_fit(k, q, e, mode=mode, ridge=1.0, steps=3)
        assert c.shape == (b, t, 3, 5) and c.dtype == torch.float32
        assert r.shape == (b, t, 3) and r.dtype == torch.float32
        (c.sum() + r.sum()).backward()
        assert k.grad is not None and q.grad is not None and e.grad is not None

    # 2. Non-contiguous views match contiguous copies.
    gen = torch.Generator().manual_seed(404)
    k_nc = torch.randn(4, 10, 4, generator=gen).transpose(0, 1)[::2, ::2, :]  # [5, 2, 4] -> transpose back
    k_nc = k_nc.transpose(0, 1)  # [2, 5, 4] non-contiguous
    q_nc = torch.randn(5, 2, 4, generator=gen).transpose(0, 1)
    e_nc = torch.randn(5, 2, 3, generator=gen).transpose(0, 1)
    assert not k_nc.is_contiguous() and not q_nc.is_contiguous() and not e_nc.is_contiguous()
    c_nc, r_nc = prefix_fit(k_nc, q_nc, e_nc, mode=mode, ridge=1.0, steps=4)
    c_ct, r_ct = prefix_fit(k_nc.contiguous(), q_nc.contiguous(), e_nc.contiguous(), mode=mode, ridge=1.0, steps=4)
    assert torch.allclose(c_nc, c_ct, atol=1e-6)
    assert torch.allclose(r_nc, r_ct, atol=1e-6)

    # 3. BF16 under CPU BF16 autocast returns FP32 outputs and finite gradients.
    k_bf = k_nc.contiguous().to(torch.bfloat16).requires_grad_(True)
    q_bf = q_nc.contiguous().to(torch.bfloat16).requires_grad_(True)
    e_bf = e_nc.contiguous().to(torch.bfloat16).requires_grad_(True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        c_bf, r_bf = prefix_fit(k_bf, q_bf, e_bf, mode=mode, ridge=1.0, steps=4)
    assert c_bf.dtype == torch.float32 and r_bf.dtype == torch.float32
    assert torch.isfinite(c_bf).all() and torch.isfinite(r_bf).all()
    c_ref, r_ref = _ref_prefix_fit(k_bf, q_bf, e_bf, mode=mode, ridge=1.0, steps=4)
    assert torch.allclose(c_bf, c_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(r_bf, r_ref, atol=1e-4, rtol=1e-4)
    (c_bf.pow(2).sum() + r_bf.pow(2).sum()).backward()
    for t in (k_bf, q_bf, e_bf):
        assert t.grad is not None and torch.isfinite(t.grad).all()


def test_invalid_inputs_raise() -> None:
    k = torch.randn(2, 4, 3)
    q = torch.randn(2, 4, 3)
    e = torch.randn(2, 4, 2)

    with pytest.raises(TypeError):
        prefix_fit(k.tolist(), q, e)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        prefix_fit(torch.zeros(2, 4, 3, dtype=torch.int64), q, e)
    with pytest.raises(ValueError):
        prefix_fit(k[0], q, e)
    with pytest.raises(ValueError):
        prefix_fit(k, q[0], e)
    with pytest.raises(ValueError):
        prefix_fit(k, q, e[0])
    with pytest.raises(ValueError):
        prefix_fit(torch.randn(2, 4, 1), torch.randn(2, 4, 1), e)  # E < 2
    with pytest.raises(ValueError):
        prefix_fit(k, q, torch.empty(2, 4, 0))  # K < 1
    with pytest.raises(ValueError):
        prefix_fit(k, torch.randn(2, 4, 4), e)  # E mismatch
    with pytest.raises(ValueError):
        prefix_fit(k, torch.randn(2, 3, 3), e)  # T mismatch
    with pytest.raises(ValueError):
        prefix_fit(k, q, torch.randn(3, 4, 2))  # B mismatch
    with pytest.raises(ValueError):
        prefix_fit(k, q, e, mode="invalid")
    for bad_ridge in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            prefix_fit(k, q, e, ridge=bad_ridge)  # type: ignore[arg-type]
    for bad_steps in (0, 17, -2, True, 3.5):
        with pytest.raises(ValueError):
            prefix_fit(k, q, e, steps=bad_steps)  # type: ignore[arg-type]
