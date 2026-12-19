"""CPU unit tests for cross-document parameter-update alignment."""
from __future__ import annotations

import math

import pytest
import torch

from update_alignment import alignment

ALL_MODES = ("cross", "self", "shuffle", "state", "error")


def _ref_half_vectors(
    q_h: torch.Tensor,
    u_h: torch.Tensor,
    e_h: torch.Tensor,
    w_h: torch.Tensor,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build explicit FP64 flattened (w, Q, G) for independent kernel/loop verification."""
    b_h, t_len, num_e = q_h.shape
    n_h = b_h * t_len

    w_pos = w_h.to(torch.float64).clamp_min(0.0).reshape(n_h)
    w = w_pos / max(float(w_pos.sum().item()), 1e-12)

    q_flat = q_h.to(torch.float64).reshape(n_h, num_e)
    q_mean = (w[:, None] * q_flat).sum(dim=0, keepdim=True)
    q_c = q_flat - q_mean

    u_d = u_h.to(torch.float64)
    e_d = e_h.to(torch.float64)
    u_hat = u_d / u_d.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    e_hat = e_d / e_d.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    if mode == "state":
        g_mat = u_hat.reshape(n_h, -1)
    elif mode == "error":
        g_mat = e_hat.reshape(n_h, -1)
    else:
        g_full = torch.einsum("btk,btr->btkr", u_hat, e_hat)
        if mode == "shuffle":
            g_full = torch.roll(g_full, shifts=1, dims=0)
        g_mat = g_full.reshape(n_h, -1)
    return w, q_c, g_mat


def _ref_pair_kernel(
    w1: torch.Tensor,
    q1: torch.Tensor,
    g1: torch.Tensor,
    w2: torch.Tensor,
    q2: torch.Tensor,
    g2: torch.Tensor,
    ridge: float,
) -> float:
    """Explicit N1 x N2 cross-row kernel matrix reference (tests only)."""
    k_q = q1 @ q2.T
    k_g = g1 @ g2.T
    w_mat = w1[:, None] * w2[None, :]
    num = (w_mat * k_q * k_g).sum().item()
    den_sq = max((w_mat * k_q * k_q).sum().item(), 0.0)
    return num / math.sqrt(den_sq + ridge * ridge)


def _ref_alignment_kernel(
    q: torch.Tensor,
    u: torch.Tensor,
    e: torch.Tensor,
    weight: torch.Tensor,
    mode: str = "cross",
    ridge: float = 0.01,
) -> float:
    w_a, q_a, g_a = _ref_half_vectors(q[0::2], u[0::2], e[0::2], weight[0::2], mode)
    w_b, q_b, g_b = _ref_half_vectors(q[1::2], u[1::2], e[1::2], weight[1::2], mode)
    if mode == "self":
        return 0.5 * (
            _ref_pair_kernel(w_a, q_a, g_a, w_a, q_a, g_a, ridge)
            + _ref_pair_kernel(w_b, q_b, g_b, w_b, q_b, g_b, ridge)
        )
    return _ref_pair_kernel(w_a, q_a, g_a, w_b, q_b, g_b, ridge)


def _ref_alignment_double_loop(
    q: torch.Tensor,
    u: torch.Tensor,
    e: torch.Tensor,
    weight: torch.Tensor,
    mode: str = "cross",
    ridge: float = 0.01,
) -> float:
    """Explicit Python double-loop over all row pairs (tests only)."""
    w_a, q_a, g_a = _ref_half_vectors(q[0::2], u[0::2], e[0::2], weight[0::2], mode)
    w_b, q_b, g_b = _ref_half_vectors(q[1::2], u[1::2], e[1::2], weight[1::2], mode)

    def pair_loop(w1, q1, g1, w2, q2, g2) -> float:
        num = 0.0
        den_sq = 0.0
        for i in range(len(w1)):
            for j in range(len(w2)):
                wij = float(w1[i].item() * w2[j].item())
                qij = float((q1[i] * q2[j]).sum().item())
                gij = float((g1[i] * g2[j]).sum().item())
                num += wij * qij * gij
                den_sq += wij * qij * qij
        return num / math.sqrt(max(den_sq, 0.0) + ridge * ridge)

    if mode == "self":
        return 0.5 * (
            pair_loop(w_a, q_a, g_a, w_a, q_a, g_a)
            + pair_loop(w_b, q_b, g_b, w_b, q_b, g_b)
        )
    return pair_loop(w_a, q_a, g_a, w_b, q_b, g_b)


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize(
    "shape",
    [
        (4, 5, 4, 3, 6),  # even B, k < r
        (5, 4, 3, 7, 3),  # odd B, k > r
        (2, 6, 4, 4, 4),  # minimal B = 2, k == r
        (5, 1, 3, 4, 5),  # T = 1, odd B
    ],
)
def test_all_modes_match_kernel_and_double_loop(
    mode: str, shape: tuple[int, int, int, int, int]
) -> None:
    bsz, seq_len, num_e, dim_k, dim_r = shape
    gen = torch.Generator().manual_seed(101 + bsz * 7 + dim_k)
    q = torch.randn(bsz, seq_len, num_e, generator=gen) * 1.5 - 0.3
    u = torch.randn(bsz, seq_len, dim_k, generator=gen)
    e = torch.randn(bsz, seq_len, dim_r, generator=gen)
    weight = torch.randn(bsz, seq_len, generator=gen)  # includes negative entries -> clamped to 0

    q_orig, u_orig, e_orig, w_orig = q.clone(), u.clone(), e.clone(), weight.clone()
    out = alignment(q, u, e, weight, mode=mode, ridge=0.05)

    assert out.ndim == 0 and out.dtype == torch.float32 and torch.isfinite(out)
    # No input mutation.
    assert torch.equal(q, q_orig) and torch.equal(u, u_orig)
    assert torch.equal(e, e_orig) and torch.equal(weight, w_orig)

    ref_k = _ref_alignment_kernel(q, u, e, weight, mode=mode, ridge=0.05)
    assert math.isclose(out.item(), ref_k, rel_tol=1e-5, abs_tol=1e-5)

    if bsz * seq_len <= 20:
        ref_loop = _ref_alignment_double_loop(q, u, e, weight, mode=mode, ridge=0.05)
        assert math.isclose(out.item(), ref_loop, rel_tol=1e-5, abs_tol=1e-5)


@pytest.mark.parametrize("mode", ALL_MODES)
def test_gradients_only_on_q_numerical_check_and_no_grad(mode: str) -> None:
    gen = torch.Generator().manual_seed(202)
    q = (torch.randn(5, 3, 4, generator=gen) * 1.2).requires_grad_(True)
    u = torch.randn(5, 3, 5, generator=gen, requires_grad=True)
    e = torch.randn(5, 3, 3, generator=gen, requires_grad=True)
    weight = torch.rand(5, 3, generator=gen).add(0.1).requires_grad_(True)

    score = alignment(q, u, e, weight, mode=mode, ridge=0.1)
    assert score.requires_grad
    score.backward()

    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert q.grad.abs().max().item() > 0.0
    assert u.grad is None and e.grad is None and weight.grad is None

    # Central finite-difference check against analytical gradient on q.
    eps = 1e-3
    num_grad = torch.zeros_like(q)
    with torch.no_grad():
        score_ng = alignment(q, u, e, weight, mode=mode, ridge=0.1)
        assert not score_ng.requires_grad
        assert torch.allclose(score_ng, score.detach(), atol=1e-6)
        base = q.detach().clone()
        for b in range(5):
            for t in range(3):
                for idx in range(4):
                    qp = base.clone()
                    qm = base.clone()
                    qp[b, t, idx] += eps
                    qm[b, t, idx] -= eps
                    fp = alignment(qp, u, e, weight, mode=mode, ridge=0.1)
                    fm = alignment(qm, u, e, weight, mode=mode, ridge=0.1)
                    num_grad[b, t, idx] = (fp - fm) / (2.0 * eps)
    assert torch.allclose(q.grad, num_grad, atol=2e-3, rtol=2e-2)


@pytest.mark.parametrize("mode", ALL_MODES)
def test_bf16_half_and_autocast_fp32_accumulation(mode: str) -> None:
    gen = torch.Generator().manual_seed(303)
    q32 = torch.randn(4, 6, 4, generator=gen)
    u32 = torch.randn(4, 6, 6, generator=gen)
    e32 = torch.randn(4, 6, 5, generator=gen)
    w32 = torch.rand(4, 6, generator=gen) + 0.05

    q_bf = q32.to(torch.bfloat16).requires_grad_(True)
    u_bf = u32.to(torch.bfloat16).requires_grad_(True)
    e_bf = e32.to(torch.bfloat16).requires_grad_(True)
    w_bf = w32.to(torch.bfloat16).requires_grad_(True)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf = alignment(q_bf, u_bf, e_bf, w_bf, mode=mode, ridge=0.05)

    assert out_bf.dtype == torch.float32 and torch.isfinite(out_bf)
    ref_bf = _ref_alignment_kernel(
        q_bf.detach(), u_bf.detach(), e_bf.detach(), w_bf.detach(), mode=mode, ridge=0.05
    )
    assert math.isclose(out_bf.item(), ref_bf, rel_tol=1e-4, abs_tol=1e-4)

    out_bf.backward()
    assert q_bf.grad is not None and torch.isfinite(q_bf.grad).all()
    assert u_bf.grad is None and e_bf.grad is None and w_bf.grad is None

    # FP16 inputs also accumulate cleanly in FP32.
    out_fp16 = alignment(
        q32.half(), u32.half(), e32.half(), w32.half(), mode=mode, ridge=0.05
    )
    assert out_fp16.dtype == torch.float32 and torch.isfinite(out_fp16)


@pytest.mark.parametrize("mode", ALL_MODES)
def test_edge_cases_zero_weight_constant_q_b2_and_zero_vectors(mode: str) -> None:
    gen = torch.Generator().manual_seed(404)
    u = torch.randn(4, 5, 4, generator=gen)
    e = torch.randn(4, 5, 3, generator=gen)
    w = torch.rand(4, 5, generator=gen) + 0.1

    # 1. All-zero and all-negative weights.
    for w_bad in (torch.zeros(4, 5), -torch.ones(4, 5)):
        q = torch.randn(4, 5, 3, generator=gen, requires_grad=True)
        out = alignment(q, u, e, w_bad, mode=mode, ridge=0.05)
        assert out.item() == 0.0
        out.backward()
        assert q.grad is not None and torch.isfinite(q.grad).all()
        assert q.grad.abs().max().item() == 0.0

    # 2. Only half A has zero weight.
    w_half = w.clone()
    w_half[0::2] = 0.0
    q = torch.randn(4, 5, 3, generator=gen, requires_grad=True)
    out = alignment(q, u, e, w_half, mode=mode, ridge=0.05)
    assert torch.isfinite(out)
    if mode != "self":
        assert out.item() == 0.0
    out.backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()

    # 3. Constant q (both halves, and single-half constant).
    q_const = torch.full((4, 5, 3), 2.5, requires_grad=True)
    out_c = alignment(q_const, u, e, w, mode=mode, ridge=0.05)
    assert abs(out_c.item()) < 1e-5
    out_c.backward()
    assert q_const.grad is not None and torch.isfinite(q_const.grad).all()
    assert q_const.grad.abs().max().item() < 1e-5

    q_one_const = torch.randn(4, 5, 3, generator=gen)
    q_one_const[0::2] = 1.75
    q_one_const.requires_grad_(True)
    out_oc = alignment(q_one_const, u, e, w, mode=mode, ridge=0.05)
    assert torch.isfinite(out_oc)
    out_oc.backward()
    assert q_one_const.grad is not None and torch.isfinite(q_one_const.grad).all()

    # 4. Zero u / zero e vectors.
    q_z = torch.randn(4, 5, 3, generator=gen, requires_grad=True)
    out_z = alignment(q_z, torch.zeros_like(u), torch.zeros_like(e), w, mode=mode, ridge=0.05)
    assert out_z.item() == 0.0
    out_z.backward()
    assert q_z.grad is not None and torch.isfinite(q_z.grad).all()

    # 5. B = 2: shuffle equals cross (1 doc per half).
    if mode == "shuffle":
        q2 = torch.randn(2, 5, 3, generator=gen)
        u2 = torch.randn(2, 5, 4, generator=gen)
        e2 = torch.randn(2, 5, 3, generator=gen)
        w2 = torch.rand(2, 5, generator=gen) + 0.1
        assert torch.allclose(
            alignment(q2, u2, e2, w2, mode="shuffle"),
            alignment(q2, u2, e2, w2, mode="cross"),
            atol=1e-6,
        )


@pytest.mark.parametrize("mode", ALL_MODES)
def test_invariances(mode: str) -> None:
    gen = torch.Generator().manual_seed(505)
    q = torch.randn(6, 5, 4, generator=gen)
    u = torch.randn(6, 5, 5, generator=gen)
    e = torch.randn(6, 5, 6, generator=gen)
    w = torch.rand(6, 5, generator=gen) + 0.2
    base = alignment(q, u, e, w, mode=mode, ridge=0.05)

    # 1. Per-half shift invariance on q.
    q_shift = q.clone()
    q_shift[0::2] += torch.tensor([3.0, -7.0, 1.5, 4.2])
    q_shift[1::2] += torch.tensor([-2.0, 5.5, -0.8, 9.1])
    assert torch.allclose(alignment(q_shift, u, e, w, mode=mode, ridge=0.05), base, atol=1e-5)

    # 2. Orthogonal transform / sign-flip invariance on q.
    rot, _ = torch.linalg.qr(torch.randn(4, 4, generator=gen))
    assert torch.allclose(alignment(q @ rot, u, e, w, mode=mode, ridge=0.05), base, atol=1e-5)
    assert torch.allclose(alignment(-q, u, e, w, mode=mode, ridge=0.05), base, atol=1e-5)

    # 3. Per-half positive scaling invariance on weight.
    w_scaled = w.clone()
    w_scaled[0::2] *= 7.5
    w_scaled[1::2] *= 0.13
    assert torch.allclose(alignment(q, u, e, w_scaled, mode=mode, ridge=0.05), base, atol=1e-5)

    # 4. Positive row-wise scaling invariance on u and e.
    su = torch.rand(6, 5, 1, generator=gen) * 5.0 + 0.5
    se = torch.rand(6, 5, 1, generator=gen) * 5.0 + 0.5
    assert torch.allclose(alignment(q, u * su, e * se, w, mode=mode, ridge=0.05), base, atol=1e-5)

    # 5. Exact joint scaling (alpha * q, alpha^2 * ridge).
    alpha = 2.5
    assert torch.allclose(
        alignment(alpha * q, u, e, w, mode=mode, ridge=0.05 * alpha * alpha),
        base,
        atol=1e-5,
    )


def test_shared_rule_signal_vs_shuffle_state_and_error() -> None:
    # Construct 8 documents sharing 4 latent clusters so cross >> shuffle and cross matches self.
    gen = torch.Generator().manual_seed(606)
    bsz, seq_len, num_e, dim_k, dim_r = 8, 12, 4, 6, 6
    u_proto = torch.eye(dim_k)[:num_e]  # orthogonal state prototypes
    e_proto = torch.eye(dim_r)[:num_e]  # orthogonal error prototypes

    # Each doc has a distinct random cluster sequence over time, shared rule cluster -> (u, e).
    cluster = torch.randint(0, num_e, (bsz, seq_len), generator=gen)
    q = torch.nn.functional.one_hot(cluster, num_classes=num_e).float()
    u = u_proto[cluster]
    e = e_proto[cluster]
    w = torch.ones(bsz, seq_len)

    s_cross = alignment(q, u, e, w, mode="cross", ridge=0.01)
    s_self = alignment(q, u, e, w, mode="self", ridge=0.01)
    s_shuf = alignment(q, u, e, w, mode="shuffle", ridge=0.01)
    # Theoretical score for 4 balanced orthogonal unit prototypes is sqrt(3) / 4 ~= 0.433.
    assert s_cross.item() > 0.30
    assert s_self.item() > 0.30
    assert s_cross.item() > s_shuf.item() + 0.25

    # Negating only half B flips cross sign.
    q_flip_b = q.clone()
    q_flip_b[1::2] = -q_flip_b[1::2]
    assert torch.allclose(
        alignment(q_flip_b, u, e, w, mode="cross", ridge=0.01), -s_cross, atol=1e-5
    )

    # Pure state signal (e is independent noise) vs pure error signal (u is independent noise).
    e_noise = torch.randn(bsz, seq_len, dim_r, generator=gen)
    u_noise = torch.randn(bsz, seq_len, dim_k, generator=gen)
    assert alignment(q, u, e_noise, w, mode="state", ridge=0.01).item() > 0.30
    assert abs(alignment(q, u, e_noise, w, mode="error", ridge=0.01).item()) < 0.18
    assert alignment(q, u_noise, e, w, mode="error", ridge=0.01).item() > 0.30
    assert abs(alignment(q, u_noise, e, w, mode="state", ridge=0.01).item()) < 0.18


def test_validation_rejects_invalid_inputs() -> None:
    q = torch.randn(4, 3, 2)
    u = torch.randn(4, 3, 5)
    e = torch.randn(4, 3, 4)
    w = torch.ones(4, 3)

    with pytest.raises(TypeError):
        alignment(q.tolist(), u, e, w)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        alignment(q[0], u, e, w)
    with pytest.raises(ValueError):
        alignment(q, u[0], e, w)
    with pytest.raises(ValueError):
        alignment(q, u, e[0], w)
    with pytest.raises(ValueError):
        alignment(q, u, e, w.unsqueeze(-1))
    with pytest.raises(ValueError):
        alignment(q[:1], u[:1], e[:1], w[:1])  # B < 2
    with pytest.raises(ValueError):
        alignment(torch.empty(2, 0, 2), torch.empty(2, 0, 5), torch.empty(2, 0, 4), torch.empty(2, 0))
    with pytest.raises(ValueError):
        alignment(q, torch.randn(4, 2, 5), e, w)  # T mismatch
    with pytest.raises(ValueError):
        alignment(q, u, torch.randn(3, 3, 4), w)  # B mismatch
    with pytest.raises(ValueError):
        alignment(q, u, e, torch.ones(4, 2))  # weight shape mismatch
    with pytest.raises(ValueError):
        alignment(q, u, e, w, mode="invalid")
    for bad_ridge in (0.0, -0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            alignment(q, u, e, w, ridge=bad_ridge)  # type: ignore[arg-type]
