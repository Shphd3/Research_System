from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from subspace import basis, project_, response


def _assert_raises(exc_types, fn, *args, **kwargs):
    with pytest.raises(exc_types):
        fn(*args, **kwargs)


def test_response_reference_equivalence_autocast_and_grad():
    torch.manual_seed(11)
    N, D, E, H = 7, 5, 4, 6
    inputs = torch.randn(N, D, dtype=torch.float64)
    raw_w = torch.randn(N, E, dtype=torch.float64)
    top_idx = raw_w.topk(2, dim=-1).indices
    weights = torch.zeros_like(raw_w)
    weights.scatter_(-1, top_idx, F.softmax(raw_w.gather(-1, top_idx), dim=-1))
    wi = torch.randn(E, D, H, dtype=torch.float64)
    wo = torch.randn(E, H, D, dtype=torch.float64)

    # Non-contiguous inputs
    inputs_nc = inputs.t().contiguous().t()
    weights_nc = weights.t().contiguous().t()
    wi_nc = wi.transpose(1, 2).contiguous().transpose(1, 2)
    z = response(inputs_nc, weights_nc, wi_nc)
    assert z.shape == (N, E, H) and z.dtype == torch.float64

    # Independent per-expert loop reference & exact MoE second-layer identity
    ref_z = torch.empty(N, E, H, dtype=torch.float64)
    ref_delta = torch.zeros(N, D, dtype=torch.float64)
    for e in range(E):
        he = F.gelu(inputs @ wi[e])
        ref_z[:, e, :] = weights[:, e : e + 1] * he
        ref_delta = ref_delta + weights[:, e : e + 1] * (he @ wo[e])

    torch.testing.assert_close(z, ref_z, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        z.reshape(N, E * H) @ wo.reshape(E * H, D),
        ref_delta,
        rtol=1e-12,
        atol=1e-12,
    )

    # Double-precision gradcheck
    inp_g = inputs[:3].clone().requires_grad_(True)
    w_g = weights[:3].clone().requires_grad_(True)
    wi_g = wi.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(response, (inp_g, w_g, wi_g), eps=1e-6, atol=1e-5, rtol=1e-4)

    # CPU BF16 autocast compatibility (matching Cross._run_cross_moe: fp32 router weights)
    inp32 = inputs.float()
    w32 = weights.float()
    wi32 = wi.float()
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        z_bf = response(inp32, w32, wi32)
    assert z_bf.dtype == torch.bfloat16 and z_bf.shape == (N, E, H)
    torch.testing.assert_close(z_bf.float(), ref_z.float(), rtol=2e-2, atol=2e-2)


def test_basis_all_modes_uncentered_moments_rank_seed_and_no_global_rng():
    torch.manual_seed(23)
    N, E, H = 30, 3, 4
    EH = E * H
    # Strong non-zero mean so uncentered second moment differs clearly from centered covariance
    mean_shift = torch.linspace(1.0, 3.0, EH, dtype=torch.float64).view(1, E, H)
    z = (torch.randn(N, E, H, dtype=torch.float64) * 0.4 + mean_shift).float()
    z_orig64 = z.double().reshape(N, EH)
    z_snap = z.clone()

    # Record global RNG state before all basis calls
    rng_before = torch.get_rng_state()

    # 1) joint: exact match to uncentered second moment C = Z^T Z / N
    C_full = (z_orig64.T @ z_orig64) / float(N)
    evals_full, evecs_full = torch.linalg.eigh(C_full)
    evals_full = evals_full.flip(0)
    evecs_full = evecs_full.flip(1)

    U_j, s_j = basis(z, rank=5, mode="joint", seed=7)
    assert U_j.device.type == "cpu" and U_j.dtype == torch.float64 and U_j.shape == (EH, 5)
    assert s_j.device.type == "cpu" and s_j.dtype == torch.float64 and s_j.shape == (5,)
    assert not U_j.requires_grad and not s_j.requires_grad
    torch.testing.assert_close(U_j.T @ U_j, torch.eye(5, dtype=torch.float64), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(s_j, evals_full[:5], rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(s_j, (z_orig64 @ U_j).pow(2).mean(dim=0), rtol=1e-12, atol=1e-12)
    # Confirm projector spans exact top-5 eigenvectors of uncentered C_full (not centered cov)
    torch.testing.assert_close(
        U_j @ U_j.T, evecs_full[:, :5] @ evecs_full[:, :5].T, rtol=1e-10, atol=1e-10
    )
    C_centered = ((z_orig64 - z_orig64.mean(0, keepdim=True)).T @ (z_orig64 - z_orig64.mean(0, keepdim=True))) / float(N)
    assert not torch.allclose(s_j, torch.linalg.eigvalsh(C_centered).flip(0)[:5])

    # 2) block: per-expert eigh, global top-rank descending
    U_b, s_b = basis(z, rank=5, mode="block", seed=7)
    torch.testing.assert_close(U_b.T @ U_b, torch.eye(5, dtype=torch.float64), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(s_b, (z_orig64 @ U_b).pow(2).mean(dim=0), rtol=1e-12, atol=1e-12)
    assert (s_b[:-1] >= s_b[1:] - 1e-12).all()
    # Every column of U_b is supported on exactly one expert block
    block_evals_ref = []
    for e in range(E):
        ze = z.double()[:, e, :]
        block_evals_ref.append(torch.linalg.eigvalsh((ze.T @ ze) / float(N)))
    top5_block = torch.cat(block_evals_ref).sort(descending=True).values[:5]
    torch.testing.assert_close(s_b, top5_block, rtol=1e-11, atol=1e-11)
    for col in range(5):
        block_norms = [U_b[e * H : (e + 1) * H, col].norm().item() for e in range(E)]
        assert sum(n > 1e-10 for n in block_norms) == 1

    # 3) even: strictly rank // E columns per expert
    U_e, s_e = basis(z, rank=6, mode="even", seed=7)
    torch.testing.assert_close(U_e.T @ U_e, torch.eye(6, dtype=torch.float64), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(s_e, (z_orig64 @ U_e).pow(2).mean(dim=0), rtol=1e-12, atol=1e-12)
    per_exp_counts = [0] * E
    for col in range(6):
        nz = [e for e in range(E) if U_e[e * H : (e + 1) * H, col].norm().item() > 1e-10]
        assert len(nz) == 1
        per_exp_counts[nz[0]] += 1
    assert per_exp_counts == [2, 2, 2]

    # 4) random & shuffle: seed reproducibility, seed sensitivity, s computed on ORIGINAL z
    for mode in ("random", "shuffle"):
        U1, s1 = basis(z, rank=4, mode=mode, seed=101)
        U2, s2 = basis(z, rank=4, mode=mode, seed=101)
        U3, s3 = basis(z, rank=4, mode=mode, seed=202)
        torch.testing.assert_close(U1, U2, rtol=0.0, atol=0.0)
        torch.testing.assert_close(s1, s2, rtol=0.0, atol=0.0)
        assert not torch.allclose(U1, U3)
        torch.testing.assert_close(U1.T @ U1, torch.eye(4, dtype=torch.float64), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(s1, (z_orig64 @ U1).pow(2).mean(dim=0), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(s3, (z_orig64 @ U3).pow(2).mean(dim=0), rtol=1e-12, atol=1e-12)

    # 5) rank=0, full rank=EH, and N < rank <= EH (nullspace completion) & zero z
    for mode in ("joint", "block", "even", "random", "shuffle"):
        U0, s0 = basis(z, rank=0, mode=mode, seed=5)
        assert U0.shape == (EH, 0) and s0.shape == (0,)
        assert U0.dtype == torch.float64 and s0.dtype == torch.float64

    z_small_n = z[:2]  # N=2 < rank=7 <= EH=12
    for mode in ("joint", "shuffle"):
        Un, sn = basis(z_small_n, rank=7, mode=mode, seed=9)
        assert Un.shape == (EH, 7) and sn.shape == (7,)
        torch.testing.assert_close(Un.T @ Un, torch.eye(7, dtype=torch.float64), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(
            sn, (z_small_n.double().reshape(2, EH) @ Un).pow(2).mean(dim=0), rtol=1e-12, atol=1e-12
        )
    # For joint with N=2, eigenvalues beyond index 2 must be ~0
    Un_j, sn_j = basis(z_small_n, rank=7, mode="joint", seed=9)
    torch.testing.assert_close(sn_j[2:], torch.zeros(5, dtype=torch.float64), rtol=0.0, atol=1e-12)

    U_zero, s_zero = basis(torch.zeros(4, E, H, dtype=torch.float32), rank=5, mode="joint", seed=3)
    torch.testing.assert_close(U_zero.T @ U_zero, torch.eye(5, dtype=torch.float64), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(s_zero, torch.zeros(5, dtype=torch.float64), rtol=0.0, atol=0.0)

    # No side effects on input z or global RNG state
    assert torch.equal(z, z_snap)
    assert torch.equal(torch.get_rng_state(), rng_before)


def test_proportional_experts_joint_vs_per_expert_protection():
    """Two proportional experts: joint protection allows compensating per-expert changes while
    keeping the joint output invariant; per-expert protection (block/even) cannot."""
    torch.manual_seed(41)
    N, E, H, D = 24, 2, 4, 3

    # Expert 0 and Expert 1 have proportional responses along direction u (ratio 1 : 2)
    u = torch.tensor([1.0, -2.0, 0.5, 1.5], dtype=torch.float64)
    u = u / u.norm()
    coeffs = torch.randn(N, 1, dtype=torch.float64)
    z = torch.zeros(N, E, H, dtype=torch.float64)
    z[:, 0, :] = coeffs * u.unsqueeze(0)
    z[:, 1, :] = 2.0 * coeffs * u.unsqueeze(0)
    z_flat = z.reshape(N, E * H)

    origin = torch.randn(E, H, D, dtype=torch.float64)
    # Compensating update along u: dW[0] = -2 * u v^T, dW[1] = +1 * u v^T
    v = torch.tensor([0.7, -1.1, 0.9], dtype=torch.float64)
    dW = torch.zeros(E, H, D, dtype=torch.float64)
    dW[0] = -2.0 * torch.outer(u, v)
    dW[1] = 1.0 * torch.outer(u, v)

    # Confirm individual expert outputs both change, while joint output is unchanged
    out0_delta = z[:, 0, :] @ dW[0]
    out1_delta = z[:, 1, :] @ dW[1]
    assert out0_delta.norm().item() > 1.0
    assert out1_delta.norm().item() > 1.0
    torch.testing.assert_close(
        z_flat @ dW.reshape(E * H, D), torch.zeros(N, D, dtype=torch.float64), rtol=1e-12, atol=1e-12
    )

    # 1) Joint protection at rank=1 captures 100% of z energy and keeps dW completely intact!
    U_joint, s_joint = basis(z, rank=1, mode="joint")
    total_energy = z_flat.pow(2).sum(dim=1).mean()
    torch.testing.assert_close(s_joint.sum(), total_energy, rtol=1e-12, atol=1e-12)

    W_joint = origin + dW
    project_(W_joint, origin, U_joint, strength=1.0)
    # Compensating update survives 100%, individual experts changed, joint output preserved
    torch.testing.assert_close(W_joint, origin + dW, rtol=1e-12, atol=1e-12)
    assert (z[:, 0, :] @ (W_joint[0] - origin[0])).norm().item() > 1.0
    assert (z[:, 1, :] @ (W_joint[1] - origin[1])).norm().item() > 1.0
    torch.testing.assert_close(
        z_flat @ (W_joint - origin).reshape(E * H, D),
        torch.zeros(N, D, dtype=torch.float64),
        rtol=1e-12,
        atol=1e-12,
    )

    # Even for an arbitrary random update, joint(rank=1) preserves joint output while letting both experts change
    W_rand_joint = origin + torch.randn_like(origin)
    project_(W_rand_joint, origin, U_joint, strength=1.0)
    torch.testing.assert_close(
        z_flat @ (W_rand_joint - origin).reshape(E * H, D),
        torch.zeros(N, D, dtype=torch.float64),
        rtol=1e-12,
        atol=1e-12,
    )
    assert (z[:, 0, :] @ (W_rand_joint[0] - origin[0])).norm().item() > 1e-2
    assert (z[:, 1, :] @ (W_rand_joint[1] - origin[1])).norm().item() > 1e-2

    # 2) Per-expert protection (block or even at rank=2, needed to cover both experts' u)
    #    completely kills dW: neither expert can move along u at all!
    for mode in ("block", "even"):
        U_per, _ = basis(z, rank=2, mode=mode)
        W_per = origin + dW
        project_(W_per, origin, U_per, strength=1.0)
        torch.testing.assert_close(W_per, origin, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(
            z[:, 0, :] @ (W_per[0] - origin[0]),
            torch.zeros(N, D, dtype=torch.float64),
            rtol=1e-12,
            atol=1e-12,
        )
        torch.testing.assert_close(
            z[:, 1, :] @ (W_per[1] - origin[1]),
            torch.zeros(N, D, dtype=torch.float64),
            rtol=1e-12,
            atol=1e-12,
        )

    # 3) At the same rank=1, block only protects expert 1 (larger norm), destroying dW[1] and breaking joint invariance
    U_block1, _ = basis(z, rank=1, mode="block")
    W_block1 = origin + dW
    project_(W_block1, origin, U_block1, strength=1.0)
    torch.testing.assert_close(W_block1[1], origin[1], rtol=1e-12, atol=1e-12)
    assert (z_flat @ (W_block1 - origin).reshape(E * H, D)).norm().item() > 1.0


def test_project_repeated_strength_rank0_in_place_and_no_side_effects():
    torch.manual_seed(53)
    E, H, D = 3, 5, 4
    EH = E * H
    z = torch.randn(20, E, H, dtype=torch.float64)
    U64, _ = basis(z, rank=4, mode="joint", seed=0)

    for dtype in (torch.float32, torch.float64):
        U = U64.to(dtype=dtype)
        U_snap = U.clone()
        origin = torch.randn(E, H, D, dtype=dtype)
        origin_snap = origin.clone()
        delta = torch.randn(E, H, D, dtype=dtype)

        # In-place update on nn.Parameter (requires_grad=True), idempotence for strength=1.0
        w = nn.Parameter(origin + delta)
        ptr_before = w.data_ptr()
        ret = project_(w, origin, U, strength=1.0)
        assert ret is w
        assert w.data_ptr() == ptr_before
        assert w.requires_grad is True

        tol = 1e-5 if dtype == torch.float32 else 1e-12
        G1 = (w - origin).reshape(EH, D)
        torch.testing.assert_close(U.T @ G1, torch.zeros(4, D, dtype=dtype), rtol=tol, atol=tol)

        # Repeated projection at strength=1.0 is idempotent
        w_after_1 = w.detach().clone()
        project_(w, origin, U, strength=1.0)
        torch.testing.assert_close(w, w_after_1, rtol=tol, atol=tol)

        # Partial strength contracts parallel component by (1 - strength)^k and preserves orthogonal component
        w_part = (origin + delta).clone()
        G0 = delta.reshape(EH, D)
        par0 = U.T @ G0
        orth0 = G0 - U @ par0
        strength = 0.35
        for k in range(1, 5):
            project_(w_part, origin, U, strength=strength)
            Gk = (w_part - origin).reshape(EH, D)
            torch.testing.assert_close(
                U.T @ Gk, ((1.0 - strength) ** k) * par0, rtol=tol, atol=tol
            )
            torch.testing.assert_close(
                Gk - U @ (U.T @ Gk), orth0, rtol=tol, atol=tol
            )

        # strength=0.0 and rank=0 are exact no-ops
        w_zero_s = (origin + delta).clone()
        assert project_(w_zero_s, origin, U, strength=0.0) is w_zero_s
        assert torch.equal(w_zero_s, origin + delta)

        U_r0 = torch.empty((EH, 0), dtype=dtype)
        w_r0 = (origin + delta).clone()
        assert project_(w_r0, origin, U_r0, strength=1.0) is w_r0
        assert torch.equal(w_r0, origin + delta)

        # Non-contiguous weight & origin views
        w_nc = (origin + delta).transpose(0, 2).contiguous().transpose(0, 2)
        o_nc = origin.transpose(0, 2).contiguous().transpose(0, 2)
        assert not w_nc.is_contiguous()
        ret_nc = project_(w_nc, o_nc, U, strength=1.0)
        assert ret_nc is w_nc
        torch.testing.assert_close(w_nc, w_after_1, rtol=tol, atol=tol)

        # origin and U untouched
        assert torch.equal(origin, origin_snap)
        assert torch.equal(U, U_snap)

    # Calling project_ inside CPU BF16 autocast stays strictly FP32
    w32 = (torch.randn(E, H, D) + 0.5)
    o32 = torch.randn(E, H, D)
    U32 = U64.float()
    w32_ref = w32.clone()
    project_(w32_ref, o32, U32, strength=0.7)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        project_(w32, o32, U32, strength=0.7)
    torch.testing.assert_close(w32, w32_ref, rtol=0.0, atol=0.0)


def test_invalid_arguments():
    N, D, E, H = 4, 3, 2, 4
    inp = torch.randn(N, D)
    w = torch.randn(N, E)
    wi = torch.randn(E, D, H)
    z = torch.randn(N, E, H)
    wo = torch.randn(E, H, D)
    orig = torch.randn(E, H, D)
    U = torch.eye(E * H, 2)

    # response invalid inputs
    _assert_raises(TypeError, response, inp.long(), w, wi)
    _assert_raises(TypeError, response, inp, w.bool(), wi)
    _assert_raises(ValueError, response, inp.unsqueeze(0), w, wi)
    _assert_raises(ValueError, response, inp, w[:-1], wi)
    _assert_raises(ValueError, response, inp, w, torch.randn(E + 1, D, H))
    _assert_raises(ValueError, response, inp, w, torch.randn(E, D + 1, H))
    _assert_raises(ValueError, response, torch.empty(0, D), torch.empty(0, E), wi)

    # basis invalid inputs
    _assert_raises(TypeError, basis, z.long(), 2)
    _assert_raises(ValueError, basis, z.reshape(N, E * H), 2)
    _assert_raises(ValueError, basis, torch.empty(0, E, H), 0)
    _assert_raises(TypeError, basis, z, True)
    _assert_raises(ValueError, basis, z, -1)
    _assert_raises(ValueError, basis, z, E * H + 1)
    _assert_raises(TypeError, basis, z, 2, mode=123)
    _assert_raises(ValueError, basis, z, 2, mode="pca")
    _assert_raises(ValueError, basis, z, 3, mode="even")  # 3 % 2 != 0
    _assert_raises(TypeError, basis, z, 2, seed=False)
    _assert_raises(ValueError, basis, z, 2, seed=-1)
    z_nan = z.clone()
    z_nan[0, 0, 0] = float("nan")
    _assert_raises(ValueError, basis, z_nan, 2)
    z_inf = z.clone()
    z_inf[0, 0, 0] = float("inf")
    _assert_raises(ValueError, basis, z_inf, 2)

    # project_ invalid inputs
    _assert_raises(TypeError, project_, wo.half(), orig.half(), U.half())
    _assert_raises(TypeError, project_, wo.bfloat16(), orig.bfloat16(), U.bfloat16())
    _assert_raises(TypeError, project_, wo, orig.double(), U)
    _assert_raises(TypeError, project_, wo, orig, U.double())
    _assert_raises(ValueError, project_, wo.reshape(E * H, D), orig, U)
    _assert_raises(ValueError, project_, wo, torch.randn(E, H, D + 1), U)
    _assert_raises(ValueError, project_, wo, orig, torch.eye(E * H + 1, 2))
    _assert_raises(ValueError, project_, wo, orig, torch.zeros(E * H, E * H + 1))
    _assert_raises(TypeError, project_, wo, orig, U, strength=True)
    _assert_raises(ValueError, project_, wo, orig, U, strength=-0.1)
    _assert_raises(ValueError, project_, wo, orig, U, strength=1.1)
    _assert_raises(ValueError, project_, wo, orig, U, strength=float("nan"))
    _assert_raises(ValueError, project_, wo, orig, U, strength=float("inf"))


if __name__ == "__main__":
    test_response_reference_equivalence_autocast_and_grad()
    test_basis_all_modes_uncentered_moments_rank_seed_and_no_global_rng()
    test_proportional_experts_joint_vs_per_expert_protection()
    test_project_repeated_strength_rank0_in_place_and_no_side_effects()
    test_invalid_arguments()
    print("All subspace tests passed.")
