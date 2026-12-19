from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from pair_residual import PairResidual


def _ref_rms(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)


def test_init_orthogonality_buffers_identity_P_and_rng_isolation():
    D, W = 8, 24  # 3 orthogonal blocks
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    m1 = PairResidual(D, W, mode="ridge", ridge=0.05, power=1.0, seed=317, kind="pair")
    assert torch.equal(torch.get_rng_state(), cpu_rng)
    if cuda_rng is not None:
        assert all(
            torch.equal(a, b) for a, b in zip(torch.cuda.get_rng_state_all(), cuda_rng)
        )

    assert list(m1.parameters()) == []
    assert set(m1.state_dict().keys()) == {"L", "R", "P"}
    assert m1.L.shape == (D, W) and m1.L.dtype == torch.float32
    assert m1.R.shape == (D, W) and m1.R.dtype == torch.float32
    assert m1.P.shape == (W, W) and m1.P.dtype == torch.float32
    assert torch.equal(m1.P, torch.eye(W, dtype=torch.float32))

    eye_d = torch.eye(D, dtype=torch.float32)
    for b in range(W // D):
        lb = m1.L[:, b * D : (b + 1) * D]
        rb = m1.R[:, b * D : (b + 1) * D]
        torch.testing.assert_close(lb.T @ lb, eye_d, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(rb.T @ rb, eye_d, rtol=1e-5, atol=1e-5)
        assert not torch.allclose(lb, rb)

    # Determinism & seed sensitivity
    m2 = PairResidual(D, W, mode="ridge", ridge=0.05, power=1.0, seed=317, kind="pair")
    m3 = PairResidual(D, W, mode="ridge", ridge=0.05, power=1.0, seed=318, kind="pair")
    assert torch.equal(m1.L, m2.L) and torch.equal(m1.R, m2.R)
    assert not torch.allclose(m1.L, m3.L)

    # features / fit / forward also leave global RNG untouched
    tok = torch.randn(4, 5, D)
    cpu_mid = torch.get_rng_state()
    _ = m1.features(tok)
    assert m1.fit(tok) is None
    _ = m1(tok)
    assert torch.equal(torch.get_rng_state(), cpu_mid)


def test_explicit_ridge_rotated_free_solution_and_repeat_fit():
    torch.manual_seed(19)
    N, T, D, W = 12, 6, 6, 12  # 2 blocks
    tok = torch.randn(N, T, D, dtype=torch.float64)
    ridge = 0.05

    for kind in ("pair", "sum", "self"):
        m_ridge = PairResidual(D, W, mode="ridge", ridge=ridge, seed=317, kind=kind).double()
        m_rot = PairResidual(D, W, mode="rotated", ridge=ridge, seed=317, kind=kind).double()
        m_free = PairResidual(D, W, mode="free", ridge=ridge, seed=317, kind=kind).double()

        # Before fit, forward uses P = I -> output == features(tok) (power=1)
        phi_got = m_ridge.features(tok)
        torch.testing.assert_close(m_ridge(tok), phi_got, rtol=1e-12, atol=1e-12)

        # Explicit hand computation of features(tok) and S, P_ref
        x = _ref_rms(tok)
        a = x @ m_ridge.L
        b = x @ m_ridge.R
        z_ref = torch.zeros(N, T, W, dtype=torch.float64)
        for t in range(1, T):
            if kind == "pair":
                z_ref[:, t] = a[:, t] * b[:, t - 1]
            elif kind == "sum":
                z_ref[:, t] = a[:, t] + b[:, t - 1]
            else:
                z_ref[:, t] = a[:, t] * b[:, t]
        phi_ref = F.normalize(z_ref, p=2, dim=-1, eps=1e-8)
        torch.testing.assert_close(phi_got, phi_ref, rtol=1e-12, atol=1e-12)
        assert torch.equal(phi_got[:, 0], torch.zeros(N, W, dtype=torch.float64))

        phi_flat = phi_ref[:, 1:, :].reshape(-1, W)
        S_ref = float(W) * (phi_flat.T @ phi_flat) / float(N * (T - 1))
        eye_w = torch.eye(W, dtype=torch.float64)
        P_ref = ridge * torch.linalg.inv(S_ref + ridge * eye_w)

        assert m_ridge.fit(tok) is None
        assert m_rot.fit(tok) is None
        assert m_free.fit(tok) is None

        torch.testing.assert_close(m_ridge.P, P_ref, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(m_free.P, eye_w, rtol=0.0, atol=0.0)

        # Rotated P has exact same eigenvalues and symmetric permuted entries
        eig_ridge = torch.linalg.eigvalsh(m_ridge.P)
        eig_rot = torch.linalg.eigvalsh(m_rot.P)
        torch.testing.assert_close(eig_rot, eig_ridge, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(m_rot.P, m_rot.P.T, rtol=1e-12, atol=1e-12)
        assert not torch.allclose(m_rot.P, m_ridge.P)

        # Repeated fit is idempotent and overwrites cleanly on new data
        p_snap = m_ridge.P.clone()
        m_ridge.fit(tok)
        torch.testing.assert_close(m_ridge.P, p_snap, rtol=1e-12, atol=1e-12)
        tok2 = torch.randn(8, 5, D, dtype=torch.float64)
        m_fresh = PairResidual(D, W, mode="ridge", ridge=ridge, seed=317, kind=kind).double()
        m_ridge.fit(tok2)
        m_fresh.fit(tok2)
        torch.testing.assert_close(m_ridge.P, m_fresh.P, rtol=1e-12, atol=1e-12)

    # Ridge shrinks heavily seen pair directions while keeping orthogonal unseen directions near unit norm
    m_sh = PairResidual(8, 32, mode="ridge", ridge=0.01, seed=317, kind="pair").double()
    v1, v2, v3, v4 = [torch.randn(8, dtype=torch.float64) for _ in range(4)]
    seen_seq = torch.stack((v1, v2), dim=0).unsqueeze(0).repeat(16, 1, 1)
    novel_seq = torch.stack((v3, v4), dim=0).unsqueeze(0)
    m_sh.fit(seen_seq)
    norm_seen = m_sh(seen_seq[:1])[0, 1].norm().item()
    norm_novel = m_sh(novel_seq)[0, 1].norm().item()
    assert norm_seen < 0.05 and norm_novel > 0.5


def test_forward_power_and_zero_input_derivatives():
    torch.manual_seed(41)
    B, T, D, W = 2, 5, 6, 12
    tok = torch.randn(B, T, D, dtype=torch.float64)
    fit_tok = torch.randn(10, 5, D, dtype=torch.float64)

    for power in (1.0, 1.5, 2.0, 3.0):
        m = PairResidual(D, W, mode="ridge", ridge=0.05, power=power, seed=317, kind="pair").double()
        m.fit(fit_tok)
        out = m(tok)
        u_ref = m.features(tok) @ m.P
        if power == 1.0:
            expected = u_ref
        else:
            expected = u_ref * u_ref.norm(dim=-1, keepdim=True).pow(power - 1.0)
        torch.testing.assert_close(out, expected, rtol=1e-12, atol=1e-12)
        assert torch.equal(out[:, 0], torch.zeros(B, W, dtype=torch.float64))

        # T = 1 edge case returns zeros and finite zero gradients
        t1 = tok[:, :1].clone().requires_grad_(True)
        o1 = m(t1)
        assert o1.shape == (B, 1, W) and torch.equal(o1, torch.zeros_like(o1))
        o1.sum().backward()
        assert t1.grad is not None and torch.equal(t1.grad, torch.zeros_like(t1))

    # Zero-input derivative contract (using kind='sum' where d(u)/d(tok) != 0 at tok == 0)
    for power in (1.0, 1.5, 2.0):
        m_sum = PairResidual(D, W, mode="free", power=power, seed=317, kind="sum").double()
        z_in = torch.zeros(B, T, D, dtype=torch.float64, requires_grad=True)
        g_out = torch.randn(B, T, W, dtype=torch.float64)
        out = m_sum(z_in)
        assert torch.equal(out, torch.zeros(B, T, W, dtype=torch.float64))
        (out * g_out).sum().backward()
        assert z_in.grad is not None and torch.isfinite(z_in.grad).all()
        if power == 1.0:
            assert z_in.grad.abs().max().item() > 0.0
        else:
            assert torch.equal(z_in.grad, torch.zeros_like(z_in))


def test_prefix_causality_forward_and_backward():
    torch.manual_seed(59)
    B, T_full, D, W = 2, 8, 6, 12
    tok = torch.randn(B, T_full, D, dtype=torch.float64)
    fit_tok = torch.randn(10, 6, D, dtype=torch.float64)

    for kind in ("pair", "sum", "self"):
        m = PairResidual(D, W, mode="ridge", ridge=0.05, power=1.5, seed=317, kind=kind).double()
        m.fit(fit_tok)
        out_full = m(tok)

        for t1 in (1, 2, 4, 7):
            out_pre = m(tok[:, :t1])
            torch.testing.assert_close(out_pre, out_full[:, :t1], rtol=1e-12, atol=1e-12)

            tok_p = tok.clone()
            tok_p[:, t1:] += 5.0
            out_p = m(tok_p)
            torch.testing.assert_close(out_p[:, :t1], out_full[:, :t1], rtol=0.0, atol=0.0)

        tok_g = tok.clone().requires_grad_(True)
        m(tok_g)[:, :3].square().sum().backward()
        assert torch.equal(tok_g.grad[:, 3:], torch.zeros_like(tok_g.grad[:, 3:]))


def test_double_gradcheck_dtypes_and_bf16_autocast():
    torch.manual_seed(73)
    B, T, D, W = 1, 4, 4, 8
    fit_tok = torch.randn(8, 4, D, dtype=torch.float64)

    for kind, power in (("pair", 1.0), ("sum", 1.5), ("self", 2.0)):
        m64 = PairResidual(D, W, mode="ridge", ridge=0.1, power=power, seed=317, kind=kind).double()
        m64.fit(fit_tok)
        tok64 = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(m64, (tok64,), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Dtype contract: features >= fp32; forward preserves input dtype & disables external autocast
    m32 = PairResidual(8, 16, mode="ridge", ridge=0.05, power=1.5, seed=317, kind="pair")
    m32.fit(torch.randn(10, 5, 8))
    tok32 = torch.randn(2, 5, 8)
    ref32 = m32(tok32)

    assert m32.features(tok32).dtype == torch.float32
    assert m32.features(tok32.bfloat16()).dtype == torch.float32
    assert m32.features(tok32.double()).dtype == torch.float64

    t32_g = tok32.clone().requires_grad_(True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        o32 = m32(t32_g)
        loss32 = o32.square().mean()
    assert o32.dtype == torch.float32
    torch.testing.assert_close(o32, ref32, rtol=1e-6, atol=1e-6)
    loss32.backward()
    assert t32_g.grad is not None and torch.isfinite(t32_g.grad).all()

    tbf_g = tok32.bfloat16().clone().requires_grad_(True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        obf = m32(tbf_g)
        loss_bf = obf.float().square().mean()
    assert obf.dtype == torch.bfloat16
    torch.testing.assert_close(obf.float(), ref32, rtol=3e-2, atol=3e-2)
    loss_bf.backward()
    assert tbf_g.grad is not None and torch.isfinite(tbf_g.grad).all()


def test_invalid_arguments():
    with pytest.raises(ValueError):
        PairResidual(0, 8)
    with pytest.raises(ValueError):
        PairResidual(6, 10)  # width not a multiple of dim
    with pytest.raises(ValueError):
        PairResidual(6, 0)
    with pytest.raises(ValueError):
        PairResidual(6, 12, mode="bad")
    with pytest.raises(ValueError):
        PairResidual(6, 12, ridge=0.0)
    with pytest.raises(ValueError):
        PairResidual(6, 12, ridge=-0.1)
    with pytest.raises(TypeError):
        PairResidual(6, 12, ridge=True)
    with pytest.raises(ValueError):
        PairResidual(6, 12, power=0.5)
    with pytest.raises(TypeError):
        PairResidual(6, 12, power=True)
    with pytest.raises(ValueError):
        PairResidual(6, 12, seed=-1)
    with pytest.raises(ValueError):
        PairResidual(6, 12, kind="bad")

    m = PairResidual(6, 12)
    with pytest.raises(ValueError):
        m.fit(torch.randn(4, 1, 6))  # T < 2
    with pytest.raises(ValueError):
        m.fit(torch.randn(4, 3, 5))  # wrong D
    with pytest.raises(TypeError):
        m.fit(torch.zeros(4, 3, 6, dtype=torch.int64))
    with pytest.raises(ValueError):
        m(torch.randn(2, 3, 5))


if __name__ == "__main__":
    test_init_orthogonality_buffers_identity_P_and_rng_isolation()
    test_explicit_ridge_rotated_free_solution_and_repeat_fit()
    test_forward_power_and_zero_input_derivatives()
    test_prefix_causality_forward_and_backward()
    test_double_gradcheck_dtypes_and_bf16_autocast()
    test_invalid_arguments()
    print("All pair_residual tests passed.")
