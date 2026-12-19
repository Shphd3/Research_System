from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from local_basis import LocalBasis


def _ref_rms(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)


def test_buffers_orthogonality_determinism_and_rng_isolation():
    D = 12
    cpu_rng_before = torch.get_rng_state()
    cuda_rng_before = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    m1 = LocalBasis(D, window=8, kind="product", decay=0.8, seed=271)
    assert torch.equal(torch.get_rng_state(), cpu_rng_before)
    if cuda_rng_before is not None:
        assert all(
            torch.equal(a, b) for a, b in zip(torch.cuda.get_rng_state_all(), cuda_rng_before)
        )

    assert list(m1.parameters()) == []
    assert set(m1.state_dict().keys()) == {"left", "right"}
    assert m1.left.shape == (D, D) and m1.right.shape == (D, D)
    assert not torch.allclose(m1.left, m1.right)

    eye = torch.eye(D, dtype=torch.float32)
    torch.testing.assert_close(m1.left.T @ m1.left, eye, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(m1.right.T @ m1.right, eye, rtol=1e-5, atol=1e-5)

    # Same seed -> bitwise identical; different seed -> distinct buffers
    m2 = LocalBasis(D, window=8, kind="product", decay=0.8, seed=271)
    m3 = LocalBasis(D, window=8, kind="product", decay=0.8, seed=272)
    assert torch.equal(m1.left, m2.left) and torch.equal(m1.right, m2.right)
    assert not torch.allclose(m1.left, m3.left) and not torch.allclose(m1.right, m3.right)

    # Forward also leaves global RNG untouched
    x = torch.randn(2, 6, D)
    cpu_rng_mid = torch.get_rng_state()
    _ = m1(x)
    assert torch.equal(torch.get_rng_state(), cpu_rng_mid)


def test_manual_loop_all_kinds_decays_windows_and_zero_input():
    torch.manual_seed(17)
    B, D = 2, 8

    for kind in ("product", "add", "self", "word", "ordered"):
        for decay, W, T in (
            (0.8, 5, 3),   # T < window
            (0.8, 5, 5),   # T == window
            (0.8, 5, 9),   # T > window
            (0.0, 5, 6),   # decay == 0
            (1.0, 4, 6),   # decay == 1
            (0.8, 1, 5),   # window == 1
            (0.8, 4, 1),   # T == 1
        ):
            m = LocalBasis(D, window=W, kind=kind, decay=decay, seed=271).double()
            tok = torch.randn(B, T, D, dtype=torch.float64)
            out = m(tok)
            assert out.shape == (B, T, D) and out.dtype == torch.float64

            r_tok = _ref_rms(tok)
            a = r_tok @ m.left
            b = r_tok @ m.right
            p = torch.zeros_like(b)
            if T > 1:
                p[:, 1:, :] = b[:, :-1, :]

            if kind == "product":
                z = a * p
            elif kind == "add":
                z = a + p
            elif kind == "self":
                z = a * b
            elif kind == "word":
                z = r_tok
            else:
                z = F.relu(a + p)

            acc_ref = torch.zeros_like(z)
            for t in range(T):
                s = torch.zeros(B, D, dtype=torch.float64)
                for i in range(W):
                    if t - i >= 0:
                        w_i = 1.0 if i == 0 else (decay ** i)
                        s = s + w_i * z[:, t - i, :]
                acc_ref[:, t, :] = s
            out_ref = _ref_rms(acc_ref)
            torch.testing.assert_close(out, out_ref, rtol=1e-12, atol=1e-12)

        # Exact zero input produces finite zero output and finite gradients (no NaN)
        m_z = LocalBasis(D, window=4, kind=kind, decay=0.8, seed=271).double()
        tok_zero = torch.zeros(2, 5, D, dtype=torch.float64, requires_grad=True)
        out_z = m_z(tok_zero)
        assert torch.equal(out_z, torch.zeros_like(tok_zero))
        out_z.sum().backward()
        assert tok_zero.grad is not None and torch.isfinite(tok_zero.grad).all()


def test_order_sensitivity_and_unseen_pair_distinguishability():
    torch.manual_seed(37)
    D = 16
    v_a = torch.randn(D, dtype=torch.float64)
    v_b = torch.randn(D, dtype=torch.float64)
    seq_ab = torch.stack((v_a, v_b), dim=0).unsqueeze(0)  # [1, 2, D]
    seq_ba = torch.stack((v_b, v_a), dim=0).unsqueeze(0)  # [1, 2, D]

    # Same words in swapped order produce distinct features at t=1 for product/add/ordered
    for kind in ("product", "add", "ordered"):
        for W in (1, 4):
            m = LocalBasis(D, window=W, kind=kind, decay=0.8, seed=271).double()
            u_ab = m(seq_ab)[0, 1]
            u_ba = m(seq_ba)[0, 1]
            assert (u_ab - u_ba).norm().item() > 0.1

    # Unseen pair (a1, b2) from seen words {a1,a2,b1,b2} lies outside linear span of seen pairs under product
    a1, a2, b1, b2 = [torch.randn(D, dtype=torch.float64) for _ in range(4)]
    m_prod = LocalBasis(D, window=1, kind="product", decay=0.0, seed=271).double()
    seen_seqs = torch.stack(
        (
            torch.stack((a1, b1), dim=0),
            torch.stack((a2, b2), dim=0),
            torch.stack((a2, b1), dim=0),
        ),
        dim=0,
    )
    novel_seq = torch.stack((a1, b2), dim=0).unsqueeze(0)
    u_seen = m_prod(seen_seqs)[:, 1, :]  # [3, D]
    u_novel = m_prod(novel_seq)[0, 1, :]  # [D]
    q_seen, _ = torch.linalg.qr(u_seen.T)
    residual = u_novel - q_seen @ (q_seen.T @ u_novel)
    assert residual.norm().item() > 0.1


def test_causality_future_independence_forward_and_backward():
    torch.manual_seed(53)
    B, T_full, D = 2, 11, 8
    tok = torch.randn(B, T_full, D, dtype=torch.float64)

    for kind in ("product", "add", "self", "word", "ordered"):
        m = LocalBasis(D, window=5, kind=kind, decay=0.8, seed=271).double()
        out_full = m(tok)

        for t1 in (1, 2, 4, 5, 6, 9):
            out_pre = m(tok[:, :t1])
            torch.testing.assert_close(out_pre, out_full[:, :t1], rtol=1e-12, atol=1e-12)

            tok_p = tok.clone()
            tok_p[:, t1:] = tok_p[:, t1:] + 5.0
            out_p = m(tok_p)
            torch.testing.assert_close(out_p[:, :t1], out_full[:, :t1], rtol=1e-12, atol=1e-12)

        # Backward causality: loss on prefix [:4] has strictly zero gradient on tok[:, 4:]
        tok_g = tok.clone().requires_grad_(True)
        m(tok_g)[:, :4].square().sum().backward()
        assert torch.equal(tok_g.grad[:, 4:], torch.zeros_like(tok_g.grad[:, 4:]))


def test_double_gradcheck_and_bf16_matches_fp32():
    torch.manual_seed(71)
    B, T, D = 1, 5, 6

    for kind in ("product", "add", "self", "word", "ordered"):
        m64 = LocalBasis(D, window=4, kind=kind, decay=0.8, seed=271).double()
        tok64 = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(m64, (tok64,), eps=1e-6, atol=1e-5, rtol=1e-4)

    # CPU BF16 autocast vs FP32 (and CUDA BF16 if available)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        torch.manual_seed(83)
        tok32 = torch.randn(2, 7, 12, device=dev, dtype=torch.float32)
        for kind in ("product", "add", "self", "word", "ordered"):
            m = LocalBasis(12, window=5, kind=kind, decay=0.8, seed=271).to(device=dev)
            ref32 = m(tok32)

            # With FP32 input under BF16 autocast -> matches FP32 exactly (autocast disabled internally)
            tok32_g = tok32.clone().requires_grad_(True)
            with torch.amp.autocast(device_type=dev, dtype=torch.bfloat16):
                out_f32_ac = m(tok32_g)
                loss = out_f32_ac.square().mean()
            assert out_f32_ac.dtype == torch.float32
            torch.testing.assert_close(out_f32_ac, ref32, rtol=1e-6, atol=1e-6)
            loss.backward()
            assert tok32_g.grad is not None and torch.isfinite(tok32_g.grad).all()

            # With BF16 input under BF16 autocast -> output is BF16 and matches FP32 reference
            tok_bf = tok32.to(dtype=torch.bfloat16).clone().requires_grad_(True)
            with torch.amp.autocast(device_type=dev, dtype=torch.bfloat16):
                out_bf = m(tok_bf)
                loss_bf = out_bf.float().square().mean()
            assert out_bf.dtype == torch.bfloat16
            torch.testing.assert_close(out_bf.float(), ref32, rtol=3e-2, atol=3e-2)
            loss_bf.backward()
            assert tok_bf.grad is not None and torch.isfinite(tok_bf.grad).all()


def test_invalid_arguments():
    with pytest.raises(ValueError):
        LocalBasis(0)
    with pytest.raises(ValueError):
        LocalBasis(True)
    with pytest.raises(ValueError):
        LocalBasis(8, window=0)
    with pytest.raises(ValueError):
        LocalBasis(8, kind="bad")
    with pytest.raises(TypeError):
        LocalBasis(8, decay=True)
    with pytest.raises(ValueError):
        LocalBasis(8, decay=-0.1)
    with pytest.raises(ValueError):
        LocalBasis(8, decay=1.1)
    with pytest.raises(ValueError):
        LocalBasis(8, decay=float("nan"))
    with pytest.raises(ValueError):
        LocalBasis(8, seed=-1)
    with pytest.raises(ValueError):
        LocalBasis(8, seed=False)


if __name__ == "__main__":
    test_buffers_orthogonality_determinism_and_rng_isolation()
    test_manual_loop_all_kinds_decays_windows_and_zero_input()
    test_order_sensitivity_and_unseen_pair_distinguishability()
    test_causality_future_independence_forward_and_backward()
    test_double_gradcheck_and_bf16_matches_fp32()
    test_invalid_arguments()
    print("All local_basis tests passed.")
