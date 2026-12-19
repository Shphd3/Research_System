from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from contexts import ContextChoice


def test_zero_init_degenerate_identity_and_state_dict():
    torch.manual_seed(7)
    B, T, D, K = 2, 5, 8, 4
    m_in = torch.randn(B, T, D, dtype=torch.float64)
    u_in = F.normalize(torch.randn(B, T, D, dtype=torch.float64), dim=-1)
    bank = torch.randn(K, D, dtype=torch.float64)

    for mode in ("soft", "hard", "top2"):
        for strength in ("adaptive", "energy", "full"):
            mod = ContextChoice(D, K, gain=1.3, mode=mode, strength=strength).double()
            assert sum(p.numel() for p in mod.parameters()) == K * D
            assert set(mod.state_dict().keys()) == {"score.weight", "states"}
            assert torch.equal(mod.score.weight, torch.zeros(K, D, dtype=torch.float64))
            assert torch.equal(mod.states, torch.zeros(K, D, dtype=torch.float64))

            mod.states.copy_(bank)
            out, s, q, a = mod(m_in, u_in, trace=True)
            assert torch.equal(s, torch.zeros(B, T, K, dtype=torch.float64))
            torch.testing.assert_close(
                q, torch.full((B, T, K), 1.0 / K, dtype=torch.float64), rtol=1e-12, atol=1e-12
            )
            if strength in ("adaptive", "energy"):
                assert torch.equal(a, torch.zeros(B, T, dtype=torch.float64))
                assert torch.equal(out, m_in)
            else:
                assert torch.equal(a, torch.ones(B, T, dtype=torch.float64))
                if mode == "soft":
                    exp = bank.mean(dim=0).view(1, 1, D).expand(B, T, D)
                    torch.testing.assert_close(out, exp, rtol=1e-12, atol=1e-12)
                elif mode == "hard":
                    exp = bank[0].view(1, 1, D).expand(B, T, D)
                    torch.testing.assert_close(out, exp, rtol=1e-12, atol=1e-12)


def test_manual_all_modes_strengths_and_position_independence():
    torch.manual_seed(23)
    B, T, D, K = 2, 6, 10, 5
    m_in = torch.randn(B, T, D, dtype=torch.float64)
    u_in = torch.randn(B, T, D, dtype=torch.float64)
    bank = torch.randn(K, D, dtype=torch.float64)
    w_init = torch.randn(K, D, dtype=torch.float64) * 0.6

    for mode in ("soft", "hard", "top2"):
        for strength in ("adaptive", "full", "energy"):
            gain = 1.4
            mod = ContextChoice(D, K, gain=gain, mode=mode, strength=strength).double()
            with torch.no_grad():
                mod.score.weight.copy_(w_init)
                mod.states.copy_(bank)

            out_plain = mod(m_in, u_in, trace=False)
            out, s, q, a = mod(m_in, u_in, trace=True)
            torch.testing.assert_close(out, out_plain, rtol=0.0, atol=0.0)

            # Manual reference
            s_ref = (u_in @ w_init.t()) * gain
            q_ref = F.softmax(s_ref, dim=-1)
            if mode == "soft":
                w_ref = q_ref
            elif mode == "hard":
                w_ref = F.one_hot(q_ref.argmax(dim=-1), num_classes=K).double()
            else:
                tv, ti = torch.topk(s_ref, k=2, dim=-1)
                w_ref = torch.zeros_like(s_ref).scatter(-1, ti, F.softmax(tv, dim=-1))

            if strength == "adaptive":
                a_ref = ((q_ref.amax(dim=-1) * K - 1.0) / (K - 1.0)).clamp(0.0, 1.0)
            elif strength == "full":
                a_ref = torch.ones(B, T, dtype=torch.float64)
            else:
                a_ref = (s_ref.square().mean(dim=-1).sqrt() * 2.0).clamp(0.0, 1.0)

            out_ref = m_in + a_ref.unsqueeze(-1) * (w_ref @ bank - m_in)
            torch.testing.assert_close(s, s_ref, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(q, q_ref, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(a, a_ref, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(out, out_ref, rtol=1e-12, atol=1e-12)

            # Strict per-position independence (no cross-token or future leakage)
            m_pert = m_in.clone()
            u_pert = u_in.clone()
            m_pert[:, 3:] += 5.0
            u_pert[:, 3:] -= 3.0
            out_p = mod(m_pert, u_pert)
            torch.testing.assert_close(out_p[:, :3], out[:, :3], rtol=0.0, atol=0.0)


def test_dictionary_swap_and_permutation_invariance():
    torch.manual_seed(41)
    B, T, D, K = 2, 5, 8, 4
    m_in = torch.randn(B, T, D, dtype=torch.float64)
    u_in = torch.randn(B, T, D, dtype=torch.float64)
    bank = torch.randn(K, D, dtype=torch.float64)
    bank_alt = torch.randn(K, D, dtype=torch.float64)
    w_init = torch.randn(K, D, dtype=torch.float64) * 0.8
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.int64)

    for mode in ("soft", "hard", "top2"):
        mod1 = ContextChoice(D, K, gain=1.2, mode=mode, strength="adaptive").double()
        mod2 = ContextChoice(D, K, gain=1.2, mode=mode, strength="adaptive").double()
        with torch.no_grad():
            mod1.score.weight.copy_(w_init)
            mod1.states.copy_(bank)
            mod2.score.weight.copy_(w_init[perm])
            mod2.states.copy_(bank[perm])

        o1, s1, q1, a1 = mod1(m_in, u_in, trace=True)
        o2, s2, q2, a2 = mod2(m_in, u_in, trace=True)
        torch.testing.assert_close(s2, s1[..., perm], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(q2, q1[..., perm], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(a2, a1, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(o2, o1, rtol=1e-12, atol=1e-12)

        # Swapping states alone preserves s, q, a and redirects output to bank_alt
        with torch.no_grad():
            mod1.states.copy_(bank_alt)
        o_alt, s_alt, q_alt, a_alt = mod1(m_in, u_in, trace=True)
        assert torch.equal(s_alt, s1) and torch.equal(q_alt, q1) and torch.equal(a_alt, a1)
        assert not torch.allclose(o_alt, o1)


def test_hard_ste_and_detached_strength_backward():
    torch.manual_seed(59)
    B, T, D, K = 2, 4, 6, 4
    bank = torch.randn(K, D, dtype=torch.float64)
    w_init = torch.randn(K, D, dtype=torch.float64) * 0.5
    grad_out = torch.randn(B, T, D, dtype=torch.float64)

    # Analytical check of hard-mode STE backward + detached strength (adaptive & energy)
    for strength in ("adaptive", "energy", "full"):
        mod = ContextChoice(D, K, gain=1.25, mode="hard", strength=strength).double()
        with torch.no_grad():
            mod.score.weight.copy_(w_init)
            mod.states.copy_(bank)

        m_in = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
        u_in = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
        out, s, q, a = mod(m_in, u_in, trace=True)
        assert a.requires_grad is False
        (out * grad_out).sum().backward()

        # Since a is detached and w = q + (hard - q).detach(), dL/dw = dL/dq = (a * grad_out) @ states.T
        dl_dm = (1.0 - a).unsqueeze(-1) * grad_out
        dl_dq = (a.unsqueeze(-1) * grad_out) @ bank.t()  # [B, T, K]
        # Softmax Jacobian: dL/ds = q * (dL/dq - sum(q * dL/dq))
        q_d = q.detach()
        dl_ds = q_d * (dl_dq - (q_d * dl_dq).sum(dim=-1, keepdim=True))
        dl_du = (dl_ds * 1.25) @ w_init
        dl_dw = (dl_ds * 1.25).reshape(-1, K).t() @ u_in.detach().reshape(-1, D)

        torch.testing.assert_close(m_in.grad, dl_dm, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(u_in.grad, dl_du, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(mod.score.weight.grad, dl_dw, rtol=1e-12, atol=1e-12)
        assert mod.score.weight.grad.abs().max().item() > 1e-3

    # Full gradcheck on smooth soft & top2 modes with strength='full'
    for mode in ("soft", "top2"):
        mod = ContextChoice(D, K, gain=1.1, mode=mode, strength="full").double()
        with torch.no_grad():
            mod.score.weight.copy_(w_init)
            mod.states.copy_(bank)
        m_g = torch.randn(1, 3, D, dtype=torch.float64, requires_grad=True)
        u_g = torch.randn(1, 3, D, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(mod, (m_g, u_g), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_project_zeroes_old_preserves_orthogonal_and_bf16():
    torch.manual_seed(73)
    B, T, D, K, r = 2, 5, 8, 4, 3
    mod = ContextChoice(D, K, gain=1.5, mode="soft", strength="adaptive").double()
    with torch.no_grad():
        mod.score.weight.normal_(0.0, 0.7)
        mod.states.normal_(0.0, 1.0)

    q_full, _ = torch.linalg.qr(torch.randn(D, D, dtype=torch.float64))
    U = q_full[:, :r].contiguous()
    U_orth = q_full[:, r:].contiguous()
    U_snap = U.clone()

    m_in = torch.randn(B, T, D, dtype=torch.float64)
    u_old = torch.randn(B, T, r, dtype=torch.float64) @ U.T
    u_orth = torch.randn(B, T, D - r, dtype=torch.float64) @ U_orth.T

    o_orth_before, s_orth_before, q_orth_before, a_orth_before = mod(m_in, u_orth, trace=True)
    assert mod.score(u_old).abs().max().item() > 1e-2

    # k=0 is an exact no-op
    w_snap = mod.score.weight.detach().clone()
    mod.project_(torch.empty((D, 0), dtype=torch.float64))
    assert torch.equal(mod.score.weight, w_snap)

    # In-place projection
    ptr_before = mod.score.weight.data_ptr()
    mod.project_(U)
    assert mod.score.weight.data_ptr() == ptr_before
    assert mod.score.weight.requires_grad is True
    assert torch.equal(U, U_snap)

    # Old directions score 0 -> adaptive strength a=0 -> exact identity out == m_in
    o_old, s_old, _, a_old = mod(m_in, u_old, trace=True)
    torch.testing.assert_close(s_old, torch.zeros_like(s_old), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(a_old, torch.zeros_like(a_old), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(o_old, m_in, rtol=1e-12, atol=1e-12)

    # Orthogonal directions completely unchanged
    o_orth_after, s_orth_after, q_orth_after, a_orth_after = mod(m_in, u_orth, trace=True)
    torch.testing.assert_close(s_orth_after, s_orth_before, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(q_orth_after, q_orth_before, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(a_orth_after, a_orth_before, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(o_orth_after, o_orth_before, rtol=1e-12, atol=1e-12)

    # CPU BF16 autocast: projection stays FP32; forward keeps s/q/a FP32 and out matches m.dtype
    m32 = ContextChoice(D, K, gain=1.2, mode="hard", strength="energy")
    m32_ref = ContextChoice(D, K, gain=1.2, mode="hard", strength="energy")
    with torch.no_grad():
        m32.score.weight.normal_(0.0, 0.6)
        m32.states.normal_(0.0, 1.0)
        m32_ref.load_state_dict(m32.state_dict())

    U32 = U.float()
    m32_ref.project_(U32)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        m32.project_(U32)
    torch.testing.assert_close(m32.score.weight, m32_ref.score.weight, rtol=0.0, atol=0.0)

    for m_dtype in (torch.float32, torch.bfloat16):
        m32.zero_grad(set_to_none=True)
        m_bf = m_in.to(dtype=m_dtype)
        u_bf = u_orth.float()
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out_bf, s_bf, q_bf, a_bf = m32(m_bf, u_bf, trace=True)
            loss = out_bf.float().square().mean()
        assert out_bf.dtype == m_dtype
        assert s_bf.dtype == torch.float32 and q_bf.dtype == torch.float32 and a_bf.dtype == torch.float32
        loss.backward()
        assert m32.score.weight.grad is not None and torch.isfinite(m32.score.weight.grad).all()
        assert m32.score.weight.grad.abs().max().item() > 0.0


def test_invalid_arguments():
    with pytest.raises(ValueError):
        ContextChoice(0, 4)
    with pytest.raises(ValueError):
        ContextChoice(8, 1)
    with pytest.raises(TypeError):
        ContextChoice(8, 4, gain=True)
    with pytest.raises(ValueError):
        ContextChoice(8, 4, gain=-0.1)
    with pytest.raises(ValueError):
        ContextChoice(8, 4, gain=float("nan"))
    with pytest.raises(ValueError):
        ContextChoice(8, 4, mode="bad")
    with pytest.raises(ValueError):
        ContextChoice(8, 4, strength="bad")

    mod = ContextChoice(8, 4)
    with pytest.raises(ValueError):
        mod.project_(torch.zeros(7, 2))
    with pytest.raises(ValueError):
        mod.project_(torch.zeros(8, 2, dtype=torch.float64))


if __name__ == "__main__":
    test_zero_init_degenerate_identity_and_state_dict()
    test_manual_all_modes_strengths_and_position_independence()
    test_dictionary_swap_and_permutation_invariance()
    test_hard_ste_and_detached_strength_backward()
    test_project_zeroes_old_preserves_orthogonal_and_bf16()
    test_invalid_arguments()
    print("All contexts tests passed.")