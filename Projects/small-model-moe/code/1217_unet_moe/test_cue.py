from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from cue import Cue


def _ref_rms(t: torch.Tensor) -> torch.Tensor:
    return t * torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + 1e-6)


def test_manual_loop_all_sources_mix_and_param_count():
    torch.manual_seed(13)
    B, D, span, width = 2, 10, 12, 6
    f, c, x, w = [torch.randn(B, span, D, dtype=torch.float64) for _ in range(4)]

    configs = [
        ("coarse", "fine", "word", 0.0, "only", 7),
        ("fine", "state", "coarse", 0.25, "state", 12),
        ("state", "word", "fine", 0.1, "coarse", 5),
        ("word", "coarse", "state", 0.4, "only", 1),
    ]

    for ask, key, value, decay, mix, T in configs:
        torch.manual_seed(29)
        m = Cue(D, span, width=width, ask=ask, key=key, value=value, decay=decay, mix=mix).double()

        # Exact parameter count and no persistent buffers
        assert sum(p.numel() for p in m.parameters()) == 2 * D * width + span
        assert set(m.state_dict().keys()) == {"q_proj.weight", "k_proj.weight", "relative"}

        ft, ct, xt, wt = f[:, :T], c[:, :T], x[:, :T], w[:, :T]
        out_plain = m(ft, ct, xt, wt, trace=False)
        out_tr, attn = m(ft, ct, xt, wt, trace=True)
        torch.testing.assert_close(out_tr, out_plain, rtol=0.0, atol=0.0)
        assert out_tr.shape == (B, T, D) and out_tr.dtype == torch.float64
        assert attn.shape == (B, T, T) and attn.dtype == torch.float64

        # Explicit per-batch, per-position loop reference
        src_map = {"fine": ft, "coarse": ct, "state": xt, "word": wt}
        q_ref = _ref_rms(src_map[ask]) @ m.q_proj.weight.t()
        k_ref = _ref_rms(src_map[key]) @ m.k_proj.weight.t()
        v_ref = _ref_rms(src_map[value])

        attn_ref = torch.zeros(B, T, T, dtype=torch.float64)
        z_ref = torch.zeros(B, T, D, dtype=torch.float64)
        scale = 1.0 / math.sqrt(width)
        for b in range(B):
            for t in range(T):
                logits_t = torch.empty(t + 1, dtype=torch.float64)
                for i in range(t + 1):
                    logits_t[i] = torch.dot(q_ref[b, t], k_ref[b, i]) * scale + m.relative[t - i]
                p_t = F.softmax(logits_t, dim=0)
                attn_ref[b, t, : t + 1] = p_t
                z_ref[b, t] = (p_t.unsqueeze(-1) * v_ref[b, : t + 1]).sum(dim=0)

        out_ref = _ref_rms(z_ref)
        if mix != "only":
            out_ref = (out_ref + _ref_rms(src_map[mix])) / math.sqrt(2.0)

        torch.testing.assert_close(attn, attn_ref, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out_tr, out_ref, rtol=1e-12, atol=1e-12)


def test_causality_no_future_leakage_forward_and_backward():
    torch.manual_seed(47)
    B, T_full, D, span = 2, 11, 8, 14
    f, c, x, w = [torch.randn(B, T_full, D, dtype=torch.float64) for _ in range(4)]
    m = Cue(D, span, width=6, ask="coarse", key="fine", value="word", decay=0.2, mix="state").double()

    out_full, attn_full = m(f, c, x, w, trace=True)
    # Upper triangle strictly zero; rows sum to 1
    upper = torch.triu(torch.ones(T_full, T_full, dtype=torch.bool), diagonal=1)
    assert torch.equal(attn_full[:, upper], torch.zeros_like(attn_full[:, upper]))
    torch.testing.assert_close(attn_full.sum(dim=-1), torch.ones(B, T_full, dtype=torch.float64), rtol=1e-12, atol=1e-12)

    for t1 in (1, 2, 4, 7, 10):
        out_pre, attn_pre = m(f[:, :t1], c[:, :t1], x[:, :t1], w[:, :t1], trace=True)
        torch.testing.assert_close(out_pre, out_full[:, :t1], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(attn_pre, attn_full[:, :t1, :t1], rtol=1e-12, atol=1e-12)

        fp, cp, xp, wp = [t.clone() for t in (f, c, x, w)]
        for t in (fp, cp, xp, wp):
            t[:, t1:] = t[:, t1:] + 7.0
        out_p, attn_p = m(fp, cp, xp, wp, trace=True)
        torch.testing.assert_close(out_p[:, :t1], out_full[:, :t1], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(attn_p[:, :t1, :t1], attn_full[:, :t1, :t1], rtol=1e-12, atol=1e-12)

    # Backward causality: loss on [:4] has zero gradient on future inputs [4:] and unused relative[4:]
    fg, cg, xg, wg = [t.clone().requires_grad_(True) for t in (f, c, x, w)]
    m.zero_grad(set_to_none=True)
    m(fg, cg, xg, wg)[:, :4].square().sum().backward()
    for tg in (fg, cg, xg, wg):
        assert torch.equal(tg.grad[:, 4:], torch.zeros_like(tg.grad[:, 4:]))
    assert torch.equal(m.relative.grad[4:], torch.zeros_like(m.relative.grad[4:]))


def test_decay_init_learnable_and_same_word_different_positions():
    torch.manual_seed(71)
    B, T, D, span = 1, 8, 12, 10

    m0 = Cue(D, span, width=6, ask="coarse", key="word", value="word", decay=0.0, mix="only").double()
    m_dec = Cue(D, span, width=6, ask="coarse", key="word", value="word", decay=0.5, mix="only").double()
    torch.testing.assert_close(m0.relative, torch.zeros(span, dtype=torch.float64), rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        m_dec.relative, -0.5 * torch.arange(span, dtype=torch.float64), rtol=1e-12, atol=1e-12
    )
    assert m_dec.relative.requires_grad is True

    # Copy q/k weights so m0 and m_dec differ only by relative decay
    with torch.no_grad():
        m_dec.q_proj.weight.copy_(m0.q_proj.weight)
        m_dec.k_proj.weight.copy_(m0.k_proj.weight)

    f, c, x, w = [torch.randn(B, T, D, dtype=torch.float64) for _ in range(4)]
    # Place the exact same word embedding at positions 1 and 5
    w[:, 5] = w[:, 1]

    _, attn0 = m0(f, c, x, w, trace=True)
    _, attn_dec = m_dec(f, c, x, w, trace=True)

    # With decay=0 and key='word', same word at positions 1 and 5 gets identical attention at t=7
    torch.testing.assert_close(attn0[:, 7, 1], attn0[:, 7, 5], rtol=1e-12, atol=1e-12)
    # With decay=0.5 and key='word', ratio equals exp(0.5 * (5 - 1)) = exp(2.0)
    torch.testing.assert_close(
        attn_dec[:, 7, 5] / attn_dec[:, 7, 1],
        torch.tensor([math.exp(2.0)], dtype=torch.float64),
        rtol=1e-12,
        atol=1e-12,
    )

    # With contextualized key='fine' and decay=0, distinct fine states differentiate the same word
    m_fine = Cue(D, span, width=6, ask="coarse", key="fine", value="word", decay=0.0, mix="only").double()
    _, attn_fine = m_fine(f, c, x, w, trace=True)
    assert not torch.allclose(attn_fine[:, 7, 1], attn_fine[:, 7, 5])

    # Confirm relative is learnable (non-zero grad for lags 0..T-1, zero for unused lags T..span-1)
    m_dec.zero_grad(set_to_none=True)
    m_dec(f, c, x, w).square().sum().backward()
    assert m_dec.relative.grad is not None
    assert m_dec.relative.grad[:T].abs().max().item() > 0.0
    assert torch.equal(m_dec.relative.grad[T:], torch.zeros(span - T, dtype=torch.float64))


def test_double_gradcheck_and_bf16_autocast():
    torch.manual_seed(97)
    B, T, D, span, width = 1, 4, 6, 6, 4
    m64 = Cue(D, span, width=width, ask="coarse", key="fine", value="word", decay=0.2, mix="state").double()
    f, c, x, w = [torch.randn(B, T, D, dtype=torch.float64, requires_grad=True) for _ in range(4)]
    assert torch.autograd.gradcheck(m64, (f, c, x, w), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Directional finite-difference check on q_proj, k_proj, and relative
    m64.zero_grad(set_to_none=True)
    m64(f.detach(), c.detach(), x.detach(), w.detach()).square().sum().backward()
    dirs = [torch.randn_like(p) for p in m64.parameters()]
    analytic = sum((p.grad * d).sum() for p, d in zip(m64.parameters(), dirs))
    eps = 1e-6
    with torch.no_grad():
        for p, d in zip(m64.parameters(), dirs):
            p.add_(d, alpha=eps)
        loss_p = m64(f.detach(), c.detach(), x.detach(), w.detach()).square().sum()
        for p, d in zip(m64.parameters(), dirs):
            p.add_(d, alpha=-2.0 * eps)
        loss_m = m64(f.detach(), c.detach(), x.detach(), w.detach()).square().sum()
        for p, d in zip(m64.parameters(), dirs):
            p.add_(d, alpha=eps)
    numeric = (loss_p - loss_m) / (2.0 * eps)
    torch.testing.assert_close(analytic, numeric, rtol=1e-5, atol=1e-5)

    # CPU BF16 autocast with both float32 and bfloat16 x
    for x_dtype in (torch.float32, torch.bfloat16):
        m_bf = Cue(D, span, width=width, ask="coarse", key="fine", value="word", decay=0.3, mix="state")
        f32, c32, x32, w32 = [torch.randn(2, T, D) for _ in range(4)]
        x_in = x32.to(dtype=x_dtype)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out_bf, attn_bf = m_bf(f32, c32, x_in, w32, trace=True)
            loss = out_bf.float().square().mean()
        assert out_bf.dtype == x_dtype
        assert attn_bf.dtype == torch.float32
        loss.backward()
        for p in m_bf.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
        assert m_bf.q_proj.weight.grad.abs().max().item() > 0.0
        assert m_bf.k_proj.weight.grad.abs().max().item() > 0.0
        assert m_bf.relative.grad[:T].abs().max().item() > 0.0


def test_invalid_arguments():
    with pytest.raises(ValueError):
        Cue(0, 8)
    with pytest.raises(ValueError):
        Cue(8, 0)
    with pytest.raises(ValueError):
        Cue(8, 8, width=0)
    with pytest.raises(ValueError):
        Cue(8, 8, ask="bad")
    with pytest.raises(ValueError):
        Cue(8, 8, key="bad")
    with pytest.raises(ValueError):
        Cue(8, 8, value="bad")
    with pytest.raises(ValueError):
        Cue(8, 8, mix="fine")
    with pytest.raises(TypeError):
        Cue(8, 8, decay=True)
    with pytest.raises(ValueError):
        Cue(8, 8, decay=-0.1)
    with pytest.raises(ValueError):
        Cue(8, 8, decay=float("nan"))

    m = Cue(8, 6, width=4)
    f, c, x, w = [torch.randn(1, 7, 8) for _ in range(4)]
    with pytest.raises(ValueError):
        m(f, c, x, w)  # T=7 > span=6


if __name__ == "__main__":
    test_manual_loop_all_sources_mix_and_param_count()
    test_causality_no_future_leakage_forward_and_backward()
    test_decay_init_learnable_and_same_word_different_positions()
    test_double_gradcheck_and_bf16_autocast()
    test_invalid_arguments()
    print("All cue tests passed.")
