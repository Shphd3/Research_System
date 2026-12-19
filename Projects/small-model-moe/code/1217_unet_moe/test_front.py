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

from front import Front


def test_identity_and_param_counts():
    torch.manual_seed(7)
    D, W = 12, 8
    m_id = Front(D, kind="identity", window=W)
    assert list(m_id.parameters()) == []
    assert list(m_id.buffers()) == []
    assert m_id.state_dict() == {}

    x = torch.randn(2, 5, D, dtype=torch.float64)
    dummy_mask = torch.ones(5, 5, dtype=torch.bool)
    out = m_id(x, attn_mask=dummy_mask)
    assert out is x or torch.equal(out, x)
    assert out.dtype == x.dtype

    for kind in ("local", "signed", "center"):
        m = Front(D, kind=kind, window=W)
        assert [n for n, _ in m.named_parameters()] == ["kernel"]
        assert list(m.buffers()) == []
        assert m.kernel.shape == (D, W)
        assert sum(p.numel() for p in m.parameters()) == D * W

    # Init std check ~0.03
    torch.manual_seed(11)
    m_big = Front(64, kind="local", window=32)
    std = float(m_big.kernel.std().item())
    assert 0.02 < std < 0.04


def test_manual_loop_all_kinds_short_and_long_sequences():
    torch.manual_seed(19)
    B, D = 2, 8

    for kind in ("local", "signed", "center"):
        for T, W in ((3, 6), (6, 6), (10, 6), (4, 1)):
            torch.manual_seed(29)
            m = Front(D, kind=kind, window=W).double()
            with torch.no_grad():
                m.kernel.normal_(0.0, 0.5)
            x = torch.randn(B, T, D, dtype=torch.float64)
            mask = torch.zeros(T, T, dtype=torch.bool)

            out = m(x)
            out_masked = m(x, attn_mask=mask)
            torch.testing.assert_close(out_masked, out, rtol=0.0, atol=0.0)
            assert out.shape == (B, T, D) and out.dtype == torch.float64

            # Independent kernel transform + explicit lag loop reference
            k = m.kernel
            if kind == "local":
                b = F.softmax(k, dim=-1) * math.sqrt(W)
            elif kind == "signed":
                b = k / torch.sqrt(k.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
            else:
                b_loc = F.softmax(k, dim=-1) * math.sqrt(W)
                b = b_loc - b_loc.mean(dim=-1, keepdim=True)

            conv_ref = torch.zeros_like(x)
            for t in range(T):
                acc = torch.zeros(B, D, dtype=torch.float64)
                for i in range(W):
                    if t - i >= 0:
                        acc = acc + b[:, i].unsqueeze(0) * x[:, t - i, :]
                conv_ref[:, t, :] = acc
            out_ref = (x + conv_ref) / math.sqrt(2.0)

            torch.testing.assert_close(out, out_ref, rtol=1e-12, atol=1e-12)

    # center kernel has zero channel sum -> constant signal produces zero conv for t >= W - 1
    m_c = Front(D, kind="center", window=5).double()
    x_const = torch.randn(1, 1, D, dtype=torch.float64).expand(1, 8, D).clone()
    out_c = m_c(x_const)
    torch.testing.assert_close(
        out_c[:, 4:, :], x_const[:, 4:, :] / math.sqrt(2.0), rtol=1e-12, atol=1e-12
    )


def test_prefix_invariance_and_causality():
    torch.manual_seed(41)
    B, T_full, D, W = 2, 11, 8, 5
    x = torch.randn(B, T_full, D, dtype=torch.float64)

    for kind in ("local", "signed", "center"):
        torch.manual_seed(43)
        m = Front(D, kind=kind, window=W).double()
        with torch.no_grad():
            m.kernel.normal_(0.0, 0.4)
        out_full = m(x)

        for t1 in (1, 2, 4, 5, 6, 9):
            out_pre = m(x[:, :t1])
            torch.testing.assert_close(out_pre, out_full[:, :t1], rtol=1e-12, atol=1e-12)

            x_p = x.clone()
            x_p[:, t1:] = x_p[:, t1:] + 6.0
            out_p = m(x_p)
            torch.testing.assert_close(out_p[:, :t1], out_full[:, :t1], rtol=1e-12, atol=1e-12)

        # Backward causality: loss on prefix [:4] gives zero gradient on x[:, 4:]
        x_g = x.clone().requires_grad_(True)
        m(x_g)[:, :4].square().sum().backward()
        assert torch.equal(x_g.grad[:, 4:], torch.zeros_like(x_g.grad[:, 4:]))


def test_double_gradcheck_and_bf16_autocast():
    torch.manual_seed(61)
    B, T, D, W = 1, 5, 6, 4

    for kind in ("local", "signed", "center"):
        torch.manual_seed(67)
        m64 = Front(D, kind=kind, window=W).double()
        with torch.no_grad():
            m64.kernel.normal_(0.0, 0.3)
        x64 = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(m64, (x64,), eps=1e-6, atol=1e-5, rtol=1e-4)

        # Directional finite-difference check on kernel parameter
        m64.zero_grad(set_to_none=True)
        m64(x64.detach()).square().sum().backward()
        v = torch.randn_like(m64.kernel)
        analytic = (m64.kernel.grad * v).sum()
        eps = 1e-6
        with torch.no_grad():
            m64.kernel.add_(v, alpha=eps)
            loss_p = m64(x64.detach()).square().sum()
            m64.kernel.add_(v, alpha=-2.0 * eps)
            loss_m = m64(x64.detach()).square().sum()
            m64.kernel.add_(v, alpha=eps)
        numeric = (loss_p - loss_m) / (2.0 * eps)
        torch.testing.assert_close(analytic, numeric, rtol=1e-5, atol=1e-5)

    # CPU BF16 autocast with both float32 and bfloat16 x, plus pure bfloat16 without autocast
    x32 = torch.randn(2, 7, 8)
    for kind in ("identity", "local", "signed", "center"):
        for x_dtype in (torch.float32, torch.bfloat16):
            m = Front(8, kind=kind, window=5)
            x_in = x32.to(dtype=x_dtype).clone().requires_grad_(True)
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                out = m(x_in)
                loss = out.float().square().mean()
            assert out.dtype == x_dtype
            loss.backward()
            assert x_in.grad is not None and torch.isfinite(x_in.grad).all()
            if kind != "identity":
                assert m.kernel.grad is not None and torch.isfinite(m.kernel.grad).all()
                assert m.kernel.grad.abs().max().item() > 0.0

        m_pure = Front(8, kind=kind, window=5).to(dtype=torch.bfloat16)
        out_pure = m_pure(x32.to(dtype=torch.bfloat16))
        assert out_pure.dtype == torch.bfloat16


def test_invalid_arguments():
    for bad_kw in (
        {"dim": 0},
        {"dim": True},
        {"window": 0},
        {"window": False},
        {"kind": "bad"},
        {"kind": None},
    ):
        kw = {"dim": 8, "kind": "local", "window": 4, **bad_kw}
        with pytest.raises(ValueError):
            Front(**kw)


if __name__ == "__main__":
    test_identity_and_param_counts()
    test_manual_loop_all_kinds_short_and_long_sequences()
    test_prefix_invariance_and_causality()
    test_double_gradcheck_and_bf16_autocast()
    test_invalid_arguments()
    print("All front tests passed.")
