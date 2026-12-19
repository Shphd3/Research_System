from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from fine_read import FineRead


def _ref_rms(t: torch.Tensor) -> torch.Tensor:
    return t * torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + 1e-6)


def test_zero_init_param_count_and_no_input_mutation():
    torch.manual_seed(7)
    B, T, D, W = 2, 6, 12, 16
    m = FineRead(D, W, source="fine", style="cross", gain=1.5)
    assert sum(p.numel() for p in m.parameters()) == 3 * D * W
    assert list(m.buffers()) == []
    assert torch.equal(m.back.weight, torch.zeros(D, W))

    tensors = [torch.randn(B, T, D) for _ in range(5)]
    snaps = [t.clone() for t in tensors]
    r, f, c, x, tok = tensors

    delta = m(r, f, c, x, tok)
    assert delta.shape == (B, T, D) and delta.dtype == r.dtype
    assert torch.equal(delta, torch.zeros_like(r))
    for t, s in zip(tensors, snaps):
        assert torch.equal(t, s)


def test_manual_all_sources_and_styles_and_autocast():
    torch.manual_seed(19)
    B, T, D, W, win = 2, 7, 10, 14, 4
    r, f, c, x, tok = [torch.randn(B, T, D, dtype=torch.float64) for _ in range(5)]

    # Explicit loop reference for causal local moving average
    local_avg = torch.empty_like(tok)
    for t in range(T):
        s0 = max(0, t + 1 - win)
        local_avg[:, t, :] = tok[:, s0 : t + 1, :].mean(dim=1)
    expected_u = {
        "fine": _ref_rms(f),
        "coarse": _ref_rms(c),
        "state": _ref_rms(x),
        "read": _ref_rms(r),
        "local": _ref_rms(local_avg),
    }

    for source in ("fine", "coarse", "state", "read", "local"):
        for style in ("cross", "same", "add"):
            torch.manual_seed(31)
            gain = 0.75
            m = FineRead(D, W, source=source, style=style, gain=gain, window=win).double()
            with torch.no_grad():
                m.back.weight.normal_(0.0, 0.2)

            u_got = m.gate_input(f, c, x, r, tok)
            u_ref = expected_u[source]
            torch.testing.assert_close(u_got, u_ref, rtol=1e-12, atol=1e-12)

            v_ref = u_ref if style == "same" else _ref_rms(r)
            vh = F.gelu(v_ref @ m.value.weight.t())
            gh = u_ref @ m.gate.weight.t()
            h_ref = (vh + gh) if style == "add" else (vh * gh)
            delta_ref = (h_ref @ m.back.weight.t()) * gain

            delta_got = m(r, f, c, x, tok)
            assert delta_got.dtype == torch.float64
            torch.testing.assert_close(delta_got, delta_ref, rtol=1e-12, atol=1e-12)

    # CPU BF16 autocast preserves r.dtype for both float32 and bfloat16 r, finite grads
    for r_dtype in (torch.float32, torch.bfloat16):
        m_bf = FineRead(D, W, source="local", style="cross", gain=1.0, window=win)
        with torch.no_grad():
            m_bf.back.weight.normal_(0.0, 0.1)
        r32, f32, c32, x32, tok32 = [t.float() for t in (r, f, c, x, tok)]
        r_in = r32.to(dtype=r_dtype)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out_bf = m_bf(r_in, f32, c32, x32, tok32)
            loss = out_bf.float().square().mean()
        assert out_bf.dtype == r_dtype
        loss.backward()
        for p in m_bf.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()


def test_local_causality_short_and_long_prefixes():
    torch.manual_seed(43)
    B, T_full, D, W = 2, 9, 8, 12
    r, f, c, x, tok = [torch.randn(B, T_full, D, dtype=torch.float64) for _ in range(5)]

    for win in (1, 4):
        m = FineRead(D, W, source="local", style="cross", gain=0.9, window=win).double()
        with torch.no_grad():
            m.back.weight.normal_(0.0, 0.2)

        u_full = m.gate_input(f, c, x, r, tok)
        d_full = m(r, f, c, x, tok)

        # Short prefixes (t1 < win), exact boundary (t1 == win), and long prefixes (t1 > win)
        for t1 in (1, 2, 3, 4, 5, 8):
            u_pre = m.gate_input(f[:, :t1], c[:, :t1], x[:, :t1], r[:, :t1], tok[:, :t1])
            d_pre = m(r[:, :t1], f[:, :t1], c[:, :t1], x[:, :t1], tok[:, :t1])
            torch.testing.assert_close(u_pre, u_full[:, :t1], rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(d_pre, d_full[:, :t1], rtol=1e-12, atol=1e-12)

            tok_pert = tok.clone()
            tok_pert[:, t1:] = tok_pert[:, t1:] + 5.0
            u_p = m.gate_input(f, c, x, r, tok_pert)
            d_p = m(r, f, c, x, tok_pert)
            torch.testing.assert_close(u_p[:, :t1], u_full[:, :t1], rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(d_p[:, :t1], d_full[:, :t1], rtol=1e-12, atol=1e-12)

        # Backward causality: loss on prefix [:3] has zero gradient on tok[:, 3:]
        tok_g = tok.clone().requires_grad_(True)
        m(r, f, c, x, tok_g)[:, :3].square().sum().backward()
        assert torch.equal(tok_g.grad[:, 3:], torch.zeros_like(tok_g.grad[:, 3:]))


def test_stop_gradient_isolation():
    torch.manual_seed(61)
    B, T, D, W = 2, 5, 8, 12

    for stop in (False, True):
        torch.manual_seed(67)
        m = FineRead(D, W, source="fine", style="cross", gain=1.0, stop=stop).double()
        with torch.no_grad():
            m.back.weight.normal_(0.0, 0.2)

        r, f, c, x, tok = [
            torch.randn(B, T, D, dtype=torch.float64, requires_grad=True) for _ in range(5)
        ]
        # Attach as residual to r: main path always gives grad to r, FineRead should NOT when stop=True
        delta = m(r, f, c, x, tok)
        main_out = r * 2.0 + delta
        target = torch.randn_like(main_out)
        ((main_out - target).square().sum()).backward()

        # Module parameters always learn
        for p in m.parameters():
            assert p.grad is not None and p.grad.abs().max().item() > 0.0

        if stop:
            # r.grad equals pure main-path gradient 4*(main_out - target); f.grad is None
            expected_r_grad = 4.0 * (main_out.detach() - target)
            torch.testing.assert_close(r.grad, expected_r_grad, rtol=1e-12, atol=1e-12)
            assert f.grad is None and c.grad is None and x.grad is None and tok.grad is None
        else:
            assert f.grad is not None and f.grad.abs().max().item() > 0.0
            expected_main_only = 4.0 * (main_out.detach() - target)
            assert not torch.allclose(r.grad, expected_main_only)


def test_project_gate_zeroes_old_and_preserves_orthogonal():
    torch.manual_seed(83)
    B, T, D, W, k = 2, 5, 8, 12, 3
    m = FineRead(D, W, source="fine", style="cross", gain=1.0).double()
    with torch.no_grad():
        m.back.weight.normal_(0.0, 0.2)

    q_full, _ = torch.linalg.qr(torch.randn(D, D, dtype=torch.float64))
    basis = q_full[:, :k].contiguous()
    orth_basis = q_full[:, k:].contiguous()
    basis_snap = basis.clone()

    # Construct vectors purely in span(basis) and purely in orthogonal complement
    u_old = torch.randn(B, T, k, dtype=torch.float64) @ basis.T
    u_orth = torch.randn(B, T, D - k, dtype=torch.float64) @ orth_basis.T
    r = torch.randn(B, T, D, dtype=torch.float64)
    zeros = torch.zeros_like(r)

    gate_orth_before = m.gate(u_orth).clone()
    delta_orth_before = m(r, u_orth, zeros, zeros, zeros).clone()
    assert m.gate(u_old).abs().max().item() > 1e-2

    # k=0 is an exact no-op
    w_snap = m.gate.weight.detach().clone()
    m.project_gate_(torch.empty((D, 0), dtype=torch.float64))
    assert torch.equal(m.gate.weight, w_snap)

    # In-place projection preserves data_ptr & requires_grad, does not mutate or store basis
    ptr_before = m.gate.weight.data_ptr()
    m.project_gate_(basis)
    assert m.gate.weight.data_ptr() == ptr_before
    assert m.gate.weight.requires_grad is True
    assert torch.equal(basis, basis_snap)
    assert list(m.buffers()) == []

    # Old directions map to 0 in gate and 0 delta; orthogonal directions are completely preserved
    torch.testing.assert_close(m.gate(u_old), torch.zeros(B, T, W, dtype=torch.float64), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(m(r, u_old, zeros, zeros, zeros), torch.zeros_like(r), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(m.gate(u_orth), gate_orth_before, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(m(r, u_orth, zeros, zeros, zeros), delta_orth_before, rtol=1e-12, atol=1e-12)

    # Repeated projection is idempotent
    w_after = m.gate.weight.detach().clone()
    m.project_gate_(basis)
    torch.testing.assert_close(m.gate.weight, w_after, rtol=1e-12, atol=1e-12)

    # Projection inside CPU BF16 autocast stays strictly FP32
    m32 = FineRead(D, W, source="fine", style="cross")
    m32_ref = FineRead(D, W, source="fine", style="cross")
    m32_ref.load_state_dict(m32.state_dict())
    b32 = basis.float()
    m32_ref.project_gate_(b32)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        m32.project_gate_(b32)
    torch.testing.assert_close(m32.gate.weight, m32_ref.gate.weight, rtol=0.0, atol=0.0)

    # Invalid arguments
    with pytest.raises(ValueError):
        FineRead(0, W)
    with pytest.raises(ValueError):
        FineRead(D, 0)
    with pytest.raises(ValueError):
        FineRead(D, W, source="bad")
    with pytest.raises(ValueError):
        FineRead(D, W, style="bad")
    with pytest.raises(ValueError):
        FineRead(D, W, gain=float("nan"))
    with pytest.raises(ValueError):
        FineRead(D, W, window=0)
    with pytest.raises(TypeError):
        FineRead(D, W, stop=1)
    with pytest.raises(ValueError):
        m.project_gate_(torch.zeros(D + 1, k, dtype=torch.float64))
    with pytest.raises(ValueError):
        m.project_gate_(basis.float())


if __name__ == "__main__":
    test_zero_init_param_count_and_no_input_mutation()
    test_manual_all_sources_and_styles_and_autocast()
    test_local_causality_short_and_long_prefixes()
    test_stop_gradient_isolation()
    test_project_gate_zeroes_old_and_preserves_orthogonal()
    print("All fine_read tests passed.")
