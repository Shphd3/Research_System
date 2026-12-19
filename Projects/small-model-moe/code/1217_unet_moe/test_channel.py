from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import pytest
import torch
import torch.nn.functional as F

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from channel import transform


def _slow_ref(
    content: torch.Tensor,
    condition: torch.Tensor,
    w1: torch.Tensor,
    wg: torch.Tensor,
    w2: torch.Tensor,
    gates: torch.Tensor,
    mode: str,
    k: int,
    gain: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, D = content.shape
    E, _, H = w1.shape
    h_all = torch.zeros(B, T, E, H, dtype=content.dtype, device=content.device)
    e_out = torch.zeros(B, T, E, D, dtype=content.dtype, device=content.device)
    out = torch.zeros(B, T, D, dtype=content.dtype, device=content.device)

    for bi in range(B):
        for ti in range(T):
            acc = torch.zeros(D, dtype=content.dtype, device=content.device)
            for ei in range(E):
                a = content[bi, ti] @ w1[ei]
                b = condition[bi, ti] @ wg[ei]
                if mode == "silu":
                    h = a * F.silu(b)
                elif mode == "gelu":
                    h = a * F.gelu(b)
                elif mode == "mod":
                    h = F.gelu(a) * (1.0 + gain * torch.tanh(b))
                elif mode == "bilinear":
                    h = a * b
                elif mode == "pos":
                    h = F.relu(a) * b
                else:
                    h = F.gelu(a) * (1.0 + gain * (2.0 * torch.sigmoid(b) - 1.0))

                if k > 0:
                    idx = torch.topk(h.abs(), k=k, dim=0).indices
                    mask = torch.zeros(H, dtype=torch.bool, device=h.device)
                    mask[idx] = True
                    h = torch.where(mask, h, h.new_zeros(()))

                y = h @ w2[ei]
                h_all[bi, ti, ei] = h
                e_out[bi, ti, ei] = y
                acc = acc + gates[bi, ti, ei] * y
            out[bi, ti] = acc
    return out, h_all, e_out


def test_manual_slow_reference_all_modes_k_zero_full_and_trace_parity():
    torch.manual_seed(11)
    B, T, D, E, H = 2, 5, 6, 3, 8
    content = torch.randn(B, T, D, dtype=torch.float64)
    condition = torch.randn(B, T, D, dtype=torch.float64)
    w1 = torch.randn(E, D, H, dtype=torch.float64) * 0.5
    wg = torch.randn(E, D, H, dtype=torch.float64) * 0.5
    w2 = torch.randn(E, H, D, dtype=torch.float64) * 0.5
    # Gates include zeros, negatives, and non-unit sums (must NOT be re-normalized)
    gates = torch.randn(B, T, E, dtype=torch.float64)
    gates[0, 0, 1] = 0.0
    gates[1, 2, 0] = -1.7

    for mode in ("silu", "gelu", "mod", "bilinear", "pos", "complement"):
        out_k0 = transform(content, condition, w1, wg, w2, gates, mode=mode, k=0, gain=0.65)
        out_kh = transform(content, condition, w1, wg, w2, gates, mode=mode, k=H, gain=0.65)
        torch.testing.assert_close(out_kh, out_k0, rtol=0.0, atol=0.0)

        for k in (0, 3, H):
            out_plain = transform(content, condition, w1, wg, w2, gates, mode=mode, k=k, gain=0.65, trace=False)
            out_tr, h_tr, e_tr = transform(content, condition, w1, wg, w2, gates, mode=mode, k=k, gain=0.65, trace=True)
            torch.testing.assert_close(out_tr, out_plain, rtol=0.0, atol=0.0)

            ref_out, ref_h, ref_e = _slow_ref(content, condition, w1, wg, w2, gates, mode=mode, k=k, gain=0.65)
            torch.testing.assert_close(out_tr, ref_out, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(h_tr, ref_h, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(e_tr, ref_e, rtol=1e-12, atol=1e-12)
            if 0 < k < H:
                assert ((h_tr != 0).sum(dim=-1) <= k).all()

    # Single-expert (E=1) explicit hand check with signed top-k (no rescaling)
    c1 = torch.randn(1, 2, 4, dtype=torch.float64)
    d1 = torch.randn(1, 2, 4, dtype=torch.float64)
    w1_1 = torch.randn(1, 4, 6, dtype=torch.float64)
    wg_1 = torch.randn(1, 4, 6, dtype=torch.float64)
    w2_1 = torch.randn(1, 6, 4, dtype=torch.float64)
    g1 = torch.tensor([[[-0.5], [2.0]]], dtype=torch.float64)
    o1, h1, e1 = transform(c1, d1, w1_1, wg_1, w2_1, g1, mode="bilinear", k=2, trace=True)
    ro1, rh1, re1 = _slow_ref(c1, d1, w1_1, wg_1, w2_1, g1, mode="bilinear", k=2, gain=1.0)
    torch.testing.assert_close(o1, ro1, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(h1, rh1, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(e1, re1, rtol=1e-12, atol=1e-12)


def test_gradients_vs_slow_reference_and_unselected_expert_zero_grad():
    torch.manual_seed(31)
    B, T, D, E, H = 1, 3, 4, 3, 5

    for mode, k in (
        ("silu", 0),
        ("gelu", 2),
        ("mod", 0),
        ("bilinear", 2),
        ("pos", 0),
        ("complement", 3),
    ):
        torch.manual_seed(37)
        tensors = [
            torch.randn(B, T, D, dtype=torch.float64, requires_grad=True),
            torch.randn(B, T, D, dtype=torch.float64, requires_grad=True),
            (torch.randn(E, D, H, dtype=torch.float64) * 0.4).requires_grad_(True),
            (torch.randn(E, D, H, dtype=torch.float64) * 0.4).requires_grad_(True),
            (torch.randn(E, H, D, dtype=torch.float64) * 0.4).requires_grad_(True),
            torch.randn(B, T, E, dtype=torch.float64, requires_grad=True),
        ]
        # Gradcheck over all 6 inputs
        assert torch.autograd.gradcheck(
            lambda c, cond, a1, ag, a2, g: transform(c, cond, a1, ag, a2, g, mode=mode, k=k, gain=0.8),
            tuple(tensors),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

        # Compare grads directly against slow reference
        t_ref = [t.detach().clone().requires_grad_(True) for t in tensors]
        t_fast = [t.detach().clone().requires_grad_(True) for t in tensors]
        grad_out = torch.randn(B, T, D, dtype=torch.float64)
        (_slow_ref(*t_ref, mode=mode, k=k, gain=0.8)[0] * grad_out).sum().backward()
        (transform(*t_fast, mode=mode, k=k, gain=0.8) * grad_out).sum().backward()
        for gr, gf in zip(t_ref, t_fast):
            torch.testing.assert_close(gf.grad, gr.grad, rtol=1e-12, atol=1e-12)

    # Unselected expert (gate == 0 everywhere) receives strictly zero gradient on w1, wg, w2
    torch.manual_seed(43)
    c = torch.randn(2, 4, D, dtype=torch.float64, requires_grad=True)
    cond = torch.randn(2, 4, D, dtype=torch.float64, requires_grad=True)
    w1 = torch.randn(E, D, H, dtype=torch.float64, requires_grad=True)
    wg = torch.randn(E, D, H, dtype=torch.float64, requires_grad=True)
    w2 = torch.randn(E, H, D, dtype=torch.float64, requires_grad=True)
    gates = torch.randn(2, 4, E, dtype=torch.float64)
    gates[:, :, 2] = 0.0
    gates.requires_grad_(True)

    transform(c, cond, w1, wg, w2, gates, mode="silu", k=2).square().sum().backward()
    assert torch.equal(w1.grad[2], torch.zeros_like(w1.grad[2]))
    assert torch.equal(wg.grad[2], torch.zeros_like(wg.grad[2]))
    assert torch.equal(w2.grad[2], torch.zeros_like(w2.grad[2]))
    assert w1.grad[0].abs().max().item() > 0.0
    assert wg.grad[0].abs().max().item() > 0.0
    assert w2.grad[0].abs().max().item() > 0.0


def test_causality_per_position_independence():
    torch.manual_seed(59)
    B, T, D, E, H = 2, 7, 6, 3, 8
    c = torch.randn(B, T, D, dtype=torch.float64)
    cond = torch.randn(B, T, D, dtype=torch.float64)
    w1 = torch.randn(E, D, H, dtype=torch.float64)
    wg = torch.randn(E, D, H, dtype=torch.float64)
    w2 = torch.randn(E, H, D, dtype=torch.float64)
    gates = torch.randn(B, T, E, dtype=torch.float64)

    o_full, h_full, e_full = transform(c, cond, w1, wg, w2, gates, mode="mod", k=3, gain=1.2, trace=True)
    for t1 in (1, 3, 6):
        o_pre, h_pre, e_pre = transform(
            c[:, :t1], cond[:, :t1], w1, wg, w2, gates[:, :t1], mode="mod", k=3, gain=1.2, trace=True
        )
        torch.testing.assert_close(o_pre, o_full[:, :t1], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(h_pre, h_full[:, :t1], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(e_pre, e_full[:, :t1], rtol=1e-12, atol=1e-12)

        cp, condp, gp = c.clone(), cond.clone(), gates.clone()
        cp[:, t1:] += 4.0
        condp[:, t1:] -= 3.0
        gp[:, t1:] += 2.0
        o_p = transform(cp, condp, w1, wg, w2, gp, mode="mod", k=3, gain=1.2)
        torch.testing.assert_close(o_p[:, :t1], o_full[:, :t1], rtol=0.0, atol=0.0)

    # Backward causality
    cg = c.clone().requires_grad_(True)
    condg = cond.clone().requires_grad_(True)
    gg = gates.clone().requires_grad_(True)
    transform(cg, condg, w1, wg, w2, gg, mode="mod", k=3, gain=1.2)[:, :3].square().sum().backward()
    assert torch.equal(cg.grad[:, 3:], torch.zeros_like(cg.grad[:, 3:]))
    assert torch.equal(condg.grad[:, 3:], torch.zeros_like(condg.grad[:, 3:]))
    assert torch.equal(gg.grad[:, 3:], torch.zeros_like(gg.grad[:, 3:]))


def test_independent_conditioning_and_gain_zero_modulation():
    torch.manual_seed(71)
    B, T, D, E, H = 2, 4, 6, 3, 8
    c = torch.randn(B, T, D, dtype=torch.float64)
    cond1 = torch.randn(B, T, D, dtype=torch.float64)
    cond2 = torch.randn(B, T, D, dtype=torch.float64)
    w1 = torch.randn(E, D, H, dtype=torch.float64)
    wg = torch.randn(E, D, H, dtype=torch.float64)
    w2 = torch.randn(E, H, D, dtype=torch.float64)
    gates = torch.randn(B, T, E, dtype=torch.float64)

    # For mod & complement, gain=0 or condition=0 degenerates to pure GELU(content @ w1) @ w2
    for mode in ("mod", "complement"):
        o_g0_1 = transform(c, cond1, w1, wg, w2, gates, mode=mode, gain=0.0)
        o_g0_2 = transform(c, cond2, w1, wg, w2, gates, mode=mode, gain=0.0)
        o_c0 = transform(c, torch.zeros_like(cond1), w1, wg, w2, gates, mode=mode, gain=1.5)
        torch.testing.assert_close(o_g0_1, o_g0_2, rtol=0.0, atol=0.0)
        torch.testing.assert_close(o_g0_1, o_c0, rtol=1e-12, atol=1e-12)

        # Non-zero gain with distinct conditions changes output independently of fixed content
        o_1 = transform(c, cond1, w1, wg, w2, gates, mode=mode, gain=1.0)
        o_2 = transform(c, cond2, w1, wg, w2, gates, mode=mode, gain=1.0)
        assert not torch.allclose(o_1, o_2)


def test_bf16_autocast_dtype_mixing_and_grads():
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        torch.manual_seed(89)
        B, T, D, E, H = 2, 5, 8, 4, 12
        c = torch.randn(B, T, D, device=dev, requires_grad=True)
        cond = torch.randn(B, T, D, device=dev, requires_grad=True)
        w1 = (torch.randn(E, D, H, device=dev) * 0.3).requires_grad_(True)
        wg = (torch.randn(E, D, H, device=dev) * 0.3).requires_grad_(True)
        w2 = (torch.randn(E, H, D, device=dev) * 0.3).requires_grad_(True)
        gates = torch.randn(B, T, E, device=dev, requires_grad=True)

        # k=4: verify exact mixing formula/dtype inside autocast, top-k sparsity, and finite gradients
        with torch.amp.autocast(device_type=dev, dtype=torch.bfloat16):
            out, h, e_out = transform(c, cond, w1, wg, w2, gates, mode="complement", k=4, gain=1.1, trace=True)
            expected = (e_out * gates.to(dtype=e_out.dtype).unsqueeze(-1)).sum(dim=-2)
            loss = out.float().square().mean()
        assert e_out.dtype == torch.bfloat16
        assert out.dtype == expected.dtype
        torch.testing.assert_close(out, expected, rtol=0.0, atol=0.0)
        assert ((h != 0).sum(dim=-1) <= 4).all()
        loss.backward()
        for t in (c, cond, w1, wg, w2, gates):
            assert t.grad is not None and torch.isfinite(t.grad).all()

        # k=0: verify BF16 autocast matches both exact autocast reduction and FP32 reference
        ref_k0 = transform(
            c.detach(), cond.detach(), w1.detach(), wg.detach(), w2.detach(), gates.detach(),
            mode="complement", k=0, gain=1.1,
        )
        with torch.amp.autocast(device_type=dev, dtype=torch.bfloat16):
            out_k0, _, e_out_k0 = transform(
                c.detach(), cond.detach(), w1.detach(), wg.detach(), w2.detach(), gates.detach(),
                mode="complement", k=0, gain=1.1, trace=True,
            )
            expected_k0 = (e_out_k0 * gates.detach().to(dtype=e_out_k0.dtype).unsqueeze(-1)).sum(dim=-2)
        assert out_k0.dtype == expected_k0.dtype
        torch.testing.assert_close(out_k0, expected_k0, rtol=0.0, atol=0.0)
        torch.testing.assert_close(out_k0.float(), ref_k0, rtol=5e-2, atol=5e-2)


def test_invalid_arguments():
    B, T, D, E, H = 2, 4, 6, 3, 8
    c = torch.randn(B, T, D)
    cond = torch.randn(B, T, D)
    w1 = torch.randn(E, D, H)
    wg = torch.randn(E, D, H)
    w2 = torch.randn(E, H, D)
    g = torch.randn(B, T, E)

    with pytest.raises(ValueError):
        transform(c[:, :, :5], cond, w1, wg, w2, g)
    with pytest.raises(ValueError):
        transform(c, cond[:, :3], w1, wg, w2, g)
    with pytest.raises(ValueError):
        transform(c, cond, w1[:, :5], wg, w2, g)
    with pytest.raises(ValueError):
        transform(c, cond, w1, wg[:, :, :7], w2, g)
    with pytest.raises(ValueError):
        transform(c, cond, w1, wg, w2[:, :7], g)
    with pytest.raises(ValueError):
        transform(c, cond, w1, wg, w2, g[:, :, :2])
    with pytest.raises(ValueError):
        transform(c, cond, w1, wg, w2, g, mode="bad")
    with pytest.raises(ValueError):
        transform(c, cond, w1, wg, w2, g, k=-1)
    with pytest.raises(ValueError):
        transform(c, cond, w1, wg, w2, g, k=H + 1)
    with pytest.raises(ValueError):
        transform(c, cond, w1, wg, w2, g, k=True)
    with pytest.raises(TypeError):
        transform(c, cond, w1, wg, w2, g, gain=True)
    with pytest.raises(ValueError):
        transform(c, cond, w1, wg, w2, g, gain=-0.1)
    with pytest.raises(ValueError):
        transform(c, cond, w1, wg, w2, g, gain=float("nan"))
    with pytest.raises(TypeError):
        transform(c, cond, w1, wg, w2, g, trace=1)


if __name__ == "__main__":
    test_manual_slow_reference_all_modes_k_zero_full_and_trace_parity()
    test_gradients_vs_slow_reference_and_unselected_expert_zero_grad()
    test_causality_per_position_independence()
    test_independent_conditioning_and_gain_zero_modulation()
    test_bf16_autocast_dtype_mixing_and_grads()
    test_invalid_arguments()
    print("All channel tests passed.")
