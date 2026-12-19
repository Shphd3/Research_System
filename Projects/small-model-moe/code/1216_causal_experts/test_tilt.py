from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_MODULE_DIR = str(Path(__file__).resolve().parent)
if _MODULE_DIR not in sys.path:
    sys.path.insert(0, _MODULE_DIR)

from tilt import Tilt


def _make_inputs(
    bsz: int = 2,
    seq_len: int = 6,
    vocab: int = 17,
    dim: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(1234)
    x = torch.randint(0, vocab, (bsz, seq_len), generator=g, dtype=torch.long)
    h = torch.randn((bsz, seq_len, dim), generator=g, dtype=torch.float32)
    raw_logits = torch.randn((bsz, seq_len, vocab), generator=g, dtype=torch.float32) * 1.5
    base = F.log_softmax(raw_logits, dim=-1)
    return x, h, base


def _float64_reference(
    model: Tilt,
    x: torch.Tensor,
    h: torch.Tensor,
    base: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Explicit float64 full [B, T, E+1, V] expansion reference."""
    bsz, seq_len, vocab = base.shape
    num_routes = model.experts + 1

    base64 = base.double()
    p0 = torch.exp(base64)  # [B, T, V]
    exp_lr = torch.clamp(model.shift.detach().double() * model.scale, -7.0, 7.0)  # [E, V]
    lr = torch.cat([torch.zeros((1, vocab), dtype=torch.float64), exp_lr], dim=0)  # [E+1, V]
    r_all = torch.exp(lr)  # [E+1, V]

    # Full [B, T, E+1, V] tilted distributions.
    unnorm = p0.unsqueeze(2) * r_all[None, None, :, :]  # [B, T, E+1, V]
    z = unnorm.sum(dim=-1)  # [B, T, E+1]
    z[:, :, 0] = 1.0
    p_all = unnorm / z.unsqueeze(-1)  # [B, T, E+1, V]
    log_z = torch.log(z)
    log_z[:, :, 0] = 0.0

    # Scalar causal evidence loop.
    d = torch.zeros((bsz, seq_len, num_routes), dtype=torch.float64)
    for b in range(bsz):
        for i in range(1, seq_len):
            tok = int(x[b, i].item())
            for e in range(1, num_routes):
                d[b, i, e] = lr[e, tok] - log_z[b, i - 1, e]

    ev = torch.zeros((bsz, seq_len, num_routes), dtype=torch.float64)
    for t in range(seq_len):
        for i in range(1, t + 1):
            ev[:, t, :] += (model.decay ** (t - i)) * d[:, i, :]

    gate_logits = F.linear(
        h.detach().double(),
        model.router.weight.detach().double(),
        model.router.bias.detach().double(),
    )
    if model.history:
        assert model.strength is not None
        gate_logits = gate_logits + model.strength.detach().double() * torch.clamp(ev, -12.0, 12.0)
    gate = torch.softmax(gate_logits, dim=-1)  # [B, T, E+1]

    p_mix = (gate.unsqueeze(-1) * p_all).sum(dim=2)  # [B, T, V]
    logp = torch.log(p_mix)
    return logp, gate, ev, lr, log_z


@pytest.mark.parametrize("history", [True, False])
def test_explicit_float64_reference_and_normalization(history: bool) -> None:
    x, h, base = _make_inputs(bsz=2, seq_len=6, vocab=17, dim=8)
    model = Tilt(vocab=17, dim=8, experts=3, history=history, scale=12.0, decay=0.94)

    # Check parameter creation and initialization invariants.
    if history:
        assert model.strength is not None
        assert torch.equal(model.strength, torch.full((4,), 0.5))
        assert "strength" in dict(model.named_parameters())
    else:
        assert model.strength is None
        assert "strength" not in dict(model.named_parameters())
    assert torch.equal(model.router.bias, torch.zeros(4))

    # Give shift/router larger varied values to exercise clamping and feedback strongly.
    g = torch.Generator().manual_seed(99)
    with torch.no_grad():
        model.shift.copy_(torch.randn((3, 17), generator=g) * 0.5)
        model.router.weight.copy_(torch.randn((4, 8), generator=g) * 0.3)
        model.router.bias.copy_(torch.tensor([0.2, -0.1, 0.3, -0.2]))

    logp, gate, evidence, log_ratio, log_z = model(x, h, base)
    ref_logp, ref_gate, ref_ev, ref_lr, ref_lz = _float64_reference(model, x, h, base)

    assert logp.shape == (2, 6, 17) and logp.dtype == torch.float32
    assert gate.shape == (2, 6, 4) and gate.dtype == torch.float32
    assert evidence.shape == (2, 6, 4) and evidence.dtype == torch.float32
    assert log_ratio.shape == (4, 17) and log_ratio.dtype == torch.float32
    assert log_z.shape == (2, 6, 4) and log_z.dtype == torch.float32

    assert torch.equal(log_ratio[0], torch.zeros(17))
    assert torch.equal(log_z[:, :, 0], torch.zeros((2, 6)))
    assert torch.equal(evidence[:, :, 0], torch.zeros((2, 6)))
    assert torch.equal(evidence[:, 0, :], torch.zeros((2, 4)))

    assert torch.allclose(logp, ref_logp.float(), atol=1e-5)
    assert torch.allclose(gate, ref_gate.float(), atol=1e-5)
    assert torch.allclose(evidence, ref_ev.float(), atol=1e-5)
    assert torch.allclose(log_ratio, ref_lr.float(), atol=1e-6)
    assert torch.allclose(log_z, ref_lz.float(), atol=1e-5)

    # Exact probability normalization.
    assert torch.allclose(torch.exp(logp).sum(dim=-1), torch.ones((2, 6)), atol=1e-5)
    assert torch.allclose(gate.sum(dim=-1), torch.ones((2, 6)), atol=1e-6)
    # Even when history=False, diagnostic evidence is non-trivial and matches true evidence.
    assert evidence[:, 1:, 1:].abs().sum() > 0


def test_prefix_step_by_step_equals_full_sequence() -> None:
    x, h, base = _make_inputs(bsz=2, seq_len=7, vocab=19, dim=8)
    model = Tilt(vocab=19, dim=8, experts=4, history=True, scale=10.0, decay=0.9)
    full_logp, full_gate, full_ev, _, full_lz = model(x, h, base)

    for prefix_len in range(1, 8):
        p_logp, p_gate, p_ev, _, p_lz = model(
            x[:, :prefix_len],
            h[:, :prefix_len],
            base[:, :prefix_len],
        )
        assert torch.allclose(p_logp, full_logp[:, :prefix_len], atol=1e-5)
        assert torch.allclose(p_gate, full_gate[:, :prefix_len], atol=1e-5)
        assert torch.allclose(p_ev, full_ev[:, :prefix_len], atol=1e-5)
        assert torch.allclose(p_lz, full_lz[:, :prefix_len], atol=1e-5)


def test_current_input_causality_and_future_perturbation_invariance() -> None:
    x, h, base = _make_inputs(bsz=2, seq_len=6, vocab=17, dim=8)
    model = Tilt(vocab=17, dim=8, experts=3, history=True, scale=12.0, decay=0.94)
    g = torch.Generator().manual_seed(77)
    with torch.no_grad():
        model.shift.copy_(torch.randn((3, 17), generator=g) * 0.4)

    logp0, gate0, ev0, _, lz0 = model(x, h, base)

    # 1. Changing current input x[:, t] (t=3) affects gate/evidence at t=3, NOT yesterday (<3).
    x_cur = x.clone()
    x_cur[:, 3] = (x[:, 3] + 5) % 17
    logp_cur, gate_cur, ev_cur, _, _ = model(x_cur, h, base)

    assert not torch.allclose(ev0[:, 3], ev_cur[:, 3])
    assert not torch.allclose(gate0[:, 3], gate_cur[:, 3])
    assert torch.equal(ev0[:, :3], ev_cur[:, :3])
    assert torch.equal(gate0[:, :3], gate_cur[:, :3])
    assert torch.equal(logp0[:, :3], logp_cur[:, :3])

    # 2. Perturbing all future inputs (t >= 3) leaves t <= 2 gate, evidence, and predictions identical.
    x_fut = x.clone()
    h_fut = h.clone()
    base_fut = base.clone()
    x_fut[:, 3:] = (x[:, 3:] + 7) % 17
    h_fut[:, 3:] = -3.0 * h[:, 3:]
    base_fut[:, 3:] = F.log_softmax(-base[:, 3:], dim=-1)

    logp_fut, gate_fut, ev_fut, _, lz_fut = model(x_fut, h_fut, base_fut)
    assert torch.allclose(ev0[:, :3], ev_fut[:, :3], atol=1e-6)
    assert torch.allclose(gate0[:, :3], gate_fut[:, :3], atol=1e-6)
    assert torch.allclose(lz0[:, :3], lz_fut[:, :3], atol=1e-6)
    assert torch.allclose(logp0[:, :3], logp_fut[:, :3], atol=1e-6)

    # 3. No power overflow on future entries for long T with small/zero decay.
    x_long, h_long, base_long = _make_inputs(bsz=1, seq_len=64, vocab=17, dim=8)
    for decay in (0.2, 0.0):
        m_decay = Tilt(vocab=17, dim=8, experts=2, history=True, decay=decay)
        lp_l, g_l, ev_l, _, _ = m_decay(x_long, h_long, base_long)
        assert torch.isfinite(lp_l).all()
        assert torch.isfinite(g_l).all()
        assert torch.isfinite(ev_l).all()


def test_disable_interventions() -> None:
    x, h, base = _make_inputs(bsz=2, seq_len=5, vocab=15, dim=6)
    model = Tilt(vocab=15, dim=6, experts=3, history=True, scale=12.0, decay=0.9)
    g = torch.Generator().manual_seed(42)
    with torch.no_grad():
        model.shift.copy_(torch.randn((3, 15), generator=g) * 0.4)
        model.router.weight.copy_(torch.randn((4, 6), generator=g) * 0.5)

    _, gate_base, ev_base, _, _ = model(x, h, base)

    # 'feedback': returns real evidence, but gate ignores it (router only).
    lp_fb, g_fb, ev_fb, _, _ = model(x, h, base, disable=("feedback",))
    assert torch.allclose(ev_fb, ev_base, atol=1e-6)
    assert torch.allclose(g_fb, torch.softmax(model.router(h), dim=-1), atol=1e-6)
    assert not torch.allclose(g_fb[:, 1:], gate_base[:, 1:])
    assert torch.allclose(torch.exp(lp_fb).sum(dim=-1), torch.ones((2, 5)), atol=1e-5)

    # 'uniform': averages non-public gate mass while preserving public probability & total mass.
    lp_uni, g_uni, _, _, _ = model(x, h, base, disable=("uniform",))
    assert torch.allclose(g_uni[..., 0], gate_base[..., 0], atol=1e-6)
    expected_non_pub = gate_base[..., 1:].mean(dim=-1, keepdim=True).expand_as(g_uni[..., 1:])
    assert torch.allclose(g_uni[..., 1:], expected_non_pub, atol=1e-6)
    assert torch.allclose(g_uni[..., 1:].sum(dim=-1), gate_base[..., 1:].sum(dim=-1), atol=1e-6)
    assert torch.allclose(torch.exp(lp_uni).sum(dim=-1), torch.ones((2, 5)), atol=1e-5)

    # 'rotate': cyclically shifts only non-public experts, preserving public probability.
    lp_rot, g_rot, _, _, _ = model(x, h, base, disable=("rotate",))
    assert torch.allclose(g_rot[..., 0], gate_base[..., 0], atol=1e-6)
    assert torch.allclose(g_rot[..., 1:], torch.roll(gate_base[..., 1:], shifts=1, dims=-1), atol=1e-6)
    assert torch.allclose(torch.exp(lp_rot).sum(dim=-1), torch.ones((2, 5)), atol=1e-5)

    # 'identity': forces pure public expert; output equals base.
    lp_id, g_id, _, _, _ = model(x, h, base, disable=("identity",))
    assert torch.equal(g_id[..., 0], torch.ones((2, 5)))
    assert torch.equal(g_id[..., 1:], torch.zeros((2, 5, 3)))
    assert torch.allclose(lp_id, base, atol=1e-6)

    # 'top1': hard one-hot on argmax route.
    lp_t1, g_t1, _, _, _ = model(x, h, base, disable=("top1",))
    expected_t1 = F.one_hot(gate_base.argmax(dim=-1), num_classes=4).float()
    assert torch.equal(g_t1, expected_t1)
    assert torch.allclose(torch.exp(lp_t1).sum(dim=-1), torch.ones((2, 5)), atol=1e-5)

    with pytest.raises(ValueError):
        model(x, h, base, disable=("invalid_flag",))


def test_gradients_finite_and_no_history_leakage() -> None:
    x, h0, base0 = _make_inputs(bsz=2, seq_len=6, vocab=17, dim=8)
    model = Tilt(vocab=17, dim=8, experts=3, history=True, scale=12.0, decay=0.94)
    g = torch.Generator().manual_seed(55)
    with torch.no_grad():
        model.shift.copy_(torch.randn((3, 17), generator=g) * 0.4)

    # 1. Evidence is strictly detached: differentiating gate at t=3 yields NO grad to shift, base, or h[:, !=3].
    h_gate = h0.clone().requires_grad_(True)
    base_gate = base0.clone().requires_grad_(True)
    _, gate, evidence, _, _ = model(x, h_gate, base_gate)
    assert not evidence.requires_grad

    w = torch.tensor([[1.0, -0.5, 0.25, -0.75], [-0.5, 1.0, -0.25, 0.5]])
    (gate[:, 3, :] * w).sum().backward()
    assert base_gate.grad is None
    assert model.shift.grad is None
    assert h_gate.grad is not None
    assert torch.equal(h_gate.grad[:, :3], torch.zeros((2, 3, 8)))
    assert torch.equal(h_gate.grad[:, 4:], torch.zeros((2, 2, 8)))
    assert h_gate.grad[:, 3].abs().sum() > 0

    # 2. Full NLL backward produces finite non-zero gradients on all parameters and inputs.
    model.zero_grad(set_to_none=True)
    h_full = h0.clone().requires_grad_(True)
    base_full = base0.clone().requires_grad_(True)
    logp, _, _, _, _ = model(x, h_full, base_full)
    targets = (x + 1) % 17
    nll = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean()
    nll.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"missing grad on {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad on {name}"
        assert param.grad.abs().sum() > 0, f"zero grad on {name}"
    assert h_full.grad is not None and torch.isfinite(h_full.grad).all() and h_full.grad.abs().sum() > 0
    assert base_full.grad is not None and torch.isfinite(base_full.grad).all() and base_full.grad.abs().sum() > 0


def test_cpu_bf16_autocast_and_validation() -> None:
    x, h, base = _make_inputs(bsz=2, seq_len=5, vocab=17, dim=8)
    model = Tilt(vocab=17, dim=8, experts=3, history=True)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        h_bf16 = h.to(torch.bfloat16).detach().requires_grad_(True)
        logp, gate, evidence, log_ratio, log_z = model(x, h_bf16, base)
        assert logp.dtype == torch.float32
        assert gate.dtype == torch.float32
        assert evidence.dtype == torch.float32
        assert log_ratio.dtype == torch.float32
        assert log_z.dtype == torch.float32
        assert torch.allclose(torch.exp(logp).sum(dim=-1), torch.ones((2, 5)), atol=1e-5)
        assert torch.allclose(gate.sum(dim=-1), torch.ones((2, 5)), atol=1e-6)
        loss = -logp.gather(-1, x.unsqueeze(-1)).mean()

    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad on {name}"
    assert h_bf16.grad is not None and torch.isfinite(h_bf16.grad).all()

    # Empty & T=1 edge cases and invalid configs.
    lp_e, g_e, ev_e, lr_e, lz_e = model(
        torch.empty((2, 0), dtype=torch.long),
        torch.empty((2, 0, 8)),
        torch.empty((2, 0, 17)),
    )
    assert lp_e.shape == (2, 0, 17) and g_e.shape == (2, 0, 4) and lr_e.shape == (4, 17)
    assert ev_e.shape == (2, 0, 4) and lz_e.shape == (2, 0, 4)

    lp_1, g_1, ev_1, _, _ = model(x[:, :1], h[:, :1], base[:, :1])
    assert lp_1.shape == (2, 1, 17) and torch.equal(ev_1, torch.zeros((2, 1, 4)))
    assert torch.allclose(g_1.sum(dim=-1), torch.ones((2, 1)), atol=1e-6)

    with pytest.raises(ValueError):
        Tilt(vocab=0, dim=8, experts=2)
    with pytest.raises(ValueError):
        Tilt(vocab=10, dim=8, experts=0)
    with pytest.raises(ValueError):
        Tilt(vocab=10, dim=8, experts=2, scale=0.0)
    with pytest.raises(ValueError):
        Tilt(vocab=10, dim=8, experts=2, decay=1.1)
    with pytest.raises(TypeError):
        Tilt(vocab=10, dim=8, experts=2, history=1)  # type: ignore[arg-type]
