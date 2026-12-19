"""CPU unit tests for OutputPreview low-dimensional candidate scoring and sparse readout."""
from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from preview_route import OutputPreview

ALL_MODES = ("link", "stop", "roll", "input", "blind", "cross", "norm")
ALL_RULES = ("soft", "signed")


def _naive_preview_fp64(
    mod: OutputPreview,
    h: torch.Tensor,
    state: torch.Tensor,
    matrices: torch.Tensor,
    logits: torch.Tensor,
    disable: tuple[str, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent per-position, per-expert FP64 differentiable reference."""
    disable_set = set(disable)
    lead = h.shape[:-1]
    n_lead = math.prod(lead) if lead else 1
    e_num = mod.experts
    d_num = mod.sample

    h_d = h.to(torch.float64).reshape(n_lead, mod.hidden)
    s_d = state.to(torch.float64).reshape(n_lead, state.shape[-2], mod.width)
    b_d = matrices.to(torch.float64)
    l_d = logits.to(torch.float64).reshape(n_lead, e_num)
    p_d = mod.proj.detach().to(torch.float64)
    iw_d = mod.intent.weight.to(torch.float64)

    prev_rows = []
    for n in range(n_lead):
        e_rows = []
        for e in range(e_num):
            s_vec = s_d[n, 0] if s_d.shape[1] == 1 else s_d[n, e]
            if mod.mode == "input":
                e_rows.append(s_vec @ p_d)
            else:
                if mod.mode == "stop":
                    mat = b_d[e].detach()
                elif mod.mode == "roll":
                    mat = b_d[(e - 1) % e_num]
                else:
                    mat = b_d[e]
                e_rows.append((s_vec @ mat) @ p_d)
        prev_rows.append(torch.stack(e_rows, dim=0))
    preview = torch.stack(prev_rows, dim=0)  # [N, E, d]

    intent_v = h_d @ iw_d.T  # [N, d]

    def rms_u(x: torch.Tensor) -> torch.Tensor:
        return x / torch.sqrt(x.square().mean(dim=-1, keepdim=True) + 1e-4)

    if mod.mode == "norm":
        g = 0.5 * torch.log(preview.square().mean(dim=-1) + 1e-4) + (intent_v * 0.0).sum(
            dim=-1, keepdim=True
        )
    else:
        rp = rms_u(preview)
        ri = rms_u(intent_v)
        if mod.mode == "cross":
            ri = torch.roll(ri, shifts=1, dims=-1)
        g_rows = []
        for n in range(n_lead):
            g_rows.append(
                torch.stack([(rp[n, e] * ri[n]).sum() / math.sqrt(d_num) for e in range(e_num)])
            )
        g = torch.stack(g_rows, dim=0)

    if "misroute" in disable_set:
        g = torch.roll(g, shifts=1, dims=-1)

    g_c = g - g.mean(dim=-1, keepdim=True)
    eff_scale = 0.0 if (mod.mode == "blind" or "preview" in disable_set) else mod.scale
    rank_scores = l_d + eff_scale * g_c

    keep_eff = e_num if "all" in disable_set else mod.keep
    q_rows = []
    for n in range(n_lead):
        rs = rank_scores[n]
        if mod.rule == "soft":
            order = sorted(range(e_num), key=lambda idx: (-float(rs[idx].item()), idx))
            kept = order[:keep_eff]
            sub = torch.stack([rs[i] for i in kept]).softmax(dim=0)
            row = [torch.zeros((), dtype=torch.float64) for _ in range(e_num)]
            for pos_k, idx in enumerate(kept):
                row[idx] = sub[pos_k]
            q_rows.append(torch.stack(row))
        else:
            t = rs - rs.mean()
            delta = (math.sqrt(e_num - 1) / e_num) * t / torch.sqrt(t.square().mean() + 0.0625)
            order = sorted(range(e_num), key=lambda idx: (-abs(float(delta[idx].item())), idx))
            kept = set(order[:keep_eff])
            b_vec = torch.stack(
                [delta[i] if i in kept else torch.zeros((), dtype=torch.float64) for i in range(e_num)]
            )
            q_rows.append((1.0 / e_num) + b_vec - b_vec.mean())

    q = torch.stack(q_rows, dim=0)
    return (
        q.reshape(*lead, e_num),
        rank_scores.reshape(*lead, e_num),
        preview.reshape(*lead, e_num, d_num),
    )


def test_init_params_qr_buffer_rng_isolation_and_mode_parity() -> None:
    # Global RNG after OutputPreview must match standalone nn.Linear(hidden, sample, bias=False).
    torch.manual_seed(77)
    lin = nn.Linear(12, 5, bias=False)
    expected_after = torch.randn(4)

    mods = {}
    for mode in ALL_MODES:
        torch.manual_seed(77)
        m = OutputPreview(hidden=12, width=10, experts=4, sample=5, keep=2, mode=mode, rule="soft", scale=0.8)
        after = torch.randn(4)
        assert torch.equal(after, expected_after), f"Global RNG disturbed by mode={mode}"
        assert [n for n, _ in m.named_parameters()] == ["intent.weight"]
        assert torch.equal(m.intent.weight, lin.weight)
        assert "proj" in m.state_dict() and m.proj.shape == (10, 5) and m.proj.dtype == torch.float32
        assert torch.allclose(m.proj.T @ m.proj, torch.eye(5), atol=1e-6)
        mods[mode] = m

    ref_proj = mods["link"].proj
    for mode in ALL_MODES[1:]:
        assert torch.equal(mods[mode].proj, ref_proj)


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("rule", ALL_RULES)
@pytest.mark.parametrize("keep", [1, 2, 4])
def test_fp64_and_fp32_match_naive_reference(mode: str, rule: str, keep: int) -> None:
    torch.manual_seed(101)
    mod = OutputPreview(hidden=10, width=8, experts=4, sample=5, keep=keep, mode=mode, rule=rule, scale=1.2)
    gen = torch.Generator().manual_seed(17 + keep)
    for lead in ((), (3,), (2, 4)):
        h = torch.randn((*lead, 10), generator=gen, dtype=torch.float64)
        state = torch.randn((*lead, 1, 8), generator=gen, dtype=torch.float64)
        mats = torch.randn((4, 8, 8), generator=gen, dtype=torch.float64)
        logits = torch.randn((*lead, 4), generator=gen, dtype=torch.float64) * 2.0

        # Double precision inputs -> exact FP64 outputs.
        q64, rs64, pv64 = mod(h, state, mats, logits)
        rq, rrs, rpv = _naive_preview_fp64(mod, h, state, mats, logits)
        assert q64.dtype == torch.float64 and rs64.dtype == torch.float64 and pv64.dtype == torch.float64
        assert torch.allclose(q64, rq, atol=1e-12, rtol=1e-12)
        assert torch.allclose(rs64, rrs, atol=1e-12, rtol=1e-12)
        assert torch.allclose(pv64, rpv, atol=1e-12, rtol=1e-12)
        assert torch.allclose(q64.sum(dim=-1), torch.ones(lead, dtype=torch.float64), atol=1e-12)

        # Float32 inputs -> FP32 outputs matching FP64 reference.
        q32, rs32, pv32 = mod(h.float(), state.float(), mats.float(), logits.float())
        assert q32.dtype == torch.float32 and rs32.dtype == torch.float32 and pv32.dtype == torch.float32
        assert torch.allclose(q32, rq.float(), atol=1e-5, rtol=1e-5)
        assert torch.allclose(rs32, rrs.float(), atol=1e-5, rtol=1e-5)
        assert torch.allclose(pv32, rpv.float(), atol=1e-5, rtol=1e-5)

    # Per-expert state [..., E, K] for rule='soft'.
    if rule == "soft":
        h = torch.randn((2, 3, 10), generator=gen, dtype=torch.float64)
        state_e = torch.randn((2, 3, 4, 8), generator=gen, dtype=torch.float64)
        mats = torch.randn((4, 8, 8), generator=gen, dtype=torch.float64)
        logits = torch.randn((2, 3, 4), generator=gen, dtype=torch.float64)
        q64, rs64, pv64 = mod(h, state_e, mats, logits)
        rq, rrs, rpv = _naive_preview_fp64(mod, h, state_e, mats, logits)
        assert torch.allclose(q64, rq, atol=1e-12, rtol=1e-12)
        assert torch.allclose(rs64, rrs, atol=1e-12, rtol=1e-12)
        assert torch.allclose(pv64, rpv, atol=1e-12, rtol=1e-12)


def test_signed_keep_all_matches_sphere_contrast_and_allows_negative_weights() -> None:
    torch.manual_seed(202)
    mod = OutputPreview(hidden=8, width=6, experts=4, sample=4, keep=4, mode="link", rule="signed", scale=1.0)
    h = torch.randn(2, 5, 8)
    state = torch.randn(2, 5, 1, 6)
    mats = torch.randn(4, 6, 6)
    # Strong negative outlier guarantees negative weight in signed output.
    logits = torch.tensor([[[-10.0, 2.0, 2.0, 2.0]] * 5] * 2)

    q, rs, _ = mod(h, state, mats, logits, disable=("preview",))
    assert torch.equal(rs, logits)
    assert (q[..., 0] < 0.0).all()
    assert torch.allclose(q.sum(dim=-1), torch.ones(2, 5), atol=1e-6)

    # Independent sphere(scale=1.0, floor=0.25) reference.
    t = logits - logits.mean(dim=-1, keepdim=True)
    expected = 0.25 + (math.sqrt(3.0) / 4.0) * t / torch.sqrt(t.square().mean(dim=-1, keepdim=True) + 0.0625)
    assert torch.allclose(q, expected, atol=1e-6)

    try:
        from contrast_route import contrasts
    except ImportError:
        return
    assert torch.allclose(q, contrasts(logits, "sphere", 1.0, 0.25), atol=1e-6)


@pytest.mark.parametrize("mode", ALL_MODES)
def test_gradients_and_disable_flags_across_all_modes(mode: str) -> None:
    torch.manual_seed(303)
    mod = OutputPreview(hidden=8, width=6, experts=4, sample=4, keep=2, mode=mode, rule="signed", scale=1.1)
    gen = torch.Generator().manual_seed(31)
    h0 = torch.randn(2, 3, 8, generator=gen, dtype=torch.float64)
    s0 = torch.randn(2, 3, 1, 6, generator=gen, dtype=torch.float64)
    b0 = torch.randn(4, 6, 6, generator=gen, dtype=torch.float64)
    l0 = torch.randn(2, 3, 4, generator=gen, dtype=torch.float64)
    w_loss = torch.randn(2, 3, 4, generator=gen, dtype=torch.float64)

    h = h0.clone().requires_grad_(True)
    s = s0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    l = l0.clone().requires_grad_(True)
    mod.zero_grad(set_to_none=True)
    q, rs, pv = mod(h, s, b, l)
    (q * w_loss).sum().backward()

    # Compare against independent FP64 autograd reference.
    mod_ref = OutputPreview(hidden=8, width=6, experts=4, sample=4, keep=2, mode=mode, rule="signed", scale=1.1)
    mod_ref.load_state_dict(mod.state_dict())
    hr = h0.clone().requires_grad_(True)
    sr = s0.clone().requires_grad_(True)
    br = b0.clone().requires_grad_(True)
    lr = l0.clone().requires_grad_(True)
    qr, _, _ = _naive_preview_fp64(mod_ref, hr, sr, br, lr)
    (qr * w_loss).sum().backward()

    assert l.grad is not None and torch.allclose(l.grad, lr.grad, atol=1e-10)
    assert mod.intent.weight.grad is not None and torch.isfinite(mod.intent.weight.grad).all()
    assert torch.allclose(mod.intent.weight.grad, mod_ref.intent.weight.grad, atol=1e-6, rtol=1e-5)

    if mode == "blind":
        assert torch.equal(rs, l0)
        assert mod.intent.weight.grad.abs().max() == 0.0
        assert h.grad is not None and h.grad.abs().max() == 0.0
        assert s.grad is not None and s.grad.abs().max() == 0.0
        assert b.grad is not None and b.grad.abs().max() == 0.0
    elif mode == "norm":
        assert mod.intent.weight.grad.abs().max() == 0.0
        assert h.grad is not None and h.grad.abs().max() == 0.0
        assert s.grad is not None and s.grad.abs().max() > 0.0
        assert b.grad is not None and b.grad.abs().max() > 0.0
        assert torch.allclose(s.grad, sr.grad, atol=1e-10)
        assert torch.allclose(b.grad, br.grad, atol=1e-10)
    elif mode == "input":
        # Shared state [..., 1, K] produces identical preview across E -> g_centered == 0.
        assert b.grad is None
        assert torch.allclose(rs, l0, atol=1e-12)
        assert mod.intent.weight.grad.abs().max() <= 1e-14
        assert h.grad is not None and h.grad.abs().max() <= 1e-14
        assert s.grad is not None and s.grad.abs().max() <= 1e-14
    elif mode == "stop":
        assert b.grad is None
        assert mod.intent.weight.grad.abs().max() > 0.0
        assert h.grad is not None and h.grad.abs().max() > 0.0
        assert s.grad is not None and s.grad.abs().max() > 0.0
        assert torch.allclose(h.grad, hr.grad, atol=1e-10)
        assert torch.allclose(s.grad, sr.grad, atol=1e-10)
    else:  # "link", "roll", "cross"
        assert mod.intent.weight.grad.abs().max() > 0.0
        assert h.grad is not None and h.grad.abs().max() > 0.0
        assert s.grad is not None and s.grad.abs().max() > 0.0
        assert b.grad is not None and b.grad.abs().max() > 0.0
        assert torch.allclose(h.grad, hr.grad, atol=1e-10)
        assert torch.allclose(s.grad, sr.grad, atol=1e-10)
        assert torch.allclose(b.grad, br.grad, atol=1e-10)

    # For mode="input", per-expert state [..., E, K] yields non-zero intent/h/state grads.
    if mode == "input":
        mod_s = OutputPreview(hidden=8, width=6, experts=4, sample=4, keep=2, mode="input", rule="soft", scale=1.1)
        mod_sr = OutputPreview(hidden=8, width=6, experts=4, sample=4, keep=2, mode="input", rule="soft", scale=1.1)
        mod_sr.load_state_dict(mod_s.state_dict())
        se0 = torch.randn(2, 3, 4, 6, generator=gen, dtype=torch.float64)
        hi = h0.clone().requires_grad_(True)
        si = se0.clone().requires_grad_(True)
        bi = b0.clone().requires_grad_(True)
        li = l0.clone().requires_grad_(True)
        qi, _, _ = mod_s(hi, si, bi, li)
        (qi * w_loss).sum().backward()

        hir = h0.clone().requires_grad_(True)
        sir = se0.clone().requires_grad_(True)
        bir = b0.clone().requires_grad_(True)
        lir = l0.clone().requires_grad_(True)
        qir, _, _ = _naive_preview_fp64(mod_sr, hir, sir, bir, lir)
        (qir * w_loss).sum().backward()

        assert bi.grad is None
        assert mod_s.intent.weight.grad is not None and mod_s.intent.weight.grad.abs().max() > 0.0
        assert torch.allclose(mod_s.intent.weight.grad, mod_sr.intent.weight.grad, atol=1e-6, rtol=1e-5)
        assert hi.grad is not None and hi.grad.abs().max() > 0.0 and torch.allclose(hi.grad, hir.grad, atol=1e-10)
        assert si.grad is not None and si.grad.abs().max() > 0.0 and torch.allclose(si.grad, sir.grad, atol=1e-10)
        assert li.grad is not None and torch.allclose(li.grad, lir.grad, atol=1e-10)

    # Disable flags match independent reference.
    for dis in (("preview",), ("misroute",), ("all",), ("misroute", "all")):
        qd, rsd, pvd = mod(h0, s0, b0, l0, disable=dis)
        rqd, rrsd, rpvd = _naive_preview_fp64(mod, h0, s0, b0, l0, disable=dis)
        assert torch.allclose(qd, rqd, atol=1e-12)
        assert torch.allclose(rsd, rrsd, atol=1e-12)
        assert torch.allclose(pvd, rpvd, atol=1e-12)
        if "preview" in dis:
            assert torch.equal(rsd, l0)


def test_ties_zeros_empty_shapes_and_bf16_autocast() -> None:
    # 1. Exact ties always prefer smaller expert index without perturbation.
    for rule in ALL_RULES:
        m = OutputPreview(hidden=6, width=6, experts=4, sample=4, keep=2, mode="link", rule=rule, scale=1.0)
        h_z = torch.zeros(2, 6, requires_grad=True)
        s_z = torch.zeros(2, 1, 6, requires_grad=True)
        b_z = torch.zeros(4, 6, 6, requires_grad=True)
        l_z = torch.zeros(2, 4, requires_grad=True)
        q, rs, pv = m(h_z, s_z, b_z, l_z)
        assert torch.isfinite(q).all() and torch.isfinite(rs).all() and torch.isfinite(pv).all()
        if rule == "soft":
            assert torch.allclose(q, torch.tensor([[0.5, 0.5, 0.0, 0.0]] * 2), atol=1e-6)
        else:
            assert torch.allclose(q, torch.full((2, 4), 0.25), atol=1e-6)
        (q * torch.tensor([1.0, -2.0, 3.0, -4.0])).sum().backward()
        for t in (h_z, s_z, b_z, l_z, m.intent.weight):
            assert t.grad is not None and torch.isfinite(t.grad).all()

        # Partial tie on indices 1, 2, 3 -> must select 1 and 2 (smaller indices first).
        l_tie = torch.tensor([[0.0, 2.0, 2.0, 2.0]])
        q_tie, _, _ = m(torch.zeros(1, 6), torch.zeros(1, 1, 6), torch.zeros(4, 6, 6), l_tie, disable="preview")
        if rule == "soft":
            assert torch.allclose(q_tie, torch.tensor([[0.0, 0.5, 0.5, 0.0]]), atol=1e-6)
        else:
            # delta = [-0.72, +0.24, +0.24, +0.24] -> largest |delta| is 0, second tie on 1,2,3 -> picks 0 and 1.
            assert q_tie[0, 0] < 0.0
            assert q_tie[0, 1] > q_tie[0, 2] and torch.allclose(q_tie[0, 2], q_tie[0, 3], atol=1e-6)
            # Equal |delta| with alternating signs -> must pick indices 0 and 1.
            l_alt = torch.tensor([[2.0, -2.0, 2.0, -2.0]])
            q_alt, _, _ = m(torch.zeros(1, 6), torch.zeros(1, 1, 6), torch.zeros(4, 6, 6), l_alt, disable="preview")
            assert q_alt[0, 0] > 0.25 and q_alt[0, 1] < 0.25
            assert torch.allclose(q_alt[0, 2:], torch.tensor([0.25, 0.25]), atol=1e-6)

    # 2. Empty leading sequences (both shared and per-expert state).
    for rule in ALL_RULES:
        m = OutputPreview(hidden=6, width=6, experts=4, sample=3, keep=2, mode="link", rule=rule, scale=0.5)
        slots_list = (1, 4) if rule == "soft" else (1,)
        for slots in slots_list:
            for lead in ((0,), (2, 0)):
                h_e = torch.zeros((*lead, 6), requires_grad=True)
                s_e = torch.zeros((*lead, slots, 6), requires_grad=True)
                b_e = torch.randn(4, 6, 6, requires_grad=True)
                l_e = torch.zeros((*lead, 4), requires_grad=True)
                qe, rse, pve = m(h_e, s_e, b_e, l_e)
                assert qe.shape == (*lead, 4) and rse.shape == (*lead, 4) and pve.shape == (*lead, 4, 3)
                assert qe.dtype == torch.float32
                (qe.sum() + rse.sum() + pve.sum()).backward()
                assert h_e.grad is not None and l_e.grad is not None

    # 3. BF16 autocast with BF16 inputs avoids NaN and preserves FP32 outputs and finite grads.
    gen = torch.Generator().manual_seed(404)
    for mode in ALL_MODES:
        for rule in ALL_RULES:
            m = OutputPreview(hidden=8, width=6, experts=4, sample=4, keep=2, mode=mode, rule=rule, scale=1.0)
            h_bf = torch.randn(2, 4, 8, generator=gen).to(torch.bfloat16).requires_grad_(True)
            s_bf = torch.randn(2, 4, 1, 6, generator=gen).to(torch.bfloat16).requires_grad_(True)
            b_bf = torch.randn(4, 6, 6, generator=gen).to(torch.bfloat16).requires_grad_(True)
            l_bf = torch.randn(2, 4, 4, generator=gen).to(torch.bfloat16).requires_grad_(True)
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                q_bf, rs_bf, pv_bf = m(h_bf, s_bf, b_bf, l_bf)
                loss = (q_bf * torch.randn(2, 4, 4, generator=gen)).sum()
            assert q_bf.dtype == torch.float32 and torch.isfinite(q_bf).all()
            assert rs_bf.dtype == torch.float32 and torch.isfinite(rs_bf).all()
            assert pv_bf.dtype == torch.float32 and torch.isfinite(pv_bf).all()
            loss.backward()
            assert l_bf.grad is not None and torch.isfinite(l_bf.grad).all()
            assert m.intent.weight.grad is not None and torch.isfinite(m.intent.weight.grad).all()


def test_invalid_arguments_raise() -> None:
    for kw in (
        dict(hidden=0, width=6, experts=4, sample=3, keep=2, mode="link", rule="soft", scale=1.0),
        dict(hidden=6, width=0, experts=4, sample=1, keep=2, mode="link", rule="soft", scale=1.0),
        dict(hidden=6, width=6, experts=1, sample=3, keep=1, mode="link", rule="soft", scale=1.0),
        dict(hidden=6, width=6, experts=4, sample=0, keep=2, mode="link", rule="soft", scale=1.0),
        dict(hidden=6, width=6, experts=4, sample=7, keep=2, mode="link", rule="soft", scale=1.0),
        dict(hidden=6, width=6, experts=4, sample=3, keep=0, mode="link", rule="soft", scale=1.0),
        dict(hidden=6, width=6, experts=4, sample=3, keep=5, mode="link", rule="soft", scale=1.0),
        dict(hidden=6, width=6, experts=4, sample=3, keep=2, mode="bad", rule="soft", scale=1.0),
        dict(hidden=6, width=6, experts=4, sample=3, keep=2, mode="link", rule="bad", scale=1.0),
        dict(hidden=6, width=6, experts=4, sample=3, keep=2, mode="link", rule="soft", scale=-0.1),
        dict(hidden=6, width=6, experts=4, sample=3, keep=2, mode="link", rule="soft", scale=float("nan")),
        dict(hidden=6, width=6, experts=4, sample=3, keep=2, mode="link", rule="soft", scale=float("inf")),
    ):
        with pytest.raises(ValueError):
            OutputPreview(**kw)

    m_signed = OutputPreview(hidden=6, width=6, experts=4, sample=3, keep=2, mode="link", rule="signed", scale=1.0)
    h = torch.randn(2, 6)
    s_shared = torch.randn(2, 1, 6)
    s_split = torch.randn(2, 4, 6)
    mats = torch.randn(4, 6, 6)
    logits = torch.randn(2, 4)

    # rule='signed' strictly requires shared state (slot dim == 1).
    with pytest.raises(ValueError, match="shared state"):
        m_signed(h, s_split, mats, logits)
    with pytest.raises(ValueError, match="Unknown disable"):
        m_signed(h, s_shared, mats, logits, disable=("bad_flag",))
    with pytest.raises(TypeError):
        m_signed(h.tolist(), s_shared, mats, logits)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        m_signed(h.long(), s_shared, mats, logits)
    with pytest.raises(ValueError):
        m_signed(h, torch.randn(2, 2, 6), mats, logits)
    with pytest.raises(ValueError):
        m_signed(h, s_shared, torch.randn(3, 6, 6), logits)
    with pytest.raises(ValueError):
        m_signed(h, s_shared, mats, torch.randn(2, 3))
