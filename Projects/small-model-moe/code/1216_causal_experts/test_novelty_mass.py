"""CPU unit tests for split_mass and MassGate novelty-mass isolation."""
from __future__ import annotations

import math
from typing import Optional

import pytest
import torch
import torch.nn.functional as F

from novelty_mass import MassGate, split_mass

ALL_MODES = ("off", "hold", "stop", "bias", "hidden", "stats", "learn")
PARAM_FREE_MODES = ("off", "hold", "stop")


def _project_full_dist_fp64(
    x: torch.Tensor,
    lp: torch.Tensor,
    gate: Optional[torch.Tensor],
    a: Optional[torch.Tensor],
) -> torch.Tensor:
    """Explicitly project (lp, gate, a) onto a full [B, T, V] probability tensor in FP64.

    ``a`` has shape ``[B, T, P, T]`` with causal copy weights over positions ``0..t``.
    """
    batch, seq_len, vocab = lp.shape
    lp_d = lp.to(torch.float64)
    p_vocab = torch.exp(lp_d)
    if gate is None:
        return p_vocab
    gate_d = gate.to(torch.float64)
    out = gate_d[..., :1] * p_vocab
    if a is None or gate_d.shape[-1] == 1:
        return out
    a_d = a.to(torch.float64)  # [B, T, P, T]
    num_ptr = gate_d.shape[-1] - 1
    out_rows = []
    for b in range(batch):
        t_rows = []
        for t in range(seq_len):
            vec = out[b, t].clone()
            for p_idx in range(num_ptr):
                g_val = gate_d[b, t, 1 + p_idx]
                for s in range(t + 1):
                    tok = int(x[b, s].item())
                    vec[tok] = vec[tok] + g_val * a_d[b, t, p_idx, s]
            t_rows.append(vec)
        out_rows.append(torch.stack(t_rows, dim=0))
    return torch.stack(out_rows, dim=0)


def _explicit_reference_fp64(
    mod: MassGate,
    x: torch.Tensor,
    h: torch.Tensor,
    common: tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
    revised: tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
    disable: tuple[str, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent per-position FP64 reference computing (full_dist_out, d, l0, l1)."""
    c_lp, c_gate, c_a = common
    r_lp, r_gate, r_a = revised
    batch, seq_len, vocab = c_lp.shape

    c_full = _project_full_dist_fp64(x, c_lp, c_gate, c_a)
    r_full = _project_full_dist_fp64(x, r_lp, r_gate, r_a)
    c_lp_d = c_lp.to(torch.float64)
    r_lp_d = r_lp.to(torch.float64)
    h_d = h.to(torch.float64)

    disabled = mod.mode == "off" or ("allocation" in disable)

    full_rows = []
    d_rows = []
    l0_rows = []
    l1_rows = []
    for b in range(batch):
        f_t = []
        d_t = []
        l0_t = []
        l1_t = []
        for t in range(seq_len):
            seen = set(int(x[b, s].item()) for s in range(t + 1))
            fresh = [v for v in range(vocab) if v not in seen]
            seen_list = sorted(seen)

            has_fresh = len(fresh) > 0
            if has_fresh:
                lf0 = torch.logsumexp(c_lp_d[b, t, fresh], dim=0)
                lf1 = torch.logsumexp(r_lp_d[b, t, fresh], dim=0)
                ls0 = torch.logsumexp(c_lp_d[b, t, seen_list], dim=0)
                ls1 = torch.logsumexp(r_lp_d[b, t, seen_list], dim=0)
                if c_gate is None:
                    log_g0 = torch.zeros((), dtype=torch.float64)
                    lp_new0, lp_old0 = lf0, ls0
                    lp_new1, lp_old1 = lf1, ls1
                else:
                    cg = c_gate[b, t].to(torch.float64)
                    rg = r_gate[b, t].to(torch.float64)
                    log_g0 = torch.log(rg[0])
                    lp_new0 = torch.log(cg[0]) + lf0
                    lp_old0 = torch.log(cg[1:].sum() + cg[0] * torch.exp(ls0))
                    lp_new1 = torch.log(rg[0]) + lf1
                    lp_old1 = torch.log(rg[1:].sum() + rg[0] * torch.exp(ls1))
                l0 = lp_new0 - lp_old0
                l1 = lp_new1 - lp_old1
            else:
                lf0 = torch.zeros((), dtype=torch.float64)
                lf1 = torch.zeros((), dtype=torch.float64)
                log_g0 = (
                    torch.zeros((), dtype=torch.float64)
                    if r_gate is None
                    else torch.log(r_gate[b, t, 0].to(torch.float64))
                )
                l0 = torch.zeros((), dtype=torch.float64)
                l1 = torch.zeros((), dtype=torch.float64)

            if disabled or not has_fresh:
                d_val = torch.zeros((), dtype=torch.float64)
            elif mod.mode == "hold":
                d_val = mod.strength * (l0 - l1)
            elif mod.mode == "stop":
                d_val = mod.strength * (l0 - l1).detach()
            elif mod.mode == "bias":
                d_val = mod.strength * mod.bias.to(torch.float64)
            elif mod.mode == "hidden":
                w = mod.proj.weight.to(torch.float64)
                bi = mod.proj.bias.to(torch.float64)
                d_val = mod.strength * ((h_d[b, t] @ w.T).squeeze(0) + bi.squeeze(0))
            else:
                stats_vec = torch.stack(
                    [
                        l0,
                        l1,
                        l0 - l1,
                        lf0,
                        lf1,
                        log_g0,
                        torch.tensor(math.log1p(t), dtype=torch.float64),
                        torch.tensor(math.log1p(len(seen)), dtype=torch.float64),
                    ]
                ).detach()
                w = mod.stats_proj.weight.to(torch.float64)
                bi = mod.stats_proj.bias.to(torch.float64)
                lin = (stats_vec @ w.T).squeeze(0) + bi.squeeze(0)
                if mod.mode == "stats":
                    d_val = mod.strength * lin
                else:
                    d_val = mod.strength * torch.sigmoid(lin) * (l0 - l1)

            if disabled or not has_fresh:
                out_dist = r_full[b, t]
            else:
                scales = torch.ones(vocab, dtype=torch.float64)
                for v in fresh:
                    scales[v] = torch.exp(d_val)
                unnorm = r_full[b, t] * scales
                out_dist = unnorm / unnorm.sum()

            f_t.append(out_dist)
            d_t.append(d_val)
            l0_t.append(l0)
            l1_t.append(l1)
        full_rows.append(torch.stack(f_t, dim=0))
        d_rows.append(torch.stack(d_t, dim=0).unsqueeze(-1))
        l0_rows.append(torch.stack(l0_t, dim=0).unsqueeze(-1))
        l1_rows.append(torch.stack(l1_t, dim=0).unsqueeze(-1))

    return (
        torch.stack(full_rows, dim=0),
        torch.stack(d_rows, dim=0),
        torch.stack(l0_rows, dim=0),
        torch.stack(l1_rows, dim=0),
    )


def _make_causal_pointers(
    batch: int, seq_len: int, num_ptr: int, gen: torch.Generator, dtype: torch.dtype
) -> torch.Tensor:
    raw = torch.randn((batch, seq_len, num_ptr, seq_len), generator=gen, dtype=dtype)
    mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool)).view(1, seq_len, 1, seq_len)
    return raw.masked_fill(~mask, -float("inf")).softmax(dim=-1)


def test_split_mass_exact_causality_exhaustion_and_single_token() -> None:
    gen = torch.Generator().manual_seed(11)
    # Sequence exhausts vocab V=4 at t=3 (all tokens 0,1,2,3 seen).
    x = torch.tensor([[0, 2, 1, 3, 2, 0], [1, 1, 1, 0, 0, 2]], dtype=torch.long)
    lp = F.log_softmax(torch.randn((2, 6, 4), generator=gen, dtype=torch.float64), dim=-1).requires_grad_(True)
    fresh, lf, ls = split_mass(lp, x)
    assert fresh.dtype == torch.bool and fresh.shape == (2, 6, 4)
    assert lf.dtype == torch.float64 and ls.dtype == torch.float64
    assert lf.shape == (2, 6, 1) and ls.shape == (2, 6, 1)

    for b in range(2):
        for t in range(6):
            seen = set(x[b, : t + 1].tolist())
            for v in range(4):
                assert bool(fresh[b, t, v].item()) == (v not in seen)
            fresh_idx = [v for v in range(4) if v not in seen]
            seen_idx = sorted(seen)
            if fresh_idx:
                assert torch.allclose(lf[b, t, 0], torch.logsumexp(lp[b, t, fresh_idx], dim=0), atol=1e-12)
            else:
                assert torch.isneginf(lf[b, t, 0])
            assert torch.allclose(ls[b, t, 0], torch.logsumexp(lp[b, t, seen_idx], dim=0), atol=1e-12)

    # Backward with -inf entries in lf must be NaN-free.
    has_f = fresh.any(dim=-1, keepdim=True)
    loss = torch.where(has_f, lf, torch.zeros_like(lf)).sum() + ls.sum()
    loss.backward()
    assert lp.grad is not None and torch.isfinite(lp.grad).all()

    # Single-token vocab V=1: always no fresh tokens, lf=-inf, ls=0, backward NaN-free.
    x1 = torch.zeros((2, 4), dtype=torch.long)
    lp1 = torch.zeros((2, 4, 1), dtype=torch.float32, requires_grad=True)
    f1, lf1, ls1 = split_mass(lp1, x1)
    assert not f1.any()
    assert torch.isneginf(lf1).all()
    assert torch.allclose(ls1, torch.zeros_like(ls1), atol=1e-7)
    (torch.where(f1.any(dim=-1, keepdim=True), lf1, torch.zeros_like(lf1)).sum() + ls1.sum()).backward()
    assert lp1.grad is not None and torch.isfinite(lp1.grad).all()


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("num_ptr", [0, 1, 3])
def test_full_distribution_projection_and_ranking_preservation(mode: str, num_ptr: int) -> None:
    gen = torch.Generator().manual_seed(100 + num_ptr)
    batch, seq_len, vocab, hidden = 2, 5, 7, 6
    x = torch.tensor([[0, 1, 1, 2, 3], [4, 2, 4, 0, 5]], dtype=torch.long)
    h = torch.randn((batch, seq_len, hidden), generator=gen, dtype=torch.float64)
    c_lp = F.log_softmax(torch.randn((batch, seq_len, vocab), generator=gen, dtype=torch.float64), dim=-1)
    r_lp = F.log_softmax(torch.randn((batch, seq_len, vocab), generator=gen, dtype=torch.float64), dim=-1)

    if num_ptr == 0:
        gate = None
        a = None
    else:
        gate = torch.randn((batch, seq_len, 1 + num_ptr), generator=gen, dtype=torch.float64).softmax(dim=-1)
        a = _make_causal_pointers(batch, seq_len, num_ptr, gen, torch.float64)

    mod = MassGate(hidden=hidden, mode=mode, strength=0.85)
    # Give parameterized modes non-zero weights so shift is active and verified.
    with torch.no_grad():
        if mode == "bias":
            mod.bias.fill_(0.6)
        elif mode == "hidden":
            mod.proj.weight.copy_(torch.randn((1, hidden), generator=gen))
            mod.proj.bias.fill_(0.2)
        elif mode in ("stats", "learn"):
            mod.stats_proj.weight.copy_(torch.randn((1, 8), generator=gen) * 0.25)
            mod.stats_proj.bias.fill_(-0.15)

    out_parts, info = mod(x, h, (c_lp, gate, a), (r_lp, gate, a))
    out_lp, out_gate, out_a = out_parts
    assert out_a is a
    assert out_lp.dtype == torch.float64
    if gate is None:
        assert out_gate is None
    else:
        assert out_gate is not None and out_gate.dtype == torch.float64
        assert torch.allclose(out_gate.sum(dim=-1), torch.ones((batch, seq_len), dtype=torch.float64), atol=1e-12)

    assert torch.allclose(torch.logsumexp(out_lp, dim=-1), torch.zeros((batch, seq_len), dtype=torch.float64), atol=1e-12)
    for key in ("d", "logit_base", "logit_full"):
        assert key in info and info[key].shape == (batch, seq_len, 1) and torch.isfinite(info[key]).all()

    ref_full, ref_d, ref_l0, ref_l1 = _explicit_reference_fp64(
        mod, x, h, (c_lp, gate, a), (r_lp, gate, a)
    )
    got_full = _project_full_dist_fp64(x, out_lp, out_gate, out_a)
    assert torch.allclose(got_full, ref_full, atol=1e-12, rtol=1e-12)
    assert torch.allclose(info["d"], ref_d, atol=1e-12, rtol=1e-12)
    assert torch.allclose(info["logit_base"], ref_l0, atol=1e-12, rtol=1e-12)
    assert torch.allclose(info["logit_full"], ref_l1, atol=1e-12, rtol=1e-12)

    # Verify intra-fresh and intra-seen conditional distributions match revised exactly.
    rev_full = _project_full_dist_fp64(x, r_lp, gate, a)
    fresh_mask, _, _ = split_mass(r_lp, x)
    for b in range(batch):
        for t in range(seq_len):
            fm = fresh_mask[b, t]
            sm = ~fm
            if fm.any():
                p_got_f = got_full[b, t, fm] / got_full[b, t, fm].sum()
                p_rev_f = rev_full[b, t, fm] / rev_full[b, t, fm].sum()
                assert torch.allclose(p_got_f, p_rev_f, atol=1e-12)
            p_got_s = got_full[b, t, sm] / got_full[b, t, sm].sum()
            p_rev_s = rev_full[b, t, sm] / rev_full[b, t, sm].sum()
            assert torch.allclose(p_got_s, p_rev_s, atol=1e-12)


@pytest.mark.parametrize("num_ptr", [0, 1, 3])
def test_hold_strength_one_matches_common_novelty_mass(num_ptr: int) -> None:
    gen = torch.Generator().manual_seed(200 + num_ptr)
    batch, seq_len, vocab, hidden = 2, 6, 8, 4
    x = torch.tensor([[0, 2, 5, 2, 1, 7], [3, 3, 4, 6, 1, 0]], dtype=torch.long)
    h = torch.randn((batch, seq_len, hidden), generator=gen, dtype=torch.float64)
    c_lp = F.log_softmax(torch.randn((batch, seq_len, vocab), generator=gen, dtype=torch.float64) * 2.0, dim=-1)
    r_lp = F.log_softmax(torch.randn((batch, seq_len, vocab), generator=gen, dtype=torch.float64) * 2.0, dim=-1)
    gate = (
        None
        if num_ptr == 0
        else torch.randn((batch, seq_len, 1 + num_ptr), generator=gen, dtype=torch.float64).softmax(dim=-1)
    )
    a = None if num_ptr == 0 else _make_causal_pointers(batch, seq_len, num_ptr, gen, torch.float64)

    mod = MassGate(hidden=hidden, mode="hold", strength=1.0)
    (out_lp, out_gate, out_a), info = mod(x, h, (c_lp, gate, a), (r_lp, gate, a))
    assert out_a is a

    fresh, _, _ = split_mass(c_lp, x)
    c_full = _project_full_dist_fp64(x, c_lp, gate, a)
    out_full = _project_full_dist_fp64(x, out_lp, out_gate, out_a)
    p_new_common = (c_full * fresh.to(torch.float64)).sum(dim=-1)
    p_new_out = (out_full * fresh.to(torch.float64)).sum(dim=-1)
    assert torch.allclose(p_new_out, p_new_common, atol=1e-12, rtol=1e-12)
    assert torch.allclose(info["logit_full"] + info["d"], info["logit_base"], atol=1e-12)


def test_rng_invariance_zero_init_disable_and_prefix_invariance() -> None:
    # 1. Parameterless modes do not touch global RNG.
    torch.manual_seed(55)
    ref_draw = torch.randn(6)
    for mode in PARAM_FREE_MODES:
        torch.manual_seed(55)
        m = MassGate(hidden=8, mode=mode, strength=1.0)
        assert list(m.parameters()) == []
        assert torch.equal(torch.randn(6), ref_draw)

    # 2. Zero-init behavior for bias/hidden/stats (d=0) and learn (sigmoid(0)=0.5).
    gen = torch.Generator().manual_seed(56)
    x = torch.tensor([[0, 1, 2, 1]], dtype=torch.long)
    h = torch.randn((1, 4, 6), generator=gen, dtype=torch.float64)
    c_lp = F.log_softmax(torch.randn((1, 4, 6), generator=gen, dtype=torch.float64), dim=-1)
    r_lp = F.log_softmax(torch.randn((1, 4, 6), generator=gen, dtype=torch.float64), dim=-1)
    gate = torch.randn((1, 4, 3), generator=gen, dtype=torch.float64).softmax(dim=-1)
    a_obj = object()

    for mode in ("bias", "hidden", "stats"):
        m = MassGate(hidden=6, mode=mode, strength=1.0)
        (o_lp, o_g, o_a), info = m(x, h, (c_lp, gate, a_obj), (r_lp, gate, a_obj))
        assert o_a is a_obj
        assert torch.equal(info["d"], torch.zeros((1, 4, 1), dtype=torch.float64))
        assert torch.allclose(o_lp, r_lp, atol=1e-12)
        assert o_g is not None and torch.allclose(o_g, gate, atol=1e-12)

    m_learn = MassGate(hidden=6, mode="learn", strength=1.2)
    _, info_learn = m_learn(x, h, (c_lp, gate, a_obj), (r_lp, gate, a_obj))
    assert torch.allclose(
        info_learn["d"], 0.5 * 1.2 * (info_learn["logit_base"] - info_learn["logit_full"]), atol=1e-12
    )

    # 3. Empty disable, unrelated disable, explicit disable='allocation', and mode='off'.
    m_hold = MassGate(hidden=6, mode="hold", strength=1.0)
    rev = (r_lp, gate, a_obj)
    p_empty, i_empty = m_hold(x, h, (c_lp, gate, a_obj), rev, disable=())
    p_other, i_other = m_hold(x, h, (c_lp, gate, a_obj), rev, disable=("memory",))
    assert torch.equal(p_empty[0], p_other[0]) and torch.equal(p_empty[1], p_other[1])
    assert torch.equal(i_empty["d"], i_other["d"])

    for dis in (("allocation",), "allocation", ("memory", "allocation")):
        p_dis, i_dis = m_hold(x, h, (c_lp, gate, a_obj), rev, disable=dis)
        assert p_dis[0] is r_lp and p_dis[1] is gate and p_dis[2] is a_obj
        assert torch.equal(i_dis["d"], torch.zeros((1, 4, 1), dtype=torch.float64))
        assert torch.isfinite(i_dis["logit_base"]).all() and torch.isfinite(i_dis["logit_full"]).all()

    m_off = MassGate(hidden=6, mode="off", strength=1.0)
    p_off, i_off = m_off(x, h, (c_lp, gate, a_obj), rev)
    assert p_off[0] is r_lp and p_off[1] is gate and p_off[2] is a_obj
    assert torch.equal(i_off["d"], torch.zeros((1, 4, 1), dtype=torch.float64))

    # 4. Strict prefix invariance: mutating future tokens/states/logits never affects earlier steps.
    x_alt = x.clone()
    x_alt[:, 2:] = torch.tensor([[5, 4]])
    h_alt = h.clone()
    h_alt[:, 2:] = torch.randn((1, 2, 6), generator=gen, dtype=torch.float64)
    c_alt = c_lp.clone()
    c_alt[:, 2:] = F.log_softmax(torch.randn((1, 2, 6), generator=gen, dtype=torch.float64), dim=-1)
    r_alt = r_lp.clone()
    r_alt[:, 2:] = F.log_softmax(torch.randn((1, 2, 6), generator=gen, dtype=torch.float64), dim=-1)
    g_alt = gate.clone()
    g_alt[:, 2:] = torch.randn((1, 2, 3), generator=gen, dtype=torch.float64).softmax(dim=-1)

    for mode in ALL_MODES:
        m = MassGate(hidden=6, mode=mode, strength=1.0)
        with torch.no_grad():
            if mode == "bias":
                m.bias.fill_(0.4)
            elif mode == "hidden":
                m.proj.weight.fill_(0.3)
            elif mode in ("stats", "learn"):
                m.stats_proj.weight.fill_(0.2)
        (lp1, g1, _), info1 = m(x, h, (c_lp, gate, a_obj), (r_lp, gate, a_obj))
        (lp2, g2, _), info2 = m(x_alt, h_alt, (c_alt, g_alt, a_obj), (r_alt, g_alt, a_obj))
        assert torch.equal(lp1[:, :2], lp2[:, :2])
        assert g1 is not None and g2 is not None and torch.equal(g1[:, :2], g2[:, :2])
        for k in ("d", "logit_base", "logit_full"):
            assert torch.equal(info1[k][:, :2], info2[k][:, :2])


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("with_ptr", [False, True])
def test_gradients_by_branch_and_fp64_autograd_parity(mode: str, with_ptr: bool) -> None:
    gen = torch.Generator().manual_seed(303 + int(with_ptr))
    batch, seq_len, vocab, hidden = 2, 4, 6, 5
    x = torch.tensor([[0, 1, 2, 1], [3, 0, 0, 4]], dtype=torch.long)
    h0 = torch.randn((batch, seq_len, hidden), generator=gen, dtype=torch.float64)
    c0 = F.log_softmax(torch.randn((batch, seq_len, vocab), generator=gen, dtype=torch.float64), dim=-1)
    r0 = F.log_softmax(torch.randn((batch, seq_len, vocab), generator=gen, dtype=torch.float64), dim=-1)
    g0 = (
        torch.randn((batch, seq_len, 3), generator=gen, dtype=torch.float64).softmax(dim=-1)
        if with_ptr
        else None
    )
    a0 = _make_causal_pointers(batch, seq_len, 2, gen, torch.float64) if with_ptr else None
    w_loss = torch.randn((batch, seq_len, vocab), generator=gen, dtype=torch.float64)

    mod = MassGate(hidden=hidden, mode=mode, strength=0.9)
    with torch.no_grad():
        if mode == "bias":
            mod.bias.fill_(0.3)
        elif mode == "hidden":
            mod.proj.weight.copy_(torch.randn((1, hidden), generator=gen) * 0.5)
            mod.proj.bias.fill_(0.1)
        elif mode in ("stats", "learn"):
            mod.stats_proj.weight.copy_(torch.randn((1, 8), generator=gen) * 0.2)
            mod.stats_proj.bias.fill_(0.1)

    mod_ref = MassGate(hidden=hidden, mode=mode, strength=0.9)
    mod_ref.load_state_dict(mod.state_dict())

    h = h0.clone().requires_grad_(True)
    c = c0.clone().requires_grad_(True)
    r = r0.clone().requires_grad_(True)
    g = None if g0 is None else g0.clone().requires_grad_(True)
    (o_lp, o_g, o_a), _ = mod(x, h, (c, g, a0), (r, g, a0))
    got_full = _project_full_dist_fp64(x, o_lp, o_g, o_a)
    (got_full * w_loss).sum().backward()

    hr = h0.clone().requires_grad_(True)
    cr = c0.clone().requires_grad_(True)
    rr = r0.clone().requires_grad_(True)
    gr = None if g0 is None else g0.clone().requires_grad_(True)
    ref_full, _, _, _ = _explicit_reference_fp64(mod_ref, x, hr, (cr, gr, a0), (rr, gr, a0))
    (ref_full * w_loss).sum().backward()

    assert r.grad is not None and torch.allclose(r.grad, rr.grad, atol=1e-10)
    if with_ptr:
        assert g is not None and gr is not None
        assert g.grad is not None and torch.allclose(g.grad, gr.grad, atol=1e-10)

    if mode in ("hold", "learn"):
        assert c.grad is not None and c.grad.abs().max() > 0.0
        assert torch.allclose(c.grad, cr.grad, atol=1e-10)
    else:
        assert c.grad is None

    if mode == "hidden":
        assert h.grad is not None and h.grad.abs().max() > 0.0
        assert torch.allclose(h.grad, hr.grad, atol=1e-10)
    else:
        assert h.grad is None

    for (name, p), (_, pr) in zip(mod.named_parameters(), mod_ref.named_parameters()):
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing grad for {mode}.{name}"
        assert p.grad.abs().max() > 0.0, f"Expected non-zero grad for {mode}.{name}"
        assert torch.allclose(p.grad, pr.grad, atol=1e-6, rtol=1e-5)


def test_exhausted_vocab_single_vocab_extreme_logits_and_bf16() -> None:
    gen = torch.Generator().manual_seed(404)

    # 1. Exhausted vocab & V=1: finite outputs, d=0 where no fresh tokens, finite grads.
    for x_case, vocab in (
        (torch.tensor([[0, 1, 2, 3, 1, 0]], dtype=torch.long), 4),
        (torch.zeros((1, 4), dtype=torch.long), 1),
    ):
        seq_len = x_case.shape[1]
        for mode in ALL_MODES:
            m = MassGate(hidden=4, mode=mode, strength=1.0)
            h = torch.randn((1, seq_len, 4), generator=gen, requires_grad=True)
            c_lp = F.log_softmax(torch.randn((1, seq_len, vocab), generator=gen), dim=-1).requires_grad_(True)
            r_lp = F.log_softmax(torch.randn((1, seq_len, vocab), generator=gen), dim=-1).requires_grad_(True)
            gate = torch.randn((1, seq_len, 3), generator=gen).softmax(dim=-1).requires_grad_(True)
            (o_lp, o_g, _), info = m(x_case, h, (c_lp, gate, None), (r_lp, gate, None))
            assert torch.isfinite(o_lp).all()
            assert o_g is not None and torch.isfinite(o_g).all()
            for k in ("d", "logit_base", "logit_full"):
                assert torch.isfinite(info[k]).all()
            fresh, _, _ = split_mass(r_lp, x_case)
            no_fresh = ~fresh.any(dim=-1, keepdim=True)
            assert torch.equal(info["d"][no_fresh], torch.zeros_like(info["d"][no_fresh]))
            (o_lp.sum() + o_g.sum()).backward()
            assert r_lp.grad is not None and torch.isfinite(r_lp.grad).all()
            assert gate.grad is not None and torch.isfinite(gate.grad).all()
            for p in m.parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all()

    # 2. Extreme logits & extreme gates (including underflowed 0 copy/vocab entries).
    x_ext = torch.tensor([[0, 1]], dtype=torch.long)
    h_ext = torch.randn((1, 2, 4), generator=gen, dtype=torch.float32)
    c_ext = F.log_softmax(torch.tensor([[[-1000.0, 1000.0, 0.0, -500.0], [500.0, -500.0, -1000.0, 0.0]]]), dim=-1)
    r_ext = F.log_softmax(torch.tensor([[[1000.0, -1000.0, -500.0, 0.0], [-500.0, -1000.0, 500.0, 0.0]]]), dim=-1)
    for g_raw in (
        None,
        torch.tensor([[[0.5, 0.3, 0.2], [1e-12, 0.6, 0.4 - 1e-12]]]),
        torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.7, 0.3]]]),
    ):
        for mode in ("hold", "stop", "stats", "learn"):
            m = MassGate(hidden=4, mode=mode, strength=1.0)
            c_in = c_ext.clone().requires_grad_(True)
            r_in = r_ext.clone().requires_grad_(True)
            g_in = None if g_raw is None else g_raw.clone().requires_grad_(True)
            (o_lp, o_g, _), info = m(x_ext, h_ext, (c_in, g_in, None), (r_in, g_in, None))
            assert torch.isfinite(o_lp).all()
            assert torch.allclose(torch.logsumexp(o_lp, dim=-1), torch.zeros((1, 2)), atol=1e-5)
            if o_g is not None:
                assert torch.isfinite(o_g).all()
                assert torch.allclose(o_g.sum(dim=-1), torch.ones((1, 2)), atol=1e-5)
            for k in ("d", "logit_base", "logit_full"):
                assert torch.isfinite(info[k]).all()
            loss = (o_lp * torch.randn((1, 2, 4), generator=gen)).sum()
            if o_g is not None:
                loss = loss + (o_g * torch.randn((1, 2, 3), generator=gen)).sum()
            loss.backward()
            assert r_in.grad is not None and torch.isfinite(r_in.grad).all()
            if c_in.grad is not None:
                assert torch.isfinite(c_in.grad).all()
            if g_in is not None and g_in.grad is not None:
                assert torch.isfinite(g_in.grad).all()

    # 3. FP16 and BF16 inputs (plus CPU BF16 autocast) stay FP32 internally, output FP32, finite grads.
    x_bf = torch.tensor([[0, 2, 1, 3], [1, 1, 0, 2]], dtype=torch.long)
    lp_f16 = F.log_softmax(torch.randn((2, 4, 6), generator=gen), dim=-1).to(torch.float16)
    _, lf_f16, ls_f16 = split_mass(lp_f16, x_bf)
    assert lf_f16.dtype == torch.float32 and ls_f16.dtype == torch.float32
    assert torch.isfinite(lf_f16).all() and torch.isfinite(ls_f16).all()

    for mode in ALL_MODES:
        m = MassGate(hidden=6, mode=mode, strength=1.0)
        h_bf = torch.randn((2, 4, 6), generator=gen).to(torch.bfloat16).requires_grad_(True)
        c_bf = F.log_softmax(torch.randn((2, 4, 6), generator=gen), dim=-1).to(torch.bfloat16).requires_grad_(True)
        r_bf = F.log_softmax(torch.randn((2, 4, 6), generator=gen), dim=-1).to(torch.bfloat16).requires_grad_(True)
        g_bf = torch.randn((2, 4, 3), generator=gen).softmax(dim=-1).to(torch.bfloat16).requires_grad_(True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            (o_lp, o_g, _), info = m(x_bf, h_bf, (c_bf, g_bf, None), (r_bf, g_bf, None))
            loss = (o_lp.float() * torch.randn((2, 4, 6), generator=gen)).sum()
            if o_g is not None:
                loss = loss + (o_g.float() * torch.randn((2, 4, 3), generator=gen)).sum()
        if mode != "off":
            assert o_lp.dtype == torch.float32
            assert o_g is not None and o_g.dtype == torch.float32
        assert torch.isfinite(o_lp).all() and (o_g is None or torch.isfinite(o_g).all())
        for k in ("d", "logit_base", "logit_full"):
            assert info[k].dtype == torch.float32 and torch.isfinite(info[k]).all()
        loss.backward()
        assert r_bf.grad is not None and torch.isfinite(r_bf.grad).all()
        for p in m.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()


def test_empty_sequences_and_invalid_arguments() -> None:
    # Empty T=0 and B=0 shapes.
    for batch, seq_len in ((2, 0), (0, 3)):
        x_e = torch.zeros((batch, seq_len), dtype=torch.long)
        h_e = torch.zeros((batch, seq_len, 4))
        lp_e = torch.zeros((batch, seq_len, 5))
        g_e = torch.zeros((batch, seq_len, 2))
        f_e, lf_e, ls_e = split_mass(lp_e, x_e)
        assert f_e.shape == (batch, seq_len, 5) and lf_e.shape == (batch, seq_len, 1) and ls_e.shape == (batch, seq_len, 1)
        m = MassGate(hidden=4, mode="learn", strength=1.0)
        (o_lp, o_g, _), info = m(x_e, h_e, (lp_e, g_e, None), (lp_e, g_e, None))
        assert o_lp.shape == (batch, seq_len, 5) and o_g is not None and o_g.shape == (batch, seq_len, 2)
        assert info["d"].shape == (batch, seq_len, 1)

    # Invalid constructor arguments.
    for kw in (
        dict(hidden=0, mode="hold", strength=1.0),
        dict(hidden=True, mode="hold", strength=1.0),
        dict(hidden=4, mode="unknown", strength=1.0),
        dict(hidden=4, mode="hold", strength=-0.1),
        dict(hidden=4, mode="hold", strength=float("nan")),
        dict(hidden=4, mode="hold", strength=float("inf")),
        dict(hidden=4, mode="hold", strength=False),
    ):
        with pytest.raises(ValueError):
            MassGate(**kw)

    # Invalid split_mass / forward inputs.
    x = torch.zeros((2, 3), dtype=torch.long)
    h = torch.zeros((2, 3, 4))
    lp = F.log_softmax(torch.zeros((2, 3, 5)), dim=-1)
    g = torch.full((2, 3, 2), 0.5)
    m = MassGate(hidden=4, mode="hold")

    with pytest.raises(ValueError):
        split_mass(lp.long(), x)
    with pytest.raises(ValueError):
        split_mass(lp, x.int())
    with pytest.raises(ValueError):
        split_mass(lp[:, :2], x)
    with pytest.raises(ValueError):
        m(x, torch.zeros((2, 3, 5)), (lp, None, None), (lp, None, None))
    with pytest.raises(ValueError):
        m(x, h, (lp, g, None), (lp, None, None))
    with pytest.raises(ValueError):
        m(x, h, (lp, None, None), (lp[..., :4], None, None))
    with pytest.raises(ValueError):
        m(x, h, (lp, g), (lp, g, None))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        m(x, h, (lp, None, None), (lp, None, None), disable=(123,))  # type: ignore[arg-type]
