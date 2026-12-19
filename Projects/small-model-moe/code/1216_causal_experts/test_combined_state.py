"""CPU unit tests for SharedAndGrouped and combine_latent."""
from __future__ import annotations

import math
from typing import Iterable, Union

import pytest
import torch

from combined_state import SharedAndGrouped, combine_latent

ALL_POOLS = ("center", "raw", "tied", "none")
ALL_GATES = ("dynamic", "global", "fixed")
_RMS_EPS = 1e-5


def _rms_vec(v: torch.Tensor) -> torch.Tensor:
    return v / torch.sqrt(v.square().mean() + _RMS_EPS)


def _reference_loop_fp64(
    mod: SharedAndGrouped,
    h: torch.Tensor,
    tok: torch.Tensor,
    err: torch.Tensor,
    gamma: torch.Tensor,
    excess: torch.Tensor,
    event: torch.Tensor,
    disable: Union[str, Iterable[str]] = (),
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Independent per-position FP64 prefix-sum loop reference."""
    dis = {disable} if isinstance(disable, str) else set(disable)
    batch, seq_len, _ = h.shape
    experts = mod.experts
    width = mod.width

    h_d = h.to(torch.float64)
    tok_d = tok.to(torch.float64)
    err_d = err.to(torch.float64)
    gamma_d = gamma.detach().to(torch.float64)
    excess_d = excess.detach().to(torch.float64)
    event_d = event.to(torch.float64)

    slope_d = mod.slope.to(torch.float64)
    thresh_d = mod.threshold.to(torch.float64)
    kw_d = mod.keys.weight.to(torch.float64)
    kb_d = mod.keys.bias.to(torch.float64)
    beta_d = mod.beta.to(torch.float64)

    state_b, a_b, d_b, k_b, u_b, grp_b = [], [], [], [], [], []
    for b in range(batch):
        s_acc = torch.zeros(width, dtype=torch.float64)
        a_acc = torch.zeros((experts, width), dtype=torch.float64)
        k_sum = torch.zeros(experts, dtype=torch.float64)

        st_t, a_t, d_t, k_t, u_t, grp_t = [], [], [], [], [], []
        for t in range(seq_len):
            if t == 0:
                d_vec = err_d[b, 0]
            else:
                sig = (
                    torch.ones((), dtype=torch.float64)
                    if "unweighted" in dis
                    else torch.sigmoid(slope_d * (excess_d[b, t] - thresh_d))
                )
                d_vec = (gamma_d[b, t] * sig) * err_d[b, t]

            s_acc = s_acc + d_vec
            u_vec = _rms_vec(s_acc)

            h_prev = torch.zeros_like(h_d[b, 0]) if t == 0 else h_d[b, t - 1]
            b_feat = (h_prev + _rms_vec(tok_d[b, t])) / math.sqrt(2.0)
            k_vec = float(experts) * (b_feat @ kw_d.T + kb_d).softmax(dim=-1)
            if "equalwrite" in dis:
                k_vec = torch.ones_like(k_vec)
            if "rollwrite" in dis:
                k_vec = torch.roll(k_vec, shifts=1, dims=-1)

            a_acc = a_acc + k_vec.unsqueeze(-1) * d_vec.unsqueeze(0)
            k_sum = k_sum + k_vec

            if mod.pool == "center":
                if "equalwrite" in dis:
                    t_mat = torch.zeros((experts, width), dtype=torch.float64)
                else:
                    t_mat = a_acc - (k_sum / float(t + 1)).unsqueeze(-1) * s_acc.unsqueeze(0)
            elif mod.pool == "raw":
                t_mat = a_acc
            elif mod.pool == "tied":
                t_mat = k_vec.unsqueeze(-1) * s_acc.unsqueeze(0)
            else:
                t_mat = torch.zeros((experts, width), dtype=torch.float64)

            u_grp = t_mat / torch.sqrt(t_mat.square().mean() + _RMS_EPS)
            if "extras" in dis:
                u_grp = torch.zeros_like(u_grp)

            if mod.gate == "dynamic":
                a_val = torch.sigmoid(
                    (h_d[b, t] @ mod.mix_gate.weight.to(torch.float64).T).squeeze(0)
                    + mod.mix_gate.bias.to(torch.float64).squeeze(0)
                )
            elif mod.gate == "global":
                a_val = torch.sigmoid(mod.mix_logit.to(torch.float64).squeeze(0))
            else:
                a_val = torch.tensor(mod.initial, dtype=torch.float64)

            if "eventonly" in dis:
                a_val = torch.ones((), dtype=torch.float64)
            elif "contextonly" in dis:
                a_val = torch.zeros((), dtype=torch.float64)
            elif "fixedmix" in dis:
                a_val = torch.tensor(mod.initial, dtype=torch.float64)

            row0 = ((1.0 - a_val) * u_vec).unsqueeze(0)
            rows_e = a_val * event_d[b, t].unsqueeze(0) + (1.0 - a_val) * beta_d * u_grp
            st_t.append(torch.cat([row0, rows_e], dim=0))
            a_t.append(a_val.unsqueeze(0))
            d_t.append(d_vec)
            k_t.append(k_vec)
            u_t.append(u_vec)
            grp_t.append(u_grp)

        state_b.append(torch.stack(st_t, dim=0))
        a_b.append(torch.stack(a_t, dim=0))
        d_b.append(torch.stack(d_t, dim=0))
        k_b.append(torch.stack(k_t, dim=0))
        u_b.append(torch.stack(u_t, dim=0))
        grp_b.append(torch.stack(grp_t, dim=0))

    info = {
        "a": torch.stack(a_b, dim=0),
        "D": torch.stack(d_b, dim=0),
        "keys": torch.stack(k_b, dim=0),
        "u": torch.stack(u_b, dim=0),
        "grouped": torch.stack(grp_b, dim=0),
    }
    return torch.stack(state_b, dim=0), info


def _reference_combine_latent_fp64(
    state: torch.Tensor,
    r: torch.Tensor,
    matrices: torch.Tensor,
) -> torch.Tensor:
    """Explicit loop reference for combine_latent in FP64."""
    lead = state.shape[:-2]
    n_lead = math.prod(lead) if lead else 1
    experts, width, _ = matrices.shape
    s_d = state.to(torch.float64).reshape(n_lead, 1 + experts, width)
    r_d = r.to(torch.float64).reshape(n_lead, 1 + experts)
    m_d = matrices.to(torch.float64)

    rows = []
    for n in range(n_lead):
        acc = r_d[n, 1:].sum() * s_d[n, 0]
        for e in range(experts):
            acc = acc + r_d[n, e + 1] * (s_d[n, e + 1] @ m_d[e])
        rows.append(acc)
    return torch.stack(rows, dim=0).reshape(*lead, width)


def _make_inputs(
    batch: int,
    seq_len: int,
    hidden: int,
    width: int,
    seed: int,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator().manual_seed(seed)
    h = torch.randn((batch, seq_len, hidden), generator=gen, dtype=dtype)
    tok = torch.randn((batch, seq_len, hidden), generator=gen, dtype=dtype)
    err = torch.randn((batch, seq_len, width), generator=gen, dtype=dtype)
    gamma = torch.rand((batch, seq_len), generator=gen, dtype=dtype)
    excess = torch.randn((batch, seq_len), generator=gen, dtype=dtype) * 2.0 + 1.0
    event = torch.randn((batch, seq_len, width), generator=gen, dtype=dtype)
    return h, tok, err, gamma, excess, event


def test_init_parity_across_gates_and_stateless_forward() -> None:
    h, tok, err, gamma, excess, event = _make_inputs(2, 4, 8, 6, seed=7)
    for initial in (0.25, 0.7):
        a_by_gate = {}
        for gate in ALL_GATES:
            torch.manual_seed(19)
            m = SharedAndGrouped(hidden=8, experts=4, width=6, pool="center", gate=gate, initial=initial)
            assert math.isclose(m.slope.item(), 2.0, abs_tol=1e-7)
            assert math.isclose(m.threshold.item(), 1.5, abs_tol=1e-7)
            assert math.isclose(m.beta.item(), 0.1, abs_tol=1e-7)
            assert torch.equal(m.keys.bias, torch.zeros(4))
            assert dict(m.named_buffers()) == {}
            if gate == "dynamic":
                assert torch.equal(m.mix_gate.weight, torch.zeros(1, 8))
            elif gate == "global":
                assert m.mix_logit.shape == (1,)
            state1, info1 = m(h, tok, err, gamma, excess, event)
            a_by_gate[gate] = info1["a"]
            assert torch.allclose(info1["a"], torch.full((2, 4, 1), initial, dtype=torch.float64), atol=1e-6)

            # Calling on a different sequence length must not leave cached state behind.
            h2, tok2, err2, g2, ex2, ev2 = _make_inputs(1, 2, 8, 6, seed=99)
            _ = m(h2, tok2, err2, g2, ex2, ev2)
            state2, info2 = m(h, tok, err, gamma, excess, event)
            assert torch.equal(state1, state2)
            for k in info1:
                assert torch.equal(info1[k], info2[k])

        assert torch.allclose(a_by_gate["dynamic"], a_by_gate["global"], atol=1e-6)
        assert torch.allclose(a_by_gate["dynamic"], a_by_gate["fixed"], atol=1e-6)


@pytest.mark.parametrize("pool", ALL_POOLS)
@pytest.mark.parametrize("gate", ALL_GATES)
def test_prefix_loop_equivalence_and_combine_latent(pool: str, gate: str) -> None:
    torch.manual_seed(42)
    batch, seq_len, hidden, experts, width = 2, 5, 8, 4, 6
    mod = SharedAndGrouped(hidden=hidden, experts=experts, width=width, pool=pool, gate=gate, initial=0.35)
    # Perturb mix_gate weight for dynamic gate so a varies across tokens.
    if gate == "dynamic":
        with torch.no_grad():
            mod.mix_gate.weight.copy_(torch.randn_like(mod.mix_gate.weight) * 0.4)

    h, tok, err, gamma, excess, event = _make_inputs(batch, seq_len, hidden, width, seed=101, dtype=torch.float64)
    state, info = mod(h, tok, err, gamma, excess, event)
    ref_state, ref_info = _reference_loop_fp64(mod, h, tok, err, gamma, excess, event)

    assert state.shape == (batch, seq_len, 1 + experts, width) and state.dtype == torch.float64
    assert info["a"].shape == (batch, seq_len, 1)
    assert info["D"].shape == (batch, seq_len, width)
    assert info["keys"].shape == (batch, seq_len, experts)
    assert info["u"].shape == (batch, seq_len, width)
    assert info["grouped"].shape == (batch, seq_len, experts, width)

    assert torch.allclose(state, ref_state, atol=1e-12, rtol=1e-12)
    for k in ("a", "D", "keys", "u", "grouped"):
        assert torch.allclose(info[k], ref_info[k], atol=1e-12, rtol=1e-12)

    # FP32 inputs match FP64 reference.
    st32, info32 = mod(h.float(), tok.float(), err.float(), gamma.float(), excess.float(), event.float())
    assert st32.dtype == torch.float32
    assert torch.allclose(st32, ref_state.float(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(info32["grouped"], ref_info["grouped"].float(), atol=1e-5, rtol=1e-5)

    # combine_latent with signed (negative) expert weights and skip gate r[..., 0].
    gen = torch.Generator().manual_seed(102)
    r = torch.randn((batch, seq_len, 1 + experts), generator=gen, dtype=torch.float64)
    mats = torch.randn((experts, width, width), generator=gen, dtype=torch.float64)
    out = combine_latent(state, r, mats)
    ref_out = _reference_combine_latent_fp64(state, r, mats)
    assert out.shape == (batch, seq_len, width) and out.dtype == torch.float64
    assert torch.allclose(out, ref_out, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("pool", ALL_POOLS)
@pytest.mark.parametrize("gate", ALL_GATES)
def test_eventonly_a1_matches_original_event_path(pool: str, gate: str) -> None:
    torch.manual_seed(77)
    batch, seq_len, hidden, experts, width = 2, 6, 8, 4, 5
    mod = SharedAndGrouped(hidden=hidden, experts=experts, width=width, pool=pool, gate=gate, initial=0.4)
    h, tok, err, gamma, excess, event = _make_inputs(batch, seq_len, hidden, width, seed=202, dtype=torch.float64)

    state, info = mod(h, tok, err, gamma, excess, event, disable="eventonly")
    assert torch.equal(info["a"], torch.ones((batch, seq_len, 1), dtype=torch.float64))
    assert torch.equal(state[..., 0, :], torch.zeros((batch, seq_len, width), dtype=torch.float64))
    assert torch.equal(state[..., 1:, :], event.unsqueeze(-2).expand(batch, seq_len, experts, width))

    gen = torch.Generator().manual_seed(203)
    r = torch.randn((batch, seq_len, 1 + experts), generator=gen, dtype=torch.float64)
    mats = torch.randn((experts, width, width), generator=gen, dtype=torch.float64)
    combined = combine_latent(state, r, mats)

    # Original event path: sum_e r[e + 1] * (event @ matrices[e]).
    orig_event_out = torch.zeros((batch, seq_len, width), dtype=torch.float64)
    for e in range(experts):
        orig_event_out = orig_event_out + r[..., e + 1 : e + 2] * (event @ mats[e])
    assert torch.allclose(combined, orig_event_out, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("pool", ALL_POOLS)
@pytest.mark.parametrize("gate", ALL_GATES)
def test_strict_causality_future_tampering(pool: str, gate: str) -> None:
    torch.manual_seed(88)
    batch, seq_len, hidden, experts, width = 2, 6, 6, 4, 5
    mod = SharedAndGrouped(hidden=hidden, experts=experts, width=width, pool=pool, gate=gate, initial=0.3)
    if gate == "dynamic":
        with torch.no_grad():
            mod.mix_gate.weight.fill_(0.25)

    h, tok, err, gamma, excess, event = _make_inputs(batch, seq_len, hidden, width, seed=303, dtype=torch.float64)
    h2, tok2, err2, g2, ex2, ev2 = [t.clone() for t in (h, tok, err, gamma, excess, event)]
    t_cut = 3
    gen = torch.Generator().manual_seed(304)
    h2[:, t_cut:] = torch.randn((batch, seq_len - t_cut, hidden), generator=gen, dtype=torch.float64)
    tok2[:, t_cut:] = torch.randn((batch, seq_len - t_cut, hidden), generator=gen, dtype=torch.float64)
    err2[:, t_cut:] = torch.randn((batch, seq_len - t_cut, width), generator=gen, dtype=torch.float64)
    g2[:, t_cut:] = torch.rand((batch, seq_len - t_cut), generator=gen, dtype=torch.float64)
    ex2[:, t_cut:] = torch.randn((batch, seq_len - t_cut), generator=gen, dtype=torch.float64)
    ev2[:, t_cut:] = torch.randn((batch, seq_len - t_cut, width), generator=gen, dtype=torch.float64)

    st1, info1 = mod(h, tok, err, gamma, excess, event)
    st2, info2 = mod(h2, tok2, err2, g2, ex2, ev2)
    assert torch.equal(st1[:, :t_cut], st2[:, :t_cut])
    for k in ("a", "D", "keys", "u", "grouped"):
        assert torch.equal(info1[k][:, :t_cut], info2[k][:, :t_cut])


def test_all_disable_flags_and_unrelated_flags() -> None:
    torch.manual_seed(99)
    batch, seq_len, hidden, experts, width = 2, 5, 6, 4, 5
    h, tok, err, gamma, excess, event = _make_inputs(batch, seq_len, hidden, width, seed=404, dtype=torch.float64)

    for pool in ALL_POOLS:
        mod = SharedAndGrouped(hidden=hidden, experts=experts, width=width, pool=pool, gate="dynamic", initial=0.3)
        with torch.no_grad():
            mod.mix_gate.weight.fill_(0.5)
            mod.mix_gate.bias.fill_(0.2)

        # Unrelated flag behaves identically to empty disable.
        s_base, i_base = mod(h, tok, err, gamma, excess, event, disable=())
        s_other, i_other = mod(h, tok, err, gamma, excess, event, disable=("unrelated",))
        assert torch.equal(s_base, s_other)
        for k in i_base:
            assert torch.equal(i_base[k], i_other[k])

        for dis in (
            "equalwrite",
            "rollwrite",
            "extras",
            "eventonly",
            "contextonly",
            "fixedmix",
            "unweighted",
            ("equalwrite", "unweighted"),
            ("rollwrite", "contextonly"),
        ):
            st, info = mod(h, tok, err, gamma, excess, event, disable=dis)
            ref_st, ref_info = _reference_loop_fp64(mod, h, tok, err, gamma, excess, event, disable=dis)
            assert torch.allclose(st, ref_st, atol=1e-12, rtol=1e-12)
            for k in ("a", "D", "keys", "u", "grouped"):
                assert torch.allclose(info[k], ref_info[k], atol=1e-12, rtol=1e-12)

            if dis == "equalwrite" and pool == "center":
                assert torch.equal(info["grouped"], torch.zeros_like(info["grouped"]))
            if dis == "equalwrite" and pool == "tied":
                assert torch.allclose(info["grouped"], info["u"].unsqueeze(-2).expand_as(info["grouped"]), atol=1e-12)
            if dis == "extras":
                assert torch.equal(info["grouped"], torch.zeros_like(info["grouped"]))
            if dis == "unweighted":
                assert torch.equal(info["D"][:, 0], err[:, 0])
                assert torch.allclose(info["D"][:, 1:], gamma[:, 1:].unsqueeze(-1) * err[:, 1:], atol=1e-12)


@pytest.mark.parametrize("pool", ALL_POOLS)
@pytest.mark.parametrize("gate", ALL_GATES)
def test_gradients_detached_inputs_and_fp64_autograd_parity(pool: str, gate: str) -> None:
    torch.manual_seed(505)
    batch, seq_len, hidden, experts, width = 2, 4, 6, 4, 5
    mod = SharedAndGrouped(hidden=hidden, experts=experts, width=width, pool=pool, gate=gate, initial=0.35)
    mod_ref = SharedAndGrouped(hidden=hidden, experts=experts, width=width, pool=pool, gate=gate, initial=0.35)
    mod_ref.load_state_dict(mod.state_dict())

    h0, tok0, err0, gamma0, excess0, event0 = _make_inputs(batch, seq_len, hidden, width, seed=506, dtype=torch.float64)
    gen = torch.Generator().manual_seed(507)
    r0 = torch.randn((batch, seq_len, 1 + experts), generator=gen, dtype=torch.float64)
    m0 = torch.randn((experts, width, width), generator=gen, dtype=torch.float64)
    w_loss = torch.randn((batch, seq_len, width), generator=gen, dtype=torch.float64)

    h, tok, err, gamma, excess, event = [t.clone().requires_grad_(True) for t in (h0, tok0, err0, gamma0, excess0, event0)]
    r = r0.clone().requires_grad_(True)
    mats = m0.clone().requires_grad_(True)
    st, _ = mod(h, tok, err, gamma, excess, event)
    out = combine_latent(st, r, mats)
    (out * w_loss).sum().backward()

    hr, tokr, errr, gammar, excessr, eventr = [t.clone().requires_grad_(True) for t in (h0, tok0, err0, gamma0, excess0, event0)]
    rr = r0.clone().requires_grad_(True)
    matsr = m0.clone().requires_grad_(True)
    str_ref, _ = _reference_loop_fp64(mod_ref, hr, tokr, errr, gammar, excessr, eventr)
    outr = _reference_combine_latent_fp64(str_ref, rr, matsr)
    (outr * w_loss).sum().backward()

    # gamma and excess must be explicitly detached.
    assert gamma.grad is None and excess.grad is None
    # Skip gate r[..., 0] does not contribute.
    assert r.grad is not None and torch.equal(r.grad[..., 0], torch.zeros_like(r.grad[..., 0]))
    assert torch.allclose(r.grad, rr.grad, atol=1e-10)
    assert mats.grad is not None and torch.allclose(mats.grad, matsr.grad, atol=1e-10)
    assert err.grad is not None and torch.allclose(err.grad, errr.grad, atol=1e-10)
    assert event.grad is not None and torch.allclose(event.grad, eventr.grad, atol=1e-10)

    # Every parameter must receive an explicit finite grad (zero tensor, never None, for unused pool='none').
    for (name, p), (_, pr) in zip(mod.named_parameters(), mod_ref.named_parameters()):
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Invalid grad for {pool}/{gate}/{name}"
        if pool == "none" and name in ("keys.weight", "keys.bias", "beta"):
            assert p.grad.abs().max() == 0.0
        else:
            assert p.grad.abs().max() > 0.0, f"Expected non-zero grad for {pool}/{gate}/{name}"
            assert pr.grad is not None and torch.allclose(p.grad, pr.grad, atol=1e-6, rtol=1e-5)

    # Even under disabling flags, all parameters retain explicit finite gradients (never None).
    for dis in ("eventonly", "contextonly", "equalwrite", "extras", "unweighted"):
        mod.zero_grad(set_to_none=True)
        sd, _ = mod(h0, tok0, err0, gamma0, excess0, event0, disable=dis)
        (combine_latent(sd, r0, m0) * w_loss).sum().backward()
        for name, p in mod.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing grad under {dis}: {name}"


def test_t1_bf16_autocast_and_combine_latent_edge_shapes() -> None:
    # 1. T=1 across all pool and gate modes.
    for pool in ALL_POOLS:
        for gate in ALL_GATES:
            mod = SharedAndGrouped(hidden=6, experts=4, width=5, pool=pool, gate=gate, initial=0.4)
            h, tok, err, gamma, excess, event = _make_inputs(2, 1, 6, 5, seed=601, dtype=torch.float32)
            st, info = mod(h, tok, err, gamma, excess, event)
            assert st.shape == (2, 1, 5, 5) and torch.isfinite(st).all()
            assert torch.equal(info["D"][:, 0], err[:, 0])
            if pool == "center":
                assert torch.equal(info["grouped"], torch.zeros_like(info["grouped"]))
            st.sum().backward()
            for name, p in mod.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"T=1 grad fail: {pool}/{gate}/{name}"

    # 2. CPU BF16 autocast with BF16 inputs -> FP32 finite outputs and finite grads.
    gen = torch.Generator().manual_seed(602)
    for pool in ALL_POOLS:
        for gate in ALL_GATES:
            mod = SharedAndGrouped(hidden=6, experts=4, width=5, pool=pool, gate=gate, initial=0.3)
            h, tok, err, gamma, excess, event = [
                t.to(torch.bfloat16).requires_grad_(True)
                for t in _make_inputs(2, 4, 6, 5, seed=603, dtype=torch.float32)
            ]
            r = torch.randn((2, 4, 5), generator=gen).to(torch.bfloat16).requires_grad_(True)
            mats = torch.randn((4, 5, 5), generator=gen).to(torch.bfloat16).requires_grad_(True)
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                st, info = mod(h, tok, err, gamma, excess, event)
                out = combine_latent(st, r, mats)
                loss = (out * torch.randn((2, 4, 5), generator=gen)).sum()
            assert st.dtype == torch.float32 and torch.isfinite(st).all()
            assert out.dtype == torch.float32 and torch.isfinite(out).all()
            for k in ("a", "D", "keys", "u", "grouped"):
                assert info[k].dtype == torch.float32 and torch.isfinite(info[k]).all()
            loss.backward()
            assert gamma.grad is None and excess.grad is None
            for name, p in mod.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"BF16 grad fail: {pool}/{gate}/{name}"

    # 3. combine_latent arbitrary leading shapes (0D, 1D, 2D, empty) and skip invariance.
    mats = torch.randn((3, 4, 4), generator=gen, dtype=torch.float64)
    for lead in ((), (2,), (2, 3), (0, 3)):
        st = torch.randn((*lead, 4, 4), generator=gen, dtype=torch.float64)
        r1 = torch.randn((*lead, 4), generator=gen, dtype=torch.float64)
        r2 = r1.clone()
        r2[..., 0] = r2[..., 0] + 10.0
        y1 = combine_latent(st, r1, mats)
        y2 = combine_latent(st, r2, mats)
        assert y1.shape == (*lead, 4) and torch.equal(y1, y2)
        if math.prod(lead) > 0 if lead else True:
            assert torch.allclose(y1, _reference_combine_latent_fp64(st, r1, mats), atol=1e-12)


def test_invalid_arguments_raise() -> None:
    for kw in (
        dict(hidden=0, experts=4, width=5, pool="center", gate="dynamic", initial=0.3),
        dict(hidden=6, experts=0, width=5, pool="center", gate="dynamic", initial=0.3),
        dict(hidden=6, experts=4, width=0, pool="center", gate="dynamic", initial=0.3),
        dict(hidden=6, experts=4, width=5, pool="bad", gate="dynamic", initial=0.3),
        dict(hidden=6, experts=4, width=5, pool="center", gate="bad", initial=0.3),
        dict(hidden=6, experts=4, width=5, pool="center", gate="dynamic", initial=0.0),
        dict(hidden=6, experts=4, width=5, pool="center", gate="dynamic", initial=1.0),
        dict(hidden=6, experts=4, width=5, pool="center", gate="dynamic", initial=float("nan")),
        dict(hidden=True, experts=4, width=5, pool="center", gate="dynamic", initial=0.3),
    ):
        with pytest.raises(ValueError):
            SharedAndGrouped(**kw)

    mod = SharedAndGrouped(hidden=6, experts=4, width=5, pool="center", gate="dynamic", initial=0.3)
    h, tok, err, gamma, excess, event = _make_inputs(2, 3, 6, 5, seed=701, dtype=torch.float32)

    with pytest.raises(ValueError):
        mod(h[:, :0], tok[:, :0], err[:, :0], gamma[:, :0], excess[:, :0], event[:, :0])
    with pytest.raises(ValueError):
        mod(h, tok[..., :5], err, gamma, excess, event)
    with pytest.raises(ValueError):
        mod(h, tok, err, gamma, excess, event, disable=("eventonly", "contextonly"))
    with pytest.raises(TypeError):
        mod(h, tok, err, gamma, excess, event, disable=(123,))  # type: ignore[arg-type]

    st, _ = mod(h, tok, err, gamma, excess, event)
    r = torch.randn(2, 3, 5)
    mats = torch.randn(4, 5, 5)
    with pytest.raises(ValueError):
        combine_latent(st, r[..., :4], mats)
    with pytest.raises(ValueError):
        combine_latent(st, r, torch.randn(4, 5, 4))
    with pytest.raises(ValueError):
        combine_latent(st.long(), r, mats)
