"""Standalone CPU unit tests for PersistentFeatures in persistent_features.py."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from persistent_features import PersistentFeatures

SMALL_KW = dict(vocab=24, dim=16, layers=1, heads=2, span=64, rank=8)


def _fp64_reference_norm_m(y: torch.Tensor, rate: torch.Tensor | None) -> torch.Tensor:
    """Direct FP64 time-loop reference for M[t, j] = sum_{i<=t} Y[i, j] * exp(-(t-i)*rate[j])."""
    y64 = y.detach().double()
    bsz, seq_len, width = y64.shape
    decay = (
        torch.ones((1, width), dtype=torch.float64)
        if rate is None
        else torch.exp(-rate.detach().double()).reshape(1, -1)
    )
    out = torch.empty_like(y64)
    acc = torch.zeros((bsz, width), dtype=torch.float64)
    for t in range(seq_len):
        acc = acc * decay + y64[:, t, :]
        out[:, t, :] = acc
    rms = torch.rsqrt(out.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return (out * rms).float()


def test_init_parameters_timescales_and_invalid_arms() -> None:
    m_full = PersistentFeatures("persist_flat_signed_full_dynamic_32_6_dense", **SMALL_KW)
    assert not hasattr(m_full, "operator_a")
    assert m_full.rate_theta is None and m_full.decay_rates() is None
    assert m_full.win.shape == (32, 6)
    assert m_full.wout.shape == (32, 6)
    assert m_full.route_r.shape == (4, 32)
    assert m_full.operator_both is not None and m_full.query_q is not None and m_full.query_k is not None

    m_eq = PersistentFeatures("persist_sig_relu_equal_static_40_8_gridpast1", **SMALL_KW)
    assert m_eq.rate_theta is not None and m_eq.rate_theta.shape == (1,)
    assert m_eq.query_write_a is not None and m_eq.query_write_b is not None
    assert torch.allclose(m_eq.decay_rates(), torch.tensor([1.0 / 64.0]), atol=1e-7)

    m_multi = PersistentFeatures("persist_gated_abs64_multi_dynamic_64_8_gridpast", **SMALL_KW)
    rates = m_multi.decay_rates()
    assert rates is not None and rates.shape == (64,)
    exp_taus = torch.exp(torch.linspace(math.log(18.0), math.log(384.0), 64))
    assert torch.allclose(1.0 / rates, exp_taus, rtol=1e-5, atol=1e-5)

    with pytest.raises(TypeError):
        PersistentFeatures(123, **SMALL_KW)  # type: ignore[arg-type]

    invalid = [
        "operator_gated_both_unit_4_8_gridpast1",
        "persist_gated_signed_full_dynamic_32_8",
        "persist_bad_signed_full_dynamic_32_8_dense",
        "persist_gated_bad_full_dynamic_32_8_dense",
        "persist_gated_signed_bad_dynamic_32_8_dense",
        "persist_gated_signed_full_bad_32_8_dense",
        "persist_gated_signed_full_dynamic_31_8_dense",
        "persist_gated_signed_full_dynamic_0_8_dense",
        "persist_gated_signed_full_dynamic_032_8_dense",
        "persist_gated_abs64_full_dynamic_48_8_dense",
        "persist_gated_signed_full_dynamic_32_0_dense",
        "persist_gated_signed_full_dynamic_32_08_dense",
        "persist_gated_signed_full_dynamic_32_8_grid1",
    ]
    for arm in invalid:
        with pytest.raises(ValueError):
            PersistentFeatures(arm, **SMALL_KW)


@pytest.mark.parametrize("timescale", ["full", "equal", "multi"])
@pytest.mark.parametrize("seq_len", [24, 512])
def test_build_state_matches_fp64_time_loop_up_to_512_and_stepwise_consistency(
    timescale: str, seq_len: int
) -> None:
    torch.manual_seed(101)
    width, dim_k = 48, 8
    arm = f"persist_gated_abs32_{timescale}_dynamic_{width}_{dim_k}_gridpast1"
    m = PersistentFeatures(arm, **SMALL_KW)
    if timescale != "full":
        # Push some rates close to the upper bound 1/16 to stress T=512 numerical stability.
        with torch.no_grad():
            if timescale == "equal":
                m.rate_theta.fill_(4.0)
            else:
                m.rate_theta[:8].fill_(6.0)
                m.rate_theta[-8:].fill_(-5.0)

    bsz = 2
    g = torch.Generator().manual_seed(17)
    d_in = torch.randn((bsz, seq_len, dim_k), generator=g) * 0.4
    u_in = torch.randn((bsz, seq_len, dim_k), generator=g)

    state = m.build_state(d_in, u_in, disable_set=())
    assert state.shape == (bsz, seq_len, dim_k + width) and state.dtype == torch.float32
    assert torch.isfinite(state).all()
    assert torch.equal(state[:, :, :dim_k], u_in)

    # Compare against direct FP64 Python time loop.
    pre = F.linear(d_in, m.win)
    y = m._apply_map(pre)
    ref_norm_m = _fp64_reference_norm_m(y, m.decay_rates())
    assert torch.allclose(state[:, :, dim_k:], ref_norm_m, atol=1e-5, rtol=1e-4)

    # Prefix causality: mutating future D leaves prefix bit-for-bit identical; truncating matches closely.
    cut = 13
    d_mut = d_in.clone()
    d_mut[:, cut:] = torch.randn((bsz, seq_len - cut, dim_k), generator=g) * 3.0
    state_mut = m.build_state(d_mut, u_in, disable_set=())
    assert torch.equal(state[:, :cut], state_mut[:, :cut])

    state_trunc = m.build_state(d_in[:, :cut], u_in[:, :cut], disable_set=())
    assert torch.allclose(state[:, :cut], state_trunc, atol=1e-5, rtol=1e-4)

    # Stepwise 2D revise matches 3D revise at selected positions.
    z = torch.randn((bsz, seq_len, m.vocab), generator=g)
    r = torch.softmax(torch.randn((bsz, seq_len, 5), generator=g), dim=-1)
    out_3d = m.revise(z, state, r)
    assert out_3d.shape == (bsz, seq_len, m.vocab) and out_3d.dtype == torch.float32
    for pos in (0, 7, seq_len - 1):
        out_2d = m.revise(z[:, pos], state[:, pos], r[:, pos])
        assert out_2d.shape == (bsz, m.vocab)
        assert torch.allclose(out_2d, out_3d[:, pos], atol=1e-5)


def test_sparse_maps_directions_and_disables() -> None:
    width, dim_k = 80, 8
    g = torch.Generator().manual_seed(33)
    d_one = torch.randn((2, 1, dim_k), generator=g)
    u_one = torch.randn((2, 1, dim_k), generator=g)

    for map_mode in ("signed", "relu", "abs32", "top32", "abs64"):
        torch.manual_seed(42)
        m = PersistentFeatures(f"persist_post_{map_mode}_full_dynamic_{width}_{dim_k}_dense", **SMALL_KW)
        pre = F.linear(d_one, m.win)  # [2, 1, W]
        state = m.build_state(d_one, u_one)
        n_feat = state[:, 0, dim_k:]  # [2, W] (T=1 -> positive scalar multiple of Y)

        if map_mode == "signed":
            assert (n_feat > 0).any() and (n_feat < 0).any()
            assert (n_feat != 0).sum(dim=-1).min().item() == width
        elif map_mode == "relu":
            assert (n_feat >= 0).all()
            assert torch.equal(n_feat > 0, pre[:, 0] > 0)
        elif map_mode in ("abs32", "abs64"):
            k = 32 if map_mode == "abs32" else 64
            assert (n_feat != 0).sum(dim=-1).tolist() == [k, k]
            assert (n_feat > 0).any() and (n_feat < 0).any()
            exp_idx = torch.topk(pre[:, 0].abs(), k=k, dim=-1).indices
            exp_y = torch.zeros_like(pre[:, 0]).scatter(-1, exp_idx, pre[:, 0].gather(-1, exp_idx))
            assert torch.equal(n_feat.sign(), exp_y.sign())
        else:  # "top32"
            assert (n_feat >= 0).all()
            assert (n_feat != 0).sum(dim=-1).max().item() <= 32

    # Explicitly test top32 when fewer than 32 entries are positive (must NOT keep negatives).
    m_top = PersistentFeatures(f"persist_post_top32_full_dynamic_{width}_{dim_k}_dense", **SMALL_KW)
    with torch.no_grad():
        m_top.win.zero_()
        m_top.win[:10, 0] = 1.0
        m_top.win[10:, 0] = -2.0
    d_few = torch.zeros((1, 1, dim_k))
    d_few[0, 0, 0] = 1.0
    st_few = m_top.build_state(d_few, torch.zeros((1, 1, dim_k)))
    nf_few = st_few[0, 0, dim_k:]
    assert (nf_few >= 0).all()
    assert int((nf_few > 0).sum().item()) == 10
    assert torch.all(nf_few[10:] == 0.0)

    # Disables: no_decay matches full (rate=0); no_features zeros M and leaves identity-u revise.
    d_seq = torch.randn((2, 16, dim_k), generator=g)
    u_seq = torch.randn((2, 16, dim_k), generator=g)
    z_seq = torch.randn((2, 16, SMALL_KW["vocab"]), generator=g)
    r_seq = torch.softmax(torch.randn((2, 16, 5), generator=g), dim=-1)

    m_multi = PersistentFeatures(f"persist_gated_abs32_multi_dynamic_{width}_{dim_k}_dense", **SMALL_KW)
    m_full = PersistentFeatures(f"persist_gated_abs32_full_dynamic_{width}_{dim_k}_dense", **SMALL_KW)
    with torch.no_grad():
        m_full.win.copy_(m_multi.win)
    st_nodecay = m_multi.build_state(d_seq, u_seq, disable_set={"no_decay"})
    st_full = m_full.build_state(d_seq, u_seq, disable_set=())
    assert torch.allclose(st_nodecay, st_full, atol=1e-6)

    st_nofeat = m_multi.build_state(d_seq, u_seq, disable_set={"no_features"})
    assert torch.all(st_nofeat[:, :, dim_k:] == 0.0)
    rev_nofeat = m_multi.revise(z_seq, st_nofeat, r_seq)
    mass = r_seq[..., 1:].sum(dim=-1, keepdim=True)
    expected_base = z_seq + 2.0 * torch.matmul(mass * u_seq, m_multi.salient_u.T)
    assert torch.allclose(rev_nofeat, expected_base, atol=1e-5)


def test_rate_differentiability_dynamic_vs_static_and_zero_mass_fallback() -> None:
    width, dim_k = 40, 8
    bsz, seq_len = 2, 18
    g = torch.Generator().manual_seed(71)

    # 1. Rate differentiability for equal and multi.
    for timescale in ("equal", "multi"):
        torch.manual_seed(80)
        m = PersistentFeatures(f"persist_gated_signed_{timescale}_dynamic_{width}_{dim_k}_gridpast1", **SMALL_KW)
        d_in = torch.randn((bsz, seq_len, dim_k), generator=g, requires_grad=True)
        u_in = torch.randn((bsz, seq_len, dim_k), generator=g, requires_grad=True)
        z_in = torch.randn((bsz, seq_len, m.vocab), generator=g, requires_grad=True)
        r_logits = torch.randn((bsz, seq_len, 5), generator=g, requires_grad=True)
        r_in = torch.softmax(r_logits, dim=-1)

        state = m.build_state(d_in, u_in, disable_set=())
        out = m.revise(z_in, state, r_in)
        loss = out.pow(2).mean()
        loss.backward()

        assert m.rate_theta is not None and m.rate_theta.grad is not None
        assert torch.isfinite(m.rate_theta.grad).all() and m.rate_theta.grad.abs().sum() > 0
        for p in (m.win, m.wout, m.route_r, m.salient_u, d_in, u_in, z_in, r_logits):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0

    # 2. Dynamic vs static distinguishability (same weights, same mass, different relative q).
    torch.manual_seed(91)
    m_dyn = PersistentFeatures(f"persist_gated_abs32_multi_dynamic_{width}_{dim_k}_dense", **SMALL_KW)
    m_sta = PersistentFeatures(f"persist_gated_abs32_multi_static_{width}_{dim_k}_dense", **SMALL_KW)
    with torch.no_grad():
        m_sta.load_state_dict(m_dyn.state_dict())

    d_in = torch.randn((bsz, seq_len, dim_k), generator=g)
    u_in = torch.randn((bsz, seq_len, dim_k), generator=g)
    z_in = torch.randn((bsz, seq_len, m_dyn.vocab), generator=g)
    state = m_dyn.build_state(d_in, u_in).detach()

    r_a = torch.zeros((bsz, seq_len, 5))
    r_a[..., 0] = 0.2
    r_a[..., 1] = 0.8
    r_b = torch.zeros((bsz, seq_len, 5))
    r_b[..., 0] = 0.2
    r_b[..., 2] = 0.8

    g_dyn_a = m_dyn.feature_gain(r_a)
    g_dyn_b = m_dyn.feature_gain(r_b)
    assert not torch.allclose(g_dyn_a, g_dyn_b, atol=1e-4)
    assert not torch.allclose(m_dyn.revise(z_in, state, r_a), m_dyn.revise(z_in, state, r_b), atol=1e-4)

    g_sta_a = m_sta.feature_gain(r_a)
    g_sta_b = m_sta.feature_gain(r_b)
    exp_static = 2.0 * torch.sigmoid(m_sta.route_r.mean(dim=0)).expand_as(g_sta_a)
    assert torch.allclose(g_sta_a, exp_static, atol=1e-6)
    assert torch.equal(g_sta_a, g_sta_b)
    assert torch.allclose(m_sta.revise(z_in, state, r_a), m_sta.revise(z_in, state, r_b), atol=1e-6)

    # Static mode still trains all 4 rows of route_r cleanly.
    m_sta.zero_grad(set_to_none=True)
    m_sta.revise(z_in, state, r_a).pow(2).mean().backward()
    assert m_sta.route_r.grad is not None and torch.isfinite(m_sta.route_r.grad).all()
    assert (m_sta.route_r.grad.abs().sum(dim=-1) > 0).all()

    # Zero-mass r[..., 1:] == 0 falls back to uniform q=0.25 with zero NaN in forward & backward.
    r_leaf = torch.zeros((bsz, 5), requires_grad=True)
    r_zero = torch.cat([torch.ones((bsz, 1)), r_leaf[:, 1:] * 0.0], dim=-1)
    g_zero = m_dyn.feature_gain(r_zero)
    assert torch.allclose(g_zero, exp_static[:, 0, :], atol=1e-6)
    g_zero.sum().backward()
    assert r_leaf.grad is not None and torch.isfinite(r_leaf.grad).all()
    assert torch.all(r_leaf.grad == 0.0)


def test_bf16_autocast_finiteness_and_invalid_runtime_inputs() -> None:
    width, dim_k = 48, 8
    bsz, seq_len = 2, 20
    g = torch.Generator().manual_seed(123)

    for arm in (
        f"persist_gated_abs32_multi_dynamic_{width}_{dim_k}_gridpast1",
        f"persist_post_top32_equal_static_{width}_{dim_k}_dense",
    ):
        torch.manual_seed(124)
        m = PersistentFeatures(arm, **SMALL_KW)
        d_in = torch.randn((bsz, seq_len, dim_k), generator=g)
        u_in = torch.randn((bsz, seq_len, dim_k), generator=g)
        z_in = torch.randn((bsz, seq_len, m.vocab), generator=g)
        r_in = torch.softmax(torch.randn((bsz, seq_len, 5), generator=g), dim=-1)

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            state = m.build_state(d_in, u_in, disable_set=())
            gain = m.feature_gain(r_in)
            out = m.revise(z_in, state, r_in)
            loss = out.pow(2).mean()
        loss.backward()

        assert state.dtype == torch.float32 and torch.isfinite(state).all()
        assert gain.dtype == torch.float32 and torch.isfinite(gain).all()
        assert out.dtype == torch.float32 and torch.isfinite(out).all()
        for p in (m.win, m.wout, m.route_r, m.salient_u, m.rate_theta):
            assert p is not None and p.grad is not None and torch.isfinite(p.grad).all()

    # Invalid runtime inputs rejected.
    m = PersistentFeatures(f"persist_gated_abs32_multi_dynamic_{width}_{dim_k}_dense", **SMALL_KW)
    d_ok = torch.zeros((2, 4, dim_k))
    u_ok = torch.zeros((2, 4, dim_k))
    st_ok = torch.zeros((2, 4, dim_k + width))
    z_ok = torch.zeros((2, 4, m.vocab))
    r_ok = torch.full((2, 4, 5), 0.2)

    with pytest.raises(ValueError):
        m.build_state(d_ok[0], u_ok[0])
    with pytest.raises(ValueError):
        m.build_state(d_ok, torch.zeros((2, 3, dim_k)))
    with pytest.raises(ValueError):
        m.build_state(torch.zeros((2, 4, dim_k + 1)), torch.zeros((2, 4, dim_k + 1)))
    with pytest.raises(ValueError):
        m.feature_gain(torch.zeros((2, 4, 4)))
    with pytest.raises(ValueError):
        m.feature_gain(torch.zeros((5,)))
    with pytest.raises(ValueError):
        m.revise(torch.zeros((2, 4, m.vocab + 1)), st_ok, r_ok)
    with pytest.raises(ValueError):
        m.revise(z_ok, torch.zeros((2, 4, dim_k)), r_ok)
    with pytest.raises(ValueError):
        m.revise(z_ok, st_ok, torch.zeros((2, 4, 4)))
