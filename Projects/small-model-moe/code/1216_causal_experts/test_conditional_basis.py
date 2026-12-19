"""CPU unit tests for ConditionalBasis task-conditional high-dimensional selection."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from basis_operator import BasisOperator
from conditional_basis import ConditionalBasis, parse_cond_arm

SMALL_KW = dict(vocab=29, dim=32, layers=2, heads=4, span=16, rank=16)
ALL_MODES = ("pre", "post", "flatpre", "flatpost", "centerpost")
ALL_ACTS = ("linear", "relu", "silu", "top16", "top32", "abs32")


def _sample_xy(
    batch: int, seq_len: int, vocab: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    return x, y


def test_parser_init_parity_pre_equals_basis_only_and_innovation_reuse() -> None:
    assert parse_cond_arm("cond_sig_err_post_top32_4_256_128_gridpast1") == (
        "sig",
        "err",
        "post",
        "top32",
        4,
        256,
        128,
        "gridpast1",
    )

    with pytest.raises(TypeError):
        parse_cond_arm(123)  # type: ignore[arg-type]

    for bad in (
        "basis_gated_both_only_top32_4_48_16_gridpast1",
        "cond_bad_err_post_top32_4_48_16_gridpast1",
        "cond_sig_bad_post_top32_4_48_16_gridpast1",
        "cond_sig_err_bad_top32_4_48_16_gridpast1",
        "cond_sig_err_post_bad_4_48_16_gridpast1",
        "cond_sig_err_post_top32_0_48_16_gridpast1",
        "cond_sig_err_post_top32_4_048_16_gridpast1",
        "cond_sig_err_post_top32_4_48_0_gridpast1",
        "cond_sig_err_post_top32_4_48_16_badsub",
        "cond_sig_err_post_top32_4_48_16",
    ):
        with pytest.raises(ValueError):
            ConditionalBasis(bad, **SMALL_KW)

    # Exact RNG / parameter parity with BasisOperator(..., mode='only') and identical predictions for pre.
    torch.manual_seed(101)
    m_only = BasisOperator("basis_gated_both_only_top32_4_48_16_gridpast1", **SMALL_KW).eval()
    ref_sd = m_only.state_dict()

    for mode in ALL_MODES:
        torch.manual_seed(101)
        mc = ConditionalBasis(f"cond_sig_err_{mode}_top32_4_48_16_gridpast1", **SMALL_KW).eval()
        assert mc.cond_mode == mode and mc.innovation_gate == "sig" and mc.innovation_content == "err"
        assert list(mc.state_dict().keys()) == list(ref_sd.keys())
        for k, v in ref_sd.items():
            assert torch.equal(mc.state_dict()[k], v), f"Init mismatch on {k} ({mode})"

    torch.manual_seed(101)
    m_pre = ConditionalBasis("cond_sig_err_pre_top32_4_48_16_gridpast1", **SMALL_KW).eval()
    x, _ = _sample_xy(2, 9, SMALL_KW["vocab"], seed=11)
    with torch.no_grad():
        _, rev_only, info_only = m_only.traces(x)
        _, rev_pre, info_pre = m_pre.traces(x)
    assert torch.equal(rev_pre[0], rev_only[0])
    assert torch.equal(info_pre["u"], info_only["u"])
    assert torch.equal(info_pre["r"], info_only["r"])

    # Innovation.innovation reuse: non-sig/err gate & content (free adds expect=1.0).
    torch.manual_seed(102)
    m_free = ConditionalBasis("cond_lift_free_post_top32_4_48_16_gridpast1", **SMALL_KW)
    assert hasattr(m_free, "expect") and torch.equal(m_free.expect.detach(), torch.ones(()))
    with torch.no_grad():
        m_free.query_write_a.fill_(0.5)
        m_free.expect.fill_(0.3)
        m_free.eval()
        _, rev_free, info_free = m_free.traces(x)
        _, rev_plain, info_plain = m_free.traces(x, disable=("plainwrite",))
    assert torch.isfinite(rev_free[0]).all()
    assert torch.isfinite(info_free["u"]).all() and torch.isfinite(info_free["r"]).all()
    assert not torch.allclose(info_free["u"], info_plain["u"], atol=1e-6)
    assert not torch.allclose(rev_free[0], rev_plain[0], atol=1e-6)
    m_free.train()
    m_free.zero_grad(set_to_none=True)
    x_tr, y_tr = _sample_xy(2, 8, SMALL_KW["vocab"], seed=12)
    m_free(x_tr, y_tr).mean().backward()
    assert m_free.expect.grad is not None and torch.isfinite(m_free.expect.grad).all()


@pytest.mark.parametrize("act", ["top16", "top32", "abs32"])
def test_hand_constructed_post_reselection_signs_and_scaling(act: str) -> None:
    # M = 48 > k so pre vs post select strictly disjoint active support sets.
    dim_m = 48
    k_eff = 16 if act == "top16" else 32
    torch.manual_seed(201)
    m_pre = ConditionalBasis(f"cond_sig_err_pre_{act}_4_{dim_m}_16_dense", **SMALL_KW).eval()
    m_post = ConditionalBasis(f"cond_sig_err_post_{act}_4_{dim_m}_16_dense", **SMALL_KW).eval()

    with torch.no_grad():
        # Craft u = e_0 (first coordinate 1.0, rest 0.0) so pre_act = basis_a.weight[:, 0].
        m_pre.basis_a.weight.zero_()
        # Coords 0..15 (and 32..47 for k=32) have larger magnitude so pre drops 16..31.
        m_pre.basis_a.weight[:16, 0] = -5.0 if act == "abs32" else 5.0
        if act == "top16":
            m_pre.basis_a.weight[16:32, 0] = 1.0
            m_pre.basis_a.weight[32:48, 0] = -9.0
        elif act == "top32":
            m_pre.basis_a.weight[16:32, 0] = 1.0
            m_pre.basis_a.weight[32:48, 0] = 3.0
        else:  # "abs32"
            m_pre.basis_a.weight[16:32, 0] = torch.where(
                torch.arange(16) % 2 == 0, torch.tensor(-1.5), torch.tensor(1.5)
            )
            m_pre.basis_a.weight[32:48, 0] = 3.0

        # Craft basis_g so expert 0 gives coeff = 0 on coords 0..15 (and 32..47),
        # and large signed coeff (-8 / +8) on coords 16..31!
        m_pre.basis_g.zero_()
        signs = torch.where(torch.arange(16) % 2 == 0, torch.tensor(-8.0), torch.tensor(8.0))
        m_pre.basis_g[0, 16:32] = signs
        m_pre.basis_d.weight.normal_(0.0, 0.25)
        m_post.load_state_dict(m_pre.state_dict(), strict=True)

    u = torch.zeros(1, 1, 16)
    u[0, 0, 0] = 1.0
    r = torch.tensor([[[0.2, 0.8, 0.0, 0.0, 0.0]]])  # only expert 0 active, mass = 0.8

    with torch.no_grad():
        f_pre = m_pre.factors(u, r)
        f_post = m_post.factors(u, r)

    # pre selected zero-coeff coords -> code * coeff == 0 -> mixed == mass * u.
    assert torch.allclose(f_pre["code"] * f_pre["coeff"], torch.zeros(1, 1, dim_m), atol=1e-6)
    assert torch.allclose(f_pre["mixed"], 0.8 * u, atol=1e-6)

    # post selected coords 16..31 by |h * coeff|, preserving signs and sqrt(M / k_eff) scaling!
    scale = math.sqrt(dim_m / k_eff)
    expected_h = m_post.basis_a.weight[16:32, 0]
    expected_coeff = 0.8 * m_post.basis_g[0]
    assert torch.allclose(f_post["coeff"][0, 0], expected_coeff, atol=1e-6)
    assert torch.allclose(f_post["code"][0, 0, 16:32], expected_h * scale, atol=1e-6)
    if act == "abs32":
        assert (f_post["code"][0, 0, 16:32] < 0.0).any() and (f_post["code"][0, 0, 16:32] > 0.0).any()
    expected_prod = torch.zeros(1, 1, dim_m)
    expected_prod[0, 0, 16:32] = expected_h * scale * expected_coeff[16:32]
    expected_mixed = 0.8 * u + m_post.basis_d(expected_prod)
    assert torch.allclose(f_post["mixed"], expected_mixed, atol=1e-6)
    assert not torch.allclose(f_post["mixed"], f_pre["mixed"], atol=1e-3)

    # Non-top/non-abs acts (linear, relu, silu) do NOT truncate or scale -> post == pre.
    for dense_act in ("linear", "relu", "silu"):
        torch.manual_seed(205)
        mp1 = ConditionalBasis(f"cond_sig_err_pre_{dense_act}_4_48_16_dense", **SMALL_KW).eval()
        torch.manual_seed(205)
        mp2 = ConditionalBasis(f"cond_sig_err_post_{dense_act}_4_48_16_dense", **SMALL_KW).eval()
        u_r = torch.randn(2, 4, 16)
        r_r = torch.softmax(torch.randn(2, 4, 5), dim=-1)
        with torch.no_grad():
            a1, a2 = mp1.factors(u_r, r_r), mp2.factors(u_r, r_r)
        for k in ("mass", "code", "coeff", "mixed"):
            assert torch.allclose(a1[k], a2[k], atol=1e-6)

    # Small M < k boundary (M = 12 with top16 / top32 / abs32): no crash, scale = 1.0.
    for sp_act in ("top16", "top32", "abs32"):
        ms = ConditionalBasis(f"cond_sig_err_post_{sp_act}_4_12_16_dense", **SMALL_KW).eval()
        u_s = torch.randn(2, 16)
        r_s = torch.softmax(torch.randn(2, 5), dim=-1)
        with torch.no_grad():
            fs = ms.factors(u_s, r_s)
        pre_s = ms.basis_a(u_s)
        exp_h = pre_s if sp_act == "abs32" else F.relu(pre_s)
        assert torch.allclose(fs["code"], exp_h, atol=1e-6)


def test_flat_center_zero_mass_close_gate_and_2d_3d() -> None:
    torch.manual_seed(301)
    mods = {}
    for mode in ALL_MODES:
        torch.manual_seed(301)
        mods[mode] = ConditionalBasis(
            f"cond_sig_err_{mode}_top16_4_48_16_gridpast1", **SMALL_KW
        ).eval()
    with torch.no_grad():
        mods["pre"].basis_g.mul_(4.0)
        mods["pre"].basis_a.weight.mul_(3.0)
        mods["pre"].basis_d.weight.mul_(3.0)
        mods["pre"].operator_both.weight.normal_(0.0, 0.3)
    sd = mods["pre"].state_dict()
    for mode in ALL_MODES[1:]:
        mods[mode].load_state_dict(sd, strict=True)

    gen = torch.Generator().manual_seed(31)
    z3 = torch.randn(2, 6, SMALL_KW["vocab"], generator=gen)
    u3 = torch.randn(2, 6, 16, generator=gen)
    r3 = torch.softmax(torch.randn(2, 6, 5, generator=gen) * 2.0, dim=-1)
    mass = r3[..., 1:].sum(dim=-1, keepdim=True)
    r_unif = torch.cat([r3[..., :1], (mass / 4.0).expand_as(r3[..., 1:])], dim=-1)
    r_zero = torch.zeros_like(r3)
    r_zero[..., 0] = 1.0

    with torch.no_grad():
        # flatpre == pre(r_unif); flatpost == post(r_unif).
        assert torch.allclose(mods["flatpre"].revise(z3, u3, r3), mods["pre"].revise(z3, u3, r_unif), atol=1e-6)
        assert torch.allclose(mods["flatpost"].revise(z3, u3, r3), mods["post"].revise(z3, u3, r_unif), atol=1e-6)

        # centerpost with uniform r has coeff == 0 and mixed == mass * u.
        fc_unif = mods["centerpost"].factors(u3, r_unif)
        assert torch.allclose(fc_unif["coeff"], torch.zeros_like(fc_unif["coeff"]), atol=1e-6)
        assert torch.allclose(fc_unif["mixed"], mass * u3, atol=1e-6)

        # centerpost with non-uniform r matches manual centered G and differs from post.
        fc_nu = mods["centerpost"].factors(u3, r3)
        g_c = mods["centerpost"].basis_g - mods["centerpost"].basis_g.mean(dim=0, keepdim=True)
        assert torch.allclose(fc_nu["coeff"], r3[..., 1:] @ g_c, atol=1e-6)
        assert not torch.allclose(mods["centerpost"].revise(z3, u3, r3), mods["post"].revise(z3, u3, r3), atol=1e-4)

        # Zero mass (closed gate): exact zero mixed and exact revise == z.float() for all modes.
        for mode, m in mods.items():
            fz = m.factors(u3, r_zero)
            assert torch.equal(fz["mass"], torch.zeros(2, 6, 1))
            assert torch.equal(fz["coeff"], torch.zeros(2, 6, 48))
            assert torch.equal(fz["mixed"], torch.zeros(2, 6, 16))
            assert torch.equal(m.revise(z3, u3, r_zero), z3.float())

            # 2D slice matches 3D slice.
            f2 = m.factors(u3[:, 2], r3[:, 2])
            f3 = m.factors(u3, r3)
            for k in ("mass", "code", "coeff", "mixed"):
                assert torch.allclose(f2[k], f3[k][:, 2], atol=1e-6)
            assert torch.allclose(m.revise(z3[:, 2], u3[:, 2], r3[:, 2]), m.revise(z3, u3, r3)[:, 2], atol=1e-6)

        # Full-model disable=("flatgate",) parity for pre->flatpre and post->flatpost.
        x, _ = _sample_xy(2, 9, SMALL_KW["vocab"], seed=37)
        assert torch.allclose(mods["pre"].traces(x, disable=("flatgate",))[1][0], mods["flatpre"].traces(x)[1][0], atol=1e-5)
        assert torch.allclose(mods["post"].traces(x, disable=("flatgate",))[1][0], mods["flatpost"].traces(x)[1][0], atol=1e-5)


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("act", ALL_ACTS)
def test_gradients_and_bf16_autocast(mode: str, act: str) -> None:
    torch.manual_seed(401)
    m = ConditionalBasis(f"cond_sig_err_{mode}_{act}_4_48_16_gridpast1", **SMALL_KW)
    with torch.no_grad():
        m.operator_both.weight.normal_(0.0, 0.25)
    x, y = _sample_xy(2, 8, SMALL_KW["vocab"], seed=41)

    m.zero_grad(set_to_none=True)
    loss = m(x, y).mean()
    assert torch.isfinite(loss)
    loss.backward()

    assert m.basis_a.weight.grad is not None and m.basis_a.weight.grad.abs().max() > 0.0
    assert m.basis_d.weight.grad is not None and m.basis_d.weight.grad.abs().max() > 0.0
    assert m.basis_g.grad is not None and m.basis_g.grad.abs().max() > 0.0

    if mode in ("flatpre", "flatpost"):
        for e in range(1, 4):
            assert torch.allclose(m.basis_g.grad[e], m.basis_g.grad[0], atol=1e-6)
    elif mode == "centerpost":
        assert torch.allclose(m.basis_g.grad.sum(dim=0), torch.zeros(48), atol=1e-5)

    # CPU BF16 autocast preserves FP32 factors/revise and finite gradients.
    u_bf = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    r_bf = torch.softmax(torch.randn(2, 4, 5), dim=-1).to(torch.bfloat16)
    z_bf = torch.randn(2, 4, SMALL_KW["vocab"], dtype=torch.bfloat16)
    m.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        fac_bf = m.factors(u_bf, r_bf)
        rev_bf = m.revise(z_bf, u_bf, r_bf)
        bf_loss = m(x, y).mean()
    for k in ("mass", "code", "coeff", "mixed"):
        assert fac_bf[k].dtype == torch.float32 and torch.isfinite(fac_bf[k]).all()
    assert rev_bf.dtype == torch.float32 and torch.isfinite(rev_bf).all()
    assert torch.isfinite(bf_loss)
    bf_loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad BF16 grad on {name}"


def test_prefix_causality_and_out_of_bounds_shapes() -> None:
    x, _ = _sample_xy(2, 11, SMALL_KW["vocab"], seed=51)
    cut = 6
    x_mut = x.clone()
    x_mut[:, cut:] = (x_mut[:, cut:] + 4) % SMALL_KW["vocab"]

    for arm in (
        "cond_sig_err_post_top32_4_48_16_gridpast1",
        "cond_lift_adaptive_centerpost_abs32_4_48_16_gridpast1",
        "cond_sig_err_flatpost_top16_4_48_16_gridpast1",
    ):
        torch.manual_seed(501)
        m = ConditionalBasis(arm, **SMALL_KW).eval()
        with torch.no_grad():
            m.operator_both.weight.normal_(0.0, 0.25)
            m.query_write_a.fill_(0.4)
            p_full = m.predict(x)[0]
            p_mut = m.predict(x_mut)[0]
            p_pref = m.predict(x[:, :cut])[0]
        assert torch.allclose(p_full[:, :cut], p_mut[:, :cut], atol=1e-5)
        assert torch.allclose(p_full[:, :cut], p_pref, atol=1e-5)

    # Out-of-bounds / invalid shapes on factors() and revise().
    m = ConditionalBasis("cond_sig_err_post_top32_4_48_16_gridpast1", **SMALL_KW)
    with pytest.raises(ValueError):
        m.factors(torch.zeros(16), torch.zeros(5))
    with pytest.raises(ValueError):
        m.factors(torch.zeros(1, 2, 3, 16), torch.zeros(1, 2, 3, 5))
    with pytest.raises(ValueError):
        m.factors(torch.zeros(2, 3, 15), torch.zeros(2, 3, 5))
    with pytest.raises(ValueError):
        m.factors(torch.zeros(2, 3, 16), torch.zeros(2, 3, 4))
    with pytest.raises(ValueError):
        m.revise(torch.zeros(2, 28), torch.zeros(2, 16), torch.zeros(2, 5))
    with pytest.raises(ValueError):
        m.revise(torch.zeros(2, 3, 29), torch.zeros(2, 4, 16), torch.zeros(2, 3, 5))
