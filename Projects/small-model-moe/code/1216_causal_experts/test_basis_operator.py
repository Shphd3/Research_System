"""CPU unit tests for BasisOperator high-dimensional shared dictionary decomposition."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from basis_operator import BasisOperator, _apply_basis_act, _parse_basis_arm

SMALL_KW = dict(vocab=29, dim=32, layers=2, heads=4, span=16, rank=16)


def _sample_xy(
    batch: int, seq_len: int, vocab: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    return x, y


def _per_expert_loop_mixed(m: BasisOperator, u: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Explicit sum_{e=0}^{E-1} r[..., 1+e] * (u + D(code * g_eff[e])) reference."""
    u_f = u.float()
    r_exp = r[..., 1:].float()
    pre = m.basis_a(u_f.to(dtype=m.basis_a.weight.dtype)).float()
    code = _apply_basis_act(pre, m.basis_act)
    g_mat = m.basis_g.float()
    experts = m.salient_experts

    out = torch.zeros_like(u_f)
    g_mean = g_mat.mean(dim=0)
    for e in range(experts):
        if m.basis_mode == "shared":
            g_e = 1.0 + g_mat[e]
        elif m.basis_mode == "center":
            g_e = 1.0 + (g_mat[e] - g_mean)
        elif m.basis_mode == "only":
            g_e = g_mat[e]
        elif m.basis_mode == "uniform":
            g_e = 1.0 + g_mean
        else:  # "flat"
            g_e = torch.ones_like(g_mat[e])
        op_e = u_f + m.basis_d((code * g_e).to(dtype=m.basis_d.weight.dtype)).float()
        out = out + r_exp[..., e : e + 1] * op_e
    return out


def test_parser_strict_validation_shapes_and_seed_init_parity() -> None:
    assert _parse_basis_arm("basis_gated_both_shared_top32_4_256_128_gridpast1") == (
        "gated",
        "both",
        "shared",
        "top32",
        4,
        256,
        128,
        "gridpast1",
    )

    with pytest.raises(TypeError):
        _parse_basis_arm(123)  # type: ignore[arg-type]

    for bad in (
        "operator_gated_both_unit_4_16_gridpast1",
        "basis_gated_both_shared_top32_4_64_16",  # missing SUB
        "basis_bad_both_shared_top32_4_64_16_gridpast1",
        "basis_gated_bad_shared_top32_4_64_16_gridpast1",
        "basis_gated_both_bad_top32_4_64_16_gridpast1",
        "basis_gated_both_shared_bad_4_64_16_gridpast1",
        "basis_gated_both_shared_top32_0_64_16_gridpast1",
        "basis_gated_both_shared_top32_4_064_16_gridpast1",
        "basis_gated_both_shared_top32_4_64_0_gridpast1",
        "basis_gated_both_shared_top32_4_64_16_badsub",
    ):
        with pytest.raises(ValueError):
            BasisOperator(bad, **SMALL_KW)

    # Exact init RNG order & bit-identical state_dict across all modes and activations.
    models = []
    for mode in ("shared", "center", "only", "uniform", "flat"):
        torch.manual_seed(101)
        m = BasisOperator(f"basis_gated_both_{mode}_top32_4_64_16_gridpast1", **SMALL_KW)
        models.append(m)
        assert not hasattr(m, "operator_a")
        assert m.basis_mode == mode and m.basis_act == "top32" and m.basis_dim == 64
        assert m.basis_a.weight.shape == (64, 16) and m.basis_a.bias is None
        assert m.basis_d.weight.shape == (16, 64) and m.basis_d.bias is None
        assert m.basis_g.shape == (4, 64)

    ref_sd = models[0].state_dict()
    for m in models[1:]:
        assert list(m.state_dict().keys()) == list(ref_sd.keys())
        for k, v in ref_sd.items():
            assert torch.equal(m.state_dict()[k], v), f"Init mismatch on {k} for {m.basis_mode}"

    # Strict 2D/3D shape checks on factors() and revise().
    m0 = models[0]
    with pytest.raises(ValueError):
        m0.factors(torch.zeros(16), torch.zeros(5))
    with pytest.raises(ValueError):
        m0.factors(torch.zeros(2, 3, 15), torch.zeros(2, 3, 5))
    with pytest.raises(ValueError):
        m0.factors(torch.zeros(2, 3, 16), torch.zeros(2, 3, 4))
    with pytest.raises(ValueError):
        m0.revise(torch.zeros(2, 28), torch.zeros(2, 16), torch.zeros(2, 5))
    with pytest.raises(ValueError):
        m0.revise(torch.zeros(2, 3, 29), torch.zeros(2, 4, 16), torch.zeros(2, 3, 5))


@pytest.mark.parametrize("mode", ["shared", "center", "only", "uniform", "flat"])
@pytest.mark.parametrize("act", ["linear", "relu", "silu", "top16", "top32", "abs32"])
def test_per_expert_loop_equivalence_2d_and_3d(mode: str, act: str) -> None:
    torch.manual_seed(202)
    m = BasisOperator(f"basis_gated_both_{mode}_{act}_4_48_16_gridpast1", **SMALL_KW)
    gen = torch.Generator().manual_seed(21)
    z3 = torch.randn(2, 5, SMALL_KW["vocab"], generator=gen)
    u3 = torch.randn(2, 5, 16, generator=gen)
    r3 = torch.softmax(torch.randn(2, 5, 5, generator=gen), dim=-1)

    with torch.no_grad():
        fac3 = m.factors(u3, r3)
        assert set(fac3.keys()) >= {"mass", "code", "coeff", "mixed"}
        assert fac3["mass"].shape == (2, 5, 1)
        assert fac3["code"].shape == (2, 5, 48)
        assert fac3["coeff"].shape == (2, 5, 48)
        assert fac3["mixed"].shape == (2, 5, 16)

        exp_mixed3 = _per_expert_loop_mixed(m, u3, r3)
        assert torch.allclose(fac3["mixed"], exp_mixed3, atol=1e-6)

        rev3 = m.revise(z3, u3, r3)
        exp_rev3 = z3.float() + 2.0 * torch.matmul(exp_mixed3, m.salient_u.float().T)
        assert torch.allclose(rev3, exp_rev3, atol=1e-5)

        # 2D path matches 3D slices bit-for-bit / within FP32 tolerance.
        fac2 = m.factors(u3[:, 2], r3[:, 2])
        rev2 = m.revise(z3[:, 2], u3[:, 2], r3[:, 2])
        assert fac2["mixed"].shape == (2, 16) and rev2.shape == (2, SMALL_KW["vocab"])
        assert torch.allclose(fac2["mixed"], fac3["mixed"][:, 2], atol=1e-6)
        assert torch.allclose(rev2, rev3[:, 2], atol=1e-6)


def test_uniform_weight_transfer_and_counterfactual_identities() -> None:
    torch.manual_seed(303)
    m_sh = BasisOperator("basis_gated_both_shared_top32_4_64_16_gridpast1", **SMALL_KW).eval()
    m_ce = BasisOperator("basis_gated_both_center_top32_4_64_16_gridpast1", **SMALL_KW).eval()
    m_un = BasisOperator("basis_gated_both_uniform_top32_4_64_16_gridpast1", **SMALL_KW).eval()
    m_fl = BasisOperator("basis_gated_both_flat_top32_4_64_16_gridpast1", **SMALL_KW).eval()
    with torch.no_grad():
        m_sh.basis_g.mul_(4.0)
        m_sh.basis_a.weight.mul_(3.0)
        m_sh.basis_d.weight.mul_(3.0)
        m_sh.operator_both.weight.normal_(0.0, 0.3)
    sd = m_sh.state_dict()
    for mod in (m_ce, m_un, m_fl):
        mod.load_state_dict(sd, strict=True)

    # 1. Direct uniform r[..., 1:] = mass / E makes shared == uniform and center == flat.
    gen = torch.Generator().manual_seed(31)
    z = torch.randn(2, 6, SMALL_KW["vocab"], generator=gen)
    u = torch.randn(2, 6, 16, generator=gen)
    r_nonunif = torch.softmax(torch.randn(2, 6, 5, generator=gen) * 2.0, dim=-1)
    mass = r_nonunif[..., 1:].sum(dim=-1, keepdim=True)
    r_unif = torch.cat([r_nonunif[..., :1], (mass / 4.0).expand_as(r_nonunif[..., 1:])], dim=-1)

    with torch.no_grad():
        assert torch.allclose(m_sh.revise(z, u, r_unif), m_un.revise(z, u, r_unif), atol=1e-6)
        assert torch.allclose(m_ce.revise(z, u, r_unif), m_fl.revise(z, u, r_unif), atol=1e-6)
        assert not torch.allclose(m_sh.revise(z, u, r_nonunif), m_un.revise(z, u, r_nonunif), atol=1e-4)
        assert not torch.allclose(m_ce.revise(z, u, r_nonunif), m_fl.revise(z, u, r_nonunif), atol=1e-4)

    # 2. Full-model counterfactual transfer via inherited disable=("flatgate",).
    x, _ = _sample_xy(2, 9, SMALL_KW["vocab"], seed=35)
    with torch.no_grad():
        _, rev_sh_flat, _ = m_sh.traces(x, disable=("flatgate",))
        _, rev_un, _ = m_un.traces(x)
        _, rev_ce_flat, _ = m_ce.traces(x, disable=("flatgate",))
        _, rev_fl, _ = m_fl.traces(x)
    assert torch.allclose(rev_sh_flat[0], rev_un[0], atol=1e-5)
    assert torch.allclose(rev_ce_flat[0], rev_fl[0], atol=1e-5)


def test_topk_support_sets_signs_and_scaling() -> None:
    # M = 64: craft pre with 40 positive and 24 negative entries, including huge negatives.
    pre = torch.zeros((1, 1, 64), dtype=torch.float32)
    pre[0, 0, :40] = torch.linspace(1.0, 40.0, 40)
    pre[0, 0, 40:64] = -torch.linspace(50.0, 73.0, 24)  # huge magnitudes with negative sign

    c16 = _apply_basis_act(pre, "top16")
    assert int(c16.ne(0.0).sum().item()) == 16
    assert torch.all(c16 >= 0.0)
    assert torch.all(c16[0, 0, :24] == 0.0) and torch.all(c16[0, 0, 40:] == 0.0)
    assert torch.allclose(c16[0, 0, 24:40], pre[0, 0, 24:40] * math.sqrt(64 / 16), atol=1e-6)

    c32 = _apply_basis_act(pre, "top32")
    assert int(c32.ne(0.0).sum().item()) == 32
    assert torch.all(c32 >= 0.0)
    assert torch.all(c32[0, 0, :8] == 0.0) and torch.all(c32[0, 0, 40:] == 0.0)
    assert torch.allclose(c32[0, 0, 8:40], pre[0, 0, 8:40] * math.sqrt(64 / 32), atol=1e-6)

    cabs = _apply_basis_act(pre, "abs32")
    assert int(cabs.ne(0.0).sum().item()) == 32
    # All 24 huge negatives (-50..-73) + top 8 positives (33..40) must be kept with signs.
    assert torch.all(cabs[0, 0, :32] == 0.0)
    assert torch.allclose(cabs[0, 0, 32:40], pre[0, 0, 32:40] * math.sqrt(64 / 32), atol=1e-6)
    assert torch.allclose(cabs[0, 0, 40:64], pre[0, 0, 40:64] * math.sqrt(64 / 32), atol=1e-6)
    assert (cabs < 0.0).any() and (cabs > 0.0).any()

    # Small M < k_req edge case (M = 12): k_eff = 12, scale = 1.0.
    pre_small = torch.tensor([[[-3.0, 2.0, -1.0, 4.0, 0.5, -2.0, 1.0, 3.0, -4.0, 5.0, -0.5, 6.0]]])
    assert torch.allclose(_apply_basis_act(pre_small, "top16"), F.relu(pre_small), atol=1e-6)
    assert torch.allclose(_apply_basis_act(pre_small, "abs32"), pre_small, atol=1e-6)


@pytest.mark.parametrize("mode", ["shared", "center", "only", "uniform", "flat"])
@pytest.mark.parametrize("act", ["linear", "relu", "silu", "top16", "top32", "abs32"])
def test_all_modes_and_acts_gradients(mode: str, act: str) -> None:
    torch.manual_seed(404)
    m = BasisOperator(f"basis_gated_both_{mode}_{act}_4_48_16_gridpast1", **SMALL_KW)
    with torch.no_grad():
        m.operator_both.weight.normal_(0.0, 0.25)
    x, y = _sample_xy(2, 8, SMALL_KW["vocab"], seed=41)

    m.zero_grad(set_to_none=True)
    loss = m(x, y).mean()
    assert torch.isfinite(loss)
    loss.backward()

    assert m.basis_a.weight.grad is not None and torch.isfinite(m.basis_a.weight.grad).all()
    assert m.basis_a.weight.grad.abs().max() > 0.0
    assert m.basis_d.weight.grad is not None and torch.isfinite(m.basis_d.weight.grad).all()
    assert m.basis_d.weight.grad.abs().max() > 0.0
    assert m.salient_u.grad is not None and torch.isfinite(m.salient_u.grad).all()

    if mode == "flat":
        assert m.basis_g.grad is None, "flat mode must not touch basis_g"
    else:
        assert m.basis_g.grad is not None and torch.isfinite(m.basis_g.grad).all()
        assert m.basis_g.grad.abs().max() > 0.0
        if mode == "center":
            assert torch.allclose(m.basis_g.grad.sum(dim=0), torch.zeros(48), atol=1e-5)
        elif mode == "uniform":
            for e in range(1, 4):
                assert torch.allclose(m.basis_g.grad[e], m.basis_g.grad[0], atol=1e-6)


def test_zero_grad_special_cases_and_bf16() -> None:
    # 1. r[..., 1:] == 0 (mass == 0) -> zero revision and exact zero grads on basis_a, basis_d, basis_g.
    torch.manual_seed(501)
    m = BasisOperator("basis_gated_both_shared_top32_4_48_16_gridpast1", **SMALL_KW)
    z = torch.randn(2, 4, SMALL_KW["vocab"])
    u = torch.randn(2, 4, 16)
    r_zero = torch.zeros(2, 4, 5)
    r_zero[..., 0] = 1.0
    out = m.revise(z, u, r_zero)
    assert torch.equal(out, z.float())
    out.pow(2).mean().backward()
    assert m.basis_a.weight.grad is not None and m.basis_a.weight.grad.abs().max() == 0.0
    assert m.basis_d.weight.grad is not None and m.basis_d.weight.grad.abs().max() == 0.0
    assert m.basis_g.grad is not None and m.basis_g.grad.abs().max() == 0.0

    # 2. center with E = 1: G - mean_e G == 0 -> exact zero grad on basis_g and equals flat.
    torch.manual_seed(502)
    m_c1 = BasisOperator("basis_gated_both_center_relu_1_32_16_dense", **SMALL_KW)
    torch.manual_seed(502)
    m_f1 = BasisOperator("basis_gated_both_flat_relu_1_32_16_dense", **SMALL_KW)
    r1 = torch.tensor([[0.3, 0.7], [0.6, 0.4]])
    u1 = torch.randn(2, 16)
    z1 = torch.randn(2, SMALL_KW["vocab"])
    o_c1 = m_c1.revise(z1, u1, r1)
    o_f1 = m_f1.revise(z1, u1, r1)
    assert torch.allclose(o_c1, o_f1, atol=1e-6)
    o_c1.sum().backward()
    assert m_c1.basis_g.grad is not None and m_c1.basis_g.grad.abs().max() == 0.0

    # 3. top16 when all pre-activations are strictly negative -> zero code and zero grads on A, D, G.
    m_neg = BasisOperator("basis_gated_both_shared_top16_4_32_16_dense", **SMALL_KW)
    with torch.no_grad():
        m_neg.basis_a.weight.fill_(-1.0)
    u_pos = torch.ones(2, 16)
    r_pos = torch.full((2, 5), 0.2)
    z_pos = torch.randn(2, SMALL_KW["vocab"])
    fac = m_neg.factors(u_pos, r_pos)
    assert torch.all(fac["code"] == 0.0)
    assert torch.allclose(fac["mixed"], fac["mass"] * u_pos, atol=1e-6)
    m_neg.revise(z_pos, u_pos, r_pos).pow(2).sum().backward()
    assert m_neg.basis_a.weight.grad.abs().max() == 0.0
    assert m_neg.basis_d.weight.grad.abs().max() == 0.0
    assert m_neg.basis_g.grad.abs().max() == 0.0

    # 4. CPU BF16 autocast preserves FP32 factors/revise across all modes and finite gradients.
    x, y = _sample_xy(2, 8, SMALL_KW["vocab"], seed=59)
    r_bf_in = torch.softmax(torch.randn(2, 4, 5, generator=torch.Generator().manual_seed(60)), dim=-1)
    for mode in ("shared", "center", "only", "uniform", "flat"):
        torch.manual_seed(509)
        m_mode = BasisOperator(f"basis_gated_both_{mode}_top32_4_48_16_gridpast1", **SMALL_KW)
        with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            fac_bf = m_mode.factors(u.to(torch.bfloat16), r_bf_in.to(torch.bfloat16))
            rev_bf = m_mode.revise(
                z.to(torch.bfloat16), u.to(torch.bfloat16), r_bf_in.to(torch.bfloat16)
            )
            exp_rev_bf = z.to(torch.bfloat16).float() + 2.0 * torch.matmul(
                fac_bf["mixed"].to(dtype=m_mode.salient_u.dtype), m_mode.salient_u.T
            ).float()
        for key in ("mass", "code", "coeff", "mixed"):
            assert fac_bf[key].dtype == torch.float32, f"{mode} factors[{key}] not FP32"
            assert torch.isfinite(fac_bf[key]).all(), f"{mode} factors[{key}] non-finite"
        assert rev_bf.dtype == torch.float32 and torch.isfinite(rev_bf).all()
        assert torch.allclose(rev_bf, exp_rev_bf, atol=1e-5)

    m_bf = BasisOperator("basis_gated_both_shared_top32_4_48_16_gridpast1", **SMALL_KW)
    m_bf.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        bf_loss = m_bf(x, y).mean()
    assert torch.isfinite(bf_loss)
    bf_loss.backward()
    for name, p in m_bf.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad BF16 grad on {name}"


def test_inherited_prefix_causality_traces_and_state_dict_replay(tmp_path: Path) -> None:
    torch.manual_seed(606)
    m = BasisOperator("basis_gated_both_shared_top32_4_64_16_gridpast1", **SMALL_KW)
    with torch.no_grad():
        m.operator_both.weight.normal_(0.0, 0.25)
        m.basis_g.mul_(3.0)
        m.basis_d.weight.mul_(3.0)
    m.eval()

    x, _ = _sample_xy(2, 12, SMALL_KW["vocab"], seed=61)
    cut = 7
    x_mut = x.clone()
    x_mut[:, cut:] = (x_mut[:, cut:] + 4) % SMALL_KW["vocab"]

    with torch.no_grad():
        _, rev_full, info_full = m.traces(x)
        _, rev_mut, info_mut = m.traces(x_mut)
        _, rev_pref, _ = m.traces(x[:, :cut])
        _, rev_off, info_off = m.traces(x, disable=("salient",))
        _, rev_roll, _ = m.traces(x, disable=("rollgate",))

    assert torch.allclose(rev_full[0][:, :cut], rev_mut[0][:, :cut], atol=1e-5)
    assert torch.allclose(rev_full[0][:, :cut], rev_pref[0], atol=1e-5)
    assert torch.allclose(info_full["u"][:, :cut], info_mut["u"][:, :cut], atol=1e-5)
    assert torch.allclose(info_full["r"][:, :cut], info_mut["r"][:, :cut], atol=1e-5)
    assert info_off["u"] is None and not torch.allclose(rev_full[0], rev_off[0], atol=1e-5)
    assert not torch.allclose(rev_full[0], rev_roll[0], atol=1e-5)

    # Save & strict reload replay reproduces bit-identical predict() and factors().
    ckpt = tmp_path / "basis_op.pt"
    torch.save(m.state_dict(), ckpt)
    m2 = BasisOperator("basis_gated_both_shared_top32_4_64_16_gridpast1", **SMALL_KW)
    m2.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    m2.eval()
    with torch.no_grad():
        p1 = m.predict(x)
        p2 = m2.predict(x)
        assert torch.equal(p1[0], p2[0])
        assert torch.equal(p1[1], p2[1])
        assert torch.equal(p1[2], p2[2])
        f1 = m.factors(info_full["u"], info_full["r"])
        f2 = m2.factors(info_full["u"], info_full["r"])
        for k in ("mass", "code", "coeff", "mixed"):
            assert torch.equal(f1[k], f2[k])
