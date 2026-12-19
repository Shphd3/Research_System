"""CPU unit tests for ForkOperator binary-tree operator decomposition."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from fork_operator import ForkOperator, fork_gradient, parse_fork_arm
from innovation import Innovation

SMALL_KW = dict(vocab=29, dim=32, layers=2, heads=4, span=16, rank=16)
ALL_MODES = ("equiv", "immediate", "auto", "clock", "root", "frozen")


def _sample_xy(
    batch: int, seq_len: int, vocab: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    return x, y


def test_parser_validation_and_parent_init_parity_all_modes() -> None:
    assert parse_fork_arm("fork_auto_sig_err_128_gridpast1") == (
        "auto",
        "sig",
        "err",
        128,
        "gridpast1",
    )

    with pytest.raises(TypeError):
        parse_fork_arm(99)  # type: ignore[arg-type]

    for bad in (
        "innov_sig_err_0_4_16_gridpast1",
        "fork_bad_sig_err_16_gridpast1",
        "fork_auto_bad_err_16_gridpast1",
        "fork_auto_sig_bad_16_gridpast1",
        "fork_auto_sig_err_0_gridpast1",
        "fork_auto_sig_err_016_gridpast1",
        "fork_auto_sig_err_16_badsub",
        "fork_auto_sig_err_16",
    ):
        with pytest.raises(ValueError):
            ForkOperator(bad, **SMALL_KW)

    # Compare all 6 modes against parent Innovation under identical seed.
    torch.manual_seed(101)
    m_parent = Innovation("innov_sig_err_0_4_16_gridpast1", **SMALL_KW).eval()
    parent_params = dict(m_parent.named_parameters())
    a_parent = m_parent.operator_a.detach()
    c_expected = a_parent.mean(dim=0)

    x, _ = _sample_xy(2, 9, SMALL_KW["vocab"], seed=11)
    with torch.no_grad():
        _, rev_p, info_p = m_parent.traces(x)

    for mode in ALL_MODES:
        torch.manual_seed(101)
        mf = ForkOperator(f"fork_{mode}_sig_err_16_gridpast1", **SMALL_KW).eval()
        f_params = dict(mf.named_parameters())
        # Zero extra parameters added.
        assert list(f_params.keys()) == list(parent_params.keys())
        for name, p_val in parent_params.items():
            if name == "operator_a":
                continue
            assert torch.equal(f_params[name], p_val), f"Param init mismatch on {name} ({mode})"

        # Common C matches mean(A) identically across all modes.
        assert torch.allclose(mf.operator_a[0], c_expected, atol=1e-6)
        exp_live = mode in ("equiv", "immediate", "frozen")
        assert mf.fork_live.shape == (3,) and mf.fork_live.dtype == torch.bool
        assert torch.equal(mf.fork_live, torch.full((3,), exp_live, dtype=torch.bool))

        with torch.no_grad():
            _, rev_f, info_f = mf.traces(x)
        # Identical write stream (weight, u) and read route r.
        assert torch.allclose(info_f["weight"], info_p["weight"], atol=1e-6)
        assert torch.allclose(info_f["u"], info_p["u"], atol=1e-6)
        assert torch.allclose(info_f["r"], info_p["r"], atol=1e-6)

        if mode == "equiv":
            assert torch.allclose(mf.reconstruct_leaves(), a_parent, atol=1e-6)
            assert torch.allclose(rev_f[0], rev_p[0], atol=1e-5)
        else:
            assert torch.all(mf.operator_a[1:] == 0.0)

    # Also verify non-sig/non-err Innovation gate & content (lift + adaptive, exp + free) stay identical.
    for gate, content, sub in (("lift", "adaptive", "gridpast1"), ("exp", "free", "dense")):
        torch.manual_seed(109)
        mp = Innovation(f"innov_{gate}_{content}_0_4_16_{sub}", **SMALL_KW).eval()
        torch.manual_seed(109)
        mf = ForkOperator(f"fork_equiv_{gate}_{content}_16_{sub}", **SMALL_KW).eval()
        with torch.no_grad():
            _, rp, ip = mp.traces(x)
            _, rf, if_ = mf.traces(x)
        assert torch.allclose(if_["weight"], ip["weight"], atol=1e-6)
        assert torch.allclose(if_["u"], ip["u"], atol=1e-6)
        assert torch.allclose(rf[0], rp[0], atol=1e-5)


def test_random_matrix_equivalence_2d_3d_and_uniform_vanishing() -> None:
    torch.manual_seed(202)
    mp = Innovation("innov_sig_err_0_4_16_gridpast1", **SMALL_KW).eval()
    torch.manual_seed(202)
    mf = ForkOperator("fork_equiv_sig_err_16_gridpast1", **SMALL_KW).eval()

    # Replace leaf matrices with arbitrary random [4, K, K] and transform into fork basis.
    gen = torch.Generator().manual_seed(23)
    leaves = torch.randn(4, 16, 16, generator=gen) * 0.6
    a1, a2, a3, a4 = leaves.unbind(dim=0)
    with torch.no_grad():
        mp.operator_a.copy_(leaves)
        mf.operator_a.copy_(
            torch.stack(
                [
                    0.25 * (a1 + a2 + a3 + a4),
                    0.25 * (a1 + a2 - a3 - a4),
                    0.5 * (a1 - a2),
                    0.5 * (a3 - a4),
                ],
                dim=0,
            )
        )
    assert torch.allclose(mf.reconstruct_leaves(), leaves, atol=1e-6)

    z3 = torch.randn(2, 6, SMALL_KW["vocab"], generator=gen)
    u3 = torch.randn(2, 6, 16, generator=gen)
    r3 = torch.softmax(torch.randn(2, 6, 5, generator=gen), dim=-1)

    with torch.no_grad():
        # 3D parity.
        assert torch.allclose(mf.revise(z3, u3, r3), mp.revise(z3, u3, r3), atol=1e-5)
        # 2D parity.
        assert torch.allclose(mf.revise(z3[:, 3], u3[:, 3], r3[:, 3]), mp.revise(z3[:, 3], u3[:, 3], r3[:, 3]), atol=1e-5)

        # Uniform expert weights -> all three deviation coefficients vanish identically.
        mass = r3[..., 1:].sum(dim=-1, keepdim=True)
        r_unif = torch.cat([r3[..., :1], (mass * 0.25).expand_as(r3[..., 1:])], dim=-1)
        c_unif = mf.fork_coeffs(r_unif)
        assert torch.allclose(c_unif[..., :1], mass, atol=1e-6)
        assert torch.allclose(c_unif[..., 1:], torch.zeros_like(c_unif[..., 1:]), atol=1e-6)

        # Under flatgate disable, ForkOperator matches C-only (B1..B3 zeroed).
        x, _ = _sample_xy(2, 8, SMALL_KW["vocab"], seed=29)
        _, rev_flat, _ = mf.traces(x, disable=("flatgate",))
        mf_c_only = ForkOperator("fork_immediate_sig_err_16_gridpast1", **SMALL_KW).eval()
        mf_c_only.load_state_dict(mf.state_dict())
        mf_c_only.operator_a[1:].zero_()
        _, rev_c, _ = mf_c_only.traces(x, disable=("flatgate",))
        assert torch.allclose(rev_flat[0], rev_c[0], atol=1e-6)


@pytest.mark.parametrize("mode", ["auto", "clock", "root"])
def test_inactive_branches_have_exact_first_backward_grad_and_live_never_masks_forward(
    mode: str,
) -> None:
    torch.manual_seed(303)
    m = ForkOperator(f"fork_{mode}_sig_err_16_gridpast1", **SMALL_KW)
    with torch.no_grad():
        m.operator_both.weight.normal_(0.0, 0.3)
    assert torch.all(~m.fork_live) and torch.all(m.operator_a[1:] == 0.0)

    x, y = _sample_xy(2, 8, SMALL_KW["vocab"], seed=31)
    m.zero_grad(set_to_none=True)
    m(x, y).mean().backward()

    assert m.operator_a.grad is not None and torch.isfinite(m.operator_a.grad).all()
    for j in range(4):
        assert m.operator_a.grad[j].abs().max() > 0.0, f"Zero grad on operator_a[{j}] for {mode}"

    # Toggling fork_live must NEVER mask forward output or gradients even when B1..B3 != 0.
    with torch.no_grad():
        m.operator_a[1:].normal_(0.0, 0.25)
    m.zero_grad(set_to_none=True)
    loss_false = m(x, y).mean()
    loss_false.backward()
    grad_false = m.operator_a.grad.clone()

    m.fork_live.fill_(True)
    m.zero_grad(set_to_none=True)
    loss_true = m(x, y).mean()
    loss_true.backward()
    assert torch.equal(loss_true, loss_false)
    assert torch.equal(m.operator_a.grad, grad_false)


def test_frozen_mode_stops_ratio_grad_keeps_mass_grad_and_handles_zero_sum() -> None:
    torch.manual_seed(404)
    m_frz = ForkOperator("fork_frozen_sig_err_16_gridpast1", **SMALL_KW)
    torch.manual_seed(404)
    m_imm = ForkOperator("fork_immediate_sig_err_16_gridpast1", **SMALL_KW)
    with torch.no_grad():
        m_frz.operator_a[1:].normal_(0.0, 0.3)
        m_imm.operator_a.copy_(m_frz.operator_a)

    gen = torch.Generator().manual_seed(41)
    z = torch.randn(2, 5, SMALL_KW["vocab"], generator=gen)
    u = torch.randn(2, 5, 16, generator=gen)
    upstream = torch.randn(2, 5, SMALL_KW["vocab"], generator=gen)
    s_raw = torch.rand(2, 5, 1, generator=gen) * 0.7 + 0.15
    q_raw = torch.randn(2, 5, 4, generator=gen)

    # Parameterize r = [1 - s, s * softmax(q_logits)].
    s_frz = s_raw.clone().requires_grad_(True)
    q_frz = q_raw.clone().requires_grad_(True)
    r_frz = torch.cat([1.0 - s_frz, s_frz * torch.softmax(q_frz, dim=-1)], dim=-1)

    s_imm = s_raw.clone().requires_grad_(True)
    q_imm = q_raw.clone().requires_grad_(True)
    r_imm = torch.cat([1.0 - s_imm, s_imm * torch.softmax(q_imm, dim=-1)], dim=-1)

    out_frz = m_frz.revise(z, u, r_frz)
    out_imm = m_imm.revise(z, u, r_imm)
    assert torch.allclose(out_frz, out_imm, atol=1e-6)

    (out_frz * upstream).sum().backward()
    (out_imm * upstream).sum().backward()

    # Frozen stops gradient to relative ratios q while retaining full total-mass gradient s.
    assert q_frz.grad is not None and q_frz.grad.abs().max() < 1e-6
    assert q_imm.grad is not None and q_imm.grad.abs().max() > 1e-4
    assert s_frz.grad is not None and s_frz.grad.abs().max() > 1e-4
    assert torch.allclose(s_frz.grad, s_imm.grad, atol=1e-5)

    # Boundary s == 0 (all-zero and signed-cancelling): deviations are strictly 0 and NaN-free.
    r_zero = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.5, -0.5, 0.0, 0.0]], requires_grad=True)
    c_zero = m_frz.fork_coeffs(r_zero)
    assert torch.equal(c_zero, torch.zeros(2, 4))
    c_zero.sum().backward()
    assert r_zero.grad is not None and torch.isfinite(r_zero.grad).all()
    assert torch.equal(r_zero.grad[:, 1:], torch.ones(2, 4))  # d(sum(r_i))/d(r_i) = 1, d(dev)/d(r_i) = 0


def test_fork_gradient_projection_and_boundaries() -> None:
    gen = torch.Generator().manual_seed(501)
    g = torch.randn(4, 16, 16, generator=gen)
    proj = fork_gradient(g)
    assert proj.shape == (3, 16, 16) and proj.dtype == torch.float32
    for j in range(3):
        assert (proj[j] * g[0]).sum().abs() < 1e-5

    # Purely parallel branch gradient projects to 0; purely orthogonal stays unchanged.
    g_spec = torch.zeros(4, 4, 4)
    g_spec[0, 0, 0] = 3.0
    g_spec[1, 0, 0] = -7.5  # parallel to G0
    g_spec[2, 1, 2] = 4.0   # orthogonal to G0
    g_spec[3, 0, 0] = 6.0
    g_spec[3, 2, 1] = -2.0  # mixed
    p_spec = fork_gradient(g_spec)
    assert torch.allclose(p_spec[0], torch.zeros(4, 4), atol=1e-6)
    assert torch.allclose(p_spec[1], g_spec[2], atol=1e-6)
    expected_3 = torch.zeros(4, 4)
    expected_3[2, 1] = -2.0
    assert torch.allclose(p_spec[2], expected_3, atol=1e-6)

    # G0 == 0 returns G1..G3 unchanged in FP32 without NaN.
    g_z0 = g.clone()
    g_z0[0].zero_()
    p_z0 = fork_gradient(g_z0)
    assert torch.isfinite(p_z0).all() and torch.equal(p_z0, g_z0[1:].float())

    # Always fixed in FP32 even with BF16 input and CPU BF16 autocast.
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        p_bf = fork_gradient(g.to(torch.bfloat16))
    assert p_bf.dtype == torch.float32 and torch.isfinite(p_bf).all()

    # Validation errors.
    with pytest.raises(TypeError):
        fork_gradient(torch.zeros(4, 4, 4, dtype=torch.long))
    with pytest.raises(ValueError):
        fork_gradient(torch.zeros(3, 4, 4))
    with pytest.raises(ValueError):
        fork_gradient(torch.zeros(4, 4, 5))


def test_bf16_causality_state_dict_and_shape_boundaries(tmp_path: Path) -> None:
    x, y = _sample_xy(2, 11, SMALL_KW["vocab"], seed=61)
    cut = 6
    x_mut = x.clone()
    x_mut[:, cut:] = (x_mut[:, cut:] + 5) % SMALL_KW["vocab"]

    # 1. CPU BF16 autocast across all 6 modes.
    for mode in ALL_MODES:
        torch.manual_seed(601)
        m = ForkOperator(f"fork_{mode}_sig_err_16_gridpast1", **SMALL_KW)
        m.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            r_bf = torch.softmax(torch.randn(2, 4, 5), dim=-1).to(torch.bfloat16)
            assert m.fork_coeffs(r_bf).dtype == torch.float32
            rev_bf = m.revise(
                torch.randn(2, 4, SMALL_KW["vocab"], dtype=torch.bfloat16),
                torch.randn(2, 4, 16, dtype=torch.bfloat16),
                r_bf,
            )
            assert rev_bf.dtype == torch.float32 and torch.isfinite(rev_bf).all()
            loss = m(x, y).mean()
        assert torch.isfinite(loss)
        loss.backward()
        for name, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad BF16 grad on {name} ({mode})"

    # 2. Prefix causality with non-zero B1..B3.
    torch.manual_seed(602)
    mc = ForkOperator("fork_auto_sig_err_16_gridpast1", **SMALL_KW).eval()
    with torch.no_grad():
        mc.operator_a[1:].normal_(0.0, 0.25)
        mc.operator_both.weight.normal_(0.0, 0.25)
        _, rev_full, _ = mc.traces(x)
        _, rev_mut, _ = mc.traces(x_mut)
        _, rev_pref, _ = mc.traces(x[:, :cut])
    assert torch.allclose(rev_full[0][:, :cut], rev_mut[0][:, :cut], atol=1e-5)
    assert torch.allclose(rev_full[0][:, :cut], rev_pref[0], atol=1e-5)

    # 3. state_dict save & strict reload preserves fork_live and matches predict() bit-for-bit.
    mc.fork_live.copy_(torch.tensor([True, False, True]))
    ckpt = tmp_path / "fork_op.pt"
    torch.save(mc.state_dict(), ckpt)
    m_re = ForkOperator("fork_auto_sig_err_16_gridpast1", **SMALL_KW).eval()
    m_re.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    assert torch.equal(m_re.fork_live, torch.tensor([True, False, True]))
    with torch.no_grad():
        assert torch.equal(mc.predict(x)[0], m_re.predict(x)[0])

    # 4. Empty batch & shape boundaries.
    assert mc.fork_coeffs(torch.empty((0, 3, 5))).shape == (0, 3, 4)
    assert mc.revise(
        torch.empty((0, 3, SMALL_KW["vocab"])),
        torch.empty((0, 3, 16)),
        torch.empty((0, 3, 5)),
    ).shape == (0, 3, SMALL_KW["vocab"])
    with pytest.raises(ValueError):
        mc.fork_coeffs(torch.zeros(2, 4))
    with pytest.raises(ValueError):
        mc.revise(torch.zeros(2, SMALL_KW["vocab"]), torch.zeros(2, 16), torch.zeros(2, 4))
