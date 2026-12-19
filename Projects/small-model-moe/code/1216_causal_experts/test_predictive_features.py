"""CPU unit tests for PredictiveFeatures sparse causal residual-credit module."""
from __future__ import annotations

import math
from typing import Iterable, Union

import pytest
import torch
import torch.nn.functional as F

from predictive_features import PredictiveFeatures

ALL_MODES = ("aligned", "roll", "current", "flat", "lag2", "uniform", "fixed", "shuffle")
ALL_NORMS = ("raw", "energy", "center")


def _reference_loop_fp64(
    mod: PredictiveFeatures,
    h: torch.Tensor,
    D: torch.Tensor,
    disable: Union[str, Iterable[str]] = (),
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Independent per-timestep FP64 loop reference."""
    dis = {disable} if isinstance(disable, str) else set(disable)
    batch, seq_len, _ = h.shape
    width = mod.width

    h_d = h.to(torch.float64)
    d_d = D.to(torch.float64)
    enc_w = mod.encoder.weight.to(torch.float64)
    if mod.mode == "fixed":
        enc_w = enc_w.detach()
    basis_w = mod.basis.to(torch.float64)
    beta_w = mod.beta.to(torch.float64)

    b_dict = basis_w / torch.sqrt(basis_w.square().sum(dim=-1, keepdim=True) + 1e-8)
    b_write = torch.roll(b_dict, shifts=1, dims=0) if mod.mode == "shuffle" else b_dict

    corr_b, q_b, k_b, cr_b, st_b, z_b = [], [], [], [], [], []
    for b in range(batch):
        q_base_t = []
        for t in range(seq_len):
            pre = h_d[b, t] @ enc_w.T
            act = F.softplus(pre)
            if 0 < mod.active < width:
                _, idx = torch.topk(pre, k=mod.active, dim=-1)
                act = torch.zeros_like(act).scatter(-1, idx, act.gather(-1, idx))
            q_base_t.append(act / torch.sqrt(act.square().mean() + 1e-6))

        sum_kp = torch.zeros(width, dtype=torch.float64)
        sum_k = torch.zeros(width, dtype=torch.float64)
        sum_p = torch.zeros(width, dtype=torch.float64)
        sum_k2 = torch.zeros(width, dtype=torch.float64)

        corr_t, q_t_list, k_t_list, cr_t_list, st_t_list, z_t_list = [], [], [], [], [], []
        for t in range(seq_len):
            if t == 0:
                k_t = torch.zeros(width, dtype=torch.float64)
            elif mod.mode in ("aligned", "uniform", "fixed", "shuffle"):
                k_t = q_base_t[t - 1]
            elif mod.mode == "roll":
                k_t = torch.roll(q_base_t[t - 1], shifts=1, dims=-1)
            elif mod.mode == "current":
                k_t = q_base_t[t]
            elif mod.mode == "flat":
                k_t = torch.ones(width, dtype=torch.float64)
            else:  # "lag2"
                k_t = torch.zeros(width, dtype=torch.float64) if t < 2 else q_base_t[t - 2]

            if "flatkey" in dis:
                k_t = torch.zeros(width, dtype=torch.float64) if t == 0 else torch.ones(width, dtype=torch.float64)
            if "rollkey" in dis:
                k_t = torch.roll(k_t, shifts=1, dims=-1)

            q_t = torch.ones(width, dtype=torch.float64) if (mod.mode == "uniform" or "flatread" in dis) else q_base_t[t]
            p_t = torch.zeros(width, dtype=torch.float64) if t == 0 else d_d[b, t] @ b_write.T

            credit_t = k_t * p_t
            sum_kp = sum_kp + credit_t
            sum_k = sum_k + k_t
            sum_p = sum_p + p_t
            sum_k2 = sum_k2 + k_t.square()

            if mod.norm == "raw":
                g_t = sum_kp
            elif mod.norm == "energy":
                g_t = sum_kp / torch.sqrt(1.0 + sum_k2)
            else:  # "center"
                if mod.mode == "flat" or "flatkey" in dis:
                    g_num = 0.0 * sum_kp
                else:
                    g_num = sum_kp - (sum_k * sum_p) / float(max(1, t))
                g_t = g_num / torch.sqrt(1.0 + sum_k2)

            z_t = q_t * g_t
            r_t = z_t @ b_dict
            c_t = beta_w * r_t / torch.sqrt(r_t.square().mean() + 1e-5)
            if "nofeature" in dis:
                c_t = torch.zeros_like(c_t)

            corr_t.append(c_t)
            q_t_list.append(q_t)
            k_t_list.append(k_t)
            cr_t_list.append(credit_t)
            st_t_list.append(g_t)
            z_t_list.append(z_t)

        corr_b.append(torch.stack(corr_t, dim=0))
        q_b.append(torch.stack(q_t_list, dim=0))
        k_b.append(torch.stack(k_t_list, dim=0))
        cr_b.append(torch.stack(cr_t_list, dim=0))
        st_b.append(torch.stack(st_t_list, dim=0))
        z_b.append(torch.stack(z_t_list, dim=0))

    details = {
        "basis": b_dict,
        "read": torch.stack(q_b, dim=0),
        "write": torch.stack(k_b, dim=0),
        "credit": torch.stack(cr_b, dim=0),
        "state": torch.stack(st_b, dim=0),
        "active_state": torch.stack(z_b, dim=0),
    }
    return torch.stack(corr_b, dim=0), details


def test_init_parameter_parity_and_rng_across_modes() -> None:
    ref_state = None
    ref_after = None
    for mode in ALL_MODES:
        torch.manual_seed(31)
        m = PredictiveFeatures(hidden=8, latent=6, width=10, active=4, mode=mode, norm="energy")
        after = torch.randn(4)
        param_names = [n for n, _ in m.named_parameters()]
        assert len(param_names) == 3 and set(param_names) == {"encoder.weight", "basis", "beta"}
        assert dict(m.named_buffers()) == {}
        assert m.encoder.bias is None
        assert math.isclose(m.beta.item(), 0.1, abs_tol=1e-7)
        if ref_state is None:
            ref_state = {k: v.clone() for k, v in m.state_dict().items()}
            ref_after = after
        else:
            for k, v in ref_state.items():
                assert torch.equal(m.state_dict()[k], v)
            assert torch.equal(after, ref_after)


@pytest.mark.parametrize("active", [0, 4])
@pytest.mark.parametrize("norm", ALL_NORMS)
def test_aligned_credit_matches_exact_one_step_theta_zero_gradient(active: int, norm: str) -> None:
    torch.manual_seed(55)
    batch, seq_len, hidden, latent, width = 2, 5, 6, 5, 10
    mod = PredictiveFeatures(hidden=hidden, latent=latent, width=width, active=active, mode="aligned", norm=norm)
    gen = torch.Generator().manual_seed(56)
    h = torch.randn((batch, seq_len, hidden), generator=gen, dtype=torch.float64)
    D = torch.randn((batch, seq_len, latent), generator=gen, dtype=torch.float64)

    corr, det = mod(h, D)
    B = det["basis"].detach()
    q = det["read"].detach()
    credit = det["credit"].detach()

    assert torch.equal(credit[:, 0], torch.zeros((batch, width), dtype=torch.float64))
    for b in range(batch):
        for i in range(1, seq_len):
            theta = torch.zeros(width, dtype=torch.float64, requires_grad=True)
            pred = (theta * q[b, i - 1]) @ B
            obj = -0.5 * (D[b, i] - pred).square().sum()
            (grad_theta,) = torch.autograd.grad(obj, theta)
            assert torch.allclose(credit[b, i], grad_theta, atol=1e-12, rtol=1e-12)
    # Cumulative normalized correction is distinct from the single-step raw credit projection.
    assert not torch.allclose(corr[:, -1], (credit[:, -1] @ B), atol=1e-3)


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("norm", ALL_NORMS)
def test_for_loop_equivalence_sparse_and_dense(mode: str, norm: str) -> None:
    batch, seq_len, hidden, latent, width = 2, 5, 6, 5, 8
    gen = torch.Generator().manual_seed(101)
    h = torch.randn((batch, seq_len, hidden), generator=gen, dtype=torch.float64)
    D = torch.randn((batch, seq_len, latent), generator=gen, dtype=torch.float64)

    for active in (0, 3):
        torch.manual_seed(102)
        mod = PredictiveFeatures(hidden=hidden, latent=latent, width=width, active=active, mode=mode, norm=norm)
        corr, det = mod(h, D)
        ref_corr, ref_det = _reference_loop_fp64(mod, h, D)

        assert corr.dtype == torch.float64 and corr.shape == (batch, seq_len, latent)
        assert torch.allclose(corr, ref_corr, atol=1e-12, rtol=1e-12)
        assert set(det.keys()) == {"basis", "read", "write", "credit", "state", "active_state"}
        for key in det:
            assert torch.allclose(det[key], ref_det[key], atol=1e-12, rtol=1e-12)

        # FP32 inputs match FP64 reference.
        c32, d32 = mod(h.float(), D.float())
        assert c32.dtype == torch.float32
        assert torch.allclose(c32, ref_corr.float(), atol=1e-5, rtol=1e-5)
        assert torch.allclose(d32["state"], ref_det["state"].float(), atol=1e-5, rtol=1e-5)

    # active=0 (all open) and active=width produce identical outputs.
    torch.manual_seed(103)
    m0 = PredictiveFeatures(hidden=hidden, latent=latent, width=width, active=0, mode=mode, norm=norm)
    torch.manual_seed(103)
    m_all = PredictiveFeatures(hidden=hidden, latent=latent, width=width, active=width, mode=mode, norm=norm)
    c0, _ = m0(h, D)
    ca, _ = m_all(h, D)
    assert torch.allclose(c0, ca, atol=1e-12)


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("norm", ALL_NORMS)
def test_first_position_d0_unused_t1_zeros_and_causality(mode: str, norm: str) -> None:
    batch, seq_len, hidden, latent, width = 2, 6, 5, 4, 8
    gen = torch.Generator().manual_seed(201)
    h = torch.randn((batch, seq_len, hidden), generator=gen, dtype=torch.float64)
    D = torch.randn((batch, seq_len, latent), generator=gen, dtype=torch.float64)

    torch.manual_seed(202)
    mod = PredictiveFeatures(hidden=hidden, latent=latent, width=width, active=3, mode=mode, norm=norm)

    # 1. D[:, 0] is completely unused.
    D_d0 = D.clone()
    D_d0[:, 0] = 1e5
    c1, det1 = mod(h, D)
    c2, det2 = mod(h, D_d0)
    assert torch.equal(c1, c2)
    for k in det1:
        assert torch.equal(det1[k], det2[k])

    # 2. Strict prefix causality under future tampering.
    t_cut = 3
    h_alt = h.clone()
    D_alt = D.clone()
    h_alt[:, t_cut:] = torch.randn((batch, seq_len - t_cut, hidden), generator=gen, dtype=torch.float64)
    D_alt[:, t_cut:] = torch.randn((batch, seq_len - t_cut, latent), generator=gen, dtype=torch.float64)
    c3, det3 = mod(h_alt, D_alt)
    assert torch.equal(c1[:, :t_cut], c3[:, :t_cut])
    for k in ("read", "write", "credit", "state", "active_state"):
        assert torch.equal(det1[k][:, :t_cut], det3[k][:, :t_cut])

    # 3. T=1 returns exact zero correction and NaN-free zero gradients on all parameters.
    mod.zero_grad(set_to_none=True)
    h1 = h[:, :1].clone().requires_grad_(True)
    D1 = D[:, :1].clone().requires_grad_(True)
    ct1, det_t1 = mod(h1, D1)
    assert torch.equal(ct1, torch.zeros((batch, 1, latent), dtype=torch.float64))
    assert torch.equal(det_t1["write"], torch.zeros((batch, 1, width), dtype=torch.float64))
    assert torch.equal(det_t1["credit"], torch.zeros((batch, 1, width), dtype=torch.float64))
    ct1.sum().backward()
    for name, p in mod.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() == 0.0, name


def test_misalignment_disables_and_mode_identities() -> None:
    batch, seq_len, hidden, latent, width = 2, 5, 6, 5, 8
    gen = torch.Generator().manual_seed(301)
    h = torch.randn((batch, seq_len, hidden), generator=gen, dtype=torch.float64)
    D = torch.randn((batch, seq_len, latent), generator=gen, dtype=torch.float64)

    for norm in ALL_NORMS:
        torch.manual_seed(302)
        m_aligned = PredictiveFeatures(hidden, latent, width, active=4, mode="aligned", norm=norm)
        torch.manual_seed(302)
        m_roll = PredictiveFeatures(hidden, latent, width, active=4, mode="roll", norm=norm)
        torch.manual_seed(302)
        m_flat = PredictiveFeatures(hidden, latent, width, active=4, mode="flat", norm=norm)
        torch.manual_seed(302)
        m_unif = PredictiveFeatures(hidden, latent, width, active=4, mode="uniform", norm=norm)

        # Unrelated disable flag is ignored.
        c_base, _ = m_aligned(h, D, disable=())
        c_unrel, _ = m_aligned(h, D, disable=("other_flag",))
        assert torch.equal(c_base, c_unrel)

        # 'rollkey' on aligned == mode='roll'; 'flatkey' == mode='flat'; 'flatread' == mode='uniform'.
        assert torch.allclose(m_aligned(h, D, disable="rollkey")[0], m_roll(h, D)[0], atol=1e-12)
        assert torch.allclose(m_aligned(h, D, disable="flatkey")[0], m_flat(h, D)[0], atol=1e-12)
        assert torch.allclose(m_aligned(h, D, disable="flatread")[0], m_unif(h, D)[0], atol=1e-12)
        if norm == "center":
            assert torch.equal(m_aligned(h, D, disable="flatkey")[1]["state"], torch.zeros((batch, seq_len, width), dtype=torch.float64))

        for dis in ("rollkey", "flatkey", "flatread", "nofeature", ("flatkey", "flatread")):
            m_aligned.zero_grad(set_to_none=True)
            cd, dd = m_aligned(h, D, disable=dis)
            rcd, rdd = _reference_loop_fp64(m_aligned, h, D, disable=dis)
            assert torch.allclose(cd, rcd, atol=1e-12)
            assert torch.allclose(dd["state"], rdd["state"], atol=1e-12)
            if dis == "nofeature":
                assert torch.equal(cd, torch.zeros_like(cd))
            (cd * torch.randn((batch, seq_len, latent), generator=gen, dtype=torch.float64)).sum().backward()
            for name, p in m_aligned.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"{norm}/{dis}/{name}"


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("norm", ("energy", "center"))
def test_gradients_fp64_autograd_parity_and_fixed_mode(mode: str, norm: str) -> None:
    batch, seq_len, hidden, latent, width = 2, 5, 6, 5, 8
    gen = torch.Generator().manual_seed(401)
    h0 = torch.randn((batch, seq_len, hidden), generator=gen, dtype=torch.float64)
    d0 = torch.randn((batch, seq_len, latent), generator=gen, dtype=torch.float64)
    w_loss = torch.randn((batch, seq_len, latent), generator=gen, dtype=torch.float64)

    torch.manual_seed(402)
    mod = PredictiveFeatures(hidden=hidden, latent=latent, width=width, active=4, mode=mode, norm=norm)
    mod_ref = PredictiveFeatures(hidden=hidden, latent=latent, width=width, active=4, mode=mode, norm=norm)
    mod_ref.load_state_dict(mod.state_dict())

    h = h0.clone().requires_grad_(True)
    D = d0.clone().requires_grad_(True)
    corr, _ = mod(h, D)
    (corr * w_loss).sum().backward()

    hr = h0.clone().requires_grad_(True)
    Dr = d0.clone().requires_grad_(True)
    ref_corr, _ = _reference_loop_fp64(mod_ref, hr, Dr)
    (ref_corr * w_loss).sum().backward()

    assert D.grad is not None and torch.equal(D.grad[:, 0], torch.zeros((batch, latent), dtype=torch.float64))
    assert torch.allclose(D.grad, Dr.grad, atol=1e-10)
    assert h.grad is not None and torch.allclose(h.grad, hr.grad, atol=1e-10)

    for (name, p), (_, pr) in zip(mod.named_parameters(), mod_ref.named_parameters()):
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing grad {mode}/{norm}/{name}"
        if mode == "flat" and norm == "center":
            assert p.grad.abs().max() == 0.0
        elif mode == "fixed" and name == "encoder.weight":
            assert p.grad.abs().max() == 0.0
        else:
            assert p.grad.abs().max() > 0.0, f"Expected non-zero grad {mode}/{norm}/{name}"
            assert pr.grad is not None and torch.allclose(p.grad, pr.grad, atol=1e-6, rtol=1e-5)


def test_bf16_autocast_raw_bf16_empty_batch_and_invalid_args() -> None:
    gen = torch.Generator().manual_seed(501)
    for mode in ALL_MODES:
        for norm in ALL_NORMS:
            mod = PredictiveFeatures(hidden=6, latent=5, width=8, active=4, mode=mode, norm=norm)
            h_bf = torch.randn((2, 4, 6), generator=gen).to(torch.bfloat16).requires_grad_(True)
            d_bf = torch.randn((2, 4, 5), generator=gen).to(torch.bfloat16).requires_grad_(True)
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                corr, det = mod(h_bf, d_bf)
                loss = (corr * torch.randn((2, 4, 5), generator=gen)).sum()
            assert corr.dtype == torch.float32 and torch.isfinite(corr).all()
            for k in det:
                assert det[k].dtype == torch.float32 and torch.isfinite(det[k]).all()
            loss.backward()
            for name, p in mod.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"BF16 {mode}/{norm}/{name}"

    # Raw BF16 inputs outside autocast and empty batch B=0.
    m = PredictiveFeatures(hidden=6, latent=5, width=8, active=4, mode="aligned", norm="energy")
    c_raw, _ = m(torch.randn(2, 4, 6).to(torch.bfloat16), torch.randn(2, 4, 5).to(torch.bfloat16))
    assert c_raw.dtype == torch.float32 and torch.isfinite(c_raw).all()
    c_emp, d_emp = m(torch.empty(0, 3, 6), torch.empty(0, 3, 5))
    assert c_emp.shape == (0, 3, 5) and d_emp["state"].shape == (0, 3, 8)

    # Invalid constructor and forward arguments.
    for kw in (
        dict(hidden=0, latent=5, width=8, active=4, mode="aligned", norm="energy"),
        dict(hidden=6, latent=0, width=8, active=4, mode="aligned", norm="energy"),
        dict(hidden=6, latent=5, width=0, active=0, mode="aligned", norm="energy"),
        dict(hidden=6, latent=5, width=8, active=-1, mode="aligned", norm="energy"),
        dict(hidden=6, latent=5, width=8, active=9, mode="aligned", norm="energy"),
        dict(hidden=6, latent=5, width=8, active=4, mode="bad", norm="energy"),
        dict(hidden=6, latent=5, width=8, active=4, mode="aligned", norm="bad"),
        dict(hidden=True, latent=5, width=8, active=4, mode="aligned", norm="energy"),
    ):
        with pytest.raises(ValueError):
            PredictiveFeatures(**kw)

    h = torch.randn(2, 3, 6)
    D = torch.randn(2, 3, 5)
    with pytest.raises(ValueError):
        m(h[:, :0], D[:, :0])
    with pytest.raises(ValueError):
        m(h[..., :5], D)
    with pytest.raises(ValueError):
        m(h, D[..., :4])
    with pytest.raises(ValueError):
        m(h.long(), D)
    with pytest.raises(TypeError):
        m(h, D, disable=(123,))  # type: ignore[arg-type]
