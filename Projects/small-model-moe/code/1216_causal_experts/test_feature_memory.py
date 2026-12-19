"""CPU unit tests for FeatureMemory high-dimensional context-modulated memory."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from expert import Predictor
from feature_memory import FeatureMemory, _rms_norm
from study import Study

SMALL_KW = dict(vocab=29, dim=32, layers=2, heads=4, span=20, rank=16)


def _mixed_xy(
    batch: int, seq_len: int, vocab: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 6, (batch, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    if seq_len >= 7:
        for b in range(batch):
            x[b, 2] = (11 + b) % vocab
            x[b, 5] = x[b, 2]
            y[b, 3] = x[b, 1]
    return x, y


def _naive_feature_reference(
    model: FeatureMemory,
    x: torch.Tensor,
    disable: tuple[str, ...] = (),
):
    """Independent position-by-position math reference for FeatureMemory."""
    disable_set = set(disable)
    bsz, seq_len = x.shape
    h = model.encode(x)
    z = model.lm_head(h).float()
    lp = z.log_softmax(dim=-1)

    addr_disable = disable_set - {
        "study", "feature", "flatgate", "rollgate", "flatgain", "rotate", "exchange", "unweighted"
    }
    if model.parts and "memory" not in disable_set:
        gate, addr = model.address(h, x, lp, addr_disable)
    else:
        gate, addr = None, None
    common = (lp, gate, addr)

    U = model.study_u.float()
    p_all = lp.detach().exp()
    gamma = torch.ones((bsz, seq_len), dtype=torch.float32)
    excess = torch.zeros((bsz, seq_len), dtype=torch.float32)
    for b in range(bsz):
        for i in range(1, seq_len):
            prev_lp = lp[b, i - 1].detach()
            prev_p = p_all[b, i - 1]
            tok = int(x[b, i].item())
            excess[b, i] = (prev_p * prev_lp).sum() - prev_lp[tok]
            if gate is not None and addr is not None:
                p_pub = gate[b, i - 1, 0].detach() * prev_p[tok]
                p_mem = torch.tensor(0.0)
                for e in range(model.parts):
                    mass = sum(
                        (addr[b, e, i - 1, j].detach() for j in range(i) if int(x[b, j].item()) == tok),
                        torch.tensor(0.0),
                    )
                    p_mem = p_mem + gate[b, i - 1, e + 1].detach() * mass
                gamma[b, i] = p_pub / (p_pub + p_mem)

    wmode = model.feature_write
    D = torch.zeros((bsz, seq_len, model.study_dim), dtype=torch.float32)
    for b in range(bsz):
        for i in range(seq_len):
            tok = int(x[b, i].item())
            ux = U[tok]
            if wmode == "count":
                D[b, i] = ux
            elif wmode == "post":
                D[b, i] = ux if i == 0 else gamma[b, i] * (ux - p_all[b, i - 1] @ U)
            elif wmode == "select":
                if i == 0:
                    D[b, i] = ux
                else:
                    err = ux - p_all[b, i - 1] @ U
                    st = torch.sigmoid(model.write_slope * (excess[b, i] - model.write_threshold))
                    if "unweighted" in disable_set:
                        st = torch.ones_like(st)
                    err = (err.reshape(4, -1) * st[:, None]).reshape(-1)
                    D[b, i] = gamma[b, i] * err
            elif wmode in ("sig", "signp"):
                w = 2.0 * torch.sigmoid(4.0 * (model.feature_write_a[0] * excess[b, i] + model.feature_write_b[0]))
                if "unweighted" in disable_set:
                    w = torch.tensor(1.0)
                D[b, i] = w * ux
            else:  # "gated", "gatep"
                if i == 0:
                    D[b, i] = ux
                else:
                    w = 2.0 * torch.sigmoid(4.0 * (model.feature_write_a[0] * excess[b, i] + model.feature_write_b[0]))
                    if "unweighted" in disable_set:
                        w = torch.tensor(1.0)
                    D[b, i] = gamma[b, i] * w * (ux - p_all[b, i - 1] @ U)

    S = torch.cumsum(D, dim=1)
    u = _rms_norm(S)
    r = 2.0 * torch.sigmoid(model.study_w(h).float())

    # Context and gain.
    cond = model.feature_cond
    if cond == "static":
        context = None
        gain = torch.ones((bsz, seq_len, model.feature_width), dtype=torch.float32)
    else:
        if cond == "hidden":
            context = h.float()
        else:
            emb = model.tok_emb(x).float()
            k_lag = model.feature_lag_k.float()
            lag_sum = torch.zeros_like(emb)
            for b in range(bsz):
                for t in range(seq_len):
                    acc = torch.zeros((model.dim,), dtype=torch.float32)
                    for lag in range(9):
                        if t - lag >= 0:
                            acc = acc + k_lag[lag] * emb[b, t - lag]
                    lag_sum[b, t] = acc
            lag_ctx = _rms_norm(lag_sum)
            context = lag_ctx if cond == "lag" else (lag_ctx + h.float()) / math.sqrt(2.0)
        gain = 2.0 * torch.sigmoid(model.feature_cond_proj(context).float())

    if "flatgate" in disable_set:
        r = r.mean(dim=-1, keepdim=True).expand_as(r)
    if "exchange" in disable_set:
        u = torch.roll(u, shifts=1, dims=0)
    if "flatgain" in disable_set:
        gain = gain.mean(dim=-1, keepdim=True).expand_as(gain)
    if "rotate" in disable_set:
        gain = torch.roll(gain, shifts=1, dims=-1)

    v0 = (u.reshape(bsz, seq_len, 4, model.study_group_dim) * r.unsqueeze(-1)).reshape(
        bsz, seq_len, model.study_dim
    )
    pre = model.feature_in(u).float()
    if "feature" in disable_set:
        features = torch.zeros_like(pre)
        delta = torch.zeros_like(v0)
    else:
        mode = model.feature_mode
        M = model.feature_width
        scale = 1.0
        if mode == "relu":
            features = F.relu(pre) * gain
        elif mode == "signed":
            features = pre * gain
        elif mode in ("top16", "top32"):
            k_eff = min(16 if mode == "top16" else 32, M)
            act = F.relu(pre)
            if k_eff < M:
                tv, ti = torch.topk(act, k=k_eff, dim=-1)
                act = torch.zeros_like(act).scatter(-1, ti, tv)
            features = act * gain
            scale = math.sqrt(M / k_eff)
        else:
            k_eff = min(16 if mode == "joint16" else 32, M)
            w_act = F.relu(pre) * gain
            if k_eff < M:
                tv, ti = torch.topk(w_act, k=k_eff, dim=-1)
                features = torch.zeros_like(w_act).scatter(-1, ti, tv)
            else:
                features = w_act
            scale = math.sqrt(M / k_eff)
        delta = scale * model.feature_out(features).float()

    lp_prime = (z + (v0 + delta) @ U.T).log_softmax(dim=-1)
    return common, (lp_prime, gate, addr), dict(
        u=u, r=r, D=D, features=features, gain=gain, pre=pre, context=context, v_total=v0 + delta
    )


@pytest.mark.parametrize("wmode", ["post", "select", "count"])
def test_study_seed_parity_disable_feature_and_static_no_idle(wmode: str) -> None:
    x, _ = _mixed_xy(2, 9, SMALL_KW["vocab"], seed=5)

    torch.manual_seed(111)
    st = Study(f"study_{wmode}_4_16_gridpast1", **SMALL_KW)
    torch.manual_seed(111)
    fm = FeatureMemory(f"feature_{wmode}_hidden_top16_32_16_gridpast1", **SMALL_KW)
    torch.manual_seed(111)
    fm_static = FeatureMemory(f"feature_{wmode}_static_top16_32_16_gridpast1", **SMALL_KW)

    assert fm.feature_width == 32 and fm.feature_mode == "top16" and fm.feature_cond == "hidden"
    assert fm_static.feature_cond == "static"
    assert fm_static.feature_cond_proj is None and fm_static.feature_lag_k is None

    # Exact Study parameter parity and bit-for-bit A / Dout parity across static vs hidden.
    for name, val in st.state_dict().items():
        assert torch.equal(fm.state_dict()[name], val)
        assert torch.equal(fm_static.state_dict()[name], val)
    assert torch.equal(fm.feature_in.weight, fm_static.feature_in.weight)
    assert torch.equal(fm.feature_in.bias, fm_static.feature_in.bias)
    assert torch.equal(fm.feature_out.weight, fm_static.feature_out.weight)

    # Check A unit-norm rows, zero biases, Dout no bias.
    assert torch.allclose(fm.feature_in.weight.norm(dim=-1), torch.ones(32), atol=1e-6)
    assert torch.all(fm.feature_in.bias == 0.0)
    assert fm.feature_out.bias is None
    assert torch.all(fm.feature_cond_proj.bias == 0.0)

    # disable=('feature',) matches parent Study numerically.
    with torch.no_grad():
        st_rev = st.predict(x)
        fm_rev = fm.predict(x, disable=("feature",))
    for a, b in zip(st_rev, fm_rev):
        assert torch.allclose(a, b, atol=1e-6)

    # Check sig/gated vs signp/gatep initial write parameters.
    for wm, exp_a in (("sig", 0.0), ("gated", 0.0), ("signp", 0.2), ("gatep", 0.2)):
        m_w = FeatureMemory(f"feature_{wm}_static_relu_16_8_dense", **SMALL_KW)
        assert math.isclose(float(m_w.feature_write_a.item()), exp_a, abs_tol=1e-6)
        assert float(m_w.feature_write_b.item()) == 0.0


@pytest.mark.parametrize(
    ("wmode", "cond", "map_mode", "width_m", "sub"),
    [
        ("post", "hidden", "relu", 32, "gridpast1"),
        ("select", "both", "top16", 64, "gridpast"),
        ("count", "lag", "top32", 12, "dense"),  # M < 32 clamps topk safely
        ("sig", "static", "joint16", 48, "dense"),
        ("signp", "both", "joint32", 64, "gridpast1"),
        ("gated", "hidden", "signed", 32, "gridpast"),
        ("gatep", "lag", "joint32", 16, "gridpast1"),  # M < 32 clamps topk safely
    ],
)
def test_naive_math_reference_and_top_magnitude(
    wmode: str, cond: str, map_mode: str, width_m: int, sub: str
) -> None:
    torch.manual_seed(202)
    m = FeatureMemory(f"feature_{wmode}_{cond}_{map_mode}_{width_m}_16_{sub}", **SMALL_KW)
    with torch.no_grad():
        if m.grid:
            m.offsets.normal_(0.0, 0.2)
        if m.feature_write_a is not None:
            m.feature_write_a.fill_(0.28)
            m.feature_write_b.fill_(-0.15)
        if m.feature_cond_proj is not None:
            m.feature_cond_proj.bias.normal_(0.0, 0.4)
        if m.feature_lag_k is not None:
            m.feature_lag_k.copy_(torch.linspace(-0.2, 0.6, 9))
        m.study_w.weight.normal_(0.0, 0.25)
        m.study_w.bias.normal_(0.0, 0.2)
        m.feature_in.bias.normal_(0.0, 0.1)

    x, _ = _mixed_xy(2, 12, SMALL_KW["vocab"], seed=29)
    with torch.no_grad():
        common, rev, info = m.traces(x)
        pred = m.predict(x)
        ref_common, ref_rev, ref_info = _naive_feature_reference(m, x)

    for a, b in zip(pred, rev):
        if a is None:
            assert b is None
        else:
            assert torch.allclose(a, b, atol=1e-6)
    assert torch.allclose(common[0], ref_common[0], atol=1e-6)
    assert torch.allclose(rev[0], ref_rev[0], atol=1e-5)
    assert torch.allclose(Predictor.distribution(rev, x).sum(dim=-1), torch.ones(2, 12), atol=1e-5)

    for key in ("u", "r", "D", "features", "gain", "pre"):
        assert torch.allclose(info[key], ref_info[key], atol=1e-5), f"Mismatch in {key}"
    if cond == "static":
        assert info["context"] is None and torch.all(info["gain"] == 1.0)
    else:
        assert torch.allclose(info["context"], ref_info["context"], atol=1e-5)

    # Check sparsity bound and sqrt(M / k_eff) scaling on top/joint modes.
    if map_mode.startswith(("top", "joint")):
        k_req = 16 if map_mode.endswith("16") else 32
        k_eff = min(k_req, width_m)
        nnz = (info["features"] != 0.0).sum(dim=-1)
        assert torch.all(nnz <= k_eff)
        v0 = (info["u"].reshape(2, 12, 4, 4) * info["r"].unsqueeze(-1)).reshape(2, 12, 16)
        exp_delta = math.sqrt(width_m / k_eff) * m.feature_out(info["features"]).float()
        v_tot, _, _ = m.correction(info["u"], info["r"], info["gain"])
        assert torch.allclose(v_tot, v0 + exp_delta, atol=1e-5)

    # M=256 and M=512 smoke check.
    if wmode == "post":
        for big_m in (256, 512):
            mb = FeatureMemory(f"feature_post_hidden_top32_{big_m}_16_dense", **SMALL_KW)
            with torch.no_grad():
                assert mb.predict(x[:, :3])[0].shape == (2, 3, SMALL_KW["vocab"])


def test_interventions_correction_2d_3d_and_joint_vs_top_distinction() -> None:
    torch.manual_seed(303)
    m = FeatureMemory("feature_select_both_joint16_48_16_gridpast", **SMALL_KW)
    with torch.no_grad():
        m.offsets.normal_(0.0, 0.25)
        m.study_w.weight.normal_(0.0, 0.3)
        m.study_w.bias.normal_(0.0, 0.2)
        m.feature_cond_proj.weight.normal_(0.0, 0.4)
        m.feature_cond_proj.bias.normal_(0.0, 0.5)

    x, _ = _mixed_xy(3, 10, SMALL_KW["vocab"], seed=41)
    with torch.no_grad():
        base_common, base_rev, base_info = m.traces(x)

        # study off returns exact common and all-None trace fields.
        c_off, r_off, i_off = m.traces(x, disable="study")
        assert torch.equal(r_off[0], base_common[0])
        assert all(v is None for v in i_off.values())

        for flag in ("memory", "feature", "flatgate", "flatgain", "rotate", "exchange"):
            c_f, rev_f, info_f = m.traces(x, disable=(flag,))
            ref_c, ref_rev, ref_info = _naive_feature_reference(m, x, disable=(flag,))
            assert torch.allclose(rev_f[0], ref_rev[0], atol=1e-5)
            for key in ("u", "r", "features", "gain", "pre"):
                assert torch.allclose(info_f[key], ref_info[key], atol=1e-5)
            if flag == "rotate":
                # rotate rolls gain without altering gridpast's memory pointer gate.
                assert torch.equal(c_f[1], base_common[1])
                assert torch.equal(info_f["gain"], torch.roll(base_info["gain"], 1, -1))
            if flag == "flatgain":
                assert torch.allclose(
                    info_f["gain"],
                    base_info["gain"].mean(dim=-1, keepdim=True).expand_as(base_info["gain"]),
                    atol=1e-6,
                )
            if flag == "exchange":
                assert torch.equal(info_f["u"], torch.roll(base_info["u"], 1, 0))

        # Direct correction() supports both 3D and 2D inputs and disable flags.
        v3, f3, p3 = m.correction(base_info["u"], base_info["r"], base_info["gain"], disable=("rotate",))
        _, _, rot_info = m.traces(x, disable=("rotate",))
        assert torch.allclose(f3, rot_info["features"], atol=1e-5)
        v2, f2, p2 = m.correction(
            base_info["u"][:, 4, :], base_info["r"][:, 4, :], base_info["gain"][:, 4, :], disable=("rotate",)
        )
        assert torch.allclose(v2, v3[:, 4, :], atol=1e-5)
        assert torch.allclose(f2, f3[:, 4, :], atol=1e-5)
        assert torch.allclose(p2, p3[:, 4, :], atol=1e-5)

    # Differentiable correction() flows gradient into u, r, gain, A, Dout.
    u_g = base_info["u"].detach().clone().requires_grad_(True)
    r_g = base_info["r"].detach().clone().requires_grad_(True)
    g_g = base_info["gain"].detach().clone().requires_grad_(True)
    v_tot, _, _ = m.correction(u_g, r_g, g_g)
    v_tot.pow(2).mean().backward()
    assert u_g.grad is not None and u_g.grad.abs().max() > 0.0
    assert r_g.grad is not None and r_g.grad.abs().max() > 0.0
    assert g_g.grad is not None and g_g.grad.abs().max() > 0.0


def test_causality_T1_gradients_bf16_reload_and_validation(tmp_path: Path) -> None:
    torch.manual_seed(404)
    m = FeatureMemory("feature_gatep_both_top16_48_16_gridpast", **SMALL_KW)
    with torch.no_grad():
        m.offsets.normal_(0.0, 0.2)
        m.feature_lag_k.copy_(torch.linspace(0.5, -0.2, 9))
        m.feature_write_b.fill_(-0.15)

    x, y = _mixed_xy(2, 15, SMALL_KW["vocab"], seed=55)
    cut = 9
    x_mut = x.clone()
    x_mut[:, cut:] = (x_mut[:, cut:] + 6) % SMALL_KW["vocab"]

    with torch.no_grad():
        _, rev_full, info_full = m.traces(x)
        _, rev_mut, info_mut = m.traces(x_mut)
        _, rev_trunc, info_trunc = m.traces(x[:, :cut])
    for o_rev, o_info in ((rev_mut, info_mut), (rev_trunc, info_trunc)):
        assert torch.allclose(rev_full[0][:, :cut], o_rev[0][:, :cut], atol=1e-5)
        for key in ("u", "r", "D", "gamma", "features", "gain", "pre", "context"):
            assert torch.allclose(info_full[key][:, :cut], o_info[key][:, :cut], atol=1e-5)

    # T = 1 sanity across writes.
    with torch.no_grad():
        _, rev1, info1 = m.traces(x[:, :1])
        _, ref1, _ = _naive_feature_reference(m, x[:, :1])
    assert torch.allclose(rev1[0], ref1[0], atol=1e-5)
    assert info1["strength"] is None

    # Full-model finite gradients across static and conditioned variants + CPU BF16 autocast.
    for arm in (
        "feature_gatep_both_top16_48_16_gridpast",
        "feature_signp_static_signed_32_16_dense",
        "feature_select_lag_joint16_32_16_gridpast1",
    ):
        torch.manual_seed(505)
        mm = FeatureMemory(arm, **SMALL_KW)
        mm(x, y).mean().backward()
        for name, p in mm.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name} ({arm})"

        mm.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            _, rev_bf, _ = mm.traces(x)
            bf_loss = -Predictor.target(rev_bf, x, y).mean()
        assert rev_bf[0].dtype == torch.float32 and torch.isfinite(rev_bf[0]).all()
        bf_loss.backward()
        for name, p in mm.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad BF16 grad on {name}"

    # state_dict save & reload roundtrip.
    ckpt = tmp_path / "fm.pt"
    torch.save(m.state_dict(), ckpt)
    m2 = FeatureMemory("feature_gatep_both_top16_48_16_gridpast", **SMALL_KW)
    m2.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    with torch.no_grad():
        assert torch.equal(m.predict(x)[0], m2.predict(x)[0])

    # Invalid arms & correction shapes.
    for bad in (
        "study_post_4_16_dense",
        "feature_bad_hidden_relu_32_16_dense",
        "feature_post_bad_relu_32_16_dense",
        "feature_post_hidden_bad_32_16_dense",
        "feature_post_hidden_relu_0_16_dense",
        "feature_post_hidden_relu_32_10_dense",  # K not divisible by 4
        "feature_post_hidden_relu_32_16_one",
    ):
        with pytest.raises(ValueError):
            FeatureMemory(bad, **SMALL_KW)
    with pytest.raises(ValueError):
        m.correction(torch.zeros(2, 15), torch.zeros(2, 4), torch.zeros(2, 48))
    with pytest.raises(ValueError):
        m.correction(torch.zeros(2, 16), torch.zeros(2, 3), torch.zeros(2, 48))
    with pytest.raises(ValueError):
        m.correction(torch.zeros(2, 16), torch.zeros(2, 4), torch.zeros(2, 47))
