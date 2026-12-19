"""CPU unit tests for Salient causal salience-weighted memory and expert readouts."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from expert import Predictor
from salient import Salient

SMALL_KW = dict(vocab=29, dim=32, layers=2, heads=4, span=24, rank=16)


def _sample_xy(batch: int, seq_len: int, vocab: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    # Inject repeated tokens when long enough to exercise memory addressing and repeated writes.
    if seq_len >= 5:
        x[:, 3] = x[:, 1]
        x[:, 4] = x[:, 0]
        y[:, 2] = x[:, 1]
    return x, y


def _naive_reference(
    model: Salient,
    x: torch.Tensor,
    disable: tuple[str, ...] = (),
):
    """Independent position-by-position reference without cumsum or fused B matmul."""
    disable_set = set(disable)
    bsz, seq_len = x.shape
    h = model.encode(x)
    z = model.lm_head(h).float()
    lp = z.log_softmax(dim=-1)

    if model.parts and "memory" not in disable_set:
        gate, addr = model.address(h, x, lp, disable_set)
    else:
        gate, addr = None, None
    common = (lp, gate, addr)

    # Position-by-position gamma and excess.
    gamma = torch.ones((bsz, seq_len), dtype=torch.float32)
    excess = torch.zeros((bsz, seq_len), dtype=torch.float32)
    p_all = lp.detach().exp()

    for b in range(bsz):
        for i in range(1, seq_len):
            prev_lp_i = lp[b, i - 1].detach()
            prev_p_i = p_all[b, i - 1]
            tok = int(x[b, i].item())
            excess[b, i] = (prev_p_i * prev_lp_i).sum() - prev_lp_i[tok]
            if gate is not None and addr is not None:
                p_pub = gate[b, i - 1, 0].detach() * prev_p_i[tok]
                p_mem = torch.tensor(0.0, dtype=torch.float32)
                for e in range(model.parts):
                    mass = torch.tensor(0.0, dtype=torch.float32)
                    for j in range(i):
                        if int(x[b, j].item()) == tok:
                            mass = mass + addr[b, e, i - 1, j].detach()
                    p_mem = p_mem + gate[b, i - 1, e + 1].detach() * mass
                gamma[b, i] = p_pub / (p_pub + p_mem)

    # Position-by-position write weights, vectors, running sum S, and RMSNorm u.
    mode = model.salient_mode
    dim_k = model.salient_dim
    weight = torch.ones((bsz, seq_len), dtype=torch.float32)
    u_out = torch.zeros((bsz, seq_len, dim_k), dtype=torch.float32)
    U = model.salient_u.float()

    for b in range(bsz):
        running = torch.zeros((dim_k,), dtype=torch.float32)
        for i in range(seq_len):
            tok = int(x[b, i].item())
            if mode == "flat" or "plainwrite" in disable_set:
                w_i = torch.tensor(1.0, dtype=torch.float32)
            else:
                w_i = gamma[b, i] * torch.sigmoid(2.0 * (excess[b, i] - 1.5))
                if mode in ("learn", "post"):
                    a_val = model.salient_a[tok, 0].float()
                    w_i = w_i * torch.exp(torch.clamp(8.0 * a_val, -6.0, 6.0))
            weight[b, i] = w_i

            v_i = U[tok]
            if mode == "post" and i >= 1:
                v_i = v_i - p_all[b, i - 1] @ U
            running = running + w_i * v_i
            u_out[b, i] = running * torch.rsqrt(running.pow(2).mean() + 1e-5)

    r = model.salient_w(h).float().softmax(dim=-1)
    if "flatgate" in disable_set:
        r = torch.cat([r[..., :1], r[..., 1:].mean(dim=-1, keepdim=True).expand_as(r[..., 1:])], dim=-1)
    if "rollgate" in disable_set:
        r = torch.cat([r[..., :1], torch.roll(r[..., 1:], shifts=1, dims=-1)], dim=-1)
    if "exchange" in disable_set:
        u_out = torch.roll(u_out, shifts=1, dims=0)

    # Explicit per-expert readout expansion for independent verification.
    B_mat = model.salient_b.float()  # [E, K, V]
    delta = torch.zeros_like(z)
    for e in range(model.salient_experts):
        delta = delta + 4.0 * r[..., e + 1 : e + 2] * (u_out @ B_mat[e])
    z_prime = z + delta
    lp_prime = z_prime.log_softmax(dim=-1)
    return common, (lp_prime, gate, addr), z, z_prime, dict(
        r=r, u=u_out, weight=weight, gamma=gamma, excess=excess
    )


def test_arm_parsing_and_revise_validation() -> None:
    m = Salient("salient_post_3_5_gridpast1", **SMALL_KW)
    assert m.arm == "salient_post_3_5_gridpast1"
    assert m.salient_mode == "post"
    assert m.salient_experts == 3
    assert m.salient_dim == 5
    assert m.salient_sub == "gridpast1"
    assert m.parts == 1

    for bad_arm in (
        "study_post_2_8_dense",
        "salient_unknown_2_8_dense",
        "salient_flat_0_8_dense",
        "salient_flat_2_0_dense",
        "salient_flat_2_8_one",
        "salient_flat_2_8",
    ):
        with pytest.raises(ValueError):
            Salient(bad_arm, **SMALL_KW)
    with pytest.raises(TypeError):
        Salient(123, **SMALL_KW)  # type: ignore[arg-type]

    z2 = torch.zeros(2, SMALL_KW["vocab"])
    u2 = torch.zeros(2, 5)
    r2 = torch.zeros(2, 4)
    assert m.revise(z2, u2, r2).shape == (2, SMALL_KW["vocab"])

    with pytest.raises(ValueError):
        m.revise(torch.zeros(2, 3, 4, SMALL_KW["vocab"]), torch.zeros(2, 3, 4, 5), torch.zeros(2, 3, 4, 4))
    with pytest.raises(ValueError):
        m.revise(z2, torch.zeros(2, 6), r2)
    with pytest.raises(ValueError):
        m.revise(z2, u2, torch.zeros(2, 3))
    with pytest.raises(ValueError):
        m.revise(torch.zeros(2, SMALL_KW["vocab"] + 1), u2, r2)


@pytest.mark.parametrize("sub", ["dense", "gridpast1", "gridpast"])
@pytest.mark.parametrize("mode", ["flat", "fixed", "learn", "post"])
def test_super_init_parity_and_init_properties(sub: str, mode: str) -> None:
    experts = 4 if mode in ("flat", "post") else 1
    arm = f"salient_{mode}_{experts}_6_{sub}"

    torch.manual_seed(123)
    parent = Predictor(sub, **SMALL_KW)
    torch.manual_seed(123)
    model = Salient(arm, **SMALL_KW)

    assert model.arm == arm
    assert model.parts == parent.parts

    p_sd = parent.state_dict()
    m_sd = model.state_dict()
    for name, tensor in p_sd.items():
        assert name in m_sd
        assert torch.equal(m_sd[name], tensor)

    # Gate bias starts with bias[0] = ln(E), others 0.
    assert math.isclose(float(model.salient_w.bias[0].item()), math.log(experts), abs_tol=1e-6)
    assert torch.all(model.salient_w.bias[1:] == 0.0)

    if mode in ("learn", "post"):
        assert model.salient_a is not None
        assert model.salient_a.shape == (SMALL_KW["vocab"], 1)
        assert torch.all(model.salient_a == 0.0)
    else:
        assert model.salient_a is None

    # Disabling salient matches Predictor.predict exactly.
    x, _ = _sample_xy(2, 8, SMALL_KW["vocab"], seed=5)
    with torch.no_grad():
        p_out = parent.predict(x)
        m_out = model.predict(x, disable=("salient",))
    for a, b in zip(p_out, m_out):
        if a is None:
            assert b is None
        else:
            assert torch.equal(a, b)


@pytest.mark.parametrize("mode", ["flat", "fixed", "learn", "post"])
@pytest.mark.parametrize("sub", ["dense", "gridpast1", "gridpast"])
@pytest.mark.parametrize("experts", [1, 3])
def test_independent_formula_and_revise_2d_3d(mode: str, sub: str, experts: int) -> None:
    torch.manual_seed(77)
    model = Salient(f"salient_{mode}_{experts}_5_{sub}", **SMALL_KW)
    with torch.no_grad():
        if model.grid:
            model.offsets.normal_(0.0, 0.2)
        if model.salient_a is not None:
            model.salient_a.normal_(0.0, 0.35)
        model.salient_w.weight.normal_(0.0, 0.25)
        model.salient_w.bias.normal_(0.0, 0.2)

    x, _ = _sample_xy(2, 9, SMALL_KW["vocab"], seed=11)
    with torch.no_grad():
        common, revised, info = model.traces(x)
        pred = model.predict(x)
        ref_common, ref_revised, z, ref_z_prime, ref_info = _naive_reference(model, x)

    # predict() matches traces()[1] exactly.
    for a, b in zip(pred, revised):
        if a is None:
            assert b is None
        else:
            assert torch.allclose(a, b, atol=1e-6)

    # Common address/gate are preserved verbatim on revised parts.
    assert torch.allclose(common[0], ref_common[0], atol=1e-6)
    if common[1] is None:
        assert revised[1] is None and revised[2] is None
    else:
        assert torch.equal(revised[1], common[1])
        assert torch.equal(revised[2], common[2])

    for key in ("r", "u", "weight", "gamma", "excess"):
        assert key in info and info[key] is not None
        assert info[key].shape == ref_info[key].shape
        assert torch.allclose(info[key], ref_info[key], atol=1e-5)

    assert torch.allclose(revised[0], ref_revised[0], atol=1e-5)
    assert torch.allclose(revised[0].exp().sum(dim=-1), torch.ones(2, 9), atol=1e-5)
    dist = Predictor.distribution(revised, x)
    assert torch.allclose(dist.sum(dim=-1), torch.ones(2, 9), atol=1e-5)

    # Verify revise() on both 3D [B, T, V] and 2D [B, V] slices.
    with torch.no_grad():
        z_prime_3d = model.revise(z, info["u"], info["r"])
        assert torch.allclose(z_prime_3d, ref_z_prime, atol=1e-5)
        for t in (0, 4, 8):
            z_prime_2d = model.revise(z[:, t, :], info["u"][:, t, :], info["r"][:, t, :])
            assert torch.allclose(z_prime_2d, ref_z_prime[:, t, :], atol=1e-5)


@pytest.mark.parametrize("mode", ["flat", "fixed", "learn", "post"])
@pytest.mark.parametrize("sub", ["dense", "gridpast1"])
def test_single_step_T1_and_single_expert(mode: str, sub: str) -> None:
    torch.manual_seed(19)
    model = Salient(f"salient_{mode}_1_4_{sub}", **SMALL_KW)
    with torch.no_grad():
        if model.salient_a is not None:
            model.salient_a.fill_(0.25)

    x, y = _sample_xy(3, 1, SMALL_KW["vocab"], seed=23)
    common, revised, info = model.traces(x)
    _, ref_revised, _, _, ref_info = _naive_reference(model, x)

    assert info["gamma"].shape == (3, 1) and torch.all(info["gamma"] == 1.0)
    assert info["excess"].shape == (3, 1) and torch.all(info["excess"] == 0.0)
    assert info["weight"].shape == (3, 1)
    assert info["r"].shape == (3, 1, 2)
    assert info["u"].shape == (3, 1, 4)

    if mode == "flat":
        assert torch.allclose(info["weight"], torch.ones(3, 1), atol=1e-6)
    elif mode == "fixed":
        expected_w = torch.full((3, 1), math.copysign(1.0, 1.0) / (1.0 + math.exp(3.0)))
        assert torch.allclose(info["weight"], expected_w, atol=1e-6)
    else:
        expected_w = torch.full((3, 1), math.exp(2.0) / (1.0 + math.exp(3.0)))
        assert torch.allclose(info["weight"], expected_w, atol=1e-6)

    assert torch.allclose(revised[0], ref_revised[0], atol=1e-5)
    assert torch.allclose(info["u"], ref_info["u"], atol=1e-5)

    loss = model(x, y).mean()
    loss.backward()
    assert model.salient_u.grad is not None and torch.isfinite(model.salient_u.grad).all()
    assert model.salient_b.grad is not None and torch.isfinite(model.salient_b.grad).all()
    if model.salient_a is not None:
        assert model.salient_a.grad is not None and torch.isfinite(model.salient_a.grad).all()


def test_interventions_salient_memory_plainwrite_flatgate_rollgate_exchange() -> None:
    torch.manual_seed(42)
    model = Salient("salient_post_4_6_gridpast", **SMALL_KW)
    with torch.no_grad():
        model.offsets.normal_(0.0, 0.25)
        model.salient_a.normal_(0.0, 0.4)
        model.salient_w.weight.normal_(0.0, 0.35)
        model.salient_w.bias.normal_(0.0, 0.25)

    x, _ = _sample_xy(3, 10, SMALL_KW["vocab"], seed=31)
    with torch.no_grad():
        base_common, base_rev, base_info = model.traces(x)

        # 1. disable='salient' (also check string shorthand) returns exact common parts.
        c_dis, r_dis, i_dis = model.traces(x, disable="salient")
        assert torch.equal(r_dis[0], base_common[0])
        assert torch.equal(r_dis[1], base_common[1])
        assert torch.equal(r_dis[2], base_common[2])
        assert all(v is None for v in i_dis.values())
        assert torch.equal(model.predict(x, disable=("salient",))[0], c_dis[0])

        # 2. disable='memory' removes address/gate and forces gamma=1, keeping salient active.
        c_nomem, r_nomem, i_nomem = model.traces(x, disable=("memory",))
        _, ref_nomem, _, _, _ = _naive_reference(model, x, disable=("memory",))
        assert c_nomem[1] is None and c_nomem[2] is None
        assert r_nomem[1] is None and r_nomem[2] is None
        assert torch.all(i_nomem["gamma"] == 1.0)
        assert torch.allclose(r_nomem[0], ref_nomem[0], atol=1e-5)
        assert not torch.allclose(r_nomem[0], c_nomem[0])

        # 3. disable='plainwrite' forces weight=1 everywhere while keeping post centering.
        _, r_pw, i_pw = model.traces(x, disable=("plainwrite",))
        _, ref_pw, _, _, _ = _naive_reference(model, x, disable=("plainwrite",))
        assert torch.all(i_pw["weight"] == 1.0)
        assert torch.allclose(r_pw[0], ref_pw[0], atol=1e-5)
        assert not torch.allclose(r_pw[0], base_rev[0])

        # 4. disable='flatgate' preserves skip prob r[..., 0] and averages expert probs.
        _, r_fg, i_fg = model.traces(x, disable=("flatgate",))
        _, ref_fg, _, _, _ = _naive_reference(model, x, disable=("flatgate",))
        assert torch.allclose(i_fg["r"][..., 0], base_info["r"][..., 0], atol=1e-6)
        assert torch.allclose(
            i_fg["r"][..., 1:],
            base_info["r"][..., 1:].mean(dim=-1, keepdim=True).expand_as(base_info["r"][..., 1:]),
            atol=1e-6,
        )
        assert torch.allclose(i_fg["r"].sum(dim=-1), torch.ones(3, 10), atol=1e-6)
        assert torch.allclose(r_fg[0], ref_fg[0], atol=1e-5)

        # 5. disable='rollgate' preserves skip prob r[..., 0] and rolls expert probs by 1.
        _, r_rg, i_rg = model.traces(x, disable=("rollgate",))
        _, ref_rg, _, _, _ = _naive_reference(model, x, disable=("rollgate",))
        assert torch.allclose(i_rg["r"][..., 0], base_info["r"][..., 0], atol=1e-6)
        assert torch.allclose(i_rg["r"][..., 1:], torch.roll(base_info["r"][..., 1:], 1, -1), atol=1e-6)
        assert torch.allclose(r_rg[0], ref_rg[0], atol=1e-5)

        # 6. disable='exchange' rolls u along batch dim 0 without altering r.
        _, r_ex, i_ex = model.traces(x, disable=("exchange",))
        _, ref_ex, _, _, _ = _naive_reference(model, x, disable=("exchange",))
        assert torch.equal(i_ex["r"], base_info["r"])
        assert torch.equal(i_ex["u"], torch.roll(base_info["u"], 1, 0))
        assert torch.allclose(r_ex[0], ref_ex[0], atol=1e-5)
        assert not torch.allclose(r_ex[0], base_rev[0])


@pytest.mark.parametrize("arm", ["salient_post_4_6_gridpast", "salient_learn_2_5_dense"])
def test_strict_prefix_causality_and_truncation(arm: str) -> None:
    torch.manual_seed(99)
    model = Salient(arm, **SMALL_KW)
    with torch.no_grad():
        if model.grid:
            model.offsets.normal_(0.0, 0.2)
        if model.salient_a is not None:
            model.salient_a.normal_(0.0, 0.3)

    x, _ = _sample_xy(2, 12, SMALL_KW["vocab"], seed=41)
    cut = 7
    x_mut = x.clone()
    x_mut[:, cut:] = (x_mut[:, cut:] + 5) % SMALL_KW["vocab"]

    with torch.no_grad():
        _, rev_full, info_full = model.traces(x)
        _, rev_mut, info_mut = model.traces(x_mut)
        _, rev_trunc, info_trunc = model.traces(x[:, :cut])

    for other_rev, other_info in ((rev_mut, info_mut), (rev_trunc, info_trunc)):
        assert torch.allclose(rev_full[0][:, :cut], other_rev[0][:, :cut], atol=1e-5)
        if rev_full[1] is not None:
            assert torch.allclose(rev_full[1][:, :cut], other_rev[1][:, :cut], atol=1e-5)
            assert torch.allclose(rev_full[2][:, :, :cut, :cut], other_rev[2][:, :, :cut, :cut], atol=1e-5)
        for key in ("r", "u", "weight", "gamma", "excess"):
            assert torch.allclose(info_full[key][:, :cut], other_info[key][:, :cut], atol=1e-5)


@pytest.mark.parametrize("mode", ["flat", "fixed", "learn", "post"])
@pytest.mark.parametrize("sub", ["dense", "gridpast1"])
def test_full_gradients_and_detach_boundaries(mode: str, sub: str) -> None:
    torch.manual_seed(55)
    model = Salient(f"salient_{mode}_3_5_{sub}", **SMALL_KW)
    x, y = _sample_xy(2, 8, SMALL_KW["vocab"], seed=61)

    loss = model(x, y).mean()
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"

    assert model.salient_u.grad.abs().max() > 0.0
    assert model.salient_b.grad.abs().max() > 0.0
    assert model.salient_w.weight.grad.abs().max() > 0.0
    assert model.salient_w.bias.grad.abs().max() > 0.0
    if model.salient_a is not None:
        assert model.salient_a.grad.abs().max() > 0.0

    # Verify stop-gradient on s_i, gamma_i, and P[i-1]: loss on u alone must not flow to backbone/address.
    model.zero_grad(set_to_none=True)
    _, _, info = model.traces(x)
    assert not info["gamma"].requires_grad
    assert not info["excess"].requires_grad

    u_loss = (info["u"] * torch.linspace(-1.0, 1.0, info["u"].numel()).reshape_as(info["u"])).sum()
    u_loss.backward()

    assert model.salient_u.grad is not None and model.salient_u.grad.abs().max() > 0.0
    if model.salient_a is not None:
        assert model.salient_a.grad is not None and model.salient_a.grad.abs().max() > 0.0
    assert model.tok_emb.weight.grad is None
    for name, param in model.named_parameters():
        if not name.startswith("salient_"):
            assert param.grad is None, f"Leaked gradient from u into backbone/address param {name}"


def test_a_clamp_and_cpu_bf16_autocast() -> None:
    torch.manual_seed(88)
    model = Salient("salient_post_4_8_gridpast", **SMALL_KW)
    with torch.no_grad():
        model.salient_a.fill_(10.0)  # 8 * 10 = 80 -> clamped to 6.0

    x, y = _sample_xy(2, 9, SMALL_KW["vocab"], seed=71)
    with torch.no_grad():
        _, _, info = model.traces(x)
        expected_w = info["gamma"] * torch.sigmoid(2.0 * (info["excess"] - 1.5)) * math.exp(6.0)
        assert torch.allclose(info["weight"], expected_w, atol=1e-4)

    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.salient_a.normal_(0.0, 0.2)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        lp, gate, addr = model.predict(x)
        loss = -Predictor.target((lp, gate, addr), x, y).mean()
    assert lp.dtype == torch.float32 and torch.isfinite(lp).all()
    assert gate is not None and torch.isfinite(gate).all()
    assert addr is not None and torch.isfinite(addr).all()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad BF16 grad on {name}"
