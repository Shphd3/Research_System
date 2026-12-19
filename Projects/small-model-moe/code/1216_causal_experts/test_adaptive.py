"""CPU unit tests for Adaptive LM-learned write gates on top of Salient."""
from __future__ import annotations

import math

import pytest
import torch

from adaptive import Adaptive
from expert import Predictor
from salient import Salient

SMALL_KW = dict(vocab=29, dim=32, layers=2, heads=4, span=24, rank=16)


def _sample_xy(
    batch: int, seq_len: int, vocab: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    if seq_len >= 5:
        x[:, 3] = x[:, 1]
        x[:, 4] = x[:, 0]
        y[:, 2] = x[:, 1]
    return x, y


def _naive_adaptive_reference(
    model: Adaptive,
    x: torch.Tensor,
    disable: tuple[str, ...] = (),
):
    """Independent position-by-position reference for Adaptive write gates & readouts."""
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

    gamma = torch.ones((bsz, seq_len), dtype=torch.float32)
    excess = torch.zeros((bsz, seq_len), dtype=torch.float32)
    f_feat = torch.zeros((bsz, seq_len, 3), dtype=torch.float32)
    p_all = lp.detach().exp()

    for b in range(bsz):
        for i in range(1, seq_len):
            prev_lp_i = lp[b, i - 1].detach()
            prev_p_i = p_all[b, i - 1]
            tok = int(x[b, i].item())
            info_i = -prev_lp_i[tok]
            ent_i = -(prev_p_i * prev_lp_i).sum()
            excess[b, i] = info_i - ent_i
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
            f_feat[b, i, 0] = info_i
            f_feat[b, i, 1] = ent_i
            f_feat[b, i, 2] = 1.0 - gamma[b, i]

    dim_k = model.salient_dim
    weight = torch.ones((bsz, seq_len), dtype=torch.float32)
    u_out = torch.zeros((bsz, seq_len, dim_k), dtype=torch.float32)
    U = model.salient_u.float()

    for b in range(bsz):
        running = torch.zeros((dim_k,), dtype=torch.float32)
        for i in range(seq_len):
            tok = int(x[b, i].item())
            if "plainwrite" in disable_set:
                w_i = torch.tensor(1.0, dtype=torch.float32)
            else:
                g_val = torch.tensor(0.0, dtype=torch.float32)
                has_term = False
                if model.use_scalar and "noinfo" not in disable_set:
                    g_val = g_val + 4.0 * torch.dot(f_feat[b, i], model.adaptive_a.float())
                    has_term = True
                if model.use_token and "nolex" not in disable_set:
                    g_val = g_val + 8.0 * model.adaptive_b[tok, 0].float()
                    has_term = True
                if model.use_context and "nostate" not in disable_set:
                    g_val = g_val + torch.dot(h[b, i].float(), model.adaptive_w.weight[0].float())
                    has_term = True
                w_i = torch.exp(torch.clamp(g_val, -6.0, 6.0)) if has_term else torch.tensor(1.0)
            weight[b, i] = w_i
            running = running + w_i * U[tok]
            u_out[b, i] = running * torch.rsqrt(running.pow(2).mean() + 1e-5)

    r = model.salient_w(h).float().softmax(dim=-1)
    if "flatgate" in disable_set:
        r = torch.cat(
            [r[..., :1], r[..., 1:].mean(dim=-1, keepdim=True).expand_as(r[..., 1:])], dim=-1
        )
    if "rollgate" in disable_set:
        r = torch.cat([r[..., :1], torch.roll(r[..., 1:], shifts=1, dims=-1)], dim=-1)
    if "exchange" in disable_set:
        u_out = torch.roll(u_out, shifts=1, dims=0)

    B_mat = model.salient_b.float()
    delta = torch.zeros_like(z)
    for e in range(model.salient_experts):
        delta = delta + 4.0 * r[..., e + 1 : e + 2] * (u_out @ B_mat[e])
    z_prime = z + delta
    lp_prime = z_prime.log_softmax(dim=-1)
    return common, (lp_prime, gate, addr), z, z_prime, dict(
        r=r, u=u_out, weight=weight, gamma=gamma, excess=excess
    )


def test_arm_parsing_and_parameter_allocation() -> None:
    expected_extra = {
        "scalar": {"adaptive_a"},
        "token": {"adaptive_b"},
        "context": {"adaptive_w.weight"},
        "score": {"adaptive_a", "adaptive_b"},
        "dual": {"adaptive_a", "adaptive_b", "adaptive_w.weight"},
    }
    for mode, extras in expected_extra.items():
        torch.manual_seed(7)
        base = Salient("salient_flat_3_5_gridpast1", **SMALL_KW)
        torch.manual_seed(7)
        arm = f"adaptive_{mode}_3_5_gridpast1"
        model = Adaptive(arm, **SMALL_KW)

        assert model.arm == arm
        assert model.adaptive_mode == mode
        assert model.salient_mode == "flat"
        assert model.parts == base.parts

        base_keys = set(base.state_dict().keys())
        model_keys = set(model.state_dict().keys())
        assert model_keys - base_keys == extras
        assert base_keys - model_keys == set()
        for k in base_keys:
            assert torch.equal(model.state_dict()[k], base.state_dict()[k])
        for k in extras:
            assert torch.all(model.state_dict()[k] == 0.0)

        if "adaptive_w.weight" in extras:
            assert model.adaptive_w is not None and model.adaptive_w.bias is None

    for bad_arm in (
        "salient_flat_2_6_dense",
        "adaptive_unknown_2_6_dense",
        "adaptive_scalar_0_6_dense",
        "adaptive_scalar_2_0_dense",
        "adaptive_scalar_2_6_one",
        "adaptive_scalar_2_6",
    ):
        with pytest.raises(ValueError):
            Adaptive(bad_arm, **SMALL_KW)
    with pytest.raises(TypeError):
        Adaptive(42, **SMALL_KW)  # type: ignore[arg-type]


@pytest.mark.parametrize("mode", ["scalar", "token", "context", "score", "dual"])
@pytest.mark.parametrize("sub", ["dense", "gridpast1", "gridpast"])
def test_init_matches_salient_flat_exactly(mode: str, sub: str) -> None:
    torch.manual_seed(123)
    flat = Salient(f"salient_flat_2_6_{sub}", **SMALL_KW)
    torch.manual_seed(123)
    model = Adaptive(f"adaptive_{mode}_2_6_{sub}", **SMALL_KW)

    x, _ = _sample_xy(2, 8, SMALL_KW["vocab"], seed=5)
    with torch.no_grad():
        f_common, f_rev, f_info = flat.traces(x)
        m_common, m_rev, m_info = model.traces(x)
        m_pred = model.predict(x)

    for a, b in zip(f_rev, m_rev):
        if a is None:
            assert b is None
        else:
            assert torch.allclose(a, b, atol=1e-6)
    for a, b in zip(m_pred, m_rev):
        if a is None:
            assert b is None
        else:
            assert torch.equal(a, b)
    assert torch.all(m_info["weight"] == 1.0)
    assert torch.allclose(m_info["u"], f_info["u"], atol=1e-6)
    assert torch.allclose(m_info["r"], f_info["r"], atol=1e-6)
    assert torch.allclose(m_info["gamma"], f_info["gamma"], atol=1e-6)
    assert torch.allclose(m_info["excess"], f_info["excess"], atol=1e-6)
    assert torch.equal(m_common[0], f_common[0])


@pytest.mark.parametrize("mode", ["scalar", "token", "context", "score", "dual"])
@pytest.mark.parametrize("sub", ["dense", "gridpast1", "gridpast"])
@pytest.mark.parametrize("experts", [1, 3])
def test_independent_formula_and_revise(mode: str, sub: str, experts: int) -> None:
    torch.manual_seed(77)
    model = Adaptive(f"adaptive_{mode}_{experts}_5_{sub}", **SMALL_KW)
    with torch.no_grad():
        if model.grid:
            model.offsets.normal_(0.0, 0.25)
        if model.adaptive_a is not None:
            model.adaptive_a.copy_(torch.tensor([0.12, -0.09, 0.35]))
        if model.adaptive_b is not None:
            model.adaptive_b.normal_(0.0, 0.25)
        if model.adaptive_w is not None:
            model.adaptive_w.weight.normal_(0.0, 0.2)
        model.salient_w.weight.normal_(0.0, 0.25)
        model.salient_w.bias.normal_(0.0, 0.2)

    x, _ = _sample_xy(2, 9, SMALL_KW["vocab"], seed=13)
    with torch.no_grad():
        common, revised, info = model.traces(x)
        pred = model.predict(x)
        ref_common, ref_rev, z, ref_z_prime, ref_info = _naive_adaptive_reference(model, x)

    for a, b in zip(pred, revised):
        if a is None:
            assert b is None
        else:
            assert torch.allclose(a, b, atol=1e-6)
    assert torch.allclose(common[0], ref_common[0], atol=1e-6)
    if common[1] is not None:
        assert torch.equal(revised[1], common[1])
        assert torch.equal(revised[2], common[2])

    for key in ("r", "u", "weight", "gamma", "excess"):
        assert info[key] is not None and info[key].shape == ref_info[key].shape
        assert torch.allclose(info[key], ref_info[key], atol=1e-5)
    assert torch.allclose(revised[0], ref_rev[0], atol=1e-5)
    assert torch.allclose(Predictor.distribution(revised, x).sum(dim=-1), torch.ones(2, 9), atol=1e-5)

    with torch.no_grad():
        assert torch.allclose(model.revise(z, info["u"], info["r"]), ref_z_prime, atol=1e-5)
        assert torch.allclose(
            model.revise(z[:, 5, :], info["u"][:, 5, :], info["r"][:, 5, :]),
            ref_z_prime[:, 5, :],
            atol=1e-5,
        )


def test_token_and_context_predict_skip_stats_computation(monkeypatch: pytest.MonkeyPatch) -> None:
    x, _ = _sample_xy(2, 9, SMALL_KW["vocab"], seed=29)
    for mode in ("token", "context"):
        model = Adaptive(f"adaptive_{mode}_2_5_gridpast", **SMALL_KW)
        # traces() must still return full gamma and excess.
        with torch.no_grad():
            _, _, info = model.traces(x)
        assert info["gamma"].shape == (2, 9) and info["excess"].shape == (2, 9)

        # predict() must not call _public_posterior (no f, gamma, or p_prev overhead).
        def _forbid(*args, **kwargs):
            raise AssertionError("_public_posterior must not run during token/context predict()")

        monkeypatch.setattr(model, "_public_posterior", _forbid)
        with torch.no_grad():
            lp, gate, addr = model.predict(x)
        assert lp.shape == (2, 9, SMALL_KW["vocab"]) and gate is not None and addr is not None

    # dual with noinfo or plainwrite also skips stats during predict().
    dual = Adaptive("adaptive_dual_2_5_gridpast", **SMALL_KW)
    monkeypatch.setattr(
        dual,
        "_public_posterior",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should skip stats")),
    )
    with torch.no_grad():
        dual.predict(x, disable=("noinfo",))
        dual.predict(x, disable=("plainwrite",))


def test_interventions_including_noinfo_nolex_nostate() -> None:
    torch.manual_seed(42)
    model = Adaptive("adaptive_dual_4_6_gridpast", **SMALL_KW)
    with torch.no_grad():
        model.offsets.normal_(0.0, 0.25)
        model.adaptive_a.copy_(torch.tensor([0.15, -0.1, 0.4]))
        model.adaptive_b.normal_(0.0, 0.3)
        model.adaptive_w.weight.normal_(0.0, 0.25)
        model.salient_w.weight.normal_(0.0, 0.3)
        model.salient_w.bias.normal_(0.0, 0.2)

    x, _ = _sample_xy(3, 10, SMALL_KW["vocab"], seed=31)
    with torch.no_grad():
        base_common, base_rev, base_info = model.traces(x)

        # salient off -> exact common
        _, r_off, i_off = model.traces(x, disable="salient")
        assert torch.equal(r_off[0], base_common[0])
        assert all(v is None for v in i_off.values())

        # plainwrite -> weight=1
        _, r_pw, i_pw = model.traces(x, disable=("plainwrite",))
        assert torch.all(i_pw["weight"] == 1.0)
        assert not torch.allclose(r_pw[0], base_rev[0])

        # noinfo / nolex / nostate individually and together
        for flag in ("noinfo", "nolex", "nostate"):
            _, rev_f, info_f = model.traces(x, disable=(flag,))
            _, ref_f, _, _, ref_info_f = _naive_adaptive_reference(model, x, disable=(flag,))
            assert torch.allclose(info_f["weight"], ref_info_f["weight"], atol=1e-5)
            assert torch.allclose(rev_f[0], ref_f[0], atol=1e-5)
            assert not torch.allclose(info_f["weight"], base_info["weight"])

        _, rev_all_off, info_all_off = model.traces(x, disable=("noinfo", "nolex", "nostate"))
        assert torch.all(info_all_off["weight"] == 1.0)
        assert torch.allclose(rev_all_off[0], r_pw[0], atol=1e-6)

        # memory, flatgate, rollgate, exchange match independent reference
        for flag in ("memory", "flatgate", "rollgate", "exchange"):
            _, rev_f, info_f = model.traces(x, disable=(flag,))
            _, ref_f, _, _, ref_info_f = _naive_adaptive_reference(model, x, disable=(flag,))
            assert torch.allclose(rev_f[0], ref_f[0], atol=1e-5)
            assert torch.allclose(info_f["r"], ref_info_f["r"], atol=1e-5)
            assert torch.allclose(info_f["u"], ref_info_f["u"], atol=1e-5)
            if flag == "memory":
                assert rev_f[1] is None and rev_f[2] is None
                assert torch.all(info_f["gamma"] == 1.0)


@pytest.mark.parametrize("mode", ["scalar", "token", "context", "score", "dual"])
def test_single_step_T1_and_single_expert_E1(mode: str) -> None:
    torch.manual_seed(17)
    model = Adaptive(f"adaptive_{mode}_1_4_gridpast1", **SMALL_KW)
    with torch.no_grad():
        if model.adaptive_a is not None:
            model.adaptive_a.fill_(0.3)
        if model.adaptive_b is not None:
            model.adaptive_b.fill_(0.2)
        if model.adaptive_w is not None:
            model.adaptive_w.weight.fill_(0.05)

    x, y = _sample_xy(2, 1, SMALL_KW["vocab"], seed=19)
    _, revised, info = model.traces(x)
    _, ref_rev, _, _, ref_info = _naive_adaptive_reference(model, x)

    assert info["gamma"].shape == (2, 1) and torch.all(info["gamma"] == 1.0)
    assert info["excess"].shape == (2, 1) and torch.all(info["excess"] == 0.0)
    if mode == "scalar":
        assert torch.all(info["weight"] == 1.0)
    assert torch.allclose(info["weight"], ref_info["weight"], atol=1e-5)
    assert torch.allclose(revised[0], ref_rev[0], atol=1e-5)

    loss = model(x, y).mean()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad T=1 grad on {name}"


@pytest.mark.parametrize(
    "arm",
    ["adaptive_dual_4_6_gridpast", "adaptive_context_2_5_dense", "adaptive_scalar_1_5_gridpast1"],
)
def test_strict_prefix_causality_and_truncation(arm: str) -> None:
    torch.manual_seed(99)
    model = Adaptive(arm, **SMALL_KW)
    with torch.no_grad():
        if model.grid:
            model.offsets.normal_(0.0, 0.2)
        if model.adaptive_a is not None:
            model.adaptive_a.copy_(torch.tensor([0.1, -0.08, 0.3]))
        if model.adaptive_b is not None:
            model.adaptive_b.normal_(0.0, 0.25)
        if model.adaptive_w is not None:
            model.adaptive_w.weight.normal_(0.0, 0.2)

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


@pytest.mark.parametrize("mode", ["scalar", "token", "context", "score", "dual"])
def test_gradients_detach_and_context_backbone_flow(mode: str) -> None:
    torch.manual_seed(55)
    model = Adaptive(f"adaptive_{mode}_3_5_gridpast1", **SMALL_KW)
    x, y = _sample_xy(2, 8, SMALL_KW["vocab"], seed=61)

    # Full LM loss from zero-initialized adaptive params must produce non-zero grads on them.
    loss = model(x, y).mean()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad on {name}"
    if model.adaptive_a is not None:
        assert model.adaptive_a.grad.abs().max() > 0.0
    if model.adaptive_b is not None:
        assert model.adaptive_b.grad.abs().max() > 0.0
    if model.adaptive_w is not None:
        assert model.adaptive_w.weight.grad.abs().max() > 0.0

    # Isolate gradients flowing strictly through u:
    # scalar/token/score must NEVER leak into backbone; context/dual MUST flow into backbone.
    model.zero_grad(set_to_none=True)
    if model.adaptive_w is not None:
        with torch.no_grad():
            model.adaptive_w.weight.normal_(0.0, 0.2)

    _, _, info = model.traces(x)
    assert not info["gamma"].requires_grad
    assert not info["excess"].requires_grad
    u_loss = (info["u"] * torch.linspace(-1.0, 1.0, info["u"].numel()).reshape_as(info["u"])).sum()
    u_loss.backward()

    if model.use_context:
        assert model.tok_emb.weight.grad is not None and model.tok_emb.weight.grad.abs().max() > 0.0
        assert model.adaptive_w.weight.grad is not None and model.adaptive_w.weight.grad.abs().max() > 0.0
    else:
        for name, param in model.named_parameters():
            if not name.startswith(("salient_", "adaptive_")):
                assert param.grad is None, f"Unexpected gradient leak from u into {name}"


def test_clamp_bounds_and_cpu_bf16_autocast() -> None:
    torch.manual_seed(88)
    model = Adaptive("adaptive_dual_4_8_gridpast", **SMALL_KW)
    x, y = _sample_xy(2, 9, SMALL_KW["vocab"], seed=71)

    with torch.no_grad():
        model.adaptive_b.fill_(10.0)
        _, _, info_hi = model.traces(x)
        assert torch.allclose(info_hi["weight"], torch.full((2, 9), math.exp(6.0)), atol=1e-3)

        model.adaptive_b.fill_(-10.0)
        _, _, info_lo = model.traces(x)
        assert torch.allclose(info_lo["weight"], torch.full((2, 9), math.exp(-6.0)), atol=1e-6)

        model.adaptive_a.copy_(torch.tensor([0.1, -0.05, 0.2]))
        model.adaptive_b.normal_(0.0, 0.15)
        model.adaptive_w.weight.normal_(0.0, 0.1)

    model.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        _, rev, info = model.traces(x)
        loss = -Predictor.target(rev, x, y).mean()
    assert rev[0].dtype == torch.float32 and torch.isfinite(rev[0]).all()
    assert info["weight"].dtype == torch.float32 and torch.isfinite(info["weight"]).all()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad BF16 grad on {name}"
