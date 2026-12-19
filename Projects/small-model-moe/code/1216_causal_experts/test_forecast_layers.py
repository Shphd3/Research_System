"""CPU unit tests for ForecastLayers causal lagged forecast-residual grouped MoE mixin."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from expert import Predictor
from fair_layers import _BAL_STEP
from forecast_layers import ForecastLayers, parse_forecast_style
from grouped_layers import GroupedLayers

SMALL_KW = dict(vocab=29, dim=32, layers=4, heads=4, span=16, rank=16)


class GroupedPred(GroupedLayers, Predictor):
    pass


class ForecastPred(ForecastLayers, Predictor):
    pass


def _sample_xy(
    batch: int, seq_len: int, vocab: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    return x, y


def _manual_forecast_route(
    key: torch.Tensor,
    router_w: torch.Tensor,
    forecaster_w: torch.Tensor,
    groups: int,
    mode: str,
    lag: int,
    bias: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    bsz, seq_len, _ = key.shape
    l = F.linear(key.float(), router_w.float()).reshape(bsz, seq_len, groups, 4)
    s = l - l.mean(dim=-1, keepdim=True)
    raw_f = F.linear(key.float(), forecaster_w.float()).reshape(bsz, seq_len, groups, 4)
    raw_f = raw_f - raw_f.mean(dim=-1, keepdim=True)

    if lag == 0:
        f = raw_f
    elif seq_len <= lag:
        f = torch.zeros_like(raw_f)
    else:
        pad = torch.zeros((bsz, lag, groups, 4), dtype=raw_f.dtype, device=raw_f.device)
        f = torch.cat([pad, raw_f[:, :-lag]], dim=1)

    if bsz == 0 or seq_len <= lag:
        err = raw_f.sum() * 0.0
    else:
        s_t = s[:, lag:].detach()
        err = (f[:, lag:] - s_t).pow(2).mean() / s_t.pow(2).mean().clamp_min(0.01)

    if mode == "split":
        P, C = s + f, s - f
    elif mode == "assist":
        P, C = s, s - f
    elif mode == "prior":
        C = s - f
        if lag == 0:
            P = f
        elif seq_len <= lag:
            P = s
        else:
            P = torch.cat([s[:, :lag], f[:, lag:]], dim=1)
    elif mode == "innov":
        P = C = s - f
    elif mode == "sum":
        P = C = s + f
    else:  # "reserve"
        P, C = s + f, s

    if mode in ("innov", "sum"):
        sc = P + bias if bias is not None else P
        idx = torch.topk(sc, k=2, dim=-1).indices
        p_idx, c_idx = idx[..., :1], idx[..., 1:2]
        pair_raw = P.gather(-1, idx)
    else:
        p_sc = P + bias if bias is not None else P
        c_sc = C + bias if bias is not None else C
        p_idx = p_sc.argmax(dim=-1, keepdim=True)
        is_p = torch.zeros_like(l, dtype=torch.bool).scatter(-1, p_idx, True)
        c_idx = c_sc.masked_fill(is_p, float("-inf")).argmax(dim=-1, keepdim=True)
        idx = torch.cat([p_idx, c_idx], dim=-1)
        pair_raw = torch.cat([P.gather(-1, p_idx), C.gather(-1, c_idx)], dim=-1)

    mask = torch.zeros_like(l, dtype=torch.bool).scatter(-1, idx, True)
    gate = torch.zeros_like(l).scatter(-1, idx, torch.softmax(pair_raw, dim=-1))
    return dict(
        gate=gate,
        mask=mask,
        logits=l,
        forecast=f,
        signal=s,
        primary=p_idx.squeeze(-1),
        secondary=c_idx.squeeze(-1),
        error=err,
    )


def test_parse_forecast_style_valid_and_invalid() -> None:
    for mode in ("split", "assist", "prior", "innov", "sum", "reserve"):
        for lag in (0, 1, 4):
            for c_int, c_val in ((0, 0.0), (1, 0.01), (10, 0.1), (100, 1.0)):
                assert parse_forecast_style(f"fc{mode}d{lag}c{c_int}") == (mode, lag, c_val)

    for bad in (
        "",
        "top",
        "fc_split_d1_c10",
        "fctopd1c10",
        "fcsplitd2c10",
        "fcsplitd1c5",
        "fcsplitd1c01",
        "fcsplitd1c10\n",
        "xfcsplitd1c10",
        123,
    ):
        with pytest.raises(ValueError):
            parse_forecast_style(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("groups", [1, 4])
@pytest.mark.parametrize("mode", ["split", "assist", "innov", "sum", "reserve"])
@pytest.mark.parametrize("balance", ["raw", "bal", "aux"])
def test_zero_init_parity_with_grouped_top(groups: int, mode: str, balance: str) -> None:
    style = f"fc{mode}d1c10"
    torch.manual_seed(101)
    m_grp = GroupedPred("gridpast1", **SMALL_KW).install_grouped(
        groups=groups, style="top", feature="plain", balance=balance, weight="soft"
    )
    torch.manual_seed(101)
    m_fc = ForecastPred("gridpast1", **SMALL_KW).install_forecast(
        groups=groups, style=style, feature="plain", balance=balance, weight="soft"
    )

    assert m_fc.fair_style == "top"
    assert m_fc.forecast_style == style
    assert m_fc.forecast_coef == 0.1
    assert m_fc.forecast_aux is None
    assert len(m_fc.intra_forecasters) == len(m_fc.intra_routers)
    for fc, r in zip(m_fc.intra_forecasters, m_fc.intra_routers):
        assert fc.weight.shape == r.weight.shape and fc.bias is None
        assert torch.all(fc.weight == 0.0)

    # All baseline GroupedLayers parameters & buffers match bit-for-bit at init.
    fc_sd = m_fc.state_dict()
    for name, val in m_grp.state_dict().items():
        assert torch.equal(fc_sd[name], val), f"Init mismatch on {name}"

    x, y = _sample_xy(2, 8, SMALL_KW["vocab"], seed=11)
    m_grp.fair_watch = True
    m_fc.fair_watch = True
    loss_g = m_grp(x, y).mean()
    loss_f = m_fc(x, y).mean()
    assert torch.allclose(loss_f, loss_g, atol=1e-6)
    if balance == "aux":
        assert torch.allclose(m_fc.fair_aux, m_grp.fair_aux, atol=1e-6)
        loss_g = loss_g + 0.05 * m_grp.fair_aux
        loss_f = loss_f + 0.05 * m_fc.fair_aux

    for tr_g, tr_f in zip(m_grp.fair_trace, m_fc.fair_trace):
        assert torch.equal(tr_f["mask"], tr_g["mask"])
        assert torch.allclose(tr_f["gate"], tr_g["gate"], atol=1e-6)
        assert torch.allclose(tr_f["logits"], tr_g["logits"], atol=1e-6)

    loss_g.backward()
    loss_f.backward()
    assert torch.equal(m_fc.intra_counts, m_grp.intra_counts)
    if balance == "bal":
        assert torch.equal(m_fc.intra_bias, m_grp.intra_bias)
    for name, p_g in m_grp.named_parameters():
        p_f = dict(m_fc.named_parameters())[name]
        assert p_f.grad is not None and p_g.grad is not None
        assert torch.allclose(p_f.grad, p_g.grad, atol=1e-5), f"Grad mismatch on {name}"


def test_prior_zero_init_boundary_t_lt_lag_matches_top() -> None:
    torch.manual_seed(111)
    m_grp = GroupedPred("dense", **SMALL_KW).install_grouped(
        groups=4, style="top", feature="plain", balance="raw", weight="soft"
    )
    torch.manual_seed(111)
    m_pri = ForecastPred("dense", **SMALL_KW).install_forecast(
        groups=4, style="fcpriord4c10", feature="plain", balance="raw", weight="soft"
    )
    key = torch.randn(2, 7, SMALL_KW["dim"], generator=torch.Generator().manual_seed(12))
    with torch.no_grad():
        g_top, m_top = m_grp.route(key, 0)
        diag = m_pri.route_diagnostics(key, 0)
    # t < lag=4 uses P = C = s -> exact parity with top.
    assert torch.equal(diag["mask"][:, :4], m_top[:, :4])
    assert torch.allclose(diag["gate"][:, :4], g_top[:, :4], atol=1e-6)
    # t >= lag=4 has P = f = 0 (4-way zero tie broken to expert 0) and C = s.
    assert torch.all(diag["forecast"][:, 4:] == 0.0)
    assert torch.all(diag["primary"][:, 4:] == 0)
    assert torch.all(diag["secondary"][:, 4:] != 0)


@pytest.mark.parametrize("mode", ["split", "assist", "prior", "innov", "sum", "reserve"])
@pytest.mark.parametrize("lag", [0, 1, 4])
def test_hand_computed_scores_weights_lags_and_diagnostics(mode: str, lag: int) -> None:
    groups = 4
    torch.manual_seed(202)
    m = ForecastPred("dense", **SMALL_KW).install_forecast(
        groups=groups, style=f"fc{mode}d{lag}c10", feature="plain", balance="bal", weight="soft"
    )
    with torch.no_grad():
        nn.init.normal_(m.intra_forecasters[0].weight, mean=0.0, std=0.6)
        m.intra_bias[0].copy_(torch.randn(groups, 4) * 0.25)

    key = torch.randn(2, 8, SMALL_KW["dim"], generator=torch.Generator().manual_seed(29))
    m.forecast_aux = None
    with torch.no_grad():
        diag = m.route_diagnostics(key, 0)
        gate_r, mask_r = m.route(key, 0)

    # route_diagnostics must not populate forecast_aux and must return all 8 keys.
    assert m.forecast_aux is None
    assert set(diag.keys()) == {
        "gate",
        "mask",
        "logits",
        "forecast",
        "signal",
        "primary",
        "secondary",
        "error",
    }
    assert torch.equal(gate_r, diag["gate"]) and torch.equal(mask_r, diag["mask"])

    exp = _manual_forecast_route(
        key,
        m.intra_routers[0].weight,
        m.intra_forecasters[0].weight,
        groups=groups,
        mode=mode,
        lag=lag,
        bias=m.intra_bias[0],
    )
    assert torch.equal(diag["mask"], exp["mask"])
    assert torch.allclose(diag["gate"], exp["gate"], atol=1e-6)
    assert torch.allclose(diag["logits"], exp["logits"], atol=1e-6)
    assert torch.allclose(diag["forecast"], exp["forecast"], atol=1e-6)
    assert torch.allclose(diag["signal"], exp["signal"], atol=1e-6)
    assert torch.equal(diag["primary"], exp["primary"])
    assert torch.equal(diag["secondary"], exp["secondary"])
    assert torch.allclose(diag["error"], exp["error"], atol=1e-6)
    assert torch.all(diag["mask"].sum(dim=-1) == 2)
    assert torch.allclose(diag["gate"].sum(dim=-1), torch.ones(2, 8, groups), atol=1e-6)
    if lag > 0:
        assert torch.all(diag["forecast"][:, :lag] == 0.0)
        assert diag["forecast"][:, lag:].abs().max() > 0.0
    else:
        assert diag["forecast"][:, :1].abs().max() > 0.0

    # Verify denominator clamp_min(0.01) when router signal s is zero.
    with torch.no_grad():
        m.intra_routers[0].weight.zero_()
        d_zero = m.route_diagnostics(key, 0)
        exp_err = d_zero["forecast"][:, lag:].pow(2).mean() / 0.01
    assert torch.allclose(d_zero["error"], exp_err, atol=1e-6)


@pytest.mark.parametrize("mode", ["split", "prior", "innov", "sum", "assist", "reserve"])
@pytest.mark.parametrize("lag", [0, 1, 4])
def test_prefix_causality_single_token_and_empty_sequences(mode: str, lag: int) -> None:
    torch.manual_seed(303)
    m = ForecastPred("dense", **SMALL_KW).install_forecast(
        groups=4, style=f"fc{mode}d{lag}c10", feature="plain", balance="raw", weight="soft"
    )
    with torch.no_grad():
        for fc in m.intra_forecasters:
            nn.init.normal_(fc.weight, mean=0.0, std=0.5)

    x, _ = _sample_xy(2, 11, SMALL_KW["vocab"], seed=31)
    cut = 6
    x_mut = x.clone()
    x_mut[:, cut:] = (x_mut[:, cut:] + 5) % SMALL_KW["vocab"]

    m.eval()
    with torch.no_grad():
        h_full = m.encode(x)
        assert m.forecast_aux is None
        assert torch.allclose(h_full[:, :cut], m.encode(x_mut)[:, :cut], atol=1e-5)
        assert torch.allclose(h_full[:, :cut], m.encode(x[:, :cut]), atol=1e-5)

    # Single token (T=1) and empty sequence (T=0, B=0).
    m.train()
    x1, _ = _sample_xy(2, 1, SMALL_KW["vocab"], seed=37)
    h1 = m.encode(x1)
    assert h1.shape == (2, 1, SMALL_KW["dim"])
    assert m.forecast_aux is not None and torch.isfinite(m.forecast_aux)
    if lag > 0:
        assert float(m.forecast_aux.item()) == 0.0
    m.zero_grad(set_to_none=True)
    m.forecast_aux.backward()
    for fc in m.intra_forecasters:
        assert fc.weight.grad is not None and torch.isfinite(fc.weight.grad).all()

    x_empty_t = torch.empty((2, 0), dtype=torch.long)
    assert m.encode(x_empty_t).shape == (2, 0, SMALL_KW["dim"])
    assert m.forecast_aux is None

    d_empty = m.route_diagnostics(torch.empty((0, 3, SMALL_KW["dim"])), 0)
    assert d_empty["gate"].shape == (0, 3, 4, 4) and float(d_empty["error"].item()) == 0.0


def test_gradients_teacher_stopgrad_input_flow_and_coef_independence() -> None:
    # 1. forecast_aux equals unscaled mean error across layers even when coef=0 (c0 vs c100).
    torch.manual_seed(401)
    m_c0 = ForecastPred("dense", **SMALL_KW).install_forecast(
        groups=4, style="fcsplitd1c0", feature="plain", balance="raw", weight="soft"
    )
    torch.manual_seed(401)
    m_c100 = ForecastPred("dense", **SMALL_KW).install_forecast(
        groups=4, style="fcsplitd1c100", feature="plain", balance="raw", weight="soft"
    )
    assert m_c0.forecast_coef == 0.0 and m_c100.forecast_coef == 1.0
    with torch.no_grad():
        for fc0, fc1 in zip(m_c0.intra_forecasters, m_c100.intra_forecasters):
            nn.init.normal_(fc0.weight, mean=0.0, std=0.4)
            fc1.weight.copy_(fc0.weight)

    x, y = _sample_xy(2, 8, SMALL_KW["vocab"], seed=41)
    m_c0.fair_watch = True
    m_c0.encode(x)
    m_c100.encode(x)
    assert m_c0.forecast_aux is not None and m_c100.forecast_aux is not None
    assert torch.allclose(m_c0.forecast_aux, m_c100.forecast_aux, atol=1e-6)

    # Check exact mean error across layers and that each layer's error does NOT train same-layer router.
    errs = []
    for moe_idx, entry in enumerate(m_c0.fair_trace):
        diag = m_c0.route_diagnostics(entry["key"], moe_idx)
        errs.append(diag["error"])
        (g_same_router,) = torch.autograd.grad(
            diag["error"],
            m_c0.intra_routers[moe_idx].weight,
            retain_graph=True,
            allow_unused=True,
        )
        assert g_same_router is None or g_same_router.abs().max() == 0.0
        (g_same_fc,) = torch.autograd.grad(
            diag["error"],
            m_c0.intra_forecasters[moe_idx].weight,
            retain_graph=True,
            allow_unused=True,
        )
        assert g_same_fc is not None and g_same_fc.abs().max() > 0.0
        # Error must NOT detach key: input gradient flows back through key[:, :-lag].
        (g_key,) = torch.autograd.grad(diag["error"], entry["key"], retain_graph=True)
        assert g_key[:, :-1].abs().max() > 0.0
        assert g_key[:, -1].abs().max() == 0.0

    assert torch.allclose(m_c0.forecast_aux, torch.stack(errs).mean(), atol=1e-6)

    # Final MoE layer router has no downstream forecaster, so total forecast_aux has zero grad on it.
    m_c0.zero_grad(set_to_none=True)
    m_c0.forecast_aux.backward()
    last_r_grad = m_c0.intra_routers[-1].weight.grad
    assert last_r_grad is None or last_r_grad.abs().max() == 0.0
    for fc in m_c0.intra_forecasters:
        assert fc.weight.grad is not None and fc.weight.grad.abs().max() > 0.0

    # 2. Main NLL loss alone (without forecast_aux) trains intra_forecasters (V receives NLL grad).
    m_c0.zero_grad(set_to_none=True)
    loss_nll = m_c0(x, y).mean()
    loss_nll.backward()
    for fc in m_c0.intra_forecasters:
        assert fc.weight.grad is not None and fc.weight.grad.abs().max() > 0.0

    # 3. At zero-init V=0, forecast_aux still provides non-zero gradient to V to break symmetry.
    torch.manual_seed(402)
    m_zero = ForecastPred("dense", **SMALL_KW).install_forecast(
        groups=4, style="fcsplitd1c10", feature="plain", balance="raw", weight="soft"
    )
    m_zero.encode(x)
    m_zero.forecast_aux.backward()
    for fc in m_zero.intra_forecasters:
        assert fc.weight.grad is not None and fc.weight.grad.abs().max() > 0.0


def test_balance_override_reload_bf16_and_invalid_arguments(tmp_path: Path) -> None:
    torch.manual_seed(501)
    m_aux = ForecastPred("gridpast1", **SMALL_KW).install_forecast(
        groups=4, style="fcsplitd1c10", feature="plain", balance="aux", weight="soft"
    )
    torch.manual_seed(501)
    m_bal = ForecastPred("gridpast1", **SMALL_KW).install_forecast(
        groups=4, style="fcsplitd1c10", feature="plain", balance="bal", weight="soft"
    )
    with torch.no_grad():
        for f1, f2 in zip(m_aux.intra_forecasters, m_bal.intra_forecasters):
            nn.init.normal_(f1.weight, mean=0.0, std=0.6)
            f2.weight.copy_(f1.weight)

    x, y = _sample_xy(3, 5, SMALL_KW["vocab"], seed=51)  # B*T=15 odd -> non-uniform counts
    m_aux.fair_watch = True
    m_bal.fair_watch = True
    h_aux = m_aux.encode(x)
    h_bal = m_bal.encode(x)
    assert torch.equal(h_aux, h_bal)

    # aux uses raw logits l and final mask.
    terms = []
    for entry in m_aux.fair_trace:
        f_mat = entry["mask"].detach().float().sum(dim=(0, 1)) / (2.0 * 3 * 5)
        p_mat = torch.softmax(entry["logits"], dim=-1).mean(dim=(0, 1))
        terms.append((4.0 * (f_mat * p_mat).sum(dim=-1)).mean())
    assert torch.allclose(m_aux.fair_aux, torch.stack(terms).mean(), atol=1e-6)
    for moe_idx, term in enumerate(terms):
        (g_fc,) = torch.autograd.grad(
            term, m_aux.intra_forecasters[moe_idx].weight, retain_graph=True, allow_unused=True
        )
        assert g_fc is None or g_fc.abs().max() == 0.0

    # bal updates per group from final mask; eval does not mutate counts/bias and clears forecast_aux.
    for moe_idx, entry in enumerate(m_bal.fair_trace):
        c_mat = entry["mask"].detach().sum(dim=(0, 1)).to(torch.long)
        assert torch.equal(m_bal.intra_counts[moe_idx], c_mat)
        c_f = c_mat.float()
        step = _BAL_STEP * torch.sign(c_f.mean(dim=-1, keepdim=True) - c_f)
        assert torch.allclose(
            m_bal.intra_bias[moe_idx], step - step.mean(dim=-1, keepdim=True), atol=1e-6
        )

    c_snap, b_snap = m_bal.intra_counts.clone(), m_bal.intra_bias.clone()
    m_bal.eval()
    with torch.no_grad():
        m_bal.encode(x)
    assert torch.equal(m_bal.intra_counts, c_snap) and torch.equal(m_bal.intra_bias, b_snap)
    assert m_bal.forecast_aux is None

    # fair_override blocked in train, active in eval.
    def _override(moe_idx, key, logits, gate):
        out = torch.zeros_like(gate)
        out[..., 1] = 1.0
        return out

    m_bal.train()
    m_bal.fair_override = _override
    with pytest.raises(RuntimeError):
        m_bal.encode(x)
    m_bal.eval()
    with torch.no_grad():
        assert m_bal.encode(x).shape == (3, 5, SMALL_KW["dim"])
    m_bal.fair_override = lambda idx, k, l, g: torch.zeros(1)
    with pytest.raises(ValueError):
        m_bal.encode(x)
    m_bal.fair_override = None

    # state_dict save & strict reload reproduces bit-identical eval output.
    ckpt = tmp_path / "forecast.pt"
    torch.save(m_bal.state_dict(), ckpt)
    m_re = ForecastPred("gridpast1", **SMALL_KW).install_forecast(
        groups=4, style="fcsplitd1c10", feature="plain", balance="bal", weight="soft"
    )
    m_re.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    m_re.eval()
    with torch.no_grad():
        assert torch.equal(m_bal.encode(x), m_re.encode(x))

    # CPU BF16 autocast forward + backward with fair_aux and forecast_aux.
    m_aux.train()
    m_aux.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        bf_loss = m_aux(x, y).mean() + 0.02 * m_aux.fair_aux + m_aux.forecast_coef * m_aux.forecast_aux
    assert torch.isfinite(bf_loss)
    bf_loss.backward()
    for name, p in m_aux.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad BF16 grad on {name}"

    # Invalid arguments & early errors.
    with pytest.raises(ValueError):
        ForecastPred("dense", **SMALL_KW).install_forecast(groups=0)
    with pytest.raises(ValueError):
        ForecastPred("dense", **SMALL_KW).install_forecast(groups=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ForecastPred("dense", **SMALL_KW).install_forecast(groups=3)
    with pytest.raises(ValueError):
        ForecastPred("dense", **SMALL_KW).install_forecast(groups=4, style="bad")
    with pytest.raises(ValueError):
        ForecastPred("dense", **SMALL_KW).install_forecast(groups=4, feature="wide")
    with pytest.raises(ValueError):
        ForecastPred("dense", **SMALL_KW).install_forecast(groups=4, weight="sig")
    with pytest.raises(ValueError):
        ForecastPred("dense", **SMALL_KW).install_forecast(groups=4, balance="bad")
    with pytest.raises(RuntimeError):
        m_aux.install_forecast(groups=4)
    uninst = ForecastPred("dense", **SMALL_KW)
    with pytest.raises(RuntimeError):
        uninst.route(torch.zeros(1, 2, SMALL_KW["dim"]), 0)
    with pytest.raises(TypeError):
        m_aux.route(torch.zeros(1, 2, SMALL_KW["dim"]), True)  # type: ignore[arg-type]
    with pytest.raises(IndexError):
        m_aux.route(torch.zeros(1, 2, SMALL_KW["dim"]), 5)
