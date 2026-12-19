"""CPU unit tests for RouteDictionary and DictionaryRoute."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from route_dictionary import RouteDictionary, parse_book_arm

ALL_MODES = ("learn", "fixed", "untied", "shuffled", "linear")
SMALL_KW = dict(vocab=29, dim=32, layers=2, heads=4, span=16, rank=16)


def _signed_sum1(shape: tuple[int, ...], seed: int = 0) -> torch.Tensor:
    """Generate signed routing weights summing strictly to 1 along the last dim."""
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(shape, generator=g, dtype=torch.float32) * 1.8
    centered = raw - raw.mean(dim=-1, keepdim=True)
    return (1.0 / shape[-1]) + centered


def _ref_route_dictionary(
    rd: RouteDictionary,
    q: torch.Tensor,
    disable: tuple[str, ...] = (),
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Independent FP64 reference implementation for RouteDictionary."""
    disable_set = set(disable)
    q_d = q.detach().to(torch.float64)
    e = rd.experts
    d = (q_d - q_d.mean(dim=-1, keepdim=True)) * (e / math.sqrt(e - 1))

    c_d = rd.codebook.detach().to(torch.float64)
    keys = c_d - c_d.mean(dim=-1, keepdim=True)
    if rd.mode == "untied":
        v_d = rd.value_table.detach().to(torch.float64)
        values = v_d - v_d.mean(dim=-1, keepdim=True)
    else:
        values = keys

    if rd.mode == "shuffled":
        values = torch.roll(values, shifts=1, dims=0)
    if "roll_book" in disable_set:
        values = torch.roll(values, shifts=1, dims=0)

    if "flat_book" in disable_set:
        weights = torch.full((*q_d.shape[:-1], rd.size), 1.0 / rd.size, dtype=torch.float64)
    elif rd.mode == "linear":
        weights = (d @ keys.T) / rd.size
    else:
        # Explicit broadcast mean(d * keys, -1) reference.
        num = (d.unsqueeze(-2) * keys).mean(dim=-1)
        d_ms = d.pow(2).mean(dim=-1, keepdim=True) + 0.0625
        k_ms = keys.pow(2).mean(dim=-1) + 1e-6
        scores = num / torch.sqrt(d_ms * k_ms)
        scaled = rd.sharpness * scores
        if rd.keep > 0 and rd.keep < rd.size:
            top_v, top_i = torch.topk(scaled, k=rd.keep, dim=-1)
            weights = torch.zeros_like(scaled).scatter(-1, top_i, top_v.softmax(dim=-1))
        else:
            weights = scaled.softmax(dim=-1)

    if rd.beta == 0.0 or "no_book" in disable_set:
        q_out = q_d
    else:
        val = weights @ values
        val = val - val.mean(dim=-1, keepdim=True)
        q_out = q_d + rd.beta * (math.sqrt(e - 1) / e) * (val - d)

    return q_out.float(), {
        "weights": weights.float(),
        "keys": keys.float(),
        "values": values.float(),
    }


def _require_dictionary_route():
    pytest.importorskip("innovation")
    import contrast_route
    import route_dictionary

    if not hasattr(contrast_route, "ContrastRoute") or not hasattr(
        route_dictionary, "DictionaryRoute"
    ):
        pytest.skip("DictionaryRoute unavailable because model dependencies are missing")
    return contrast_route.ContrastRoute, route_dictionary.DictionaryRoute


def _sample_xy(batch: int, seq_len: int, vocab: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    return x, y


@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("shape", [(4,), (3, 4), (2, 5, 8)])
def test_route_dictionary_math_reference_signed_sum1_and_details(
    mode: str, shape: tuple[int, ...]
) -> None:
    experts = shape[-1]
    keep = 0 if mode == "linear" else 4
    torch.manual_seed(101 + experts)
    rd = RouteDictionary(
        experts=experts, size=16, keep=keep, beta=0.75, sharpness=8, mode=mode
    )
    if mode == "untied":
        with torch.no_grad():
            rd.value_table.add_(torch.randn_like(rd.value_table) * 0.3)

    q = _signed_sum1(shape, seed=17 + len(shape))
    assert (q < 0.0).any()
    q_orig = q.clone()

    q_out, det = rd(q, return_details=True)
    q_only = rd(q)
    ref_out, ref_det = _ref_route_dictionary(rd, q)

    assert torch.equal(q, q_orig)
    assert torch.equal(q_out, q_only)
    assert q_out.dtype == torch.float32 and q_out.shape == shape
    assert set(det.keys()) == {"weights", "keys", "values"}
    assert det["weights"].shape == (*shape[:-1], 16)
    assert det["keys"].shape == (16, experts) and det["values"].shape == (16, experts)
    assert torch.allclose(q_out, ref_out, atol=1e-5, rtol=1e-5)
    for key in ("weights", "keys", "values"):
        assert torch.allclose(det[key], ref_det[key], atol=1e-5, rtol=1e-5)
    assert torch.allclose(q_out.sum(dim=-1), torch.ones(shape[:-1]), atol=1e-5)
    if keep > 0:
        assert ((det["weights"] != 0.0).sum(dim=-1) == keep).all()
        assert torch.allclose(det["weights"].sum(dim=-1), torch.ones(shape[:-1]), atol=1e-5)

    # Empty batch / sequence shapes work without crashing.
    q_empty = torch.empty((0, experts), dtype=torch.float32)
    qe_out, qe_det = rd(q_empty, return_details=True)
    assert qe_out.shape == (0, experts) and qe_det["weights"].shape == (0, 16)


def test_init_rms_one_seed_parity_modes_and_disable_flags() -> None:
    models = {}
    for mode in ALL_MODES:
        torch.manual_seed(202)
        models[mode] = RouteDictionary(
            experts=4, size=16, keep=0, beta=0.5, sharpness=4, mode=mode
        )

    base_c = models["learn"].codebook.detach()
    # Initial rows have zero mean and unit RMS across all modes with exact seed parity.
    assert torch.allclose(base_c.mean(dim=-1), torch.zeros(16), atol=1e-6)
    assert torch.allclose(base_c.pow(2).mean(dim=-1).sqrt(), torch.ones(16), atol=1e-6)
    for mode, mod in models.items():
        assert torch.equal(mod.codebook.detach(), base_c), f"Codebook init mismatch for {mode}"

    assert list(models["fixed"].parameters()) == [] and "codebook" in dict(models["fixed"].named_buffers())
    assert torch.equal(models["untied"].value_table.detach(), base_c)

    q = _signed_sum1((2, 5, 4), seed=23)
    with torch.no_grad():
        q_learn, d_learn = models["learn"](q, return_details=True)
        q_untied, _ = models["untied"](q, return_details=True)
        q_fixed, _ = models["fixed"](q, return_details=True)
        q_shuf, d_shuf = models["shuffled"](q, return_details=True)
        assert torch.allclose(q_learn, q_untied, atol=1e-6)
        assert torch.allclose(q_learn, q_fixed, atol=1e-6)
        assert torch.equal(d_shuf["values"], torch.roll(d_learn["values"], 1, dims=0))
        assert not torch.allclose(q_learn, q_shuf, atol=1e-4)

        # roll_book shifts values by 1 (and by 1 more on shuffled -> total 2).
        _, d_rb = models["learn"](q, disable=("roll_book",), return_details=True)
        _, d_shuf_rb = models["shuffled"](q, disable=("roll_book",), return_details=True)
        assert torch.equal(d_rb["values"], torch.roll(d_learn["values"], 1, dims=0))
        assert torch.equal(d_shuf_rb["values"], torch.roll(d_learn["values"], 2, dims=0))

        # flat_book forces uniform 1/size weights.
        _, d_fb = models["learn"](q, disable=("flat_book",), return_details=True)
        assert torch.allclose(d_fb["weights"], torch.full((2, 5, 16), 1.0 / 16.0), atol=1e-6)

        # no_book and beta=0 return bit-identical q.
        assert torch.equal(models["learn"](q, disable="no_book"), q.float())
        rd_b0 = RouteDictionary(experts=4, size=16, keep=4, beta=0.0, sharpness=4, mode="learn")
        assert torch.equal(rd_b0(q), q.float())


@pytest.mark.parametrize("mode", ALL_MODES)
def test_zero_inputs_gradients_bf16_and_state_dict_replay(mode: str, tmp_path: Path) -> None:
    keep = 0 if mode == "linear" else 4
    torch.manual_seed(303)
    rd = RouteDictionary(experts=4, size=16, keep=keep, beta=0.5, sharpness=4, mode=mode)
    w_loss = torch.randn(2, 4, 4, generator=torch.Generator().manual_seed(31))

    # 1. Uniform (d=0) and literal-zero inputs produce finite outputs & gradients.
    for q_in in (torch.full((2, 4, 4), 0.25), torch.zeros(2, 4, 4)):
        q_t = q_in.clone().requires_grad_(True)
        out = rd(q_t)
        assert torch.isfinite(out).all()
        (out * w_loss).sum().backward()
        assert q_t.grad is not None and torch.isfinite(q_t.grad).all()

    # 2. General signed input gradients for input q and learned parameters (including fixed input grad).
    rd.zero_grad(set_to_none=True)
    q = _signed_sum1((2, 4, 4), seed=32).requires_grad_(True)
    out = rd(q)
    (out * w_loss).sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all() and q.grad.abs().max() > 0.0
    if mode == "fixed":
        assert list(rd.parameters()) == []
    elif mode == "untied":
        assert rd.codebook.grad is not None and torch.isfinite(rd.codebook.grad).all()
        assert rd.codebook.grad.abs().max() > 0.0
        assert rd.value_table.grad is not None and torch.isfinite(rd.value_table.grad).all()
        assert rd.value_table.grad.abs().max() > 0.0
    else:
        assert rd.codebook.grad is not None and torch.isfinite(rd.codebook.grad).all()
        assert rd.codebook.grad.abs().max() > 0.0

    # 3. CPU BF16 autocast preserves FP32 outputs and finite gradients.
    rd.zero_grad(set_to_none=True)
    q_bf = _signed_sum1((2, 4, 4), seed=33).to(torch.bfloat16).requires_grad_(True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf, det_bf = rd(q_bf, return_details=True)
        loss_bf = (out_bf * w_loss).sum()
    assert out_bf.dtype == torch.float32 and torch.isfinite(out_bf).all()
    for key in ("weights", "keys", "values"):
        assert det_bf[key].dtype == torch.float32 and torch.isfinite(det_bf[key]).all()
    ref_bf, _ = _ref_route_dictionary(rd, q_bf.detach())
    assert torch.allclose(out_bf, ref_bf, atol=1e-4, rtol=1e-4)
    loss_bf.backward()
    assert q_bf.grad is not None and torch.isfinite(q_bf.grad).all()

    # 4. State dict save and strict reload reproduces bit-identical outputs.
    ckpt = tmp_path / f"rd_{mode}.pt"
    torch.save(rd.state_dict(), ckpt)
    rd2 = RouteDictionary(experts=4, size=16, keep=keep, beta=0.5, sharpness=4, mode=mode)
    rd2.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    with torch.no_grad():
        assert torch.equal(rd(q.detach()), rd2(q.detach()))


def test_route_dictionary_invalid_configs() -> None:
    for kw in (
        dict(experts=1, size=16, keep=4, beta=0.5, sharpness=4, mode="learn"),
        dict(experts=4, size=12, keep=4, beta=0.5, sharpness=4, mode="learn"),
        dict(experts=4, size=16, keep=3, beta=0.5, sharpness=4, mode="learn"),
        dict(experts=4, size=8, keep=16, beta=0.5, sharpness=4, mode="learn"),
        dict(experts=4, size=16, keep=4, beta=0.5, sharpness=4, mode="linear"),
        dict(experts=4, size=16, keep=4, beta=0.3, sharpness=4, mode="learn"),
        dict(experts=4, size=16, keep=4, beta=0.5, sharpness=3, mode="learn"),
        dict(experts=4, size=16, keep=4, beta=0.5, sharpness=4, mode="bad"),
        dict(experts=True, size=16, keep=4, beta=0.5, sharpness=4, mode="learn"),
    ):
        with pytest.raises(ValueError):
            RouteDictionary(**kw)  # type: ignore[arg-type]

    rd = RouteDictionary(experts=4, size=16, keep=4, beta=0.5, sharpness=4, mode="learn")
    with pytest.raises(TypeError):
        rd([0.25, 0.25, 0.25, 0.25])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        rd(torch.zeros(4, dtype=torch.int64))
    with pytest.raises(ValueError):
        rd(torch.tensor(1.0))
    with pytest.raises(ValueError):
        rd(torch.zeros(2, 5))


def test_dictionary_route_arm_parser_parent_parity_and_c_zero_safety() -> None:
    ContrastRoute, DictionaryRoute = _require_dictionary_route()
    parent = "contrast_sphere_100_25_exp_event_4_16_gridpast1"

    assert parse_book_arm(f"book_learn_32_8_50_4_{parent}") == (
        "learn", 32, 8, 0.5, 4, parent
    )
    with pytest.raises(TypeError):
        parse_book_arm(123)  # type: ignore[arg-type]
    for bad in (
        f"contrast_sphere_100_25_exp_event_4_16_gridpast1",
        f"book_bad_16_4_50_4_{parent}",
        f"book_learn_12_4_50_4_{parent}",
        f"book_learn_8_16_50_4_{parent}",
        f"book_linear_16_4_50_4_{parent}",
        f"book_learn_16_4_30_4_{parent}",
        f"book_learn_16_4_50_3_{parent}",
        "book_learn_16_4_50_4_innov_sig_err_0_4_16_gridpast1",
        "book_learn_16_4_50_4_contrast_bad_100_25_exp_event_4_16_gridpast1",
    ):
        with pytest.raises(ValueError):
            DictionaryRoute(bad, **SMALL_KW)

    # Exact parent weight/buffer parity at init.
    torch.manual_seed(404)
    p_mod = ContrastRoute(parent, **SMALL_KW).eval()
    torch.manual_seed(404)
    d_b0 = DictionaryRoute(f"book_learn_16_4_0_4_{parent}", **SMALL_KW).eval()
    torch.manual_seed(404)
    d_b75 = DictionaryRoute(f"book_learn_16_4_75_4_{parent}", **SMALL_KW).eval()

    for name, val in p_mod.state_dict().items():
        assert torch.equal(d_b0.state_dict()[name], val)
        assert torch.equal(d_b75.state_dict()[name], val)

    # beta=0 and disable='no_book' restore parent bit-for-bit.
    x, _ = _sample_xy(2, 9, SMALL_KW["vocab"], seed=41)
    with torch.no_grad():
        _, rev_p, info_p = p_mod.traces(x)
        _, rev_b0, info_b0 = d_b0.traces(x)
        _, rev_nb, info_nb = d_b75.traces(x, disable="no_book")
    assert torch.equal(rev_b0[0], rev_p[0]) and torch.equal(info_b0["r"], info_p["r"])
    assert torch.equal(rev_nb[0], rev_p[0]) and torch.equal(info_nb["r"], info_p["r"])

    # Safe c == 0 handling (no divide-by-zero NaN in forward or backward).
    d_zero_c = DictionaryRoute(f"book_learn_16_4_100_4_{parent}", **SMALL_KW)
    with torch.no_grad():
        d_zero_c.salient_w.weight.zero_()
        d_zero_c.salient_w.bias.fill_(1e6)  # c = sigmoid(-1e6 + ln 4) == 0.0 exactly
    _, rev_zc, info_zc = d_zero_c.traces(x)
    assert torch.isfinite(rev_zc[0]).all() and torch.isfinite(info_zc["r"]).all()
    assert torch.all(info_zc["r"][..., 1:] == 0.0)
    rev_zc[0].pow(2).mean().backward()
    for name, p in d_zero_c.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad at c=0 on {name}"


@pytest.mark.parametrize("mode", ALL_MODES)
def test_dictionary_route_causality_disables_bf16_and_replay(
    mode: str, tmp_path: Path
) -> None:
    _, DictionaryRoute = _require_dictionary_route()
    parent = "contrast_sphere_100_25_exp_event_4_16_gridpast1"
    keep = 0 if mode == "linear" else 4
    arm = f"book_{mode}_16_{keep}_75_4_{parent}"

    torch.manual_seed(505)
    m = DictionaryRoute(arm, **SMALL_KW)
    with torch.no_grad():
        m.operator_both.weight.normal_(0.0, 0.25)
        m.operator_a.add_(torch.randn_like(m.operator_a) * 0.2)
    m.eval()

    x, y = _sample_xy(2, 11, SMALL_KW["vocab"], seed=51)
    cut = 6
    x_mut = x.clone()
    x_mut[:, cut:] = (x_mut[:, cut:] + 5) % SMALL_KW["vocab"]

    with torch.no_grad():
        _, rev_full, info_full = m.traces(x)
        _, rev_mut, info_mut = m.traces(x_mut)
        _, rev_pref, _ = m.traces(x[:, :cut])
        _, rev_t1, info_t1 = m.traces(x[:, :1])
        _, _, info_fg = m.traces(x, disable=("flatgate",))
        _, _, info_rg = m.traces(x, disable=("rollgate",))
        _, _, info_fb = m.traces(x, disable=("flat_book",))
        _, _, info_rb = m.traces(x, disable=("roll_book",))

    # Preserves skip + total mass sum == 1.
    assert torch.allclose(info_full["r"].sum(dim=-1), torch.ones(2, 11), atol=1e-5)
    assert torch.allclose(info_t1["r"].sum(dim=-1), torch.ones(2, 1), atol=1e-5)

    # Causality across different sequence lengths (T=1, T=cut, T=11).
    assert torch.allclose(rev_full[0][:, :cut], rev_mut[0][:, :cut], atol=1e-5)
    assert torch.allclose(rev_full[0][:, :cut], rev_pref[0], atol=1e-5)
    assert torch.allclose(rev_full[0][:, :1], rev_t1[0], atol=1e-5)
    assert torch.allclose(info_full["r"][:, :cut], info_mut["r"][:, :cut], atol=1e-5)

    # flatgate / rollgate / flat_book / roll_book post-processing preserved.
    c_mass = 1.0 - info_full["r"][..., :1]
    assert torch.allclose(info_fg["r"][..., 1:], (c_mass / 4.0).expand_as(info_fg["r"][..., 1:]), atol=1e-5)
    assert torch.allclose(info_rg["r"][..., 1:], torch.roll(info_full["r"][..., 1:], 1, dims=-1), atol=1e-6)
    assert torch.allclose(info_fb["r"].sum(dim=-1), torch.ones(2, 11), atol=1e-5)
    assert torch.allclose(info_rb["r"].sum(dim=-1), torch.ones(2, 11), atol=1e-5)

    # FP32 + CPU BF16 autocast gradients finite on all parameters.
    m.train()
    m.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss_bf = m(x, y).mean()
    assert torch.isfinite(loss_bf)
    loss_bf.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad BF16 grad on {name}"

    # Save & strict reload reproduces bit-identical predict() and traces().
    ckpt = tmp_path / f"dict_route_{mode}.pt"
    torch.save(m.state_dict(), ckpt)
    m2 = DictionaryRoute(arm, **SMALL_KW).eval()
    m2.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    m.eval()
    with torch.no_grad():
        assert torch.equal(m.predict(x)[0], m2.predict(x)[0])
        assert torch.equal(m.traces(x)[2]["r"], m2.traces(x)[2]["r"])
