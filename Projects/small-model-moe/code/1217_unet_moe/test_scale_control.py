import math
import pytest
import torch

from per_layer import PerLayer
from scale_control import ScaleControl

_BASE_CFG = dict(
    vocab=17,
    dim=16,
    heads=2,
    span=16,
    experts=4,
    hidden=24,
    depth=3,
)


def _build_seeded(cls, seed: int, **kwargs):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return cls(**_BASE_CFG, **kwargs)


@pytest.mark.parametrize("balance", ["raw", "aux", "bal"])
@pytest.mark.parametrize("lexical", [False, True])
def test_same_seed_bitwise_identical_state_and_groups(balance: str, lexical: bool) -> None:
    cpu_before = torch.get_rng_state()
    cuda_before = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    parent = _build_seeded(PerLayer, 1234, balance=balance, lexical=lexical)
    ctrl1 = _build_seeded(ScaleControl, 1234, balance=balance, lexical=lexical, resolution=1)
    ctrl4 = _build_seeded(ScaleControl, 1234, balance=balance, lexical=lexical, resolution=4)

    assert torch.equal(torch.get_rng_state(), cpu_before)
    if cuda_before is not None:
        for b, a in zip(cuda_before, torch.cuda.get_rng_state_all()):
            assert torch.equal(b, a)

    p_sd = parent.state_dict()
    for ctrl in (ctrl1, ctrl4):
        c_sd = ctrl.state_dict()
        assert list(c_sd.keys()) == list(p_sd.keys())
        for key in p_sd:
            assert torch.equal(c_sd[key], p_sd[key])

        assert [n for n, _ in ctrl.named_parameters()] == [n for n, _ in parent.named_parameters()]
        p_groups = parent.groups()
        c_groups = ctrl.groups()
        assert list(c_groups.keys()) == list(p_groups.keys())
        for gname in p_groups:
            assert len(c_groups[gname]) == len(p_groups[gname])
            for cp, pp in zip(c_groups[gname], p_groups[gname]):
                assert torch.equal(cp, pp)


@pytest.mark.parametrize("resolution", [1, 4])
@pytest.mark.parametrize("lexical", [False, True])
@pytest.mark.parametrize("T", [1, 6, 8])
def test_manual_recomputation_r1_r4_lexical_and_t1(resolution: int, lexical: bool, T: int) -> None:
    model = _build_seeded(
        ScaleControl, 3141, balance="bal", lexical=lexical, resolution=resolution
    ).double()
    with torch.no_grad():
        gen = torch.Generator(device="cpu").manual_seed(909)
        model.balance_bias.copy_(torch.randn((3, _BASE_CFG["experts"]), generator=gen, dtype=torch.float64) * 0.2)

    gen_x = torch.Generator(device="cpu").manual_seed(777 + T)
    B = 2
    x = torch.randint(0, _BASE_CFG["vocab"], (B, T), generator=gen_x)

    out = model(x, last=False, trace=True)
    out_last = model(x, last=True, trace=False)

    # Independent step-by-step recomputation
    h0 = model.tok_emb(x) + model.pos_emb[:T].unsqueeze(0)
    ref_fine, ref_aux0, ref_loads0, ref_w0, ref_s0, ref_v0 = model.layers[0](
        h0, model.topk, model.balance_bias[0], v_source=None
    )

    Tc = (T + resolution - 1) // resolution
    ref_pooled = torch.empty((B, Tc, model.dim), dtype=torch.float64)
    for c_idx in range(Tc):
        acc = torch.zeros((B, model.dim), dtype=torch.float64)
        for offset in range(resolution):
            pos = c_idx * resolution + offset
            if pos < T:
                acc = acc + ref_fine[:, pos, :]
        ref_pooled[:, c_idx, :] = acc / float(resolution)

    ref_g, ref_aux1, ref_loads1, ref_w1, ref_s1, ref_v1 = model.layers[1](
        ref_pooled, model.topk, model.balance_bias[1], v_source=None
    )

    ref_coarse = torch.zeros((B, T, model.dim), dtype=torch.float64)
    for i in range(T):
        k_idx = (i + 1) // resolution
        if k_idx > 0:
            ref_coarse[:, i, :] = ref_g[:, k_idx - 1, :]

    ref_merged = (ref_fine + ref_coarse) / math.sqrt(2.0)
    v_src2 = h0 if lexical else None
    ref_h2, ref_aux2, ref_loads2, ref_w2, ref_s2, ref_v2 = model.layers[2](
        ref_merged, model.topk, model.balance_bias[2], v_source=v_src2
    )
    ref_logits = model.lm_head(model.final_norm(ref_h2))
    ref_aux = (ref_aux0 + ref_aux1 + ref_aux2) / 3.0
    ref_loads = torch.stack((ref_loads0, ref_loads1, ref_loads2), dim=0)

    assert torch.allclose(out["logits"], ref_logits, atol=1e-12, rtol=1e-12)
    assert torch.allclose(out_last["logits"], ref_logits[:, -1, :], atol=1e-12, rtol=1e-12)
    assert torch.allclose(out["aux"], ref_aux, atol=1e-12, rtol=1e-12)
    assert torch.allclose(out["loads"], ref_loads, atol=1e-12, rtol=1e-12)

    assert set(out.keys()) == {
        "logits",
        "aux",
        "loads",
        "fine",
        "coarse",
        "merged",
        "pooled",
        "layer_weights",
        "layer_scores",
        "layer_values",
    }
    assert set(out_last.keys()) == {"logits", "aux", "loads"}

    assert torch.allclose(out["fine"], ref_fine, atol=1e-12, rtol=1e-12)
    assert torch.allclose(out["pooled"], ref_pooled, atol=1e-12, rtol=1e-12)
    assert torch.allclose(out["coarse"], ref_coarse, atol=1e-12, rtol=1e-12)
    assert torch.allclose(out["merged"], ref_merged, atol=1e-12, rtol=1e-12)

    if resolution == 4:
        zero_prefix = min(3, T)
        assert torch.equal(out["coarse"][:, :zero_prefix, :], torch.zeros((B, zero_prefix, model.dim), dtype=torch.float64))
        if T >= 4:
            assert torch.allclose(out["coarse"][:, 3, :], ref_g[:, 0, :], atol=1e-12, rtol=1e-12)

    assert len(out["layer_weights"]) == 3
    assert len(out["layer_scores"]) == 3
    assert len(out["layer_values"]) == 3
    expected_lens = [T, Tc, T]
    for idx, (lw, ls, lv, rw, rs, rv) in enumerate(
        zip(
            out["layer_weights"],
            out["layer_scores"],
            out["layer_values"],
            [ref_w0, ref_w1, ref_w2],
            [ref_s0, ref_s1, ref_s2],
            [ref_v0, ref_v1, ref_v2],
        )
    ):
        assert lw.shape == (B, expected_lens[idx], model.experts)
        assert ls.shape == (B, expected_lens[idx], model.experts)
        assert lv.shape == (B, expected_lens[idx], model.dim)
        assert torch.allclose(lw, rw, atol=1e-12, rtol=1e-12)
        assert torch.allclose(ls, rs, atol=1e-12, rtol=1e-12)
        assert torch.allclose(lv, rv, atol=1e-12, rtol=1e-12)

    # Confirm lexical switches only last layer V to h0
    exp_v2_source = h0 if lexical else ref_merged
    exp_v2 = model.layers[2].attn.v_proj(model.layers[2].norm1(exp_v2_source))
    assert torch.allclose(out["layer_values"][2], exp_v2, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("resolution", [1, 4])
@pytest.mark.parametrize("lexical", [False, True])
def test_all_positions_causality_and_future_gradients(resolution: int, lexical: bool) -> None:
    model = _build_seeded(
        ScaleControl, 2026, balance="raw", lexical=lexical, resolution=resolution
    ).double()
    B, T = 2, 7  # T=7 is not divisible by 4 -> tests incomplete trailing block 4,5,6
    gen = torch.Generator(device="cpu").manual_seed(515)
    x = torch.randint(0, _BASE_CFG["vocab"], (B, T), generator=gen)

    base_out = model(x, trace=True)

    for cut in range(1, T):
        x_alt = x.clone()
        x_alt[:, cut:] = (x_alt[:, cut:] + 1) % _BASE_CFG["vocab"]
        alt_out = model(x_alt, trace=True)

        assert torch.allclose(base_out["logits"][:, :cut, :], alt_out["logits"][:, :cut, :], atol=1e-12, rtol=1e-12)
        assert torch.allclose(base_out["coarse"][:, :cut, :], alt_out["coarse"][:, :cut, :], atol=1e-12, rtol=1e-12)

        model.zero_grad()
        out_g = model(x)
        out_g["logits"][:, :cut, :].pow(2).sum().backward()
        pos_grad = model.pos_emb.grad
        assert pos_grad is not None
        assert torch.equal(pos_grad[cut:], torch.zeros_like(pos_grad[cut:]))
        assert pos_grad[:cut].abs().max() > 0


@pytest.mark.parametrize("balance", ["raw", "aux", "bal"])
def test_balance_modes_raw_aux_bal(balance: str) -> None:
    model = _build_seeded(ScaleControl, 4242, balance=balance, lexical=False, resolution=4)
    B, T = 2, 10  # Tc = 3
    gen = torch.Generator(device="cpu").manual_seed(616)
    x = torch.randint(0, _BASE_CFG["vocab"], (B, T), generator=gen)

    out = model(x, trace=True)
    loads = out["loads"]
    assert loads.shape == (3, model.experts)
    assert torch.allclose(loads.sum(dim=-1), torch.ones(3), atol=1e-6)

    # Layer 1 loads are normalized over B * Tc * topk (Tc=3)
    Tc = 3
    w1 = out["layer_weights"][1]
    assert w1.shape == (B, Tc, model.experts)
    expected_loads1 = (w1 > 0).float().sum(dim=(0, 1)) / float(B * Tc * model.topk)
    assert torch.allclose(loads[1], expected_loads1, atol=1e-6)

    # Aux backprops to all 3 routers
    model.zero_grad()
    out["aux"].backward()
    for layer in model.layers:
        assert layer.router.weight.grad is not None
        assert torch.isfinite(layer.router.weight.grad).all()

    if balance == "bal":
        assert hasattr(model, "balance_bias")
        assert model.balance_bias.shape == (3, model.experts)
        assert torch.equal(model.balance_bias, torch.zeros(3, model.experts))

        custom_loads = torch.tensor(
            [
                [0.5, 0.5, 0.0, 0.0],
                [0.0, 0.0, 0.5, 0.5],
                [0.4, 0.3, 0.2, 0.1],
            ]
        )
        model.update_balance(custom_loads)
        target = 1.0 / float(model.experts)
        expected = 0.001 * torch.sign(target - custom_loads)
        expected = expected - expected.mean(dim=-1, keepdim=True)
        assert torch.allclose(model.balance_bias, expected, atol=1e-7)
        assert torch.allclose(model.balance_bias.mean(dim=-1), torch.zeros(3), atol=1e-7)
    else:
        assert not hasattr(model, "balance_bias")
        model.update_balance(loads)  # Must be a clean no-op


def test_invalid_resolution_and_depth() -> None:
    with torch.random.fork_rng(devices=[]):
        for bad_res in (0, 2, 3, 8, -4, True, False, 4.0, "4"):
            with pytest.raises(ValueError):
                ScaleControl(**_BASE_CFG, balance="raw", resolution=bad_res)

        for bad_depth in (2, 4, 5):
            cfg = dict(_BASE_CFG, depth=bad_depth)
            with pytest.raises(ValueError):
                ScaleControl(**cfg, balance="raw", resolution=4)
