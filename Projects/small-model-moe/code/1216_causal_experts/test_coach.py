"""Standalone CPU unit tests for counterfactual coaching objective in coach.py."""
from __future__ import annotations

import pytest
import torch

import coach as coach_mod
from coach import components, force_scores, parse, terms
from expert import Predictor
from operator_memory import OperatorMemory

SMALL_KW = dict(vocab=24, dim=24, layers=2, heads=4, span=16, rank=12)


def _randomize_operator(m: OperatorMemory, seed: int = 77) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        if m.parts > 0:
            m.mem_slope.copy_(torch.randn(m.parts, generator=g) * 0.3 + 0.25)
            m.route_head.bias.copy_(torch.randn(m.parts + 1, generator=g) * 0.4)
        if m.grid:
            m.offsets.copy_(torch.randn(m.offsets.shape, generator=g) * 0.3)
        if m.feedback:
            m.gain.copy_(torch.linspace(0.6, 1.3, m.parts))
            m.trust.copy_(torch.linspace(0.4, 0.9, m.parts))
        if m.sharp:
            m.reliability.copy_(torch.linspace(0.3, 0.7, m.parts))
        m.salient_u.copy_(torch.randn(m.salient_u.shape, generator=g) * 0.3)
        m.salient_w.weight.copy_(torch.randn(m.salient_w.weight.shape, generator=g) * 0.3)
        m.salient_w.bias.copy_(torch.randn(m.salient_w.bias.shape, generator=g) * 0.3)
        if m.query_write_a is not None:
            m.query_write_a.fill_(0.28)
            m.query_write_b.fill_(-0.15)
        if m.query_q is not None:
            m.query_q.copy_(torch.randn(m.query_q.shape, generator=g) * 0.3)
            m.query_k.copy_(torch.linspace(-0.2, 0.5, 9))
        if m.operator_both is not None:
            m.operator_both.weight.copy_(torch.randn(m.operator_both.weight.shape, generator=g) * 0.3)
            m.operator_both.bias.copy_(torch.randn(m.operator_both.bias.shape, generator=g) * 0.25)
        if m.operator_init != "fixed":
            m.operator_a.copy_(torch.randn(m.operator_a.shape, generator=g) * 0.35)


def _sample_xy_with_repeats_and_misses(bsz: int = 2, seq_len: int = 8, vocab: int = 24) -> tuple[torch.Tensor, torch.Tensor]:
    # Prefix uses tokens in 1..6 with deliberate repeats; y mixes repeated prefix tokens and unseen tokens 18..22.
    x = torch.tensor(
        [
            [2, 5, 2, 3, 5, 2, 4, 6],
            [4, 1, 4, 6, 1, 3, 4, 2],
        ],
        dtype=torch.long,
    )
    y = torch.tensor(
        [
            [2, 19, 5, 2, 20, 5, 21, 2],
            [18, 4, 1, 22, 4, 1, 23, 4],
        ],
        dtype=torch.long,
    )
    assert x.shape == (bsz, seq_len) and y.shape == (bsz, seq_len)
    assert int(x.max().item()) < vocab and int(y.max().item()) < vocab
    return x, y


def test_parse_valid_and_invalid_names() -> None:
    cfg = parse("coach_posterior_50_25_100_4_operator_gated_both_unit_4_8_gridpast1")
    assert cfg == {
        "scheme": "posterior",
        "temperature": 0.5,
        "router": 0.25,
        "expert": 1.0,
        "stride": 4,
        "arm": "operator_gated_both_unit_4_8_gridpast1",
    }

    for scheme in ("posterior", "soft", "hard", "reward", "shuffle"):
        c1 = parse(f"coach_{scheme}_100_0_50_1_rest_arm")
        assert c1["scheme"] == scheme and c1["router"] == 0.0 and c1["expert"] == 0.5 and c1["stride"] == 1
        c2 = parse(f"coach_{scheme}_15_30_0_8_x")
        assert c2["temperature"] == pytest.approx(0.15) and c2["router"] == pytest.approx(0.30) and c2["expert"] == 0.0

    with pytest.raises(TypeError):
        parse(123)  # type: ignore[arg-type]

    invalid = [
        "",
        "other_soft_100_50_50_1_arm",
        "coach_soft_100_50_50_1",
        "coach_unknown_100_50_50_1_arm",
        "coach_soft_0_50_50_1_arm",
        "coach_soft_010_50_50_1_arm",
        "coach_soft_-5_50_50_1_arm",
        "coach_soft_100_0_0_1_arm",
        "coach_soft_100_00_50_1_arm",
        "coach_soft_100_50_01_1_arm",
        "coach_soft_100_50_50_0_arm",
        "coach_soft_100_50_50_02_arm",
        "coach_soft_100_50_50_1_",
        "coach_soft_100_50_50_1_   ",
    ]
    for bad in invalid:
        with pytest.raises(ValueError):
            parse(bad)


@pytest.mark.parametrize(
    "arm",
    [
        "operator_gated_both_unit_4_8_gridpast1",
        "operator_post_diff_free_3_6_gridpast",
        "operator_sig_local_unit_2_5_dense",
        "operator_flat_base_free_1_4_dense",
        "operator_gated_both_free_5_7_gridpast",
    ],
)
def test_force_scores_matches_brute_revise_and_target(arm: str) -> None:
    torch.manual_seed(11)
    m = OperatorMemory(arm, **SMALL_KW)
    _randomize_operator(m, seed=19)
    m.train()

    x, y = _sample_xy_with_repeats_and_misses()
    bsz, seq_len = x.shape
    common, _, info = m.traces(x)
    experts = m.salient_experts

    # Brute-force reference: force all transform weight c onto each expert e individually.
    c_full = info["r"][..., 1:].sum(dim=-1, keepdim=True)  # [B, T, 1]
    brute_list = []
    with torch.no_grad():
        for e in range(experts):
            r_forced = torch.zeros_like(info["r"])
            r_forced[..., 0:1] = 1.0 - c_full
            r_forced[..., 1 + e : 2 + e] = c_full
            lp_e = m.revise(common[0], info["u"], r_forced).log_softmax(dim=-1)
            target_e = m.target((lp_e, common[1], common[2]), x, y)  # [B, T]
            brute_list.append(target_e)
    brute = torch.stack(brute_list, dim=-1).reshape(bsz * seq_len, experts)  # [B*T, E]

    # Check subset (unsorted, with repeats and misses) and full flattened indices.
    for indices in (
        torch.tensor([15, 0, 5, 1, 10, 7, 13], dtype=torch.long),
        torch.arange(bsz * seq_len, dtype=torch.long),
    ):
        scores, q = force_scores(m, x, y, common, info, indices, train_bank=True)
        assert scores.shape == (len(indices), experts) and scores.dtype == torch.float32
        assert q.shape == (len(indices), experts) and q.dtype == torch.float32
        assert torch.allclose(scores, brute.index_select(0, indices), atol=1e-5)

        r_exp = info["r"].reshape(bsz * seq_len, experts + 1).index_select(0, indices)[:, 1:]
        q_exp = r_exp / r_exp.sum(dim=-1, keepdim=True)
        assert torch.allclose(q, q_exp, atol=1e-6)

    # Zero-total fallback in q: uniform 1/E with zero NaN in forward and backward.
    r_zero = info["r"].detach().clone().requires_grad_(True)
    r_masked = torch.cat([r_zero[..., :1], r_zero[..., 1:] * 0.0], dim=-1)
    info_zero = dict(info, r=r_masked)
    idx = torch.tensor([0, 3, 9], dtype=torch.long)
    _, q_zero = force_scores(m, x, y, common, info_zero, idx, train_bank=False)
    assert torch.allclose(q_zero, torch.full_like(q_zero, 1.0 / experts), atol=1e-6)
    q_zero.sum().backward()
    assert r_zero.grad is not None and torch.isfinite(r_zero.grad).all()
    assert torch.all(r_zero.grad == 0.0)


def test_force_scores_rejects_fixed_and_non_operator() -> None:
    x, y = _sample_xy_with_repeats_and_misses()
    idx = torch.tensor([0, 1], dtype=torch.long)

    m_fixed = OperatorMemory("operator_gated_both_fixed_4_8_gridpast1", **SMALL_KW)
    common, _, info = m_fixed.traces(x)
    with pytest.raises(ValueError):
        force_scores(m_fixed, x, y, common, info, idx)

    m_pred = Predictor("gridpast1", **SMALL_KW)
    with pytest.raises(TypeError):
        force_scores(m_pred, x, y, common, info, idx)  # type: ignore[arg-type]


def test_terms_teacher_formulas_zero_robustness_and_gradient_isolation() -> None:
    scores_base = torch.tensor(
        [[-1.2, -0.4, -2.1], [-0.8, -0.8, -0.3], [-3.0, -0.2, -1.0], [-0.5, -1.5, -0.1]],
        dtype=torch.float32,
    )
    q_base = torch.tensor(
        [[0.2, 0.5, 0.3], [0.7, 0.2, 0.1], [0.1, 0.1, 0.8], [0.25, 0.5, 0.25]],
        dtype=torch.float32,
    )
    temp = 0.5

    for scheme in ("soft", "posterior", "hard", "reward", "shuffle"):
        scores = scores_base.clone().requires_grad_(True)
        q = q_base.clone().requires_grad_(True)
        out = terms(scores, q, scheme, temp)
        p = out["teacher"]
        assert not p.requires_grad
        assert out["router"].shape == (4,) and out["expert"].shape == (4,) and p.shape == (4, 3)

        if scheme in ("soft", "reward"):
            exp_p = torch.softmax(scores_base / temp, dim=-1)
        elif scheme == "posterior":
            exp_p = torch.softmax(scores_base / temp + q_base.log(), dim=-1)
        elif scheme == "hard":
            exp_p = torch.zeros_like(scores_base)
            exp_p[torch.arange(4), scores_base.argmax(dim=-1)] = 1.0
        else:  # shuffle
            exp_p = torch.roll(torch.softmax(scores_base / temp, dim=-1), shifts=1, dims=0)

        assert torch.allclose(p, exp_p, atol=1e-6)
        if scheme == "reward":
            exp_router = -(q_base * scores_base).sum(dim=-1)
        else:
            p_log_p = torch.where(exp_p > 0, exp_p * exp_p.clamp_min(1e-35).log(), torch.zeros_like(exp_p))
            exp_router = (p_log_p - exp_p * q_base.log()).sum(dim=-1)
        exp_expert = -(exp_p * scores_base).sum(dim=-1)

        assert torch.allclose(out["router"], exp_router, atol=1e-6)
        assert torch.allclose(out["expert"], exp_expert, atol=1e-6)

        # Router loss gradients must NOT leak into scores.
        out["router"].sum().backward(retain_graph=True)
        assert scores.grad is None
        assert q.grad is not None and torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0

        # Expert loss gradients must NOT leak into q.
        q.grad = None
        out["expert"].sum().backward()
        assert q.grad is None
        assert scores.grad is not None and torch.allclose(scores.grad, -exp_p, atol=1e-6)

    # Robustness with exact zeros in q (partial and all-zero rows) and zeros in p.
    q_edge = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.5]], dtype=torch.float32)
    s_edge = torch.tensor([[-1.0, -0.5, -2.0], [-0.2, -0.9, -0.4], [-0.3, -0.1, -0.7]], dtype=torch.float32)
    for scheme in ("soft", "posterior", "hard", "reward", "shuffle"):
        q_in = q_edge.clone().requires_grad_(True)
        s_in = s_edge.clone().requires_grad_(True)
        out = terms(s_in, q_in, scheme, 1.0)
        assert torch.isfinite(out["teacher"]).all()
        assert torch.isfinite(out["router"]).all()
        assert torch.isfinite(out["expert"]).all()
        (out["router"].sum() + out["expert"].sum()).backward()
        assert torch.isfinite(q_in.grad).all() and torch.isfinite(s_in.grad).all()


def test_components_strides_rng_gradients_y_change_and_all_zero_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(55)
    m = OperatorMemory("operator_gated_diff_unit_4_6_gridpast1", **SMALL_KW)
    _randomize_operator(m, seed=56)
    m.train()

    x, y = _sample_xy_with_repeats_and_misses()
    with torch.no_grad():
        pred_before = m.predict(x)

    # 1. Single m.traces call, stride=1 consumes NO RNG, losses match -m.target(pred, x, y).
    trace_calls = 0
    orig_traces = m.traces

    def _counted_traces(tokens, disable=()):
        nonlocal trace_calls
        trace_calls += 1
        return orig_traces(tokens, disable=disable)

    monkeypatch.setattr(m, "traces", _counted_traces)
    cfg_s1 = parse("coach_soft_100_50_25_1_operator_gated_diff_unit_4_6_gridpast1")

    rng_before = torch.get_rng_state()
    losses, aux = components(m, x, y, cfg_s1, ignore_zero=False)
    rng_after = torch.get_rng_state()
    assert trace_calls == 1
    assert torch.equal(rng_before, rng_after)
    assert losses.shape == x.shape
    assert aux["router"].ndim == 0 and aux["expert"].ndim == 0
    with torch.no_grad():
        assert torch.allclose(losses, -m.target(pred_before, x, y), atol=1e-6)
        pred_after = m.predict(x)
        for u, v in zip(pred_before, pred_after):
            assert torch.equal(u, v)

    # 2. Gradient isolation: expert aux updates ONLY operator_a; router aux updates ONLY q path.
    m.zero_grad(set_to_none=True)
    aux["expert"].backward(retain_graph=True)
    for name, p in m.named_parameters():
        if name == "operator_a":
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        else:
            assert p.grad is None, f"unexpected expert aux grad on {name}"

    m.zero_grad(set_to_none=True)
    aux["router"].backward()
    assert m.query_q.grad is not None and m.query_q.grad.abs().sum() > 0
    assert m.query_k.grad is not None and m.query_k.grad.abs().sum() > 0
    for forbidden in ("operator_a", "salient_u", "route_head.weight", "mem_q.weight", "mem_k.weight", "query_write_a"):
        param = dict(m.named_parameters())[forbidden]
        assert param.grad is None, f"unexpected router aux grad on {forbidden}"
    # c cancels algebraically in q = (c * q_prob) / c, so salient_w grad is zero.
    if m.salient_w.weight.grad is not None:
        assert m.salient_w.weight.grad.abs().max().item() < 1e-5

    # 3. When cfg['expert'] == 0, train_bank=False -> aux['expert'] is detached while router trains.
    cfg_r_only = parse("coach_posterior_50_100_0_1_operator_gated_diff_unit_4_6_gridpast1")
    _, aux_r = components(m, x, y, cfg_r_only, ignore_zero=False)
    assert not aux_r["expert"].requires_grad
    assert aux_r["router"].requires_grad

    # 4. Stride > 1 selects 1 offset per consecutive stride block and rejects non-divisible sizes.
    cfg_s4 = parse("coach_soft_100_50_50_4_operator_gated_diff_unit_4_6_gridpast1")
    captured_idx: list[torch.Tensor] = []
    orig_fs = force_scores

    def _spy_fs(*args, **kwargs):
        captured_idx.append(args[5].clone())
        return orig_fs(*args, **kwargs)

    monkeypatch.setattr(coach_mod, "force_scores", _spy_fs)
    torch.manual_seed(99)
    _, aux_s4 = components(m, x, y, cfg_s4, ignore_zero=False)
    assert len(captured_idx) == 1
    sel = captured_idx[0]
    assert sel.shape == (x.numel() // 4,)
    for k in range(len(sel)):
        assert 4 * k <= int(sel[k].item()) < 4 * (k + 1)
    assert torch.isfinite(aux_s4["router"]) and torch.isfinite(aux_s4["expert"])

    cfg_bad_stride = parse("coach_soft_100_50_50_5_operator_gated_diff_unit_4_6_gridpast1")
    with pytest.raises(ValueError):
        components(m, x, y, cfg_bad_stride)

    monkeypatch.setattr(coach_mod, "force_scores", orig_fs)

    # 5. Changing y changes auxiliary loss while leaving m.predict(x) unchanged.
    y_alt = y.clone()
    y_alt[0, 3] = 23
    y_alt[1, 6] = 2
    losses_1, aux_1 = components(m, x, y, cfg_s1, ignore_zero=False)
    losses_2, aux_2 = components(m, x, y_alt, cfg_s1, ignore_zero=False)
    assert not torch.allclose(aux_1["router"], aux_2["router"], atol=1e-6)
    assert not torch.allclose(aux_1["expert"], aux_2["expert"], atol=1e-6)
    mask_same = y.eq(y_alt)
    assert torch.allclose(losses_1[mask_same], losses_2[mask_same], atol=1e-6)

    # 6. ignore_zero=True: partial mask matches unweighted mean over y != 0; all-zero mask -> 0.0 and finite zero grad.
    y_part = y.clone()
    y_part[:, ::2] = 0
    _, aux_part = components(m, x, y_part, cfg_s1, ignore_zero=True)
    with torch.no_grad():
        c_p, _, i_p = orig_traces(x)
        all_idx = torch.arange(x.numel(), dtype=torch.long)
        sc_p, q_p = force_scores(m, x, y_part, c_p, i_p, all_idx, train_bank=False)
        t_p = terms(sc_p, q_p, cfg_s1["scheme"], cfg_s1["temperature"])
        nz = y_part.reshape(-1) != 0
        assert torch.allclose(aux_part["router"], t_p["router"][nz].mean(), atol=1e-6)
        assert torch.allclose(aux_part["expert"], t_p["expert"][nz].mean(), atol=1e-6)

    y_zeros = torch.zeros_like(y)
    m.zero_grad(set_to_none=True)
    _, aux_zero = components(m, x, y_zeros, cfg_s1, ignore_zero=True)
    assert aux_zero["router"].item() == 0.0 and aux_zero["expert"].item() == 0.0
    (aux_zero["router"] + aux_zero["expert"]).backward()
    for p in m.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all() and torch.all(p.grad == 0.0)

    # 7. Stable BF16 autocast keeps FP32 outputs and finite gradients.
    m.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        l_bf, aux_bf = components(m, x, y, cfg_s1, ignore_zero=False)
    assert l_bf.dtype == torch.float32
    assert aux_bf["router"].dtype == torch.float32 and aux_bf["expert"].dtype == torch.float32
    assert torch.isfinite(aux_bf["router"]) and torch.isfinite(aux_bf["expert"])
    (l_bf.mean() + 0.5 * aux_bf["router"] + 0.25 * aux_bf["expert"]).backward()
    assert m.operator_a.grad is not None and torch.isfinite(m.operator_a.grad).all()
    assert m.query_q.grad is not None and torch.isfinite(m.query_q.grad).all()
