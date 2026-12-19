"""CPU unit tests for DecisionLayers two-stage grouped MoE mixin."""
from __future__ import annotations

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from decision_layers import DecisionLayers, parse_decision_style
from expert import Predictor
from fair_layers import _BAL_STEP, _SPARSE_K, _rms_norm
from grouped_layers import GroupedLayers
from model import SwiGLU

SMALL_KW = dict(vocab=29, dim=32, layers=4, heads=4, span=16, rank=16)


class GroupedPred(GroupedLayers, Predictor):
    pass


class DecisionPred(DecisionLayers, Predictor):
    pass


class _DummyBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.ffn = SwiGLU(dim)


class _DummyDecisionNet(DecisionLayers, nn.Module):
    """Minimal nn.Module + DecisionLayers mixin without Predictor/LM."""

    def __init__(self, dim: int = 32, layers: int = 2) -> None:
        super().__init__()
        self.dim = dim
        self.layers = layers
        self.tok_emb = nn.Embedding(8, dim)
        self.blocks = nn.ModuleList([_DummyBlock(dim) for _ in range(layers)])


def _sample_xy(
    batch: int, seq_len: int, vocab: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    return x, y


def _manual_extract_z(
    ffn: SwiGLU,
    extra_ffn: SwiGLU,
    x_in: torch.Tensor,
    primary_idx: torch.Tensor,
    groups: int,
    base_style: str,
) -> torch.Tensor:
    bsz, seq_len, _ = x_in.shape
    half_h = ffn.hidden_dim // 2
    unit_dim = half_h // groups
    if base_style == "direct":
        pair = torch.cat([x_in.float(), F.silu(x_in.float())], dim=-1)
        reps = (half_h + pair.shape[-1] - 1) // pair.shape[-1]
        return pair.repeat(1, 1, reps)[..., :half_h]
    hid01 = F.silu(ffn.w_gate(x_in)) * ffn.w_up(x_in)
    hid23 = F.silu(extra_ffn.w_gate(x_in)) * extra_ffn.w_up(x_in)
    all_hid = torch.cat(
        [
            hid01.reshape(bsz, seq_len, 2, groups, unit_dim).transpose(2, 3),
            hid23.reshape(bsz, seq_len, 2, groups, unit_dim).transpose(2, 3),
        ],
        dim=3,
    )
    idx = primary_idx.unsqueeze(-1).expand(bsz, seq_len, groups, 1, unit_dim)
    z = all_hid.gather(3, idx).squeeze(3).reshape(bsz, seq_len, half_h).float()
    if base_style == "refineabs":
        k = min(_SPARSE_K, half_h)
        if k < half_h:
            ti = torch.topk(z.abs(), k=k, dim=-1).indices
            z = torch.zeros_like(z).scatter(-1, ti, z.gather(-1, ti))
    elif base_style == "refinetop":
        z = F.relu(z)
        k = min(_SPARSE_K, half_h)
        if k < half_h:
            ti = torch.topk(z, k=k, dim=-1).indices
            z = torch.zeros_like(z).scatter(-1, ti, z.gather(-1, ti))
    return z


@pytest.mark.parametrize("groups", [1, 4])
@pytest.mark.parametrize(
    "style",
    ["first", "refine", "refinedetach", "refineabs", "refinetop", "direct"],
)
@pytest.mark.parametrize("balance", ["raw", "bal", "aux"])
def test_zero_init_exact_parity_with_grouped_top(groups: int, style: str, balance: str) -> None:
    torch.manual_seed(101)
    m_grp = GroupedPred("gridpast1", **SMALL_KW).install_grouped(
        groups=groups, style="top", feature="plain", balance=balance, weight="soft"
    )
    torch.manual_seed(101)
    m_dec = DecisionPred("gridpast1", **SMALL_KW).install_decision(
        groups=groups, style=style, feature="plain", balance=balance, weight="soft"
    )

    assert m_dec.fair_style == "top"
    assert m_dec.decision_style == style
    if style == "first":
        assert m_dec.intra_refiners is None
        assert set(m_dec.state_dict().keys()) == set(m_grp.state_dict().keys())
    else:
        assert m_dec.intra_refiners is not None
        assert len(m_dec.intra_refiners) == len(m_dec.intra_layers)
        for moe_idx, layer_idx in enumerate(m_dec.intra_layers):
            w = m_dec.intra_refiners[moe_idx].weight
            assert w.shape == (4 * groups, m_dec.blocks[layer_idx].ffn.hidden_dim // 2)
            assert m_dec.intra_refiners[moe_idx].bias is None
            assert torch.all(w == 0.0)

    # All inherited GroupedLayers parameters must be bit-identical at init.
    grp_sd = m_grp.state_dict()
    dec_sd = m_dec.state_dict()
    for name, val in grp_sd.items():
        assert torch.equal(dec_sd[name], val), f"Init mismatch on {name}"

    x, y = _sample_xy(2, 8, SMALL_KW["vocab"], seed=11)
    m_grp.fair_watch = True
    m_dec.fair_watch = True

    loss_g = m_grp(x, y).mean()
    loss_d = m_dec(x, y).mean()
    assert torch.allclose(loss_d, loss_g, atol=1e-6)
    if balance == "aux":
        assert torch.allclose(m_dec.fair_aux, m_grp.fair_aux, atol=1e-6)
        loss_g = loss_g + 0.05 * m_grp.fair_aux
        loss_d = loss_d + 0.05 * m_dec.fair_aux

    for tr_g, tr_d in zip(m_grp.fair_trace, m_dec.fair_trace):
        assert torch.equal(tr_d["mask"], tr_g["mask"])
        assert torch.allclose(tr_d["gate"], tr_g["gate"], atol=1e-6)
        assert torch.allclose(tr_d["logits"], tr_g["logits"], atol=1e-6)

    loss_g.backward()
    loss_d.backward()
    assert torch.equal(m_dec.intra_counts, m_grp.intra_counts)
    if balance == "bal":
        assert torch.equal(m_dec.intra_bias, m_grp.intra_bias)
    for name, p_g in m_grp.named_parameters():
        p_d = dict(m_dec.named_parameters())[name]
        assert p_d.grad is not None and p_g.grad is not None
        assert torch.allclose(p_d.grad, p_g.grad, atol=1e-5), f"Grad mismatch on {name}"


@pytest.mark.parametrize("groups", [1, 4])
@pytest.mark.parametrize("base_style", ["refine", "refinedetach", "refineabs", "refinetop", "direct"])
def test_nonzero_refiner_hand_calculation_and_single_ffn_eval(
    groups: int, base_style: str
) -> None:
    torch.manual_seed(202)
    m = _DummyDecisionNet(dim=32, layers=2).install_decision(
        groups=groups, style=base_style, feature="plain", balance="bal", weight="soft"
    )
    with torch.no_grad():
        nn.init.normal_(m.intra_refiners[0].weight, mean=0.0, std=0.8)
        m.intra_bias[0].copy_(torch.randn(groups, 4) * 0.2)

    x = torch.randn(2, 5, 32, generator=torch.Generator().manual_seed(23))
    ffn = m.blocks[1].ffn
    extra = m.intra_extra_ffns[0]

    # Verify _grouped_moe_ffn invokes w_gate / w_up / w_down exactly once per FFN.
    calls = {"g01": 0, "u01": 0, "d01": 0, "g23": 0, "u23": 0, "d23": 0}
    hooks = [
        ffn.w_gate.register_forward_hook(lambda *a: calls.__setitem__("g01", calls["g01"] + 1)),
        ffn.w_up.register_forward_hook(lambda *a: calls.__setitem__("u01", calls["u01"] + 1)),
        ffn.w_down.register_forward_hook(lambda *a: calls.__setitem__("d01", calls["d01"] + 1)),
        extra.w_gate.register_forward_hook(lambda *a: calls.__setitem__("g23", calls["g23"] + 1)),
        extra.w_up.register_forward_hook(lambda *a: calls.__setitem__("u23", calls["u23"] + 1)),
        extra.w_down.register_forward_hook(lambda *a: calls.__setitem__("d23", calls["d23"] + 1)),
    ]
    try:
        m.eval()
        with torch.no_grad():
            out, gate, mask, logits = m._grouped_moe_ffn(ffn, x, x, 0)
    finally:
        for h in hooks:
            h.remove()
    assert calls == {"g01": 1, "u01": 1, "d01": 1, "g23": 1, "u23": 1, "d23": 1}

    # External route() / _route_detailed() / route_diagnostics() must agree identically (no silent plain top).
    with torch.no_grad():
        gate_r, mask_r = m.route(x, 0)
        diag = m.route_diagnostics(x, 0)
    assert torch.equal(gate_r, gate) and torch.equal(mask_r, mask)
    assert torch.equal(diag["gate"], gate) and torch.equal(diag["mask"], mask)

    # Independent manual calculation.
    with torch.no_grad():
        l_exp = F.linear(x.float(), m.intra_routers[0].weight.float()).reshape(2, 5, groups, 4)
        bias = m.intra_bias[0].float()
        base_top2 = torch.topk(l_exp + bias, k=2, dim=-1).indices
        p_idx = base_top2[..., :1]
        z_feat = _manual_extract_z(ffn, extra, x, p_idx, groups, base_style)
        delta_exp = F.linear(_rms_norm(z_feat), m.intra_refiners[0].weight.float()).reshape(
            2, 5, groups, 4
        )
        ref_scores = (l_exp + delta_exp + bias).scatter(-1, p_idx, float("-inf"))
        c_idx = ref_scores.argmax(dim=-1, keepdim=True)
        pair_idx = torch.cat([p_idx, c_idx], dim=-1)
        pair_l = torch.cat([l_exp.gather(-1, p_idx), (l_exp + delta_exp).gather(-1, c_idx)], dim=-1)
        w_exp = torch.softmax(pair_l, dim=-1)
        gate_exp = torch.zeros_like(l_exp).scatter(-1, pair_idx, w_exp)
        mask_exp = torch.zeros_like(l_exp, dtype=torch.bool).scatter(-1, pair_idx, True)

    assert torch.allclose(logits, l_exp, atol=1e-6)
    assert torch.equal(mask, mask_exp)
    assert torch.allclose(gate, gate_exp, atol=1e-6)
    assert torch.equal(diag["primary"], p_idx.squeeze(-1))
    assert torch.equal(diag["secondary"], c_idx.squeeze(-1))
    assert torch.allclose(diag["delta"], delta_exp, atol=1e-6)
    assert torch.equal(diag["changed"], c_idx.squeeze(-1).ne(base_top2[..., 1]))
    assert torch.all(mask.sum(dim=-1) == 2)
    assert torch.allclose(gate.sum(dim=-1), torch.ones(2, 5, groups), atol=1e-6)
    assert out.shape == (2, 5, 32)


def test_refiner_flips_secondary_only_and_variants_behave_distinctly() -> None:
    # 1. Non-zero R flips secondary expert c while leaving primary expert p strictly unchanged.
    torch.manual_seed(301)
    m = _DummyDecisionNet(dim=32, layers=2).install_decision(
        groups=4, style="refine", feature="plain", balance="raw", weight="soft"
    )
    x = torch.randn(2, 6, 32, generator=torch.Generator().manual_seed(31))
    with torch.no_grad():
        base_diag = m.route_diagnostics(x, 0)
        nn.init.normal_(m.intra_refiners[0].weight, mean=0.0, std=2.0)
        ref_diag = m.route_diagnostics(x, 0)

    assert torch.equal(ref_diag["primary"], base_diag["primary"])
    assert bool(ref_diag["changed"].any().item()), "Large refiner should flip some secondary choices"
    assert not torch.equal(ref_diag["secondary"], base_diag["secondary"])

    # 2. refinedetach stops gradient from routing back into primary FFN w_gate/w_up, while refine propagates it.
    for style, expect_ffn_grad in (("refine", True), ("refinedetach", False)):
        torch.manual_seed(302)
        md = _DummyDecisionNet(dim=32, layers=2).install_decision(
            groups=4, style=style, feature="plain", balance="raw", weight="soft"
        )
        with torch.no_grad():
            nn.init.normal_(md.intra_refiners[0].weight, mean=0.0, std=0.5)
        x_in = torch.randn(2, 4, 32, generator=torch.Generator().manual_seed(32))
        w_target = torch.randn(2, 4, 4, 4, generator=torch.Generator().manual_seed(33))
        gate, _, _ = md._route_detailed(x_in, 0)
        (gate * w_target).sum().backward()
        assert md.intra_refiners[0].weight.grad is not None
        assert md.intra_refiners[0].weight.grad.abs().max() > 0.0
        ffn_grads = [
            p.grad
            for p in (
                md.blocks[1].ffn.w_gate.weight,
                md.blocks[1].ffn.w_up.weight,
                md.intra_extra_ffns[0].w_gate.weight,
                md.intra_extra_ffns[0].w_up.weight,
            )
            if p.grad is not None and p.grad.abs().max() > 0.0
        ]
        if expect_ffn_grad:
            assert len(ffn_grads) > 0
        else:
            assert len(ffn_grads) == 0

    # 3. refineabs keeps top-32 signed by |z|; refinetop zeroes negatives and keeps top-32 ReLU.
    # For dim=32, SwiGLU H=128 -> H/2=64 > 32, so coordinate pruning is active.
    m_abs = _DummyDecisionNet(dim=32, layers=2).install_decision(groups=2, style="refineabs", balance="raw")
    m_top = _DummyDecisionNet(dim=32, layers=2).install_decision(groups=2, style="refinetop", balance="raw")
    p_idx = torch.zeros((1, 1, 2, 1), dtype=torch.long)
    # Build synthetic hid01 where expert 0's 64 coords are all negative except 10 positives;
    # coord 0 = -100.0 (huge negative), coords 1..10 = +5.0, coords 11..63 = -0.01 (tiny).
    hid01 = torch.zeros((1, 1, 128), dtype=torch.float32)
    hid01[0, 0, 0] = -100.0
    hid01[0, 0, 1:11] = 5.0
    hid01[0, 0, 11:64] = -0.01
    hid23 = torch.zeros_like(hid01)
    key = torch.zeros((1, 1, 32), dtype=torch.float32)

    z_abs = m_abs._extract_refiner_input(key, p_idx, 2, 64, 32, hid01, hid23)
    z_top = m_top._extract_refiner_input(key, p_idx, 2, 64, 32, hid01, hid23)
    assert int(z_abs.ne(0.0).sum().item()) == 32
    assert float(z_abs[0, 0, 0].item()) == -100.0  # signed huge negative preserved
    assert float(z_top[0, 0, 0].item()) == 0.0     # negative zeroed by ReLU
    assert int(z_top.ne(0.0).sum().item()) == 10
    assert torch.all(z_top >= 0.0)

    # 4. direct is an equal-parameter control invariant to FFN weight perturbations.
    torch.manual_seed(305)
    m_dir = _DummyDecisionNet(dim=32, layers=2).install_decision(groups=4, style="direct", balance="raw")
    torch.manual_seed(305)
    m_ref = _DummyDecisionNet(dim=32, layers=2).install_decision(groups=4, style="refine", balance="raw")
    assert sum(p.numel() for p in m_dir.parameters()) == sum(p.numel() for p in m_ref.parameters())
    with torch.no_grad():
        nn.init.normal_(m_dir.intra_refiners[0].weight, mean=0.0, std=0.6)
        m_ref.intra_refiners[0].weight.copy_(m_dir.intra_refiners[0].weight)
        d_before = m_dir.route_diagnostics(x, 0)["delta"].clone()
        r_before = m_ref.route_diagnostics(x, 0)["delta"].clone()
        m_dir.blocks[1].ffn.w_up.weight.mul_(3.0)
        m_dir.intra_extra_ffns[0].w_up.weight.mul_(3.0)
        m_ref.blocks[1].ffn.w_up.weight.mul_(3.0)
        m_ref.intra_extra_ffns[0].w_up.weight.mul_(3.0)
        d_after = m_dir.route_diagnostics(x, 0)["delta"]
        r_after = m_ref.route_diagnostics(x, 0)["delta"]
    assert torch.equal(d_before, d_after)
    assert not torch.allclose(r_before, r_after, atol=1e-4)


@pytest.mark.parametrize("base", ["first", "refine", "direct"])
@pytest.mark.parametrize(("suffix", "alpha"), [("st25", 0.25), ("st100", 1.0)])
def test_straight_through_gradient_forward_invariance_and_eval_off(
    base: str, suffix: str, alpha: float
) -> None:
    torch.manual_seed(401)
    m_no = _DummyDecisionNet(dim=32, layers=2).install_decision(
        groups=4, style=base, feature="plain", balance="raw", weight="soft"
    )
    torch.manual_seed(401)
    m_st = _DummyDecisionNet(dim=32, layers=2).install_decision(
        groups=4, style=f"{base}{suffix}", feature="plain", balance="raw", weight="soft"
    )
    assert m_st.decision_st_alpha == alpha

    if base != "first":
        with torch.no_grad():
            w = torch.randn_like(m_no.intra_refiners[0].weight) * 0.4
            m_no.intra_refiners[0].weight.copy_(w)
            m_st.intra_refiners[0].weight.copy_(w)

    x = torch.randn(2, 5, 32, generator=torch.Generator().manual_seed(41))
    upstream = torch.randn(2, 5, 32, generator=torch.Generator().manual_seed(42))

    # Forward values and masks must be identical in train mode.
    out_no, gate_no, mask_no, logits_no = m_no._grouped_moe_ffn(m_no.blocks[1].ffn, x, x, 0)
    out_st, gate_st, mask_st, logits_st = m_st._grouped_moe_ffn(m_st.blocks[1].ffn, x, x, 0)
    assert torch.equal(mask_st, mask_no)
    assert torch.allclose(gate_st, gate_no, atol=1e-7)
    assert torch.allclose(out_st, out_no, atol=1e-7)

    # Check exact analytic ST gradient difference on intra_routers[0].weight.
    gate_no.retain_grad()
    (out_no * upstream).sum().backward()
    (out_st * upstream).sum().backward()

    dL_dgate = gate_no.grad.detach()
    l_check = F.linear(x.float(), m_no.intra_routers[0].weight.detach().float()).reshape(2, 5, 4, 4)
    l_check.requires_grad_(True)
    (alpha * torch.softmax(l_check, dim=-1) * dL_dgate).sum().backward()
    expected_st_dW = l_check.grad.reshape(-1, 16).T @ x.float().reshape(-1, 32)
    actual_diff = m_st.intra_routers[0].weight.grad - m_no.intra_routers[0].weight.grad
    assert actual_diff.abs().max() > 0.0
    assert torch.allclose(actual_diff, expected_st_dW, atol=1e-5)

    # In eval mode, ST term is disabled (grad matches alpha=0 exactly even under enable_grad).
    m_no.eval()
    m_st.eval()
    m_no.zero_grad(set_to_none=True)
    m_st.zero_grad(set_to_none=True)
    o1, _, _, _ = m_no._grouped_moe_ffn(m_no.blocks[1].ffn, x, x, 0)
    o2, _, _, _ = m_st._grouped_moe_ffn(m_st.blocks[1].ffn, x, x, 0)
    (o1 * upstream).sum().backward()
    (o2 * upstream).sum().backward()
    assert torch.allclose(m_st.intra_routers[0].weight.grad, m_no.intra_routers[0].weight.grad, atol=1e-6)


def test_balance_aux_on_base_logits_override_causality_and_bf16() -> None:
    # 1. aux uses each layer's BASE logits only (same-layer and final-layer refiners get no aux grad);
    # bal updates per group from final mask.
    torch.manual_seed(501)
    m_aux = DecisionPred("gridpast1", **SMALL_KW).install_decision(
        groups=4, style="refine", feature="plain", balance="aux", weight="soft"
    )
    torch.manual_seed(501)
    m_bal = DecisionPred("gridpast1", **SMALL_KW).install_decision(
        groups=4, style="refine", feature="plain", balance="bal", weight="soft"
    )
    with torch.no_grad():
        for r1, r2 in zip(m_aux.intra_refiners, m_bal.intra_refiners):
            nn.init.normal_(r1.weight, mean=0.0, std=1.0)
            r2.weight.copy_(r1.weight)

    x, y = _sample_xy(3, 5, SMALL_KW["vocab"], seed=51)  # B*T=15 odd -> guaranteed non-uniform counts
    m_aux.fair_watch = True
    m_bal.fair_watch = True
    h_aux = m_aux.encode(x)
    h_bal = m_bal.encode(x)
    assert torch.equal(h_aux, h_bal)

    # Verify aux matches manual formula on BASE logits and FINAL mask.
    terms = []
    for entry in m_aux.fair_trace:
        f_mat = entry["mask"].detach().float().sum(dim=(0, 1)) / (2.0 * 3 * 5)
        p_mat = torch.softmax(entry["logits"], dim=-1).mean(dim=(0, 1))
        terms.append((4.0 * (f_mat * p_mat).sum(dim=-1)).mean())
    assert torch.allclose(m_aux.fair_aux, torch.stack(terms).mean(), atol=1e-6)

    # Each layer's own aux term must not depend on that same layer's refiner weight.
    for moe_idx, term in enumerate(terms):
        (g_same,) = torch.autograd.grad(
            term,
            m_aux.intra_refiners[moe_idx].weight,
            retain_graph=True,
            allow_unused=True,
        )
        assert g_same is None or g_same.abs().max() == 0.0

    m_aux.zero_grad(set_to_none=True)
    m_aux.fair_aux.backward()
    for r in m_aux.intra_routers:
        assert r.weight.grad is not None and r.weight.grad.abs().max() > 0.0
    # Final MoE layer refiner has no downstream base logits, so total aux has zero dependence on it
    # (earlier refiners legitimately receive grad through downstream layers' inputs).
    last_ref_grad = m_aux.intra_refiners[-1].weight.grad
    assert last_ref_grad is None or last_ref_grad.abs().max() == 0.0

    # Verify bal bias updated per group from final selected mask and eval does not mutate.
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

    # 2. Prefix causality with non-zero refiners across styles.
    x_long, y_long = _sample_xy(2, 12, SMALL_KW["vocab"], seed=55)
    cut = 7
    x_mut = x_long.clone()
    x_mut[:, cut:] = (x_mut[:, cut:] + 4) % SMALL_KW["vocab"]
    for st in ("refine", "refineabs", "refinetop", "direct", "first"):
        mc = DecisionPred("dense", **SMALL_KW).install_decision(groups=4, style=st, balance="raw")
        if mc.intra_refiners is not None:
            with torch.no_grad():
                for ref in mc.intra_refiners:
                    nn.init.normal_(ref.weight, mean=0.0, std=0.5)
        mc.eval()
        with torch.no_grad():
            assert torch.allclose(mc.encode(x_long)[:, :cut], mc.encode(x_mut)[:, :cut], atol=1e-5)
            assert torch.allclose(mc.encode(x_long)[:, :cut], mc.encode(x_long[:, :cut]), atol=1e-5)

    # 3. fair_override: blocked in train, active in eval, validates callable & shape.
    def _override(moe_idx, key, logits, gate):
        out = torch.zeros_like(gate)
        out[..., 2] = 1.0
        return out

    m_bal.train()
    m_bal.fair_override = _override
    with pytest.raises(RuntimeError):
        m_bal.encode(x)
    m_bal.eval()
    with torch.no_grad():
        h_ov = m_bal.encode(x)
        assert h_ov.shape == (3, 5, SMALL_KW["dim"])
    m_bal.fair_override = "not_callable"  # type: ignore[assignment]
    with pytest.raises(TypeError):
        m_bal.encode(x)
    m_bal.fair_override = lambda idx, k, l, g: torch.zeros(1)
    with pytest.raises(ValueError):
        m_bal.encode(x)
    m_bal.fair_override = None

    # 4. Mixed CPU BF16 autocast forward + backward with ST and aux.
    torch.manual_seed(509)
    m_bf = DecisionPred("gridpast1", **SMALL_KW).install_decision(
        groups=4, style="refinest25", feature="plain", balance="aux", weight="soft"
    )
    with torch.no_grad():
        for ref in m_bf.intra_refiners:
            nn.init.normal_(ref.weight, mean=0.0, std=0.2)
    m_bf.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        bf_loss = m_bf(x_long, y_long).mean() + 0.02 * m_bf.fair_aux
    assert torch.isfinite(bf_loss)
    bf_loss.backward()
    for name, p in m_bf.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad BF16 grad on {name}"


def test_early_errors_and_style_parser() -> None:
    assert parse_decision_style("refine") == ("refine", 0.0)
    assert parse_decision_style("refinest25") == ("refine", 0.25)
    assert parse_decision_style("firstst100") == ("first", 1.0)
    assert parse_decision_style("refinedetachst25") == ("refinedetach", 0.25)
    assert parse_decision_style("refineabsst100") == ("refineabs", 1.0)
    assert parse_decision_style("refinetopst25") == ("refinetop", 0.25)
    assert parse_decision_style("directst100") == ("direct", 1.0)

    for bad_style in ("top", "global", "st25", "refine_st25", "refinest50", ""):
        with pytest.raises(ValueError):
            _DummyDecisionNet().install_decision(groups=4, style=bad_style)

    with pytest.raises(ValueError):
        _DummyDecisionNet().install_decision(groups=0, style="refine")
    with pytest.raises(ValueError):
        _DummyDecisionNet().install_decision(groups=True, style="refine")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _DummyDecisionNet().install_decision(groups=3, style="refine")  # H/2=64 not divisible by 3
    with pytest.raises(ValueError):
        _DummyDecisionNet().install_decision(groups=4, style="refine", feature="wide")
    with pytest.raises(ValueError):
        _DummyDecisionNet().install_decision(groups=4, style="refine", weight="sig")
    with pytest.raises(ValueError):
        _DummyDecisionNet().install_decision(groups=4, style="refine", balance="bad")

    # Uninstalled routing fails early.
    uninst = _DummyDecisionNet()
    with pytest.raises(RuntimeError):
        uninst.route(torch.zeros(1, 2, 32), 0)

    # Double install fails early; bad moe_idx fails early.
    m = _DummyDecisionNet().install_decision(groups=4, style="refine", balance="raw")
    with pytest.raises(RuntimeError):
        m.install_decision(groups=4, style="refine", balance="raw")
    with pytest.raises(TypeError):
        m.route(torch.zeros(1, 2, 32), True)  # type: ignore[arg-type]
    with pytest.raises(IndexError):
        m.route(torch.zeros(1, 2, 32), 3)
