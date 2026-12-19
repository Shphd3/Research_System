"""CPU unit tests for GroupedLayers routing variants: global, pooled, and coarse."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from expert import Predictor
from fair_layers import FairLayers, _BAL_STEP
from grouped_layers import GroupedLayers

SMALL_KW = dict(vocab=29, dim=32, layers=4, heads=4, span=16, rank=16)


class FairPred(FairLayers, Predictor):
    pass


class GroupedPred(GroupedLayers, Predictor):
    pass


def _sample_xy(
    batch: int, seq_len: int, vocab: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    return x, y


def _manual_route(
    raw_logits: torch.Tensor,
    style: str,
    weight: str,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent reference implementation of routing for all grouped styles."""
    bsz, seq_len, groups, n_exp = raw_logits.shape
    assert n_exp == 4
    if style == "global":
        flat_raw = raw_logits.reshape(bsz, seq_len, groups * 4)
        flat_sc = (raw_logits + bias).reshape(bsz, seq_len, groups * 4) if bias is not None else flat_raw
        idx = torch.topk(flat_sc, k=2 * groups, dim=-1).indices
        mask = torch.zeros_like(flat_raw, dtype=torch.bool).scatter(-1, idx, True).reshape(bsz, seq_len, groups, 4)
        picked = flat_raw.gather(-1, idx)
        w = torch.softmax(picked, dim=-1) * float(groups) if weight == "soft" else torch.sigmoid(picked)
        gate = torch.zeros_like(flat_raw).scatter(-1, idx, w).reshape(bsz, seq_len, groups, 4)
        return gate, mask, raw_logits

    if style == "pooled":
        p_logits = (2.0 / math.sqrt(groups)) * F.silu(raw_logits).sum(dim=-2)  # [B, T, 4]
        sc = p_logits + bias.mean(dim=0) if bias is not None else p_logits
        idx = torch.topk(sc, k=2, dim=-1).indices
        mask4 = torch.zeros_like(p_logits, dtype=torch.bool).scatter(-1, idx, True)
        picked = p_logits.gather(-1, idx)
        w = torch.softmax(picked, dim=-1) if weight == "soft" else torch.sigmoid(picked)
        gate4 = torch.zeros_like(p_logits).scatter(-1, idx, w)
        return (
            gate4.unsqueeze(-2).expand(bsz, seq_len, groups, 4).contiguous(),
            mask4.unsqueeze(-2).expand(bsz, seq_len, groups, 4).contiguous(),
            p_logits.unsqueeze(-2).expand(bsz, seq_len, groups, 4).contiguous(),
        )

    sel_sc = raw_logits + bias if bias is not None else raw_logits
    if style == "coarse":
        parent_raw_all = raw_logits.sum(dim=-2) / math.sqrt(groups)  # [B, T, 4]
        parent_sc = parent_raw_all + bias.mean(dim=0) if bias is not None else parent_raw_all
        p_idx = parent_sc.argmax(dim=-1, keepdim=True)  # [B, T, 1]
        p_idx_g = p_idx.unsqueeze(-2).expand(bsz, seq_len, groups, 1)
        is_p = torch.zeros_like(raw_logits, dtype=torch.bool).scatter(-1, p_idx_g, True)
        c_idx = sel_sc.masked_fill(is_p, float("-inf")).argmax(dim=-1, keepdim=True)
        idx = torch.cat([p_idx_g, c_idx], dim=-1)
        mask = torch.zeros_like(raw_logits, dtype=torch.bool).scatter(-1, idx, True)
        p_val = parent_raw_all.gather(-1, p_idx).unsqueeze(-2).expand(bsz, seq_len, groups, 1)
        c_val = raw_logits.gather(-1, c_idx)
        pair_raw = torch.cat([p_val, c_val], dim=-1)
        w = torch.softmax(pair_raw, dim=-1) if weight == "soft" else torch.sigmoid(pair_raw)
        gate = torch.zeros_like(raw_logits).scatter(-1, idx, w)
        return gate, mask, raw_logits

    if style == "top":
        idx = torch.topk(sel_sc, k=2, dim=-1).indices
    elif style == "parallel":
        best_rest = sel_sc[..., 1:].argmax(dim=-1, keepdim=True) + 1
        idx = torch.cat([torch.zeros_like(best_rest), best_rest], dim=-1)
    else:  # "pair"
        even = sel_sc[..., 0::2].argmax(dim=-1, keepdim=True) * 2
        odd = sel_sc[..., 1::2].argmax(dim=-1, keepdim=True) * 2 + 1
        idx = torch.cat([even, odd], dim=-1)

    mask = torch.zeros_like(raw_logits, dtype=torch.bool).scatter(-1, idx, True)
    picked = raw_logits.gather(-1, idx)
    w = torch.softmax(picked, dim=-1) if weight == "soft" else torch.sigmoid(picked)
    gate = torch.zeros_like(raw_logits).scatter(-1, idx, w)
    return gate, mask, raw_logits


def _naive_variant_encode(model: GroupedLayers, x: torch.Tensor) -> torch.Tensor:
    """Explicit 4*G-slice SwiGLU reference loop for forward + backward parity."""
    bsz, seq_len = x.shape
    groups = model.fair_groups
    h = model.tok_emb(x)
    cos = model.rope_cos[:, :, :seq_len, :]
    sin = model.rope_sin[:, :, :seq_len, :]
    prev_a = None

    for layer_idx, block in enumerate(model.blocks):
        moe_idx = model._intra_layer_to_idx.get(layer_idx)
        h = h + block.attn(block.norm1(h), cos, sin)
        x_in = block.norm2(h)
        if moe_idx is None:
            prev_a = F.silu(block.ffn.w_gate(x_in)) * block.ffn.w_up(x_in)
            h = h + block.ffn.w_down(prev_a)
            continue

        key = model._build_route_key(x_in, prev_a)
        raw_logits = F.linear(key.float(), model.intra_routers[moe_idx].weight.float()).reshape(
            bsz, seq_len, groups, 4
        )
        bias = model.intra_bias[moe_idx].float() if model.fair_balance == "bal" else None
        gate, _, _ = _manual_route(raw_logits, model.fair_style, model.fair_weight, bias=bias)

        ffn01 = block.ffn
        ffn23 = model.intra_extra_ffns[moe_idx]
        half = ffn01.hidden_dim // 2
        unit = half // groups

        ffn_out = torch.zeros_like(x_in)
        for g in range(groups):
            for e in range(4):
                src = ffn01 if e < 2 else ffn23
                slot = e if e < 2 else e - 2
                lo = slot * half + g * unit
                hi = lo + unit
                hid_ge = F.silu(F.linear(x_in, src.w_gate.weight[lo:hi])) * F.linear(
                    x_in, src.w_up.weight[lo:hi]
                )
                out_ge = F.linear(hid_ge, src.w_down.weight[:, lo:hi])
                ffn_out = ffn_out + gate[:, :, g, e : e + 1].to(out_ge.dtype) * out_ge
        h = h + ffn_out

    return model.norm(h)


def _make_fixed_logit_model(
    style: str,
    weight: str,
    balance: str,
    groups: int,
    raw_logits_g4: torch.Tensor,
    bias_g4: torch.Tensor | None = None,
) -> tuple[GroupedPred, torch.Tensor]:
    """Construct a model where router(key) equals raw_logits_g4 [1, 1, G, 4] exactly."""
    m = GroupedPred("dense", **SMALL_KW).install_grouped(
        groups=groups, style=style, feature="plain", balance=balance, weight=weight
    )
    with torch.no_grad():
        m.intra_routers[0].weight.zero_()
        m.intra_routers[0].weight[:, 0].copy_(raw_logits_g4.reshape(groups * 4))
        if bias_g4 is not None:
            assert balance == "bal"
            m.intra_bias[0].copy_(bias_g4)
    key = torch.zeros(1, 1, SMALL_KW["dim"], dtype=torch.float32)
    key[0, 0, 0] = 1.0
    return m, key


@pytest.mark.parametrize("weight", ["soft", "sig"])
def test_hand_computed_global_routing(weight: str) -> None:
    # G=2 -> 8 total experts, pick top 2*G = 4.
    # Unbiased raw logits: group 0 has [3.0, 2.0, 1.0, 0.5], group 1 has [-1.0, -2.0, 0.2, -3.0].
    # With bias boosting (g=1, e=0) by +5.0 and penalizing (g=0, e=3) by -5.0,
    # selected 4 should be (0,0), (0,1), (0,2), (1,0) -> group 0 gets 3 experts, group 1 gets 1!
    raw = torch.tensor([[[[3.0, 2.0, 1.0, 0.5], [-1.0, -2.0, 0.2, -3.0]]]], dtype=torch.float32)
    bias = torch.tensor([[0.0, 0.0, 0.0, -5.0], [5.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    m, key = _make_fixed_logit_model("global", weight, "bal", groups=2, raw_logits_g4=raw, bias_g4=bias)
    gate, mask, out_logits = m._route_detailed(key, 0)

    assert gate.shape == (1, 1, 2, 4)
    assert mask.shape == (1, 1, 2, 4)
    assert torch.equal(out_logits, raw)

    expected_mask = torch.tensor(
        [[[[True, True, True, False], [True, False, False, False]]]], dtype=torch.bool
    )
    assert torch.equal(mask, expected_mask)
    assert int(mask.sum().item()) == 4
    assert int(mask[0, 0, 0].sum().item()) == 3
    assert int(mask[0, 0, 1].sum().item()) == 1

    # Weights must use UNBIASED raw logits: [3.0, 2.0, 1.0, -1.0].
    picked_raw = torch.tensor([3.0, 2.0, 1.0, -1.0], dtype=torch.float32)
    if weight == "soft":
        w = torch.softmax(picked_raw, dim=-1) * 2.0
        assert torch.allclose(gate.sum(dim=(-2, -1)), torch.tensor([[2.0]]), atol=1e-6)
    else:
        w = torch.sigmoid(picked_raw)

    expected_gate = torch.tensor(
        [[[[w[0], w[1], w[2], 0.0], [w[3], 0.0, 0.0, 0.0]]]], dtype=torch.float32
    )
    assert torch.allclose(gate, expected_gate, atol=1e-6)


@pytest.mark.parametrize("weight", ["soft", "sig"])
def test_hand_computed_pooled_routing(weight: str) -> None:
    # G=4; include negative logits so SiLU nonlinearity differs sharply from linear mean.
    raw = torch.tensor(
        [[[[1.0, -2.0, 0.5, -0.5], [0.5, -1.0, 1.5, 0.0], [-0.5, 2.0, -1.5, 0.5], [1.0, -0.5, 0.0, -2.0]]]],
        dtype=torch.float32,
    )
    # Pooled logits: 2 * sum_g SiLU(raw_ge) / sqrt(4) = sum_g SiLU(raw_ge).
    pooled = (2.0 / math.sqrt(4)) * F.silu(raw).sum(dim=-2)  # [1, 1, 4]
    # Push expert 3 above expert 0 via bias so selection changes while weights stay unbiased.
    bias4 = torch.tensor([-2.0, 0.0, 0.0, 2.0], dtype=torch.float32)
    bias = bias4.unsqueeze(0).expand(4, 4).clone()

    m, key = _make_fixed_logit_model("pooled", weight, "bal", groups=4, raw_logits_g4=raw, bias_g4=bias)
    gate, mask, out_logits = m._route_detailed(key, 0)

    assert gate.shape == (1, 1, 4, 4)
    assert mask.shape == (1, 1, 4, 4)
    assert out_logits.shape == (1, 1, 4, 4)

    # out_logits is broadcasted pooled 4-vector across all G groups.
    for g in range(4):
        assert torch.allclose(out_logits[:, :, g, :], pooled, atol=1e-6)
        assert torch.equal(mask[:, :, g, :], mask[:, :, 0, :])
        assert torch.equal(gate[:, :, g, :], gate[:, :, 0, :])

    scores = pooled + bias4
    top2 = torch.topk(scores, k=2, dim=-1).indices  # [1, 1, 2]
    exp_mask4 = torch.zeros(1, 1, 4, dtype=torch.bool).scatter(-1, top2, True)
    picked = pooled.gather(-1, top2)
    exp_w = torch.softmax(picked, dim=-1) if weight == "soft" else torch.sigmoid(picked)
    exp_gate4 = torch.zeros(1, 1, 4, dtype=torch.float32).scatter(-1, top2, exp_w)

    assert torch.equal(mask[:, :, 0, :], exp_mask4)
    assert torch.allclose(gate[:, :, 0, :], exp_gate4, atol=1e-6)


@pytest.mark.parametrize("weight", ["soft", "sig"])
def test_hand_computed_coarse_routing(weight: str) -> None:
    # G=2; raw logits [1, 1, 2, 4].
    # parent_logits = (g0 + g1) / sqrt(2):
    #   e0 = 2.0/sqrt(2), e1 = 0.0, e2 = 1.6/sqrt(2), e3 = -1.0/sqrt(2)
    # Bias mean across g: [ -1.0, 0.0, +1.0, 0.0 ] -> shifts parent winner from e0 to e2!
    # Per-group scores = raw + bias:
    #   g0: raw=[2.0, 1.0, 0.8, -0.5] + bias=[-1.5, 0.5, 1.0, 0.0] = [0.5, 1.5, 1.8, -0.5] -> child != 2 is e1
    #   g1: raw=[0.0, -1.0, 0.8, -0.8] + bias=[-0.5, -0.5, 1.0, 0.0] = [-0.5, -1.5, 1.8, -0.8] -> child != 2 is e0
    raw = torch.tensor(
        [[[[2.0, 1.0, 0.8, -0.5], [0.0, -1.0, 0.8, -0.8]]]], dtype=torch.float32
    )
    bias = torch.tensor([[-1.5, 0.5, 1.0, 0.0], [-0.5, -0.5, 1.0, 0.0]], dtype=torch.float32)

    m, key = _make_fixed_logit_model("coarse", weight, "bal", groups=2, raw_logits_g4=raw, bias_g4=bias)
    gate, mask, out_logits = m._route_detailed(key, 0)

    assert torch.equal(out_logits, raw)
    expected_mask = torch.tensor(
        [[[[False, True, True, False], [True, False, True, False]]]], dtype=torch.bool
    )
    assert torch.equal(mask, expected_mask)

    parent_e2 = (0.8 + 0.8) / math.sqrt(2.0)
    pair_g0 = torch.tensor([parent_e2, 1.0], dtype=torch.float32)  # [parent=e2, child=e1]
    pair_g1 = torch.tensor([parent_e2, 0.0], dtype=torch.float32)  # [parent=e2, child=e0]
    if weight == "soft":
        w0 = torch.softmax(pair_g0, dim=-1)
        w1 = torch.softmax(pair_g1, dim=-1)
        # Softmax weight on shared parent e2 differs across groups because child raw logits differ.
        assert not torch.allclose(w0[0], w1[0], atol=1e-4)
        assert torch.allclose(gate.sum(dim=-1), torch.ones(1, 1, 2), atol=1e-6)
    else:
        w0 = torch.sigmoid(pair_g0)
        w1 = torch.sigmoid(pair_g1)
        # Sigmoid weight on shared parent e2 is identical across groups.
        assert torch.allclose(w0[0], w1[0], atol=1e-6)

    expected_gate = torch.tensor(
        [[[[0.0, w0[1], w0[0], 0.0], [w1[1], 0.0, w1[0], 0.0]]]], dtype=torch.float32
    )
    assert torch.allclose(gate, expected_gate, atol=1e-6)


@pytest.mark.parametrize(
    ("style", "feature", "balance", "weight"),
    [
        ("global", "plain", "raw", "soft"),
        ("global", "wide", "bal", "sig"),
        ("global", "both", "aux", "soft"),
        ("pooled", "plain", "raw", "soft"),
        ("pooled", "sparse", "bal", "sig"),
        ("pooled", "both", "aux", "soft"),
        ("coarse", "plain", "raw", "soft"),
        ("coarse", "wide", "bal", "sig"),
        ("coarse", "both", "aux", "soft"),
    ],
)
def test_variant_naive_16_slice_forward_and_backward(
    style: str, feature: str, balance: str, weight: str
) -> None:
    torch.manual_seed(701)
    m1 = GroupedPred("dense", **SMALL_KW).install_grouped(
        groups=4, style=style, feature=feature, balance=balance, weight=weight
    )
    torch.manual_seed(701)
    m2 = GroupedPred("dense", **SMALL_KW).install_grouped(
        groups=4, style=style, feature=feature, balance=balance, weight=weight
    )

    if balance == "bal":
        with torch.no_grad():
            bias = torch.randn(len(m1.intra_layers), 4, 4) * 0.05
            if style == "pooled":
                bias = bias[:, :1, :].expand(-1, 4, -1).contiguous()
            m1.intra_bias.copy_(bias)
            m2.intra_bias.copy_(bias)

    x, _ = _sample_xy(2, 8, SMALL_KW["vocab"], seed=73)
    upstream = torch.randn(2, 8, SMALL_KW["dim"], generator=torch.Generator().manual_seed(79))

    m1.fair_watch = True
    h1 = m1.encode(x)
    h2 = _naive_variant_encode(m2, x)
    assert torch.allclose(h1, h2, atol=1e-5)

    for entry in m1.fair_trace:
        gate, mask, logits = entry["gate"], entry["mask"], entry["logits"]
        assert gate.shape == (2, 8, 4, 4)
        assert mask.shape == (2, 8, 4, 4)
        assert logits.shape == (2, 8, 4, 4)
        assert torch.all(gate[~mask] == 0.0)
        if style == "global":
            assert torch.all(mask.sum(dim=(-2, -1)) == 8)
            if weight == "soft":
                assert torch.allclose(gate.sum(dim=(-2, -1)), torch.full((2, 8), 4.0), atol=1e-6)
        elif style == "pooled":
            assert torch.all(mask.sum(dim=-1) == 2)
            for g in range(1, 4):
                assert torch.equal(mask[:, :, g, :], mask[:, :, 0, :])
                assert torch.equal(gate[:, :, g, :], gate[:, :, 0, :])
                assert torch.equal(logits[:, :, g, :], logits[:, :, 0, :])
            if weight == "soft":
                assert torch.allclose(gate.sum(dim=-1), torch.ones(2, 8, 4), atol=1e-6)
        else:  # "coarse"
            assert torch.all(mask.sum(dim=-1) == 2)
            # Every token has at least one common parent expert active in all 4 groups.
            assert torch.all(mask.all(dim=-2).any(dim=-1))
            if weight == "soft":
                assert torch.allclose(gate.sum(dim=-1), torch.ones(2, 8, 4), atol=1e-6)

    (h1 * upstream).sum().backward()
    (h2 * upstream).sum().backward()
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4), f"Grad mismatch on {n1}"


@pytest.mark.parametrize("style", ["global", "pooled", "coarse"])
def test_counts_bal_aux_and_all_router_grads(style: str) -> None:
    groups = 4
    bsz, seq_len = 3, 5  # B*T=15 odd -> 2*B*T=30 and 2*G*B*T=120 cannot split uniformly.
    torch.manual_seed(808)
    m_bal = GroupedPred("dense", **SMALL_KW).install_grouped(
        groups=groups, style=style, feature="plain", balance="bal", weight="soft"
    )
    torch.manual_seed(808)
    m_aux = GroupedPred("dense", **SMALL_KW).install_grouped(
        groups=groups, style=style, feature="plain", balance="aux", weight="soft"
    )

    x, _ = _sample_xy(bsz, seq_len, SMALL_KW["vocab"], seed=83)
    m_bal.fair_watch = True
    m_aux.fair_watch = True

    h_bal = m_bal.encode(x)
    h_aux = m_aux.encode(x)
    assert torch.equal(h_bal, h_aux)

    assert m_bal.intra_counts.shape == (2, groups, 4)
    assert m_bal.intra_bias.shape == (2, groups, 4)

    # Check exact counts and manual bal bias update per style.
    for moe_idx, entry in enumerate(m_bal.fair_trace):
        c_mat = entry["mask"].detach().sum(dim=(0, 1)).to(torch.long)
        assert torch.equal(m_bal.intra_counts[moe_idx], c_mat)
        assert int(c_mat.sum().item()) == 2 * groups * bsz * seq_len

        c_f = c_mat.float()
        if style == "global":
            exp_step = _BAL_STEP * torch.sign(c_f.mean() - c_f)
            exp_bias = exp_step - exp_step.mean()
            assert torch.allclose(m_bal.intra_bias[moe_idx], exp_bias, atol=1e-6)
            assert torch.allclose(m_bal.intra_bias[moe_idx].mean(), torch.tensor(0.0), atol=1e-6)
        elif style == "pooled":
            assert torch.all(c_mat.sum(dim=-1) == 2 * bsz * seq_len)
            for g in range(1, groups):
                assert torch.equal(c_mat[g], c_mat[0])
                assert torch.equal(m_bal.intra_bias[moe_idx, g], m_bal.intra_bias[moe_idx, 0])
            c4 = c_f[0]
            exp_step = _BAL_STEP * torch.sign(c4.mean() - c4)
            exp_bias4 = exp_step - exp_step.mean()
            assert torch.allclose(m_bal.intra_bias[moe_idx, 0], exp_bias4, atol=1e-6)
        else:  # "coarse"
            assert torch.all(c_mat.sum(dim=-1) == 2 * bsz * seq_len)
            exp_step = _BAL_STEP * torch.sign(c_f.mean(dim=-1, keepdim=True) - c_f)
            exp_bias = exp_step - exp_step.mean(dim=-1, keepdim=True)
            assert torch.allclose(m_bal.intra_bias[moe_idx], exp_bias, atol=1e-6)
            assert torch.allclose(
                m_bal.intra_bias[moe_idx].mean(dim=-1), torch.zeros(groups), atol=1e-6
            )

    # Eval must not mutate counts or bias.
    c_snap = m_bal.intra_counts.clone()
    b_snap = m_bal.intra_bias.clone()
    m_bal.eval()
    with torch.no_grad():
        m_bal.encode(x)
    assert torch.equal(m_bal.intra_counts, c_snap)
    assert torch.equal(m_bal.intra_bias, b_snap)

    # Check exact aux formula per style.
    terms = []
    for entry in m_aux.fair_trace:
        mask = entry["mask"].detach().float()
        logits = entry["logits"]
        if style == "global":
            f_vec = mask.sum(dim=(0, 1)).reshape(-1) / (2.0 * groups * bsz * seq_len)
            p_vec = torch.softmax(logits.reshape(bsz, seq_len, groups * 4), dim=-1).mean(dim=(0, 1))
            terms.append(float(4 * groups) * (f_vec * p_vec).sum())
        elif style == "pooled":
            f_vec = mask[:, :, 0, :].sum(dim=(0, 1)) / (2.0 * bsz * seq_len)
            p_vec = torch.softmax(logits[:, :, 0, :], dim=-1).mean(dim=(0, 1))
            terms.append(4.0 * (f_vec * p_vec).sum())
            # Broadcasted per-group average matches identically.
            f_mat = mask.sum(dim=(0, 1)) / (2.0 * bsz * seq_len)
            p_mat = torch.softmax(logits, dim=-1).mean(dim=(0, 1))
            assert torch.allclose(terms[-1], (4.0 * (f_mat * p_mat).sum(dim=-1)).mean(), atol=1e-6)
        else:  # "coarse"
            f_mat = mask.sum(dim=(0, 1)) / (2.0 * bsz * seq_len)
            p_mat = torch.softmax(logits, dim=-1).mean(dim=(0, 1))
            terms.append((4.0 * (f_mat * p_mat).sum(dim=-1)).mean())
    assert torch.allclose(m_aux.fair_aux, torch.stack(terms).mean(), atol=1e-6)

    # Aux backward produces non-zero gradients on every router (and all 4*G rows for pooled).
    m_aux.zero_grad(set_to_none=True)
    m_aux.fair_aux.backward()
    for r in m_aux.intra_routers:
        assert r.weight.grad is not None and torch.isfinite(r.weight.grad).all()
        assert r.weight.grad.abs().max() > 0.0
        if style == "pooled":
            assert torch.all(r.weight.grad.abs().sum(dim=-1) > 0.0)

    # Also verify pooled main-loss (raw, no aux) trains all 4*G projection rows.
    if style == "pooled":
        torch.manual_seed(809)
        m_raw = GroupedPred("dense", **SMALL_KW).install_grouped(
            groups=groups, style="pooled", feature="plain", balance="raw", weight="soft"
        )
        x_big, y_big = _sample_xy(4, 12, SMALL_KW["vocab"], seed=89)
        loss = m_raw(x_big, y_big).mean()
        loss.backward()
        for r in m_raw.intra_routers:
            assert r.weight.grad is not None
            assert torch.all(r.weight.grad.abs().sum(dim=-1) > 0.0)

    # Eval mode computes finite detached fair_aux without graph.
    m_aux.eval()
    m_aux.encode(x)
    assert m_aux.fair_aux is not None and torch.isfinite(m_aux.fair_aux)
    assert not m_aux.fair_aux.requires_grad


@pytest.mark.parametrize("style", ["global", "coarse"])
@pytest.mark.parametrize("balance", ["raw", "bal", "aux"])
@pytest.mark.parametrize("weight", ["soft", "sig"])
def test_G1_global_and_coarse_degenerate_to_top(style: str, balance: str, weight: str) -> None:
    torch.manual_seed(901)
    m_ref = GroupedPred("gridpast1", **SMALL_KW).install_grouped(
        groups=1, style="top", feature="both", balance=balance, weight=weight
    )
    torch.manual_seed(901)
    m_var = GroupedPred("gridpast1", **SMALL_KW).install_grouped(
        groups=1, style=style, feature="both", balance=balance, weight=weight
    )

    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_var.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)

    for step in range(2):
        x, y = _sample_xy(2, 8, SMALL_KW["vocab"], seed=90 + step)
        m_ref.zero_grad(set_to_none=True)
        m_var.zero_grad(set_to_none=True)
        loss_r = m_ref(x, y).mean()
        loss_v = m_var(x, y).mean()
        assert torch.allclose(loss_v, loss_r, atol=1e-6)
        if balance == "aux":
            assert torch.allclose(m_var.fair_aux, m_ref.fair_aux, atol=1e-6)
            loss_r = loss_r + 0.05 * m_ref.fair_aux
            loss_v = loss_v + 0.05 * m_var.fair_aux
        loss_r.backward()
        loss_v.backward()
        for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_var.named_parameters()):
            assert torch.allclose(p2.grad, p1.grad, atol=1e-5), f"Grad mismatch on {n1}"
        assert torch.equal(m_var.intra_counts, m_ref.intra_counts)
        if balance == "bal":
            assert torch.equal(m_var.intra_bias, m_ref.intra_bias)

    # For plain + soft, G=1 global/coarse also match FairLayers exactly.
    if weight == "soft":
        torch.manual_seed(902)
        m_fair = FairPred("gridpast1", **SMALL_KW).install_fair("top", "plain", balance)
        torch.manual_seed(902)
        m_v2 = GroupedPred("gridpast1", **SMALL_KW).install_grouped(
            groups=1, style=style, feature="plain", balance=balance, weight="soft"
        )
        x, y = _sample_xy(2, 8, SMALL_KW["vocab"], seed=95)
        assert torch.allclose(m_v2(x, y).mean(), m_fair(x, y).mean(), atol=1e-6)
        assert torch.equal(m_v2.intra_counts.squeeze(1), m_fair.intra_counts)
        if balance == "bal":
            assert torch.equal(m_v2.intra_bias.squeeze(1), m_fair.intra_bias)


@pytest.mark.parametrize("balance", ["raw", "bal", "aux"])
@pytest.mark.parametrize("weight", ["soft", "sig"])
def test_G1_pooled_matches_silu_top2(balance: str, weight: str) -> None:
    torch.manual_seed(910)
    m_p = GroupedPred("dense", **SMALL_KW).install_grouped(
        groups=1, style="pooled", feature="plain", balance=balance, weight=weight
    )
    torch.manual_seed(910)
    m_top = GroupedPred("dense", **SMALL_KW).install_grouped(
        groups=1, style="top", feature="plain", balance=balance, weight=weight
    )
    x, y = _sample_xy(2, 8, SMALL_KW["vocab"], seed=97)

    # Eval parity against explicit 2*SiLU(raw) Top-2 reference.
    m_p.eval()
    m_p.fair_watch = True
    with torch.no_grad():
        h_eval = m_p.encode(x)
        h_naive = _naive_variant_encode(m_p, x)
        assert torch.allclose(h_eval, h_naive, atol=1e-5)
        for moe_idx, entry in enumerate(m_p.fair_trace):
            raw = F.linear(entry["key"].float(), m_p.intra_routers[moe_idx].weight.float()).reshape(
                2, 8, 1, 4
            )
            assert torch.allclose(entry["logits"], 2.0 * F.silu(raw), atol=1e-6)

    # Train loss + backward stays finite and updates counts/bias properly.
    m_p.train()
    m_p.zero_grad(set_to_none=True)
    loss = m_p(x, y).mean()
    if balance == "aux":
        loss = loss + 0.05 * m_p.fair_aux
    loss.backward()
    for name, p in m_p.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"

    # Pooled at G=1 uses 2*SiLU(logits), so with scaled router weights (equal zero bias) it differs from linear top.
    m_p.eval()
    m_top.eval()
    with torch.no_grad():
        if balance == "bal":
            m_p.intra_bias.zero_()
            m_top.intra_bias.zero_()
        m_p.intra_routers[0].weight.mul_(20.0)
        m_top.intra_routers[0].weight.mul_(20.0)
        assert not torch.allclose(m_p.encode(x), m_top.encode(x), atol=1e-3)


@pytest.mark.parametrize("style", ["global", "pooled", "coarse"])
def test_state_dict_seed_causality_override_reload_and_bf16(style: str, tmp_path: Path) -> None:
    torch.manual_seed(1001)
    ref_top = GroupedPred("gridpast1", **SMALL_KW).install_grouped(
        groups=4, style="top", feature="both", balance="bal", weight="sig"
    )
    torch.manual_seed(1001)
    m = GroupedPred("gridpast1", **SMALL_KW).install_grouped(
        groups=4, style=style, feature="both", balance="bal", weight="sig"
    )
    # Exact same state_dict keys, shapes, and initial values as existing grouped style.
    assert list(m.state_dict().keys()) == list(ref_top.state_dict().keys())
    for k, v in ref_top.state_dict().items():
        assert torch.equal(m.state_dict()[k], v), f"Initial state_dict mismatch on {k}"

    # Prefix causality in eval mode.
    x, y = _sample_xy(2, 12, SMALL_KW["vocab"], seed=101)
    cut = 7
    x_mut = x.clone()
    x_mut[:, cut:] = (x_mut[:, cut:] + 3) % SMALL_KW["vocab"]
    m.eval()
    with torch.no_grad():
        assert torch.allclose(m.encode(x)[:, :cut], m.encode(x_mut)[:, :cut], atol=1e-5)
        assert torch.allclose(m.encode(x)[:, :cut], m.encode(x[:, :cut]), atol=1e-5)

    # fair_watch retain_grad in train mode + state mutation.
    m.train()
    m.fair_watch = True
    loss = m(x, y).mean()
    loss.backward()
    for entry in m.fair_trace:
        assert entry["out"].grad is not None and entry["out"].grad.abs().max() > 0.0
        assert entry["gate"].shape == (2, 12, 4, 4)
        assert entry["mask"].shape == (2, 12, 4, 4)
        assert entry["logits"].shape == (2, 12, 4, 4)

    # fair_override blocked in train, works in eval.
    seen: list[tuple[int, ...]] = []

    def _override(moe_idx, key, logits, gate):
        seen.append(tuple(logits.shape))
        out = torch.zeros_like(gate)
        out[..., 1] = 1.0
        return out

    m.fair_override = _override
    with pytest.raises(RuntimeError):
        m.encode(x)
    m.eval()
    with torch.no_grad():
        m.encode(x)
    assert seen == [(2, 12, 4, 4), (2, 12, 4, 4)]
    m.fair_override = None

    # Save & strict reload preserves trained buffers and exact eval output.
    ckpt = tmp_path / f"grouped_{style}.pt"
    torch.save(m.state_dict(), ckpt)
    m2 = GroupedPred("gridpast1", **SMALL_KW).install_grouped(
        groups=4, style=style, feature="both", balance="bal", weight="sig"
    )
    m2.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    m2.eval()
    with torch.no_grad():
        assert torch.equal(m.encode(x), m2.encode(x))

    # CPU BF16 autocast forward + backward with aux.
    torch.manual_seed(1002)
    m_bf = GroupedPred("gridpast1", **SMALL_KW).install_grouped(
        groups=4, style=style, feature="wide", balance="aux", weight="soft"
    )
    m_bf.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        bf_loss = m_bf(x, y).mean() + 0.02 * m_bf.fair_aux
    assert torch.isfinite(bf_loss)
    bf_loss.backward()
    for name, p in m_bf.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad BF16 grad on {name}"


@pytest.mark.parametrize(
    ("style", "balance", "weight"),
    [
        ("top", "bal", "soft"),
        ("top", "aux", "sig"),
        ("parallel", "raw", "soft"),
        ("pair", "bal", "sig"),
        ("pair", "aux", "soft"),
    ],
)
def test_existing_styles_regression(style: str, balance: str, weight: str) -> None:
    torch.manual_seed(1101)
    m = GroupedPred("dense", **SMALL_KW).install_grouped(
        groups=4, style=style, feature="both", balance=balance, weight=weight
    )
    x, _ = _sample_xy(2, 8, SMALL_KW["vocab"], seed=111)
    upstream = torch.randn(2, 8, SMALL_KW["dim"], generator=torch.Generator().manual_seed(113))

    m.eval()
    m.fair_watch = True
    h = m.encode(x)
    h_ref = _naive_variant_encode(m, x)
    assert torch.allclose(h, h_ref, atol=1e-5)

    for entry in m.fair_trace:
        assert torch.all(entry["mask"].sum(dim=-1) == 2)
        if style == "parallel":
            assert torch.all(entry["mask"][..., 0])
        elif style == "pair":
            assert torch.all(entry["mask"][..., 0] ^ entry["mask"][..., 2])
            assert torch.all(entry["mask"][..., 1] ^ entry["mask"][..., 3])

    m.train()
    m.zero_grad(set_to_none=True)
    h_tr = m.encode(x)
    loss = (h_tr * upstream).sum()
    if balance == "aux":
        loss = loss + 0.05 * m.fair_aux
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
    assert torch.all(m.intra_counts.sum(dim=-1) == 2 * 2 * 8)

    with pytest.raises(ValueError):
        GroupedPred("dense", **SMALL_KW).install_grouped(groups=4, style="parallel", balance="bal")
    with pytest.raises(ValueError):
        GroupedPred("dense", **SMALL_KW).install_grouped(groups=4, style="unknown")
