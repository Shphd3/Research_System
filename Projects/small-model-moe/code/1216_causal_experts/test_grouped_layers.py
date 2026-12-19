"""CPU unit tests for GroupedLayers group-wise independent SwiGLU MoE mixin."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from expert import Predictor
from fair_layers import FairLayers, _rms_norm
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


def _naive_grouped_encode(model: GroupedLayers, x: torch.Tensor) -> torch.Tensor:
    """Independent per-group, per-expert SwiGLU loop (4*G separate slices) for parity checks."""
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
        logits = F.linear(key.float(), model.intra_routers[moe_idx].weight.float()).reshape(
            bsz, seq_len, groups, 4
        )
        sel_scores = logits + (
            model.intra_bias[moe_idx].float() if model.fair_balance == "bal" else 0.0
        )

        ffn01 = block.ffn
        ffn23 = model.intra_extra_ffns[moe_idx]
        half = ffn01.hidden_dim // 2
        unit = half // groups

        ffn_out = torch.zeros_like(x_in)
        for g in range(groups):
            sc_g = sel_scores[:, :, g, :]  # [B, T, 4]
            lg_g = logits[:, :, g, :]      # [B, T, 4]
            if model.fair_style == "top":
                idx = torch.topk(sc_g, k=2, dim=-1).indices
            elif model.fair_style == "parallel":
                best = sc_g[..., 1:].argmax(dim=-1, keepdim=True) + 1
                idx = torch.cat([torch.zeros_like(best), best], dim=-1)
            else:  # "pair"
                e0 = torch.where(sc_g[..., 0:1] >= sc_g[..., 2:3], 0, 2)
                e1 = torch.where(sc_g[..., 1:2] >= sc_g[..., 3:4], 1, 3)
                idx = torch.cat([e0, e1], dim=-1)

            raw2 = lg_g.gather(-1, idx)
            w2 = torch.softmax(raw2, dim=-1) if model.fair_weight == "soft" else torch.sigmoid(raw2)
            gate_g = torch.zeros_like(lg_g).scatter(-1, idx, w2)

            for e in range(4):
                src = ffn01 if e < 2 else ffn23
                slot = e if e < 2 else e - 2
                lo = slot * half + g * unit
                hi = lo + unit
                hid_ge = F.silu(F.linear(x_in, src.w_gate.weight[lo:hi])) * F.linear(
                    x_in, src.w_up.weight[lo:hi]
                )
                out_ge = F.linear(hid_ge, src.w_down.weight[:, lo:hi])
                ffn_out = ffn_out + gate_g[..., e : e + 1].to(out_ge.dtype) * out_ge

        h = h + ffn_out

    return model.norm(h)


@pytest.mark.parametrize(
    ("style", "feature", "balance"),
    [
        ("top", "plain", "raw"),
        ("top", "plain", "bal"),
        ("top", "both", "aux"),
        ("parallel", "sparse", "raw"),
    ],
)
def test_G1_exact_parity_with_fair_layers(style: str, feature: str, balance: str) -> None:
    torch.manual_seed(101)
    m_fair = FairPred("gridpast1", **SMALL_KW).install_fair(style, feature, balance)
    torch.manual_seed(101)
    m_grp = GroupedPred("gridpast1", **SMALL_KW).install_grouped(
        groups=1, style=style, feature=feature, balance=balance, weight="soft"
    )

    assert m_grp.fair_style == style
    for (n1, p1), (n2, p2) in zip(m_fair.named_parameters(), m_grp.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)

    for step in range(2):
        x, y = _sample_xy(2, 8, SMALL_KW["vocab"], seed=10 + step)
        m_fair.zero_grad(set_to_none=True)
        m_grp.zero_grad(set_to_none=True)
        loss_f = m_fair(x, y).mean()
        loss_g = m_grp(x, y).mean()
        assert torch.allclose(loss_g, loss_f, atol=1e-6)
        if balance == "aux":
            assert torch.allclose(m_grp.fair_aux, m_fair.fair_aux, atol=1e-6)
            loss_f = loss_f + 0.05 * m_fair.fair_aux
            loss_g = loss_g + 0.05 * m_grp.fair_aux
        loss_f.backward()
        loss_g.backward()
        for (n1, p1), (n2, p2) in zip(m_fair.named_parameters(), m_grp.named_parameters()):
            assert torch.allclose(p2.grad, p1.grad, atol=1e-5), f"Grad mismatch on {n1}"
        assert torch.equal(m_grp.intra_counts.squeeze(1), m_fair.intra_counts)
        if balance == "bal":
            assert torch.equal(m_grp.intra_bias.squeeze(1), m_fair.intra_bias)


@pytest.mark.parametrize(
    ("style", "feature", "balance", "weight"),
    [
        ("top", "plain", "raw", "soft"),
        ("top", "both", "aux", "sig"),
        ("parallel", "wide", "raw", "soft"),
        ("pair", "sparse", "bal", "soft"),
        ("pair", "plain", "raw", "sig"),
    ],
)
def test_G4_naive_16_expert_loop_forward_and_backward(
    style: str, feature: str, balance: str, weight: str
) -> None:
    torch.manual_seed(202)
    m1 = GroupedPred("dense", **SMALL_KW).install_grouped(
        groups=4, style=style, feature=feature, balance=balance, weight=weight
    )
    torch.manual_seed(202)
    m2 = GroupedPred("dense", **SMALL_KW).install_grouped(
        groups=4, style=style, feature=feature, balance=balance, weight=weight
    )

    if balance == "bal":
        with torch.no_grad():
            bias = torch.randn(len(m1.intra_layers), 4, 4) * 0.05
            m1.intra_bias.copy_(bias)
            m2.intra_bias.copy_(bias)

    x, _ = _sample_xy(2, 8, SMALL_KW["vocab"], seed=31)
    upstream = torch.randn(2, 8, SMALL_KW["dim"], generator=torch.Generator().manual_seed(37))

    m1.fair_watch = True
    h1 = m1.encode(x)
    h2 = _naive_grouped_encode(m2, x)
    assert torch.allclose(h1, h2, atol=1e-5)

    # Check routing invariants per style & weight.
    for entry in m1.fair_trace:
        gate, mask, logits = entry["gate"], entry["mask"], entry["logits"]
        assert gate.shape == (2, 8, 4, 4)
        assert mask.shape == (2, 8, 4, 4)
        assert logits.shape == (2, 8, 4, 4)
        assert torch.all(mask.sum(dim=-1) == 2)
        assert torch.all(gate[~mask] == 0.0)
        if style == "parallel":
            assert torch.all(mask[..., 0])
        elif style == "pair":
            assert torch.all(mask[..., 0] ^ mask[..., 2])
            assert torch.all(mask[..., 1] ^ mask[..., 3])
        if weight == "soft":
            assert torch.allclose(gate.sum(dim=-1), torch.ones(2, 8, 4), atol=1e-6)
        else:
            exp_sig = torch.sigmoid(logits).masked_fill(~mask, 0.0)
            assert torch.allclose(gate, exp_sig, atol=1e-6)
            assert not torch.allclose(gate.sum(dim=-1), torch.ones(2, 8, 4), atol=1e-3)

    (h1 * upstream).sum().backward()
    (h2 * upstream).sum().backward()
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4), f"Grad mismatch on {n1}"


@pytest.mark.parametrize("style", ["top", "pair"])
def test_independent_group_routing_counts_bal_and_aux(style: str) -> None:
    torch.manual_seed(303)
    m_bal = GroupedPred("dense", **SMALL_KW).install_grouped(
        groups=4, style=style, feature="plain", balance="bal", weight="soft"
    )
    torch.manual_seed(303)
    m_aux = GroupedPred("dense", **SMALL_KW).install_grouped(
        groups=4, style=style, feature="plain", balance="aux", weight="soft"
    )

    x, y = _sample_xy(2, 9, SMALL_KW["vocab"], seed=41)
    m_bal.fair_watch = True
    m_aux.fair_watch = True

    # Step 1: identical routing before bal bias updates; groups choose independently.
    h_bal = m_bal.encode(x)
    h_aux = m_aux.encode(x)
    assert torch.equal(h_bal, h_aux)

    # Confirm different groups make distinct expert choices on the same token.
    mask0 = m_bal.fair_trace[0]["mask"]  # [B, T, 4, 4]
    assert any(not torch.equal(mask0[:, :, g, :], mask0[:, :, 0, :]) for g in range(1, 4))

    # Counts: [L, G, 4], exactly 2*B*T per group.
    assert m_bal.intra_counts.shape == (2, 4, 4)
    assert torch.all(m_bal.intra_counts.sum(dim=-1) == 2 * 2 * 9)

    # Bias: [L, G, 4], updated independently per group and centered to mean 0 per group.
    assert m_bal.intra_bias.shape == (2, 4, 4)
    assert torch.allclose(m_bal.intra_bias.mean(dim=-1), torch.zeros(2, 4), atol=1e-6)
    assert m_bal.intra_bias.abs().max() > 0.0

    # Eval must not mutate counts or bias.
    c_snap = m_bal.intra_counts.clone()
    b_snap = m_bal.intra_bias.clone()
    m_bal.eval()
    with torch.no_grad():
        m_bal.encode(x)
    assert torch.equal(m_bal.intra_counts, c_snap)
    assert torch.equal(m_bal.intra_bias, b_snap)

    # Aux formula: mean over L layers and G groups of 4 * dot(f_{l,g}, p_{l,g}).
    terms = []
    for entry in m_aux.fair_trace:
        f_mat = entry["mask"].detach().float().sum(dim=(0, 1)) / (2.0 * 2 * 9)
        p_mat = torch.softmax(entry["logits"], dim=-1).mean(dim=(0, 1))
        terms.append((4.0 * (f_mat * p_mat).sum(dim=-1)).mean())
    assert torch.allclose(m_aux.fair_aux, torch.stack(terms).mean(), atol=1e-6)
    m_aux.zero_grad(set_to_none=True)
    m_aux.fair_aux.backward()
    for r in m_aux.intra_routers:
        assert r.weight.grad is not None and r.weight.grad.abs().max() > 0.0


def test_seed_parity_causality_trace_override_reload_and_bf16(tmp_path: Path) -> None:
    torch.manual_seed(404)
    ref = FairPred("gridpast1", **SMALL_KW).install_fair("top", "plain", "raw")
    ref_sd = ref.state_dict()

    for feature in ("plain", "wide", "sparse", "both"):
        torch.manual_seed(404)
        m = GroupedPred("gridpast1", **SMALL_KW).install_grouped(
            groups=4, style="pair", feature=feature, balance="bal", weight="sig"
        )
        m_sd = m.state_dict()
        for name, val in ref_sd.items():
            if name.startswith(("intra_routers.", "intra_counts", "intra_bias", "fair_live")):
                continue
            assert torch.equal(m_sd[name], val), f"Backbone/extra FFN parity failed on {name}"

    # Prefix causality, fair_watch retain_grad, fair_override, reload, and BF16.
    torch.manual_seed(505)
    m = GroupedPred("gridpast1", **SMALL_KW).install_grouped(
        groups=4, style="pair", feature="both", balance="aux", weight="sig"
    )
    x, y = _sample_xy(2, 12, SMALL_KW["vocab"], seed=61)
    cut = 7
    x_mut = x.clone()
    x_mut[:, cut:] = (x_mut[:, cut:] + 5) % SMALL_KW["vocab"]

    m.eval()
    with torch.no_grad():
        assert torch.allclose(m.encode(x)[:, :cut], m.encode(x_mut)[:, :cut], atol=1e-5)
        assert torch.allclose(m.encode(x)[:, :cut], m.encode(x[:, :cut]), atol=1e-5)

    # fair_watch retain_grad in train mode.
    m.train()
    m.fair_watch = True
    loss = m(x, y).mean() + 0.02 * m.fair_aux
    loss.backward()
    for entry in m.fair_trace:
        assert entry["out"].grad is not None and entry["out"].grad.abs().max() > 0.0
        assert entry["gate"].shape == (2, 12, 4, 4)

    # fair_override blocked in train, works in eval.
    seen_shapes: list[tuple[int, ...]] = []

    def _override(moe_idx, key, logits, gate):
        seen_shapes.append(tuple(gate.shape))
        out = torch.zeros_like(gate)
        out[..., 0] = 1.0
        return out

    m.fair_override = _override
    with pytest.raises(RuntimeError):
        m.encode(x)
    m.eval()
    with torch.no_grad():
        m.encode(x)
    assert seen_shapes == [(2, 12, 4, 4), (2, 12, 4, 4)]
    m.fair_override = lambda idx, k, l, g: torch.zeros(1)
    with pytest.raises(ValueError):
        m.encode(x)
    m.fair_override = None

    # Save and reload state_dict (including [L, G, 4] buffers).
    ckpt = tmp_path / "grouped.pt"
    torch.save(m.state_dict(), ckpt)
    m2 = GroupedPred("gridpast1", **SMALL_KW).install_grouped(
        groups=4, style="pair", feature="both", balance="aux", weight="sig"
    )
    m2.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    m2.eval()
    with torch.no_grad():
        assert torch.equal(m.encode(x), m2.encode(x))

    # CPU BF16 autocast forward + backward.
    m.train()
    m.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        bf_loss = m(x, y).mean() + 0.02 * m.fair_aux
    assert torch.isfinite(bf_loss)
    bf_loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad BF16 grad on {name}"


def test_d256_d128_group_configs_and_invalid_arguments() -> None:
    # D256 -> H=704 (half=352, divisible by 8, 16, 32); D128 -> H=384 (half=192, divisible by 8, 16, 32).
    for dim, exp_h in ((256, 704), (128, 384)):
        for groups in (8, 16, 32):
            m = GroupedPred("dense", vocab=32, dim=dim, layers=2, heads=4, span=8, rank=16).install_grouped(
                groups=groups, style="top", feature="plain", balance="bal", weight="soft"
            )
            assert m.blocks[1].ffn.hidden_dim == exp_h
            assert m.intra_routers[0].weight.shape == (4 * groups, dim)
            x = torch.randint(0, 32, (1, 4), dtype=torch.long)
            with torch.no_grad():
                assert m.encode(x).shape == (1, 4, dim)

    # Invalid arguments.
    with pytest.raises(ValueError):
        GroupedPred("dense", **SMALL_KW).install_grouped(groups=0)
    with pytest.raises(ValueError):
        GroupedPred("dense", **SMALL_KW).install_grouped(groups=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        GroupedPred("dense", **SMALL_KW).install_grouped(groups=3)  # H/2=64 not divisible by 3
    with pytest.raises(ValueError):
        GroupedPred("dense", **SMALL_KW).install_grouped(groups=4, style="chain")
    with pytest.raises(ValueError):
        GroupedPred("dense", **SMALL_KW).install_grouped(groups=4, style="parallel", balance="bal")
    with pytest.raises(ValueError):
        GroupedPred("dense", **SMALL_KW).install_grouped(groups=4, style="parallel", balance="aux")
    with pytest.raises(ValueError):
        GroupedPred("dense", **SMALL_KW).install_grouped(groups=4, feature="bad")
    with pytest.raises(ValueError):
        GroupedPred("dense", **SMALL_KW).install_grouped(groups=4, balance="bad")
    with pytest.raises(ValueError):
        GroupedPred("dense", **SMALL_KW).install_grouped(groups=4, weight="bad")

    m = GroupedPred("dense", **SMALL_KW).install_grouped(groups=4, style="top", balance="raw")
    with pytest.raises(RuntimeError):
        m.install_grouped(groups=4, style="top", balance="raw")
    with pytest.raises(IndexError):
        m.route(torch.zeros(1, 2, SMALL_KW["dim"]), 5)
