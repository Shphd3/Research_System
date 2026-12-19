"""CPU unit tests for FairLayers cost-aligned MoE mixin and routing features."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from expert import Predictor
from fair_layers import FairLayers, _rms_norm
from internal import Internal
from study import Study

SMALL_KW = dict(vocab=29, dim=32, layers=4, heads=4, span=20, rank=16)


class FairPredictor(FairLayers, Predictor):
    pass


class FairStudy(FairLayers, Study):
    pass


def _sample_xy(
    batch: int, seq_len: int, vocab: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (batch, seq_len), generator=g, dtype=torch.long)
    return x, y


def _naive_fair_encode(model: FairLayers, x: torch.Tensor) -> torch.Tensor:
    """Independent naive 4-separate-expert forward (including chain) for forward/backward checks."""
    bsz, seq_len = x.shape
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

        # Build routing key independently.
        feat = model.fair_feature
        if feat == "plain":
            key = x_in
        elif feat == "wide":
            key = _rms_norm(prev_a)
        else:
            a_f = prev_a.float()
            k_top = min(32, a_f.shape[-1])
            top_idx = torch.topk(a_f.abs(), k=k_top, dim=-1).indices
            sparse = torch.zeros_like(a_f).scatter(-1, top_idx, a_f.gather(-1, top_idx))
            sparse_rms = _rms_norm(sparse)
            key = sparse_rms if feat == "sparse" else torch.cat([x_in.float(), sparse_rms], dim=-1)

        logits = F.linear(key.float(), model.intra_routers[moe_idx].weight.float())
        live = model.fair_live[moe_idx]
        if model.fair_style == "top":
            sel = logits + (
                model.intra_bias[moe_idx].float() if model.fair_balance == "bal" else 0.0
            )
            sel = sel.masked_fill(~live, float("-inf"))
            idx = torch.topk(sel, k=2, dim=-1).indices
        else:
            rest = logits[..., 1:].masked_fill(~live[1:], float("-inf"))
            idx = torch.cat([torch.zeros_like(rest.argmax(-1, keepdim=True)), rest.argmax(-1, keepdim=True) + 1], dim=-1)
        w2 = torch.softmax(logits.gather(-1, idx), dim=-1)
        gate = torch.zeros_like(logits).scatter(-1, idx, w2)

        # Explicitly slice 4 separate SwiGLU experts.
        ffn01 = block.ffn
        ffn23 = model.intra_extra_ffns[moe_idx]
        half = ffn01.hidden_dim // 2

        def _exp_out(ffn, slc, inp):
            hid = F.silu(F.linear(inp, ffn.w_gate.weight[slc])) * F.linear(inp, ffn.w_up.weight[slc])
            return F.linear(hid, ffn.w_down.weight[:, slc])

        p0 = _exp_out(ffn01, slice(0, half), x_in)
        inp_rest = (
            (x_in.float() + 0.25 * _rms_norm(p0)).to(dtype=x_in.dtype)
            if model.fair_style == "chain"
            else x_in
        )
        p1 = _exp_out(ffn01, slice(half, None), inp_rest)
        p2 = _exp_out(ffn23, slice(0, half), inp_rest)
        p3 = _exp_out(ffn23, slice(half, None), inp_rest)

        ffn_out = (
            gate[..., 0:1].to(p0.dtype) * p0
            + gate[..., 1:2].to(p1.dtype) * p1
            + gate[..., 2:3].to(p2.dtype) * p2
            + gate[..., 3:4].to(p3.dtype) * p3
        )
        h = h + ffn_out

    return model.norm(h)


@pytest.mark.parametrize("balance", ["raw", "bal"])
def test_plain_top_matches_internal_exactly(balance: str) -> None:
    torch.manual_seed(123)
    ref = Internal(f"intra_active_{balance}_gridpast1", **SMALL_KW)
    torch.manual_seed(123)
    fair = FairPredictor("gridpast1", **SMALL_KW).install_fair(
        style="top", feature="plain", balance=balance
    )

    ref_sd = ref.state_dict()
    fair_sd = fair.state_dict()
    for name, val in ref_sd.items():
        assert name in fair_sd
        assert torch.equal(fair_sd[name], val), f"Init mismatch on {name}"

    assert fair.fair_aux is None

    # Compare across 3 sequential training batches (verifying bal updates only subsequent batches).
    for step in range(3):
        x, y = _sample_xy(2, 9, SMALL_KW["vocab"], seed=10 + step)
        if balance == "bal":
            bias_before = fair.intra_bias.clone()
        loss_ref = ref(x, y).mean()
        loss_fair = fair(x, y).mean()
        assert torch.allclose(loss_fair, loss_ref, atol=1e-6)
        assert fair.fair_aux is None

        ref.zero_grad(set_to_none=True)
        fair.zero_grad(set_to_none=True)
        loss_ref.backward()
        loss_fair.backward()

        for (n1, p1), (n2, p2) in zip(ref.named_parameters(), fair.named_parameters()):
            assert n1 == n2
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5)

        assert torch.equal(fair.intra_counts, ref.intra_counts)
        if balance == "bal":
            assert torch.equal(fair.intra_bias, ref.intra_bias)
            assert not torch.equal(fair.intra_bias, bias_before)

    # Eval must not mutate intra_counts or intra_bias.
    counts_snap = fair.intra_counts.clone()
    bias_snap = fair.intra_bias.clone() if balance == "bal" else None
    fair.eval()
    x_ev, _ = _sample_xy(2, 9, SMALL_KW["vocab"], seed=99)
    with torch.no_grad():
        fair.predict(x_ev)
    assert torch.equal(fair.intra_counts, counts_snap)
    if bias_snap is not None:
        assert torch.equal(fair.intra_bias, bias_snap)


def test_aux_balance_math_contract_and_eval_reset() -> None:
    torch.manual_seed(77)
    m_raw = FairPredictor("dense", **SMALL_KW).install_fair("top", "plain", "raw")
    torch.manual_seed(77)
    m_aux = FairPredictor("dense", **SMALL_KW).install_fair("top", "plain", "aux")

    x, y = _sample_xy(2, 10, SMALL_KW["vocab"], seed=21)
    m_aux.fair_watch = True
    h_raw = m_raw.encode(x)
    h_aux = m_aux.encode(x)
    assert torch.equal(h_raw, h_aux)
    assert m_aux.fair_aux is not None
    assert m_aux.fair_aux.ndim == 0 and m_aux.fair_aux.dtype == torch.float32
    assert m_aux.fair_aux.requires_grad

    # Independent formula: mean_l [ 4 * dot(f_l, p_l) ] with f_l = count / (2BT), p_l = mean softmax.
    expected_terms = []
    for entry in m_aux.fair_trace:
        f_vec = entry["mask"].detach().float().sum(dim=(0, 1)) / (2.0 * x.shape[0] * x.shape[1])
        p_vec = torch.softmax(entry["logits"], dim=-1).mean(dim=(0, 1))
        expected_terms.append(4.0 * (f_vec * p_vec).sum())
    expected_aux = torch.stack(expected_terms).mean()
    assert torch.allclose(m_aux.fair_aux, expected_aux, atol=1e-6)

    # Aux loss differentiates router weights via p while f is detached.
    m_aux.zero_grad(set_to_none=True)
    m_aux.fair_aux.backward()
    for r in m_aux.intra_routers:
        assert r.weight.grad is not None and torch.isfinite(r.weight.grad).all()
        assert r.weight.grad.abs().max() > 0.0

    # Switching to eval clears trace and does not retain an autograd graph on fair_aux.
    m_aux.eval()
    m_aux.fair_watch = False
    m_aux.encode(x)
    assert m_aux.fair_trace == []
    assert m_aux.fair_aux is not None and not m_aux.fair_aux.requires_grad


def test_seed_parity_across_all_features_styles_and_key_definitions() -> None:
    torch.manual_seed(202)
    ref = FairPredictor("gridpast1", **SMALL_KW).install_fair("top", "plain", "raw")
    ref_sd = ref.state_dict()

    x, _ = _sample_xy(2, 8, SMALL_KW["vocab"], seed=33)
    for style in ("top", "parallel", "chain"):
        for feature in ("plain", "wide", "sparse", "both"):
            torch.manual_seed(202)
            m = FairPredictor("gridpast1", **SMALL_KW).install_fair(style, feature, "raw")
            m_sd = m.state_dict()
            for name, val in ref_sd.items():
                if name.startswith("intra_routers."):
                    continue
                assert torch.equal(m_sd[name], val), f"Parity failed on {name} for {style}/{feature}"

            # Check exact router input dimensions and traced key formulas.
            m.eval()
            m.fair_watch = True
            with torch.no_grad():
                m.encode(x)
            assert len(m.fair_trace) == 2
            prev_h = m.blocks[0].ffn.hidden_dim
            exp_dim = (
                SMALL_KW["dim"]
                if feature == "plain"
                else (SMALL_KW["dim"] + prev_h if feature == "both" else prev_h)
            )
            for moe_idx, entry in enumerate(m.fair_trace):
                assert m.intra_routers[moe_idx].weight.shape == (4, exp_dim)
                assert entry["key"].shape == (2, 8, exp_dim)
                assert torch.all(entry["mask"].sum(dim=-1) == 2)
                assert torch.allclose(entry["gate"].sum(dim=-1), torch.ones(2, 8), atol=1e-6)
                assert torch.all(entry["gate"][~entry["mask"]] == 0.0)
                if style in ("parallel", "chain"):
                    assert torch.all(entry["mask"][..., 0])
                if feature == "sparse":
                    nnz = (entry["key"] != 0.0).sum(dim=-1)
                    assert torch.all(nnz <= min(32, prev_h))
                elif feature == "both":
                    nnz = (entry["key"][..., SMALL_KW["dim"] :] != 0.0).sum(dim=-1)
                    assert torch.all(nnz <= min(32, prev_h))
                    assert torch.allclose(entry["key"][..., : SMALL_KW["dim"]], entry["x"].float(), atol=1e-6)

    # Also test H <= 32 branch of _build_route_key directly.
    m_sp = FairPredictor("dense", **SMALL_KW).install_fair("top", "sparse", "raw")
    tiny_a = torch.randn(2, 4, 16)
    key_tiny = m_sp._build_route_key(torch.randn(2, 4, SMALL_KW["dim"]), tiny_a)
    assert torch.allclose(key_tiny, _rms_norm(tiny_a), atol=1e-6)


@pytest.mark.parametrize(
    ("style", "feature"),
    [
        ("top", "plain"),
        ("parallel", "wide"),
        ("chain", "plain"),
        ("chain", "sparse"),
        ("chain", "both"),
    ],
)
def test_naive_four_expert_reference_forward_and_backward(style: str, feature: str) -> None:
    torch.manual_seed(303)
    m1 = FairPredictor("dense", **SMALL_KW).install_fair(style, feature, "raw")
    torch.manual_seed(303)
    m2 = FairPredictor("dense", **SMALL_KW).install_fair(style, feature, "raw")

    x, _ = _sample_xy(2, 8, SMALL_KW["vocab"], seed=45)
    weights = torch.linspace(-1.0, 1.0, 2 * 8 * SMALL_KW["dim"]).reshape(2, 8, SMALL_KW["dim"])

    h1 = m1.encode(x)
    h2 = _naive_fair_encode(m2, x)
    assert torch.allclose(h1, h2, atol=1e-5)

    (h1 * weights).sum().backward()
    (h2 * weights).sum().backward()

    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4), f"Grad mismatch on {n1}"


@pytest.mark.parametrize("style", ["parallel", "chain"])
def test_fair_live_unused_grad_dynamic_split_and_checkpoint_restore(style: str) -> None:
    torch.manual_seed(404)
    m = FairPredictor("gridpast1", **SMALL_KW).install_fair(style, "both", "raw")
    x, y = _sample_xy(2, 9, SMALL_KW["vocab"], seed=51)

    # 1. Disable experts 2 & 3 -> only 0+1 active, extra_ffns receive exact zero grad.
    with torch.no_grad():
        m.fair_live[:, 2:] = False
    m.fair_watch = True
    loss = m(x, y).mean()
    loss.backward()
    for entry in m.fair_trace:
        assert torch.all(entry["mask"][..., 0]) and torch.all(entry["mask"][..., 1])
        assert not entry["mask"][..., 2:].any()
    for ffn in m.intra_extra_ffns:
        for p in ffn.parameters():
            assert p.grad is not None and p.grad.abs().max() == 0.0

    # 2. Split expert 1 into 2 identical copies (1 & 2), enable 0+1+2 -> function-preserving output.
    m.eval()
    with torch.no_grad():
        h_before = m.encode(x)
        for moe_idx, layer_idx in enumerate(m.intra_layers):
            src_ffn = m.blocks[layer_idx].ffn
            dst_ffn = m.intra_extra_ffns[moe_idx]
            half = src_ffn.hidden_dim // 2
            dst_ffn.w_gate.weight[:half].copy_(src_ffn.w_gate.weight[half:])
            dst_ffn.w_up.weight[:half].copy_(src_ffn.w_up.weight[half:])
            dst_ffn.w_down.weight[:, :half].copy_(src_ffn.w_down.weight[:, half:])
            m.intra_routers[moe_idx].weight[2].copy_(m.intra_routers[moe_idx].weight[1])
        m.fair_live[:, 2] = True
        h_after_exact = m.encode(x)
        assert torch.allclose(h_after_exact, h_before, atol=1e-6)

        # Nudge router row 2 so expert 2 is actually selected -> output still preserved!
        for moe_idx in range(len(m.intra_layers)):
            m.intra_routers[moe_idx].weight[2].mul_(1.0 + 1e-5)
        h_after_routed = m.encode(x)
        assert any(entry["mask"][..., 2].any() for entry in m.fair_trace)
        assert torch.allclose(h_after_routed, h_before, atol=1e-4)

    # 3. Buffer & optimizer state_dict restoration.
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    m.zero_grad(set_to_none=True)
    m(x, y).mean().backward()
    opt.step()

    saved_model = {k: v.clone() for k, v in m.state_dict().items()}
    saved_opt = opt.state_dict()

    m2 = FairPredictor("gridpast1", **SMALL_KW).install_fair(style, "both", "raw")
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
    m2.load_state_dict(saved_model, strict=True)
    opt2.load_state_dict(saved_opt)
    assert torch.equal(m2.fair_live, m.fair_live)
    assert torch.equal(m2.intra_counts, m.intra_counts)

    m.eval()
    m2.eval()
    with torch.no_grad():
        assert torch.equal(m.encode(x), m2.encode(x))


def test_top_fair_live_unused_grad_and_watch_override_and_study_mixin() -> None:
    torch.manual_seed(505)
    m = FairPredictor("dense", **SMALL_KW).install_fair("top", "plain", "raw")
    with torch.no_grad():
        m.fair_live[:, 1] = False
        m.fair_live[:, 3] = False
    x, y = _sample_xy(2, 8, SMALL_KW["vocab"], seed=61)

    # Check fair_watch=True gives identical loss and retains out.grad on every MoE layer.
    m.fair_watch = False
    loss_plain = m(x, y).mean()
    m.fair_watch = True
    loss_watch = m(x, y).mean()
    assert torch.equal(loss_watch, loss_plain)
    m.zero_grad(set_to_none=True)
    loss_watch.backward()

    for moe_idx, layer_idx in enumerate(m.intra_layers):
        entry = m.fair_trace[moe_idx]
        assert entry["out"].grad is not None and entry["out"].grad.abs().max() > 0.0
        assert not entry["mask"][..., 1].any() and not entry["mask"][..., 3].any()
        half = m.blocks[layer_idx].ffn.hidden_dim // 2
        assert m.blocks[layer_idx].ffn.w_gate.weight.grad[half:].abs().max() == 0.0
        assert m.intra_extra_ffns[moe_idx].w_gate.weight.grad[half:].abs().max() == 0.0
        assert m.intra_routers[moe_idx].weight.grad[1].abs().max() == 0.0
        assert m.intra_routers[moe_idx].weight.grad[3].abs().max() == 0.0

    # fair_override must fail in train mode and work in eval mode.
    seen_calls: list[int] = []

    def _force_expert0(moe_idx: int, key: torch.Tensor, logits: torch.Tensor, gate: torch.Tensor):
        seen_calls.append(moe_idx)
        forced = torch.zeros_like(gate)
        forced[..., 0] = 1.0
        return forced

    m.fair_override = _force_expert0
    with pytest.raises(RuntimeError):
        m.encode(x)

    m.eval()
    with torch.no_grad():
        h_forced = m.encode(x)
    assert seen_calls == [0, 1]
    assert all(torch.all(e["gate"][..., 0] == 1.0) for e in m.fair_trace)
    assert h_forced.shape == (2, 8, SMALL_KW["dim"])

    # Invalid override return shape raises ValueError.
    m.fair_override = lambda idx, k, l, g: torch.zeros(1)
    with pytest.raises(ValueError):
        m.encode(x)
    m.fair_override = None

    # Mixin with Study works seamlessly (predict, traces, backward).
    ms = FairStudy("study_select_4_16_gridpast1", **SMALL_KW).install_fair("chain", "both", "raw")
    _, rev, info = ms.traces(x)
    assert rev[0].shape == (2, 8, SMALL_KW["vocab"]) and info["r"].shape == (2, 8, 4)
    ms(x, y).mean().backward()
    for name, param in ms.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad Study grad on {name}"


@pytest.mark.parametrize(
    ("style", "feature", "balance"),
    [
        ("top", "sparse", "aux"),
        ("parallel", "wide", "raw"),
        ("chain", "both", "raw"),
    ],
)
def test_causality_and_cpu_bf16_autocast(style: str, feature: str, balance: str) -> None:
    torch.manual_seed(606)
    m = FairPredictor("gridpast1", **SMALL_KW).install_fair(style, feature, balance)
    x, y = _sample_xy(2, 12, SMALL_KW["vocab"], seed=73)
    cut = 7
    x_mut = x.clone()
    x_mut[:, cut:] = (x_mut[:, cut:] + 5) % SMALL_KW["vocab"]

    m.eval()
    with torch.no_grad():
        h_full = m.encode(x)
        h_mut = m.encode(x_mut)
        h_trunc = m.encode(x[:, :cut])
    assert torch.allclose(h_full[:, :cut], h_mut[:, :cut], atol=1e-5)
    assert torch.allclose(h_full[:, :cut], h_trunc[:, :cut], atol=1e-5)

    # CPU BF16 autocast forward + backward.
    m.train()
    m.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss = m(x, y).mean()
        if m.fair_aux is not None:
            loss = loss + 0.01 * m.fair_aux
    assert torch.isfinite(loss)
    loss.backward()
    for name, param in m.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad BF16 grad on {name}"


def test_invalid_configurations_and_live_masks_rejected() -> None:
    with pytest.raises(ValueError):
        FairPredictor("dense", **SMALL_KW).install_fair(style="bad")
    with pytest.raises(ValueError):
        FairPredictor("dense", **SMALL_KW).install_fair(feature="bad")
    with pytest.raises(ValueError):
        FairPredictor("dense", **SMALL_KW).install_fair(balance="bad")
    with pytest.raises(ValueError):
        FairPredictor("dense", **SMALL_KW).install_fair(style="parallel", balance="bal")
    with pytest.raises(ValueError):
        FairPredictor("dense", **SMALL_KW).install_fair(style="chain", balance="aux")

    m_top = FairPredictor("dense", **SMALL_KW).install_fair("top", "plain", "raw")
    with pytest.raises(RuntimeError):
        m_top.install_fair("top", "plain", "raw")
    x, _ = _sample_xy(1, 4, SMALL_KW["vocab"], seed=1)
    with torch.no_grad():
        m_top.fair_live[0] = torch.tensor([True, False, False, False])
    with pytest.raises(ValueError):
        m_top.encode(x)

    m_ch = FairPredictor("dense", **SMALL_KW).install_fair("chain", "plain", "raw")
    with torch.no_grad():
        m_ch.fair_live[0] = torch.tensor([False, True, True, True])
    with pytest.raises(ValueError):
        m_ch.encode(x)
    with torch.no_grad():
        m_ch.fair_live[0] = torch.tensor([True, False, False, False])
    with pytest.raises(ValueError):
        m_ch.encode(x)
