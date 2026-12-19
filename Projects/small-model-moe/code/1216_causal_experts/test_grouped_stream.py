"""CPU unit tests for grouped sparse dispatch, incremental Decoder streaming, and next_token loading."""
from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from expert import Predictor
from fair_layers import FairLayers
from grouped_layers import GroupedLayers
from hybrid import Hybrid
import next_token
from operator_memory import OperatorMemory
import sparse_dispatch
from sparse_dispatch import dispatch, enable_sparse, grouped_dispatch
from stream import Decoder
from study import Study

SMALL_KW = dict(vocab=26, dim=32, layers=4, heads=4, span=20, rank=16)


def _make_grouped(
    parent,
    head_arm: str,
    groups: int = 4,
    style: str = "top",
    feature: str = "plain",
    balance: str = "bal",
    weight: str = "soft",
    aligned: bool = True,
    seed: int = 101,
):
    torch.manual_seed(seed)
    cls = type(f"Grouped{parent.__name__}", (GroupedLayers, parent), {})
    m = cls(head_arm, **SMALL_KW)
    m.install_grouped(groups=groups, style=style, feature=feature, balance=balance, weight=weight)
    prefix = "aligned_" if aligned else ""
    m.head_arm = head_arm
    m.arm = f"{prefix}grouped_{groups}_{style}_{feature}_{balance}_{weight}_{head_arm}"
    return m


def _randomize_extra_params(m: Predictor, seed: int = 202) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        if m.parts > 0:
            m.mem_slope.copy_(torch.randn(m.parts, generator=g) * 0.35 + 0.2)
            m.route_head.bias.copy_(torch.randn(m.parts + 1, generator=g) * 0.4)
        if m.grid:
            m.offsets.copy_(torch.randn(m.offsets.shape, generator=g) * 0.3)
        if m.feedback:
            m.gain.copy_(torch.linspace(0.7, 1.3, m.parts))
            m.trust.copy_(torch.linspace(0.4, 0.8, m.parts))
        if m.sharp:
            m.reliability.copy_(torch.linspace(0.3, 0.6, m.parts))
        if hasattr(m, "study_u"):
            m.study_u.copy_(torch.randn(m.study_u.shape, generator=g) * 0.25)
            m.study_w.weight.copy_(torch.randn(m.study_w.weight.shape, generator=g) * 0.3)
            m.study_w.bias.copy_(torch.randn(m.study_w.bias.shape, generator=g) * 0.2)
        if hasattr(m, "salient_u"):
            m.salient_u.copy_(torch.randn(m.salient_u.shape, generator=g) * 0.25)
            m.salient_w.weight.copy_(torch.randn(m.salient_w.weight.shape, generator=g) * 0.3)
            m.salient_w.bias.copy_(torch.randn(m.salient_w.bias.shape, generator=g) * 0.2)
        if getattr(m, "query_write_a", None) is not None:
            m.query_write_a.fill_(0.3)
            m.query_write_b.fill_(-0.2)
        if getattr(m, "query_q", None) is not None:
            m.query_q.copy_(torch.randn(m.query_q.shape, generator=g) * 0.25)
            m.query_k.copy_(torch.linspace(-0.2, 0.5, 9))
        if getattr(m, "operator_both", None) is not None:
            m.operator_both.weight.copy_(torch.randn(m.operator_both.weight.shape, generator=g) * 0.25)
            m.operator_both.bias.copy_(torch.randn(m.operator_both.bias.shape, generator=g) * 0.2)
        if getattr(m, "operator_a", None) is not None and getattr(m, "operator_init", None) != "fixed":
            m.operator_a.add_(torch.randn(m.operator_a.shape, generator=g) * 0.15)
        if hasattr(m, "intra_bias"):
            b = torch.randn(m.intra_bias.shape, generator=g) * 0.12
            if getattr(m, "fair_style", None) == "pooled":
                b = b[:, :1, :].expand_as(b).contiguous()
            m.intra_bias.copy_(b)


def _sample_tokens(bsz: int, seq_len: int, vocab: int = 26, seed: int = 17) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 6, (bsz, seq_len), generator=g, dtype=torch.long)
    if seq_len >= 8:
        for b in range(bsz):
            x[b, 2] = (10 + b) % vocab
            x[b, 5] = (14 + b) % vocab
            x[b, 7] = x[b, 2]
    return x


@pytest.mark.parametrize(
    ("style", "balance", "weight"),
    [
        ("top", "bal", "soft"),
        ("global", "aux", "soft"),
        ("pooled", "bal", "sig"),
        ("coarse", "raw", "soft"),
        ("pair", "bal", "sig"),
        ("parallel", "raw", "soft"),
    ],
)
@pytest.mark.parametrize(("bsz", "seq_len"), [(1, 1), (2, 2), (2, 6)])
def test_grouped_dispatch_forward_and_backward_parity(
    style: str, balance: str, weight: str, bsz: int, seq_len: int
) -> None:
    m_d = _make_grouped(Predictor, "dense", groups=4, style=style, balance=balance, weight=weight, seed=301)
    m_s = _make_grouped(Predictor, "dense", groups=4, style=style, balance=balance, weight=weight, seed=301)
    _randomize_extra_params(m_d, seed=302)
    m_s.load_state_dict(m_d.state_dict())

    gen = torch.Generator().manual_seed(303)
    x_raw = torch.randn(bsz, seq_len, SMALL_KW["dim"], generator=gen)
    upstream = torch.randn(bsz, seq_len, SMALL_KW["dim"], generator=gen)
    moe_idx = 0
    layer_idx = m_d.intra_layers[moe_idx]

    # Dense reference with detached gate to check dL/dx, dL/dgate, and dL/dW.
    gate_raw, sel = m_d.route(x_raw, moe_idx)
    x_d = x_raw.clone().requires_grad_(True)
    gate_d = gate_raw.detach().clone().requires_grad_(True)
    ffn_d = m_d.blocks[layer_idx].ffn
    extra_d = m_d.intra_extra_ffns[moe_idx]
    u = ffn_d.hidden_dim // (2 * m_d.fair_groups)
    h01 = torch.nn.functional.silu(ffn_d.w_gate(x_d)) * ffn_d.w_up(x_d)
    o01 = ffn_d.w_down(
        (h01.reshape(bsz, seq_len, 2, 4, u) * gate_d[..., :2].transpose(-2, -1).unsqueeze(-1)).reshape(
            bsz, seq_len, ffn_d.hidden_dim
        )
    )
    h23 = torch.nn.functional.silu(extra_d.w_gate(x_d)) * extra_d.w_up(x_d)
    o23 = extra_d.w_down(
        (h23.reshape(bsz, seq_len, 2, 4, u) * gate_d[..., 2:].transpose(-2, -1).unsqueeze(-1)).reshape(
            bsz, seq_len, ffn_d.hidden_dim
        )
    )
    out_d = o01 + o23
    (out_d * upstream).sum().backward()

    # Sparse grouped_dispatch forward + backward.
    x_s = x_raw.clone().requires_grad_(True)
    gate_s = gate_raw.detach().clone().requires_grad_(True)
    out_s = grouped_dispatch(m_s, m_s.blocks[layer_idx].ffn, x_s, gate_s, moe_idx, mask=sel)
    assert out_s.shape == (bsz, seq_len, SMALL_KW["dim"]) and out_s.dtype == out_d.dtype
    assert torch.allclose(out_s, out_d, atol=1e-5)

    # mask=None matches explicit mask when gate is nonzero iff selected.
    with torch.no_grad():
        out_nomask = grouped_dispatch(m_s, m_s.blocks[layer_idx].ffn, x_raw, gate_raw, moe_idx, mask=None)
        assert torch.allclose(out_nomask, out_d, atol=1e-5)

    (out_s * upstream).sum().backward()
    assert torch.allclose(x_s.grad, x_d.grad, atol=1e-5)
    assert torch.allclose(gate_s.grad[sel], gate_d.grad[sel], atol=1e-5)
    assert torch.all(gate_s.grad[~sel] == 0.0)
    for (n1, p1), (n2, p2) in zip(
        m_s.blocks[layer_idx].ffn.named_parameters(), ffn_d.named_parameters()
    ):
        assert p1.grad is not None and torch.allclose(p1.grad, p2.grad, atol=1e-4), n1
    for (n1, p1), (n2, p2) in zip(
        m_s.intra_extra_ffns[moe_idx].named_parameters(), extra_d.named_parameters()
    ):
        assert p1.grad is not None and torch.allclose(p1.grad, p2.grad, atol=1e-4), n1


def test_grouped_dispatch_selected_rows_only_empty_zero_gate_override_and_bf16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    m = _make_grouped(Predictor, "dense", groups=4, style="global", balance="raw", weight="soft", seed=401)
    m_ref = _make_grouped(Predictor, "dense", groups=4, style="global", balance="raw", weight="soft", seed=401)
    layer_idx = m.intra_layers[0]
    ffn = m.blocks[layer_idx].ffn
    extra = m.intra_extra_ffns[0]

    # Full dense nn.Linear modules on FFN must NEVER be called by grouped_dispatch.
    def _forbid_dense(_mod, _inp, _out):
        raise AssertionError("dense FFN linear module must not be invoked during grouped_dispatch")

    hooks = [
        mod.register_forward_hook(_forbid_dense)
        for mod in (ffn.w_gate, ffn.w_up, ffn.w_down, extra.w_gate, extra.w_up, extra.w_down)
    ]

    orig_tok = sparse_dispatch._grouped_token_expert
    orig_unit = sparse_dispatch._grouped_unit_expert
    tok_ks: list[int] = []
    unit_rows: list[int] = []

    def _spy_tok(f, sel_idx, unit_dim, x_tok, w_tok):
        tok_ks.append(int(sel_idx.shape[0]))
        return orig_tok(f, sel_idx, unit_dim, x_tok, w_tok)

    def _spy_unit(f, expert_idx, unit_dim, x_sub):
        unit_rows.append(int(x_sub.shape[0]))
        return orig_unit(f, expert_idx, unit_dim, x_sub)

    monkeypatch.setattr(sparse_dispatch, "_grouped_token_expert", _spy_tok)
    monkeypatch.setattr(sparse_dispatch, "_grouped_unit_expert", _spy_unit)

    try:
        # 1. Small batch (n_tok=1): empty extra_ffn + zero-value-but-selected gate entry.
        x1 = torch.randn(1, 1, SMALL_KW["dim"], requires_grad=True)
        mask1 = torch.zeros((1, 1, 4, 4), dtype=torch.bool)
        mask1[0, 0, 0, 0] = True  # zero-value but selected!
        mask1[0, 0, 2, 1] = True
        gate1 = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
        gate1[0, 0, 2, 1] = 0.75
        gate1.requires_grad_(True)
        up1 = torch.randn(1, 1, SMALL_KW["dim"])

        out1 = grouped_dispatch(m, ffn, x1, gate1, 0, mask=mask1)
        assert tok_ks == [2, 0]  # 2 selected in ffn, 0 in extra_ffn
        assert unit_rows == []
        (out1 * up1).sum().backward()
        assert gate1.grad is not None and gate1.grad[0, 0, 0, 0].abs() > 0.0
        assert torch.all(gate1.grad[~mask1] == 0.0)
        for p in extra.parameters():
            assert p.grad is not None and p.grad.abs().max() == 0.0

        # 2. Large batch (n_tok=6): empty extra_ffn + zero-value-but-selected gate entry.
        m.zero_grad(set_to_none=True)
        tok_ks.clear()
        unit_rows.clear()
        x6 = torch.randn(2, 3, SMALL_KW["dim"], requires_grad=True)
        mask6 = torch.zeros((2, 3, 4, 4), dtype=torch.bool)
        mask6[:, :, 1, 0] = True
        mask6[0, 0, 3, 1] = True  # zero-value but selected!
        gate6 = torch.zeros((2, 3, 4, 4), dtype=torch.float32)
        gate6[:, :, 1, 0] = 0.5
        gate6.requires_grad_(True)
        up6 = torch.randn(2, 3, SMALL_KW["dim"])

        out6 = grouped_dispatch(m, ffn, x6, gate6, 0, mask=mask6)
        assert tok_ks == []
        # 6 rows for (g=1,e=0), 1 row for (g=3,e=1), plus 1 zero-row attach for empty extra_ffn.
        assert sum(unit_rows) == int(mask6.sum().item()) == 7
        assert unit_rows[-1] == 0
        (out6 * up6).sum().backward()
        assert gate6.grad is not None and gate6.grad[0, 0, 3, 1].abs() > 0.0
        assert torch.all(gate6.grad[~mask6] == 0.0)
        for p in extra.parameters():
            assert p.grad is not None and p.grad.abs().max() == 0.0

        # 3. Empty batch (B=0).
        out0 = grouped_dispatch(m, ffn, torch.empty((0, 3, SMALL_KW["dim"])), torch.empty((0, 3, 4, 4)), 0)
        assert out0.shape == (0, 3, SMALL_KW["dim"])
    finally:
        for h in hooks:
            h.remove()

    # 4. enable_sparse idempotency, reversibility, state_dict parity, override fallback, BF16.
    assert set(m.state_dict().keys()) == set(m_ref.state_dict().keys())
    assert enable_sparse(m, True) is m
    assert enable_sparse(m, True) is m
    assert set(m.state_dict().keys()) == set(m_ref.state_dict().keys())

    x_ids = _sample_tokens(2, 6, vocab=SMALL_KW["vocab"], seed=41)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        h_bf_d = m_ref.encode(x_ids)
        h_bf_s = m.encode(x_ids)
    assert h_bf_s.dtype == h_bf_d.dtype and torch.isfinite(h_bf_s).all()
    assert torch.allclose(h_bf_s.float(), h_bf_d.float(), atol=5e-2)
    m.zero_grad(set_to_none=True)
    h_bf_s.float().pow(2).mean().backward()
    for p in m.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()

    def _override(moe_idx, key, logits, gate):
        g = torch.zeros_like(gate)
        g[..., 0] = 0.6
        g[..., 3] = 0.4
        return g

    m.fair_override = _override
    with pytest.raises(RuntimeError):
        m.encode(x_ids)
    m.eval()
    m_ref.eval()
    m_ref.fair_override = _override
    tok_ks.clear()
    unit_rows.clear()
    with torch.no_grad():
        assert torch.equal(m.encode(x_ids), m_ref.encode(x_ids))
    assert tok_ks == [] and unit_rows == []
    m.fair_override = None
    m_ref.fair_override = None

    assert enable_sparse(m, False) is m
    assert enable_sparse(m, False) is m
    tok_ks.clear()
    unit_rows.clear()
    with torch.no_grad():
        assert torch.equal(m.encode(x_ids), m_ref.encode(x_ids))
    assert tok_ks == [] and unit_rows == []


@pytest.mark.parametrize(
    ("parent", "head_arm", "style", "balance", "weight", "bias"),
    [
        (Predictor, "gridpast1", "top", "bal", "soft", -0.8),
        (Predictor, "dense", "global", "aux", "sig", 0.0),
        (Study, "study_select_4_16_gridpast1", "pooled", "bal", "soft", -0.5),
        (OperatorMemory, "operator_gated_both_unit_4_8_gridpast1", "coarse", "bal", "sig", 0.6),
        (Predictor, "gridpast1", "pair", "raw", "soft", 0.0),
        (Predictor, "gridpast1", "parallel", "raw", "soft", -0.4),
    ],
)
def test_grouped_decoder_streaming_sparse_and_last_ffn_routes(
    monkeypatch: pytest.MonkeyPatch,
    parent,
    head_arm: str,
    style: str,
    balance: str,
    weight: str,
    bias: float,
) -> None:
    m = _make_grouped(parent, head_arm, groups=4, style=style, balance=balance, weight=weight, seed=501)
    _randomize_extra_params(m, seed=502)
    m.eval()

    bsz, seq_len = 2, 10
    x = _sample_tokens(bsz, seq_len, vocab=m.vocab, seed=53)
    with torch.no_grad():
        dense_parts = m.predict(x)

    # Enable sparse dispatch and verify sparse full-prefix matches dense before streaming.
    enable_sparse(m, True)
    m.fair_watch = True
    with torch.no_grad():
        full_parts = m.predict(x)
        full_trace = [dict(gate=e["gate"].clone(), mask=e["mask"].clone()) for e in m.fair_trace]
        full_info = m.traces(x)[2] if isinstance(m, (Study, OperatorMemory)) else None
    m.fair_watch = False
    assert torch.allclose(full_parts[0], dense_parts[0], atol=1e-4)

    # Spy on _grouped_moe_ffn (must be called with T=1; _fair_moe_ffn never called).
    seen_seq_lens: list[int] = []
    orig_grouped = m._grouped_moe_ffn

    def _spy_grouped(self, ffn, x_in, key, moe_idx):
        seen_seq_lens.append(int(x_in.shape[1]))
        return orig_grouped(ffn, x_in, key, moe_idx)

    m._grouped_moe_ffn = types.MethodType(_spy_grouped, m)
    monkeypatch.setattr(
        m,
        "_fair_moe_ffn",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("grouped Decoder must not call _fair_moe_ffn")),
    )
    for attr in ("encode", "predict", "address", "memory"):
        monkeypatch.setattr(m, attr, lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no full prefix")))

    dec = Decoder(m, batch_size=bsz, bias=bias, edit=True)
    assert dec.last_ffn_routes == {}
    shift = torch.tensor([0.0] + [bias] * m.parts)

    for t in range(seq_len):
        p, gate, addr, public = dec.step(x[:, t])
        L = t + 1

        exp_public = full_parts[0][:, t].exp()
        assert torch.allclose(public, exp_public, atol=1e-5)
        if m.parts == 0:
            assert torch.allclose(p, exp_public, atol=1e-5)
        else:
            exp_gate = torch.softmax(full_parts[1][:, t].clamp_min(1e-35).log() + shift, dim=-1)
            exp_addr = full_parts[2][:, :, t, :L]
            w = (exp_addr * exp_gate[:, 1:].unsqueeze(-1)).sum(dim=1)
            exp_p = (exp_gate[:, :1] * exp_public).scatter_add(-1, x[:, :L], w)
            assert torch.allclose(gate, exp_gate, atol=1e-5)
            assert torch.allclose(addr, exp_addr, atol=1e-5)
            assert torch.allclose(p, exp_p, atol=1e-5)
        if isinstance(m, OperatorMemory) and full_info is not None:
            assert torch.allclose(dec.operator_gate, full_info["r"][:, t], atol=1e-5)
        elif isinstance(m, Study) and full_info is not None:
            assert torch.allclose(dec.study_gate, full_info["r"][:, t], atol=1e-5)

        # Verify last_ffn_routes holds ONLY current step's detached gate & mask per layer.
        assert list(dec.last_ffn_routes.keys()) == list(m.intra_layers)
        for moe_idx, layer_idx in enumerate(m.intra_layers):
            rec = dec.last_ffn_routes[layer_idx]
            assert not rec["gate"].requires_grad and not rec["mask"].requires_grad
            assert rec["gate"].shape == (bsz, 1, 4, 4)
            assert rec["mask"].shape == (bsz, 1, 4, 4)
            assert torch.allclose(rec["gate"], full_trace[moe_idx]["gate"][:, t : t + 1], atol=1e-5)
            assert torch.equal(rec["mask"], full_trace[moe_idx]["mask"][:, t : t + 1])

    assert seen_seq_lens == [1] * (seq_len * len(m.intra_layers))

    # Reset clears last_ffn_routes and produces identical replay.
    dec.reset()
    assert dec.pos == 0 and dec.last_ffn_routes == {}
    fresh = Decoder(m, batch_size=bsz, bias=bias, edit=True)
    for t in range(3):
        r1 = dec.step(x[:, t])
        r2 = fresh.step(x[:, t])
        for u, v in zip(r1, r2):
            assert torch.equal(u, v)
        for layer_idx in m.intra_layers:
            assert torch.equal(dec.last_ffn_routes[layer_idx]["gate"], fresh.last_ffn_routes[layer_idx]["gate"])
            assert torch.equal(dec.last_ffn_routes[layer_idx]["mask"], fresh.last_ffn_routes[layer_idx]["mask"])


def test_standard_fair_last_ffn_routes_and_regression() -> None:
    class _FairPred(FairLayers, Predictor):
        pass

    torch.manual_seed(601)
    m = _FairPred("gridpast1", **SMALL_KW).install_fair("top", "plain", "bal").eval()
    _randomize_extra_params(m, seed=602)
    x = _sample_tokens(2, 6, vocab=m.vocab, seed=61)

    m.fair_watch = True
    with torch.no_grad():
        full_parts = m.predict(x)
        full_trace = [dict(gate=e["gate"].clone(), mask=e["mask"].clone()) for e in m.fair_trace]
    m.fair_watch = False

    enable_sparse(m, True)
    dec = Decoder(m, batch_size=2, bias=0.0, edit=True)
    assert dec.last_ffn_routes == {}
    for t in range(6):
        p, _, _, pub = dec.step(x[:, t])
        assert torch.allclose(pub, full_parts[0][:, t].exp(), atol=1e-5)
        assert list(dec.last_ffn_routes.keys()) == list(m.intra_layers)
        for moe_idx, layer_idx in enumerate(m.intra_layers):
            rec = dec.last_ffn_routes[layer_idx]
            assert rec["gate"].shape == (2, 1, 4) and rec["mask"].shape == (2, 1, 4)
            assert not rec["gate"].requires_grad and not rec["mask"].requires_grad
            assert torch.allclose(rec["gate"], full_trace[moe_idx]["gate"][:, t : t + 1], atol=1e-5)
            assert torch.equal(rec["mask"], full_trace[moe_idx]["mask"][:, t : t + 1])
    dec.reset()
    assert dec.last_ffn_routes == {}


def _save_bundle(folder: Path, model: Predictor, arm: str) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    folder.mkdir(parents=True, exist_ok=True)
    vocab_dict = {"<unk>": 0, **{f"w{i}": i for i in range(1, model.vocab)}}
    tok = Tokenizer(WordLevel(vocab=vocab_dict, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(folder / "tokenizer.json"))

    weights = {
        k: v.detach().cpu().numpy()
        for k, v in model.state_dict().items()
        if k != "lm_head.weight"
    }
    np.savez(folder / "weights.npz", **weights)

    hashes = {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
        for name in ("weights.npz", "tokenizer.json")
    }
    arch = dict(SMALL_KW, arm=arm)
    (folder / "forecast.json").write_text(json.dumps({"arch": arch, "hashes": hashes}))


@pytest.mark.parametrize(
    ("parent", "head_arm", "style", "balance", "weight", "aligned"),
    [
        (Predictor, "gridpast1", "global", "bal", "soft", True),
        (Study, "study_select_4_16_gridpast1", "coarse", "aux", "sig", False),
        (OperatorMemory, "operator_gated_both_unit_4_8_gridpast1", "pooled", "raw", "soft", True),
    ],
)
def test_next_token_read_forecast_sparse_and_modes(
    tmp_path: Path, parent, head_arm: str, style: str, balance: str, weight: str, aligned: bool
) -> None:
    pytest.importorskip("tokenizers")
    src = _make_grouped(
        parent, head_arm, groups=4, style=style, balance=balance, weight=weight, aligned=aligned, seed=701
    )
    _randomize_extra_params(src, seed=702)
    src.eval()

    bundle = tmp_path / f"{style}_{parent.__name__}"
    _save_bundle(bundle, src, src.arm)

    m, tok, _ = next_token.read(bundle, "cpu")
    assert m.arm == src.arm and m.head_arm == head_arm
    assert isinstance(m, GroupedLayers) and isinstance(m, parent)
    assert type(m).__bases__ == (GroupedLayers, parent)

    prefix = "w1 w2 w3 w1 w4"
    for mode in ("raw", "fixed", "public", "no_edit"):
        rep_cached = next_token.forecast(m, tok, prefix, steps=2, top=3, mode=mode, cached=True)
        rep_full = next_token.forecast(m, tok, prefix, steps=2, top=3, mode=mode, cached=False)
        assert rep_cached["greedy_completion"] == rep_full["greedy_completion"]
        for s1, s2 in zip(rep_cached["steps"], rep_full["steps"]):
            assert np.allclose(s1["gate"], s2["gate"], atol=1e-4)
            assert [d["id"] for d in s1["next"]] == [d["id"] for d in s2["next"]]
            assert np.allclose([d["p"] for d in s1["next"]], [d["p"] for d in s2["next"]], atol=1e-4)

    # Sparse toggle matches dense forecast across cached and full modes.
    dense_rep = next_token.forecast(m, tok, prefix, steps=2, top=3, mode="raw", cached=True)
    enable_sparse(m, True)
    sparse_cached = next_token.forecast(m, tok, prefix, steps=2, top=3, mode="raw", cached=True)
    sparse_full = next_token.forecast(m, tok, prefix, steps=2, top=3, mode="raw", cached=False)
    assert sparse_cached["greedy_completion"] == dense_rep["greedy_completion"]
    assert sparse_full["greedy_completion"] == dense_rep["greedy_completion"]
    for s1, s2 in zip(sparse_cached["steps"], dense_rep["steps"]):
        assert np.allclose([d["p"] for d in s1["next"]], [d["p"] for d in s2["next"]], atol=1e-4)


def test_lazy_import_isolation_and_strict_rejections(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 1. Minimal bundles without grouped_layers stay fully usable for Predictor, FairLayers, and sparse_dispatch.
    class _FairPred(FairLayers, Predictor):
        pass

    m_pred = Predictor("gridpast1", **SMALL_KW).eval()
    m_fair = _FairPred("gridpast1", **SMALL_KW).install_fair("top", "plain", "bal").eval()

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "grouped_layers", None)
        d_p = Decoder(m_pred, batch_size=1)
        assert d_p.step(torch.tensor([1], dtype=torch.long))[0].shape == (1, SMALL_KW["vocab"])
        assert d_p.last_ffn_routes == {}

        enable_sparse(m_fair, True)
        d_f = Decoder(m_fair, batch_size=1)
        assert d_f.step(torch.tensor([1], dtype=torch.long))[0].shape == (1, SMALL_KW["vocab"])
        assert set(d_f.last_ffn_routes.keys()) == set(m_fair.intra_layers)
        enable_sparse(m_fair, False)

    # 2. Strict rejections on Decoder.
    m_wide = _make_grouped(Predictor, "gridpast1", groups=4, style="top", feature="wide", balance="raw").eval()
    with pytest.raises(ValueError):
        Decoder(m_wide, batch_size=1)

    m_uninst = type("GroupedPredictor", (GroupedLayers, Predictor), {})("gridpast1", **SMALL_KW).eval()
    with pytest.raises(ValueError):
        Decoder(m_uninst, batch_size=1)

    m_train = _make_grouped(Predictor, "gridpast1", groups=4, style="top")
    with pytest.raises(RuntimeError):
        Decoder(m_train, batch_size=1)

    class _LeanGrouped(GroupedLayers):
        pass

    m_lean = type("BadLean", (_LeanGrouped, Predictor), {})("gridpast1", **SMALL_KW).install_grouped(
        groups=4, style="top", feature="plain", balance="raw"
    ).eval()
    with pytest.raises(TypeError):
        Decoder(m_lean, batch_size=1)

    m_hybrid = type("BadHybrid", (GroupedLayers, Hybrid), {})(
        "hybrid_2_8_p60_learn_gridpast1", **SMALL_KW
    ).install_grouped(groups=4, style="top", feature="plain", balance="raw").eval()
    with pytest.raises(TypeError):
        Decoder(m_hybrid, batch_size=1)

    # 3. Strict rejections on sparse_dispatch.
    m_grp = _make_grouped(Predictor, "dense", groups=4, style="top").eval()
    x_dummy = torch.randn(1, 2, SMALL_KW["dim"])
    with pytest.raises(TypeError):
        dispatch(m_grp, m_grp.blocks[1].ffn, x_dummy, torch.zeros(1, 2, 4), 0)
    with pytest.raises(TypeError):
        grouped_dispatch(m_fair, m_fair.blocks[1].ffn, x_dummy, torch.zeros(1, 2, 4, 4), 0)
    with pytest.raises(RuntimeError):
        grouped_dispatch(m_uninst, m_uninst.blocks[1].ffn, x_dummy, torch.zeros(1, 2, 4, 4), 0)

    # 4. Strict rejections on next_token.read() + non-grouped bundle isolation without grouped_layers.
    pytest.importorskip("tokenizers")
    plain_dir = tmp_path / "plain_bundle"
    _save_bundle(plain_dir, m_pred, "gridpast1")
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "grouped_layers", None)
        m_loaded, _, _ = next_token.read(plain_dir, "cpu")
        assert type(m_loaded) is Predictor

    for idx, bad_arm in enumerate(
        (
            "grouped_4_top_wide_bal_soft_gridpast1",
            "grouped_4_lean_plain_bal_soft_gridpast1",
            "grouped_4_top_plain_bal_soft_hybrid_2_8_p60_learn_gridpast1",
            "grouped_0_top_plain_bal_soft_gridpast1",
            "persistent_features_gridpast1",
        )
    ):
        bad_dir = tmp_path / f"bad_{idx}"
        _save_bundle(bad_dir, m_pred, bad_arm)
        with pytest.raises((ValueError, KeyError)):
            next_token.read(bad_dir, "cpu")
