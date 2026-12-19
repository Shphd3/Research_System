"""CPU unit tests for incremental Decoder & next_token support on FeatureMemory (plain, Fair, Grouped, sparse)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from expert import Predictor
from fair_layers import FairLayers
from feature_memory import FeatureMemory
from grouped_layers import GroupedLayers
import next_token
from operator_memory import OperatorMemory
from sparse_dispatch import enable_sparse
from stream import Decoder
from study import Study

SMALL_KW = dict(vocab=26, dim=32, layers=4, heads=4, span=20, rank=16)


def _randomize_params(m: Predictor, seed: int = 101) -> None:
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
            m.study_w.weight.copy_(torch.randn(m.study_w.weight.shape, generator=g) * 0.35)
            m.study_w.bias.copy_(torch.randn(m.study_w.bias.shape, generator=g) * 0.25)
        if getattr(m, "feature_write_a", None) is not None:
            m.feature_write_a.fill_(0.35)
            m.feature_write_b.fill_(-0.18)
        if hasattr(m, "feature_in"):
            m.feature_in.bias.copy_(torch.randn(m.feature_in.bias.shape, generator=g) * 0.15)
            m.feature_out.weight.copy_(torch.randn(m.feature_out.weight.shape, generator=g) * 0.12)
        if getattr(m, "feature_cond_proj", None) is not None:
            m.feature_cond_proj.bias.copy_(
                torch.randn(m.feature_cond_proj.bias.shape, generator=g) * 0.2
            )
        if getattr(m, "feature_lag_k", None) is not None:
            m.feature_lag_k.copy_(torch.linspace(0.5, -0.15, 9))
        if hasattr(m, "intra_bias"):
            b = torch.randn(m.intra_bias.shape, generator=g) * 0.12
            if getattr(m, "fair_style", None) == "pooled":
                b = b[:, :1, :].expand_as(b).contiguous()
            m.intra_bias.copy_(b)


def _sample_tokens(bsz: int, seq_len: int, vocab: int = 26, seed: int = 19) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 6, (bsz, seq_len), generator=g, dtype=torch.long)
    if seq_len >= 10:
        for b in range(bsz):
            x[b, 2] = (10 + b) % vocab
            x[b, 6] = (14 + b) % vocab
            x[b, 9] = x[b, 2]
    return x


@pytest.mark.parametrize(
    ("arm", "bias"),
    [
        ("feature_gatep_both_top32_48_16_gridpast1", -1.0),
        ("feature_post_both_top16_48_16_gridpast1", -0.7),
        ("feature_gated_lag_joint32_48_16_gridpast", 0.8),
        ("feature_select_hidden_joint16_48_16_gridpast1", -0.5),
        ("feature_sig_static_relu_48_16_dense", 0.0),
        ("feature_signp_lag_signed_48_16_gridpast1", 0.4),
        ("feature_count_hidden_top32_48_16_dense", 0.0),
    ],
)
def test_feature_memory_variants_streaming_matches_full_traces(
    monkeypatch: pytest.MonkeyPatch, arm: str, bias: float
) -> None:
    bsz, seq_len = 2, 13  # > 9 to exercise 9-lag sliding window eviction
    torch.manual_seed(201)
    m = FeatureMemory(arm, **SMALL_KW)
    _randomize_params(m, seed=202)
    m.eval()

    x = _sample_tokens(bsz, seq_len, vocab=m.vocab, seed=23)
    with torch.no_grad():
        _, full_rev, full_info = m.traces(x)
        res_base, res_gate, res_addr = full_rev

    # Forbid calling any full-prefix recomputation method during streaming.
    for attr in ("traces", "predict", "_run", "encode", "address", "memory"):
        monkeypatch.setattr(m, attr, lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no full prefix")))

    dec = Decoder(m, batch_size=bsz, bias=bias, edit=True)
    dec_zero = Decoder(m, batch_size=bsz, bias=0.0, edit=True)
    shift = torch.tensor([0.0] + [bias] * m.parts)

    init_ptrs = [buf.data_ptr() for buf in dec._caches]
    init_bytes = dec.cache_bytes()

    for t in range(seq_len):
        p, gate, addr, public = dec.step(x[:, t])
        _, _, _, public_z = dec_zero.step(x[:, t])
        L = t + 1

        exp_public = res_base[:, t].exp()
        assert torch.allclose(public, exp_public, atol=1e-5)
        # External bias=-1 only shifts final gate, never public/feature diagnostics.
        assert torch.allclose(public, public_z, atol=1e-6)

        assert dec.study_gate is not None and dec.study_gate.shape == (bsz, 4)
        assert dec.feature_gain is not None and dec.feature_gain.shape == (bsz, m.feature_width)
        assert dec.feature_values is not None and dec.feature_values.shape == (bsz, m.feature_width)
        assert dec.feature_state is not None and dec.feature_state.shape == (bsz, m.study_dim)

        assert torch.allclose(dec.study_gate, full_info["r"][:, t], atol=1e-5)
        assert torch.allclose(dec.feature_gain, full_info["gain"][:, t], atol=1e-5)
        assert torch.allclose(dec.feature_values, full_info["features"][:, t], atol=1e-5)
        assert torch.allclose(dec.feature_state, full_info["u"][:, t], atol=1e-5)
        assert torch.allclose(dec.feature_values, dec_zero.feature_values, atol=1e-6)
        assert torch.allclose(dec.feature_state, dec_zero.feature_state, atol=1e-6)

        if m.parts == 0:
            assert gate.shape == (bsz, 1) and torch.all(gate == 1.0)
            assert addr.shape == (bsz, 0, L)
            assert torch.allclose(p, exp_public, atol=1e-5)
        else:
            exp_gate = torch.softmax(res_gate[:, t].clamp_min(1e-35).log() + shift, dim=-1)
            exp_addr = res_addr[:, :, t, :L]
            w = (exp_addr * exp_gate[:, 1:].unsqueeze(-1)).sum(dim=1)
            exp_p = (exp_gate[:, :1] * exp_public).scatter_add(-1, x[:, :L], w)
            assert torch.allclose(gate, exp_gate, atol=1e-5)
            assert torch.allclose(addr, exp_addr, atol=1e-5)
            assert torch.allclose(p, exp_p, atol=1e-5)
        assert torch.allclose(p.sum(dim=-1), torch.ones(bsz), atol=1e-5)

    # Caches are fixed-size and mutated in-place (zero allocation drift).
    assert [buf.data_ptr() for buf in dec._caches] == init_ptrs
    assert dec.cache_bytes() == init_bytes


def test_feature_no_future_edit_toggle_reset_and_batch_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(301)
    m = FeatureMemory("feature_gatep_both_top32_48_16_gridpast1", **SMALL_KW)
    _randomize_params(m, seed=302)
    m.eval()

    x_a = _sample_tokens(2, 12, vocab=m.vocab, seed=31)
    x_b = _sample_tokens(2, 12, vocab=m.vocab, seed=41)
    cut = 7
    x_fut = x_a.clone()
    x_fut[:, cut:] = (x_fut[:, cut:] + 5) % m.vocab

    with torch.no_grad():
        _, full_on, _ = m.traces(x_a)
        _, full_off, _ = m.traces(x_a, disable=("study",))

    for attr in ("traces", "predict", "_run", "encode", "address", "memory"):
        monkeypatch.setattr(m, attr, lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no full prefix")))

    # 1. No-future causality + edit=False + mid-stream edit toggle.
    dec_on = Decoder(m, batch_size=2, bias=-1.0, edit=True)
    dec_fut = Decoder(m, batch_size=2, bias=-1.0, edit=True)
    dec_off = Decoder(m, batch_size=2, bias=-1.0, edit=False)
    dec_tog = Decoder(m, batch_size=2, bias=-1.0, edit=True)

    saw_edit_diff = False
    for t in range(x_a.shape[1]):
        p_on, g_on, a_on, pub_on = dec_on.step(x_a[:, t])
        p_fu, g_fu, a_fu, pub_fu = dec_fut.step(x_fut[:, t])
        p_off, g_off, a_off, pub_off = dec_off.step(x_a[:, t])
        dec_tog.edit_enabled = (t % 2 == 0)
        p_tog, g_tog, a_tog, pub_tog = dec_tog.step(x_a[:, t])

        if t < cut:
            assert torch.equal(p_on, p_fu)
            assert torch.equal(dec_on.feature_values, dec_fut.feature_values)
            assert torch.equal(dec_on.feature_state, dec_fut.feature_state)

        # no_edit disables study/feature edit while keeping memory readout (gate, addr) identical.
        assert torch.allclose(g_on, g_off, atol=1e-6)
        assert torch.allclose(a_on, a_off, atol=1e-6)
        assert torch.allclose(pub_on, full_on[0][:, t].exp(), atol=1e-5)
        assert torch.allclose(pub_off, full_off[0][:, t].exp(), atol=1e-5)
        assert dec_off.study_gate is None
        assert dec_off.feature_gain is None
        assert dec_off.feature_values is None
        assert dec_off.feature_state is None

        if t % 2 == 0:
            assert torch.allclose(p_tog, p_on, atol=1e-6)
            assert dec_tog.feature_values is not None
        else:
            assert torch.allclose(p_tog, p_off, atol=1e-6)
            assert dec_tog.feature_values is None

        if not torch.allclose(pub_on, pub_off, atol=1e-5):
            saw_edit_diff = True
    assert saw_edit_diff

    # 2. reset() zeroes all buffers & diagnostics and matches a fresh Decoder bit-for-bit.
    dec_on.reset()
    assert dec_on.pos == 0
    assert dec_on.study_gate is None and dec_on.study_strength is None
    assert dec_on.feature_gain is None and dec_on.feature_values is None and dec_on.feature_state is None
    assert dec_on.last_ffn_routes == {}

    fresh = Decoder(m, batch_size=2, bias=-1.0, edit=True)
    for t in range(x_b.shape[1]):
        r1 = dec_on.step(x_b[:, t])
        r2 = fresh.step(x_b[:, t])
        for u, v in zip(r1, r2):
            assert torch.equal(u, v)
        assert torch.equal(dec_on.feature_gain, fresh.feature_gain)
        assert torch.equal(dec_on.feature_values, fresh.feature_values)
        assert torch.equal(dec_on.feature_state, fresh.feature_state)

    # 3. Batch-row isolation.
    x_alt = x_b.clone()
    x_alt[1] = (x_b[1] + 7) % m.vocab
    d1 = Decoder(m, batch_size=2, bias=0.0, edit=True)
    d2 = Decoder(m, batch_size=2, bias=0.0, edit=True)
    for t in range(x_b.shape[1]):
        o1 = d1.step(x_b[:, t])
        o2 = d2.step(x_alt[:, t])
        for u, v in zip(o1, o2):
            assert torch.allclose(u[0], v[0], atol=1e-6)
        assert torch.allclose(d1.feature_values[0], d2.feature_values[0], atol=1e-6)


@pytest.mark.parametrize(
    ("wrapper_kind", "grouped_style", "use_sparse"),
    [
        ("fair", None, False),
        ("fair", None, True),
        ("grouped", "top", False),
        ("grouped", "top", True),
        ("grouped", "global", True),
        ("grouped", "pooled", True),
        ("grouped", "coarse", True),
    ],
)
def test_feature_memory_with_fair_and_grouped_moe_and_sparse(
    monkeypatch: pytest.MonkeyPatch,
    wrapper_kind: str,
    grouped_style: str | None,
    use_sparse: bool,
) -> None:
    head_arm = "feature_gatep_both_top32_48_16_gridpast1"
    torch.manual_seed(401)
    if wrapper_kind == "fair":
        cls = type("FairFeatureMemory", (FairLayers, FeatureMemory), {})
        m = cls(head_arm, **SMALL_KW)
        m.install_fair(style="top", feature="plain", balance="bal")
        m.head_arm = head_arm
        m.arm = f"aligned_fair_top_plain_bal_{head_arm}"
    else:
        assert grouped_style is not None
        cls = type("GroupedFeatureMemory", (GroupedLayers, FeatureMemory), {})
        m = cls(head_arm, **SMALL_KW)
        m.install_grouped(groups=4, style=grouped_style, feature="plain", balance="bal", weight="soft")
        m.head_arm = head_arm
        m.arm = f"aligned_grouped_4_{grouped_style}_plain_bal_soft_{head_arm}"

    _randomize_params(m, seed=402)
    m.eval()

    bsz, seq_len = 2, 11
    x = _sample_tokens(bsz, seq_len, vocab=m.vocab, seed=43)
    with torch.no_grad():
        _, dense_rev, _ = m.traces(x)

    if use_sparse:
        enable_sparse(m, True)

    m.fair_watch = True
    with torch.no_grad():
        _, full_rev, full_info = m.traces(x)
        full_trace = [dict(gate=e["gate"].clone(), mask=e["mask"].clone()) for e in m.fair_trace]
    m.fair_watch = False
    assert torch.allclose(full_rev[0], dense_rev[0], atol=1e-4)

    # Forbid dense FFN modules when sparse is enabled, and forbid full-prefix methods.
    hooks = []
    if use_sparse:
        def _forbid_dense(_mod, _inp, _out):
            raise AssertionError("dense FFN linear must not run when sparse is enabled")

        for moe_idx, layer_idx in enumerate(m.intra_layers):
            ffn = m.blocks[layer_idx].ffn
            extra = m.intra_extra_ffns[moe_idx]
            for mod in (ffn.w_gate, ffn.w_up, ffn.w_down, extra.w_gate, extra.w_up, extra.w_down):
                hooks.append(mod.register_forward_hook(_forbid_dense))

    for attr in ("traces", "predict", "_run", "encode", "address", "memory"):
        monkeypatch.setattr(m, attr, lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no full prefix")))

    try:
        dec = Decoder(m, batch_size=bsz, bias=-1.0, edit=True)
        shift = torch.tensor([0.0] + [-1.0] * m.parts)
        for t in range(seq_len):
            p, gate, addr, public = dec.step(x[:, t])
            L = t + 1
            exp_pub = full_rev[0][:, t].exp()
            exp_gate = torch.softmax(full_rev[1][:, t].clamp_min(1e-35).log() + shift, dim=-1)
            exp_addr = full_rev[2][:, :, t, :L]
            w = (exp_addr * exp_gate[:, 1:].unsqueeze(-1)).sum(dim=1)
            exp_p = (exp_gate[:, :1] * exp_pub).scatter_add(-1, x[:, :L], w)

            assert torch.allclose(public, exp_pub, atol=1e-5)
            assert torch.allclose(gate, exp_gate, atol=1e-5)
            assert torch.allclose(addr, exp_addr, atol=1e-5)
            assert torch.allclose(p, exp_p, atol=1e-5)
            assert torch.allclose(dec.study_gate, full_info["r"][:, t], atol=1e-5)
            assert torch.allclose(dec.feature_gain, full_info["gain"][:, t], atol=1e-5)
            assert torch.allclose(dec.feature_values, full_info["features"][:, t], atol=1e-5)
            assert torch.allclose(dec.feature_state, full_info["u"][:, t], atol=1e-5)

            assert list(dec.last_ffn_routes.keys()) == list(m.intra_layers)
            for moe_idx, layer_idx in enumerate(m.intra_layers):
                rec = dec.last_ffn_routes[layer_idx]
                assert torch.allclose(rec["gate"], full_trace[moe_idx]["gate"][:, t : t + 1], atol=1e-5)
                assert torch.equal(rec["mask"], full_trace[moe_idx]["mask"][:, t : t + 1])

        dec.reset()
        assert dec.last_ffn_routes == {} and dec.feature_values is None
    finally:
        for h in hooks:
            h.remove()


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
    ("kind", "arm_prefix"),
    [
        ("plain", ""),
        ("fair", "aligned_fair_top_plain_bal_"),
        ("grouped", "aligned_grouped_4_top_plain_bal_soft_"),
    ],
)
def test_next_token_read_forecast_modes_sparse_and_top_features(
    tmp_path: Path, kind: str, arm_prefix: str
) -> None:
    pytest.importorskip("tokenizers")
    head_arm = "feature_gatep_both_top32_48_16_gridpast1"
    full_arm = f"{arm_prefix}{head_arm}"

    torch.manual_seed(501)
    if kind == "plain":
        src = FeatureMemory(head_arm, **SMALL_KW)
    elif kind == "fair":
        cls = type("FairFeatureMemory", (FairLayers, FeatureMemory), {})
        src = cls(head_arm, **SMALL_KW).install_fair(style="top", feature="plain", balance="bal")
    else:
        cls = type("GroupedFeatureMemory", (GroupedLayers, FeatureMemory), {})
        src = cls(head_arm, **SMALL_KW).install_grouped(
            groups=4, style="top", feature="plain", balance="bal", weight="soft"
        )
    _randomize_params(src, seed=502)
    src.eval()

    bundle = tmp_path / f"bundle_{kind}"
    _save_bundle(bundle, src, full_arm)

    m, tok, _ = next_token.read(bundle, "cpu")
    assert isinstance(m, FeatureMemory)
    if kind == "fair":
        assert type(m).__bases__ == (FairLayers, FeatureMemory)
    elif kind == "grouped":
        assert type(m).__bases__ == (GroupedLayers, FeatureMemory)
    else:
        assert type(m) is FeatureMemory

    prefix = "w1 w2 w3 w1 w4 w2"
    for mode in ("raw", "fixed", "public", "no_edit"):
        rep_c = next_token.forecast(m, tok, prefix, steps=2, top=3, mode=mode, cached=True)
        rep_f = next_token.forecast(m, tok, prefix, steps=2, top=3, mode=mode, cached=False)
        assert rep_c["greedy_completion"] == rep_f["greedy_completion"]
        for s1, s2 in zip(rep_c["steps"], rep_f["steps"]):
            assert np.allclose(s1["gate"], s2["gate"], atol=1e-4)
            assert [d["id"] for d in s1["next"]] == [d["id"] for d in s2["next"]]
            assert np.allclose([d["p"] for d in s1["next"]], [d["p"] for d in s2["next"]], atol=1e-4)
            if mode == "no_edit":
                assert "study_gate" not in s1 and "top_features" not in s1
                assert "study_gate" not in s2 and "top_features" not in s2
                # Memory readout must remain active (gate length 1 + parts = 2).
                assert len(s1["gate"]) == 2
            else:
                assert "study_gate" in s1 and "top_features" in s1
                assert np.allclose(s1["study_gate"], s2["study_gate"], atol=1e-4)
                assert [f["id"] for f in s1["top_features"]] == [f["id"] for f in s2["top_features"]]
                assert np.allclose(
                    [f["weight"] for f in s1["top_features"]],
                    [f["weight"] for f in s2["top_features"]],
                    atol=1e-4,
                )

    if kind in ("fair", "grouped"):
        dense_rep = next_token.forecast(m, tok, prefix, steps=2, top=3, mode="raw", cached=True)
        enable_sparse(m, True)
        sp_c = next_token.forecast(m, tok, prefix, steps=2, top=3, mode="raw", cached=True)
        sp_f = next_token.forecast(m, tok, prefix, steps=2, top=3, mode="raw", cached=False)
        assert sp_c["greedy_completion"] == dense_rep["greedy_completion"]
        assert sp_f["greedy_completion"] == dense_rep["greedy_completion"]
        for s1, s2 in zip(sp_c["steps"], dense_rep["steps"]):
            assert np.allclose([d["p"] for d in s1["next"]], [d["p"] for d in s2["next"]], atol=1e-4)


def test_legacy_bundle_isolation_without_feature_memory_and_rejections(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    m_pred = Predictor("gridpast1", **SMALL_KW).eval()
    m_study = Study("study_post_4_16_gridpast1", **SMALL_KW).eval()
    m_op = OperatorMemory("operator_gated_both_unit_4_8_gridpast1", **SMALL_KW).eval()
    m_grp = type("GroupedPredictor", (GroupedLayers, Predictor), {})("gridpast1", **SMALL_KW).install_grouped(
        groups=4, style="top", feature="plain", balance="bal", weight="soft"
    ).eval()

    # Old subset exports without feature_memory.py stay fully functional.
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "feature_memory", None)
        for mod in (m_pred, m_study, m_op, m_grp):
            d = Decoder(mod, batch_size=1)
            p, _, _, _ = d.step(torch.tensor([1], dtype=torch.long))
            assert p.shape == (1, SMALL_KW["vocab"])
            assert d.feature_values is None and d.feature_gain is None and d.feature_state is None

    # Strict rejections: subclasses of FeatureMemory, train mode, non-plain grouped FeatureMemory.
    class _SubFeature(FeatureMemory):
        pass

    with pytest.raises(TypeError):
        Decoder(_SubFeature("feature_gatep_both_top32_48_16_gridpast1", **SMALL_KW).eval(), batch_size=1)

    with pytest.raises(RuntimeError):
        Decoder(FeatureMemory("feature_gatep_both_top32_48_16_gridpast1", **SMALL_KW), batch_size=1)

    m_wide = type("GroupedFeature", (GroupedLayers, FeatureMemory), {})(
        "feature_gatep_both_top32_48_16_gridpast1", **SMALL_KW
    ).install_grouped(groups=4, style="top", feature="wide", balance="raw", weight="soft").eval()
    with pytest.raises(ValueError):
        Decoder(m_wide, batch_size=1)

    # Legacy next_token.read without feature_memory.py.
    pytest.importorskip("tokenizers")
    plain_dir = tmp_path / "plain_legacy"
    _save_bundle(plain_dir, m_pred, "gridpast1")
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "feature_memory", None)
        loaded, _, _ = next_token.read(plain_dir, "cpu")
        assert type(loaded) is Predictor
