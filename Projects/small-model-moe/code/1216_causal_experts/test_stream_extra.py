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
from hybrid import Hybrid
import next_token
from stream import Decoder


def _init_readout_params(m: Predictor, seed: int = 101) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        if m.parts > 0:
            m.mem_slope.copy_(torch.randn(m.parts, generator=g) * 0.4 + 0.25)
            m.route_head.bias.copy_(torch.randn(m.parts + 1, generator=g) * 0.5)
        if m.grid:
            m.offsets.copy_(torch.randn(m.offsets.shape, generator=g) * 0.35)
        if m.feedback:
            m.gain.copy_(torch.linspace(0.7, 1.4, m.parts))
            m.trust.copy_(torch.linspace(0.4, 0.9, m.parts))
        if m.sharp:
            m.reliability.copy_(torch.linspace(0.3, 0.7, m.parts))


def _make_hybrid(arm: str, *, vocab: int = 24, dim: int = 32, layers: int = 2, heads: int = 4, span: int = 16, rank: int = 16, seed: int = 101) -> Hybrid:
    m = Hybrid(arm, vocab=vocab, dim=dim, layers=layers, heads=heads, span=span, rank=rank)
    _init_readout_params(m, seed=seed)
    if m.editors > 0:
        g = torch.Generator().manual_seed(seed + 17)
        with torch.no_grad():
            m.editor.selector.weight.copy_(torch.randn(m.editor.selector.weight.shape, generator=g) * 0.15)
            m.editor.left.copy_(torch.randn(m.editor.left.shape, generator=g) * 0.25)
            m.editor.right.copy_(torch.randn(m.editor.right.shape, generator=g) * 0.25)
            if m.editor.mode == "learn":
                m.editor.fraction.weight.copy_(torch.randn(m.editor.fraction.weight.shape, generator=g) * 0.3)
                m.editor.fraction.bias.fill_(0.2)
    m.eval()
    return m


def _repeated_tokens(bsz: int, seq_len: int, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 7, (bsz, seq_len), generator=g, dtype=torch.long)


class _DummyEnc:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids


class _DummyTok:
    def __init__(self, vocab: int) -> None:
        self._vocab = vocab

    def get_vocab_size(self) -> int:
        return self._vocab

    def no_truncation(self) -> None:
        return None

    def encode(self, text: str, add_special_tokens: bool = False) -> _DummyEnc:
        return _DummyEnc([int(tok) % self._vocab for tok in text.split()])

    def decode(self, ids: list[int]) -> str:
        return " ".join(str(i) for i in ids)


@pytest.mark.parametrize("batch_size", [2, 3])
@pytest.mark.parametrize("bias", [0.0, 1.5, -1.0])
def test_gridpast_four_heads_matches_full_predictor_and_bias(batch_size: int, bias: float) -> None:
    m = Predictor("gridpast", vocab=24, dim=32, layers=2, heads=4, span=16, rank=16)
    _init_readout_params(m, seed=202)
    m.eval()
    x = _repeated_tokens(batch_size, seq_len=13, seed=31 + batch_size)

    with torch.no_grad():
        full_base, full_gate, full_addr = m.predict(x)
        assert full_gate is not None and full_addr is not None

    dec = Decoder(m, batch_size=batch_size, bias=bias)
    shift = torch.tensor([0.0] + [bias] * 4)

    for t in range(x.shape[1]):
        p, gate, addr, public = dec.step(x[:, t])
        L = t + 1
        assert gate.shape == (batch_size, 5)
        assert addr.shape == (batch_size, 4, L)
        assert public.shape == (batch_size, 24)
        assert p.shape == (batch_size, 24)

        exp_public = full_base[:, t].exp()
        exp_gate = torch.softmax(full_gate[:, t].clamp_min(1e-35).log() + shift, dim=-1)
        exp_addr = full_addr[:, :, t, :L]
        weight = (exp_addr * exp_gate[:, 1:].unsqueeze(-1)).sum(dim=1)
        exp_p = (exp_gate[:, :1] * exp_public).scatter_add(-1, x[:, :L], weight)

        assert torch.allclose(public, exp_public, atol=1e-5)
        assert torch.allclose(gate, exp_gate, atol=1e-5)
        assert torch.allclose(addr, exp_addr, atol=1e-5)
        assert torch.allclose(p, exp_p, atol=1e-5)
        assert torch.allclose(p.sum(dim=-1), torch.ones(batch_size), atol=1e-5)


@pytest.mark.parametrize(
    ("arm", "bias"),
    [
        ("hybrid_0_0_p60_learn_gridpast1", 0.0),
        ("hybrid_0_0_w4_always_gridpast1", -1.0),
        ("hybrid_4_8_p60_learn_gridpast1", 0.0),
        ("hybrid_4_8_p67_prob_gridpast1", 1.25),
        ("hybrid_4_8_p0_always_gridpast1", -0.75),
        ("hybrid_4_8_w4_learn_gridpast1", 0.5),
    ],
)
def test_hybrid_windows_strengths_and_editors_match_full_paths(arm: str, bias: float) -> None:
    m = _make_hybrid(arm, span=16)
    x = _repeated_tokens(2, seq_len=14, seed=53)

    with torch.no_grad():
        _, result, ed = m.paths(x)
        res_base, res_gate, res_addr = result
        assert res_gate is not None and res_addr is not None

    dec = Decoder(m, batch_size=2, bias=bias, edit=True)
    shift = torch.tensor([0.0, bias])

    for t in range(x.shape[1]):
        p, gate, addr, public = dec.step(x[:, t])
        L = t + 1
        exp_public = res_base[:, t].exp()
        exp_gate = torch.softmax(res_gate[:, t].clamp_min(1e-35).log() + shift, dim=-1)
        exp_addr = res_addr[:, :, t, :L]
        weight = (exp_addr * exp_gate[:, 1:].unsqueeze(-1)).sum(dim=1)
        exp_p = (exp_gate[:, :1] * exp_public).scatter_add(-1, x[:, :L], weight)

        assert torch.allclose(public, exp_public, atol=1e-5)
        assert torch.allclose(gate, exp_gate, atol=1e-5)
        assert torch.allclose(addr, exp_addr, atol=1e-5)
        assert torch.allclose(p, exp_p, atol=1e-5)
        assert torch.allclose(p.sum(dim=-1), torch.ones(2), atol=1e-5)

        if m.editors > 0:
            assert ed is not None
            assert dec.edit_gate is not None and dec.edit_amount is not None
            assert torch.allclose(dec.edit_gate, ed[0][:, t], atol=1e-5)
            assert torch.allclose(dec.edit_amount, ed[1][:, t], atol=1e-5)
        else:
            assert dec.edit_gate is None and dec.edit_amount is None


def test_hybrid_disable_edit_and_true_incremental_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    m = _make_hybrid("hybrid_4_8_p60_learn_gridpast1", span=16)
    x = _repeated_tokens(2, seq_len=12, seed=67)

    with torch.no_grad():
        full_noedit = m.predict(x, disable=("edit",))
        full_edit = m.predict(x)

    # Forbid calling any full-prefix method during Decoder.step().
    def _forbid(*args, **kwargs):
        raise AssertionError("full-prefix method must not be called by Decoder.step()")

    monkeypatch.setattr(m, "encode", _forbid)
    monkeypatch.setattr(m, "predict", _forbid)
    monkeypatch.setattr(m, "paths", _forbid)
    monkeypatch.setattr(m, "address", _forbid)
    monkeypatch.setattr(m, "memory", _forbid)
    monkeypatch.setattr(m.editor, "route", _forbid)
    monkeypatch.setattr(m.editor, "revise", _forbid)

    dec_on = Decoder(m, batch_size=2, bias=0.0, edit=True)
    dec_off = Decoder(m, batch_size=2, bias=0.0, edit=False)

    saw_edit_diff = False
    for t in range(x.shape[1]):
        p_on, g_on, a_on, pub_on = dec_on.step(x[:, t])
        p_off, g_off, a_off, pub_off = dec_off.step(x[:, t])
        L = t + 1

        # Feedback caches unedited base_t -> total gate and address match identically with/without edit.
        assert torch.allclose(g_on, g_off, atol=1e-6)
        assert torch.allclose(a_on, a_off, atol=1e-6)

        assert dec_off.edit_gate is None and dec_off.edit_amount is None
        assert dec_on.edit_gate is not None and dec_on.edit_amount is not None

        pos = torch.full((2,), t, dtype=torch.long)
        assert torch.allclose(pub_off, full_noedit[0][:, t].exp(), atol=1e-5)
        assert torch.allclose(p_off, Predictor.distribution(full_noedit, x, pos=pos)[:, 0, :], atol=1e-5)
        assert torch.allclose(p_on, Predictor.distribution(full_edit, x, pos=pos)[:, 0, :], atol=1e-5)
        if not torch.allclose(pub_on, pub_off, atol=1e-5):
            saw_edit_diff = True
    assert saw_edit_diff


def test_cross_step_cache_non_contamination_reset_and_lazy_hybrid_import(monkeypatch: pytest.MonkeyPatch) -> None:
    m = _make_hybrid("hybrid_4_8_p67_learn_gridpast1", span=16)
    x_a = _repeated_tokens(2, seq_len=10, seed=71)
    x_b = _repeated_tokens(2, seq_len=10, seed=83)

    # 1. Run x_a, reset, then run x_b -> must match a fresh Decoder on x_b bit-for-bit.
    dec = Decoder(m, batch_size=2, bias=0.3, edit=True)
    for t in range(10):
        dec.step(x_a[:, t])
    assert dec.edit_gate is not None and dec.edit_amount is not None

    dec.reset()
    assert dec.pos == 0 and dec.edit_gate is None and dec.edit_amount is None

    fresh = Decoder(m, batch_size=2, bias=0.3, edit=True)
    for t in range(10):
        out_reused = dec.step(x_b[:, t])
        out_fresh = fresh.step(x_b[:, t])
        for u, v in zip(out_reused, out_fresh):
            assert torch.equal(u, v)
        assert dec.edit_gate is not None and fresh.edit_gate is not None
        assert torch.equal(dec.edit_gate, fresh.edit_gate)
        assert dec.edit_amount is not None and fresh.edit_amount is not None
        assert torch.equal(dec.edit_amount, fresh.edit_amount)

    # 2. Batch-row isolation: changing row 1 does not contaminate row 0.
    x_alt = x_b.clone()
    x_alt[1] = (x_b[1] + 5) % 24
    dec1 = Decoder(m, batch_size=2, bias=0.0, edit=True)
    dec2 = Decoder(m, batch_size=2, bias=0.0, edit=True)
    for t in range(10):
        r1 = dec1.step(x_b[:, t])
        r2 = dec2.step(x_alt[:, t])
        for u, v in zip(r1, r2):
            assert torch.allclose(u[0], v[0], atol=1e-6)
        assert dec1.edit_gate is not None and dec2.edit_gate is not None
        assert torch.allclose(dec1.edit_gate[0], dec2.edit_gate[0], atol=1e-6)

    # 3. Unsupported Hybrid configs raise ValueError.
    m_bad_sub = Hybrid("hybrid_2_4_p60_learn_dense", vocab=24, dim=32, layers=1, heads=4, span=8, rank=16)
    m_bad_sub.eval()
    with pytest.raises(ValueError):
        Decoder(m_bad_sub, batch_size=1)
    m_bad_win = Hybrid("hybrid_2_4_p50_learn_gridpast1", vocab=24, dim=32, layers=1, heads=4, span=8, rank=16)
    m_bad_win.eval()
    with pytest.raises(ValueError):
        Decoder(m_bad_win, batch_size=1)

    # 4. Predictor-only usage does not require hybrid module to be importable.
    m_pred = Predictor("gridpast", vocab=24, dim=32, layers=1, heads=4, span=8, rank=16)
    m_pred.eval()
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "hybrid", None)
        dec_pred = Decoder(m_pred, batch_size=1)
        p, g, a, pub = dec_pred.step(torch.tensor([3], dtype=torch.long))
    assert p.shape == (1, 24) and g.shape == (1, 5) and a.shape == (1, 4, 1) and pub.shape == (1, 24)


def test_next_token_forecast_and_hybrid_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tok = _DummyTok(vocab=24)
    prefix = "1 3 5 1 2 3 5"

    # 1. 4-head gridpast: cached == full across all modes, and public gate has length 5.
    m_gp = Predictor("gridpast", vocab=24, dim=32, layers=2, heads=4, span=16, rank=16)
    _init_readout_params(m_gp, seed=303)
    m_gp.eval()
    for mode in ("raw", "fixed", "public", "no_edit"):
        r_cached = next_token.forecast(m_gp, tok, prefix, steps=3, top=4, mode=mode, cached=True)
        r_full = next_token.forecast(m_gp, tok, prefix, steps=3, top=4, mode=mode, cached=False)
        assert r_cached["greedy_completion"] == r_full["greedy_completion"]
        assert len(r_cached["steps"]) == 3
        for s_c, s_f in zip(r_cached["steps"], r_full["steps"]):
            assert s_c["input_length"] == s_f["input_length"]
            assert len(s_c["gate"]) == 5
            assert np.allclose(s_c["gate"], s_f["gate"], atol=1e-5)
            if mode == "public":
                assert s_c["gate"] == [1.0, 0.0, 0.0, 0.0, 0.0]
            for d_c, d_f in zip(s_c["next"], s_f["next"]):
                assert d_c["id"] == d_f["id"]
                assert abs(d_c["p"] - d_f["p"]) < 2e-5
                assert abs(d_c["vocab"] - d_f["vocab"]) < 2e-5
                assert abs(d_c["address"] - d_f["address"]) < 2e-5

    # 2. Hybrid: cached == full across all modes including no_edit (disables edit, keeps readout).
    m_hyb = _make_hybrid("hybrid_4_8_p60_learn_gridpast1", span=16)
    rep_raw_c = next_token.forecast(m_hyb, tok, prefix, steps=3, top=4, mode="raw", cached=True)
    rep_raw_f = next_token.forecast(m_hyb, tok, prefix, steps=3, top=4, mode="raw", cached=False)
    rep_ne_c = next_token.forecast(m_hyb, tok, prefix, steps=3, top=4, mode="no_edit", cached=True)
    rep_ne_f = next_token.forecast(m_hyb, tok, prefix, steps=3, top=4, mode="no_edit", cached=False)
    rep_pub_c = next_token.forecast(m_hyb, tok, prefix, steps=2, top=4, mode="public", cached=True)
    rep_pub_f = next_token.forecast(m_hyb, tok, prefix, steps=2, top=4, mode="public", cached=False)

    for rc, rf in ((rep_raw_c, rep_raw_f), (rep_ne_c, rep_ne_f), (rep_pub_c, rep_pub_f)):
        assert rc["greedy_completion"] == rf["greedy_completion"]
        for sc, sf in zip(rc["steps"], rf["steps"]):
            assert np.allclose(sc["gate"], sf["gate"], atol=1e-5)
            for dc, df in zip(sc["next"], sf["next"]):
                assert dc["id"] == df["id"]
                assert abs(dc["p"] - df["p"]) < 2e-5

    # no_edit keeps readout active (gate[1] > 0) while changing vocab branch relative to raw.
    assert rep_ne_c["steps"][0]["gate"][1] > 0.0
    assert rep_pub_c["steps"][0]["gate"] == [1.0, 0.0]
    raw_next = rep_raw_c["steps"][0]["next"]
    ne_next = rep_ne_c["steps"][0]["next"]
    assert any(
        d1["id"] != d2["id"] or abs(d1["vocab"] - d2["vocab"]) > 1e-4
        for d1, d2 in zip(raw_next, ne_next)
    )

    # 3. next_token.read() loads a Hybrid bundle with checksum verification.
    bundle = tmp_path / "hyb_bundle"
    bundle.mkdir()
    arch = dict(arm="hybrid_4_8_p60_learn_gridpast1", vocab=24, dim=32, layers=2, heads=4, span=16, rank=16)
    weights = {k: v.detach().cpu().numpy() for k, v in m_hyb.state_dict().items() if k != "lm_head.weight"}
    np.savez(bundle / "weights.npz", **weights)
    (bundle / "tokenizer.json").write_text("{}")
    hashes = {
        name: hashlib.sha256((bundle / name).read_bytes()).hexdigest()
        for name in ("weights.npz", "tokenizer.json")
    }
    (bundle / "forecast.json").write_text(json.dumps(dict(arch=arch, hashes=hashes)))

    fake_tok_mod = types.ModuleType("tokenizers")

    class _FakeTokenizer:
        @staticmethod
        def from_file(_path: str) -> _DummyTok:
            return _DummyTok(vocab=24)

    fake_tok_mod.Tokenizer = _FakeTokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tokenizers", fake_tok_mod)

    loaded, loaded_tok, _ = next_token.read(bundle, "cpu")
    assert type(loaded) is Hybrid and not loaded.training
    assert loaded_tok.get_vocab_size() == 24
    rep_loaded = next_token.forecast(loaded, loaded_tok, prefix, steps=2, top=4, mode="raw", cached=True)
    assert rep_loaded["steps"][0]["next"][0]["id"] == rep_raw_c["steps"][0]["next"][0]["id"]
