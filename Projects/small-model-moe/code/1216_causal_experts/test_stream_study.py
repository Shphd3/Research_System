"""CPU unit tests for incremental KV-cached decoding of Study models and next_token CLI."""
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
import next_token
from stream import Decoder
from study import Study

SMALL_KW = dict(vocab=24, dim=32, layers=2, heads=4, span=16, rank=16)


def _init_study(arm: str, seed: int = 101, **kw) -> Study:
    cfg = dict(SMALL_KW, **kw)
    torch.manual_seed(seed)
    m = Study(arm, **cfg)
    g = torch.Generator().manual_seed(seed + 17)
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
        m.study_u.copy_(torch.randn(m.study_u.shape, generator=g) * 0.25)
        m.study_w.weight.copy_(torch.randn(m.study_w.weight.shape, generator=g) * 0.3)
        m.study_w.bias.copy_(torch.randn(m.study_w.bias.shape, generator=g) * 0.4)
        if m.study_kind == "select":
            m.write_threshold.copy_(torch.linspace(0.2, 2.2, m.study_experts))
            m.write_slope.copy_(torch.linspace(1.2, 2.6, m.study_experts))
        if m.study_kind == "static":
            m.study_static.weight.copy_(torch.randn(m.study_static.weight.shape, generator=g) * 0.25)
    m.eval()
    return m


def _mixed_tokens(bsz: int, seq_len: int, vocab: int = 24, seed: int = 7) -> torch.Tensor:
    """Build sequences containing both repeated tokens and fresh unseen tokens."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 6, (bsz, seq_len), generator=g, dtype=torch.long)
    # Inject strictly unseen tokens (>= 10) at selected positions to test first-seen vs repeat.
    if seq_len >= 8:
        for b in range(bsz):
            x[b, 2] = (10 + b) % vocab
            x[b, 5] = (13 + b) % vocab
            x[b, 7] = x[b, 2]  # repeat of previously unseen token
    return x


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


@pytest.mark.parametrize(
    ("arm", "bias"),
    [
        ("study_static_4_16_dense", 0.0),
        ("study_count_1_8_dense", 0.0),
        ("study_center_2_8_dense", 0.0),
        ("study_post_4_16_dense", 0.0),
        ("study_surprise_4_16_dense", 0.0),
        ("study_signal_2_8_dense", 0.0),
        ("study_select_4_16_dense", 0.0),
        ("study_static_4_16_gridpast1", -1.25),
        ("study_count_4_16_gridpast1", 0.75),
        ("study_center_4_16_gridpast1", -0.5),
        ("study_post_1_8_gridpast1", -1.25),
        ("study_surprise_4_16_gridpast1", 1.0),
        ("study_signal_4_16_gridpast", -1.0),
        ("study_select_4_16_gridpast", -1.25),
        ("study_post_4_16_gridpast", 0.9),
    ],
)
def test_all_study_kinds_and_subs_match_full_predict_and_bias_isolation(
    arm: str, bias: float
) -> None:
    bsz, seq_len = 2, 13
    m = _init_study(arm, seed=201)
    x = _mixed_tokens(bsz, seq_len, vocab=m.vocab, seed=41)

    with torch.no_grad():
        _, full_rev, full_info = m.traces(x)
        res_base, res_gate, res_addr = full_rev

    dec = Decoder(m, batch_size=bsz, bias=bias, edit=True)
    dec_zero = Decoder(m, batch_size=bsz, bias=0.0, edit=True)
    shift = torch.tensor([0.0] + [bias] * m.parts)

    for t in range(seq_len):
        p, gate, addr, public = dec.step(x[:, t])
        _, _, _, public_z = dec_zero.step(x[:, t])
        L = t + 1

        exp_public = res_base[:, t].exp()
        assert public.shape == (bsz, m.vocab)
        assert torch.allclose(public, exp_public, atol=1e-5)
        # External decoder bias must never pollute Study statistics or revised public probs.
        assert torch.allclose(public, public_z, atol=1e-6)

        if m.parts == 0:
            assert gate.shape == (bsz, 1) and torch.all(gate == 1.0)
            assert addr.shape == (bsz, 0, L)
            assert torch.allclose(p, exp_public, atol=1e-5)
        else:
            assert res_gate is not None and res_addr is not None
            exp_gate = torch.softmax(res_gate[:, t].clamp_min(1e-35).log() + shift, dim=-1)
            exp_addr = res_addr[:, :, t, :L]
            w = (exp_addr * exp_gate[:, 1:].unsqueeze(-1)).sum(dim=1)
            exp_p = (exp_gate[:, :1] * exp_public).scatter_add(-1, x[:, :L], w)
            assert gate.shape == (bsz, 1 + m.parts)
            assert addr.shape == (bsz, m.parts, L)
            assert torch.allclose(gate, exp_gate, atol=1e-5)
            assert torch.allclose(addr, exp_addr, atol=1e-5)
            assert torch.allclose(p, exp_p, atol=1e-5)

        assert torch.allclose(p.sum(dim=-1), torch.ones(bsz), atol=1e-5)
        assert dec.study_gate is not None
        assert torch.allclose(dec.study_gate, full_info["r"][:, t], atol=1e-5)

        if m.study_kind in ("surprise", "signal", "select") and t > 0:
            assert dec.study_strength is not None
            assert torch.allclose(dec.study_strength, full_info["strength"][:, t - 1], atol=1e-5)
            assert dec_zero.study_strength is not None
            assert torch.allclose(dec.study_strength, dec_zero.study_strength, atol=1e-6)
        else:
            assert dec.study_strength is None


@pytest.mark.parametrize("kind", ["static", "count", "center", "post", "surprise", "signal", "select"])
@pytest.mark.parametrize("sub", ["dense", "gridpast1"])
def test_T1_first_step_matches_full(kind: str, sub: str) -> None:
    m = _init_study(f"study_{kind}_2_8_{sub}", seed=303)
    x = torch.tensor([[5], [14]], dtype=torch.long)

    with torch.no_grad():
        _, full_rev, full_info = m.traces(x)
        exp_p = Predictor.distribution(full_rev, x)[:, 0, :]

    dec = Decoder(m, batch_size=2, bias=0.0, edit=True)
    p, gate, addr, public = dec.step(x[:, 0])

    assert torch.allclose(public, full_rev[0][:, 0].exp(), atol=1e-5)
    assert torch.allclose(p, exp_p, atol=1e-5)
    assert dec.study_gate is not None and torch.allclose(dec.study_gate, full_info["r"][:, 0], atol=1e-5)
    assert dec.study_strength is None
    if m.parts == 0:
        assert gate.shape == (2, 1) and addr.shape == (2, 0, 1)
    else:
        assert gate.shape == (2, 2) and addr.shape == (2, 1, 1)


def test_edit_toggle_disable_study_and_no_full_sequence_recompute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    m = _init_study("study_select_4_16_gridpast", seed=404)
    x = _mixed_tokens(2, 12, vocab=m.vocab, seed=67)

    with torch.no_grad():
        full_edit = m.predict(x)
        full_noedit = m.predict(x, disable=("study",))

    def _forbid(*args, **kwargs):
        raise AssertionError("full-sequence method must not be called by Decoder.step()")

    for attr in ("encode", "predict", "traces", "_run", "address", "memory", "_public_posterior"):
        monkeypatch.setattr(m, attr, _forbid)

    dec_on = Decoder(m, batch_size=2, bias=0.0, edit=True)
    dec_off = Decoder(m, batch_size=2, bias=0.0, edit=False)
    dec_toggle = Decoder(m, batch_size=2, bias=0.0, edit=True)

    saw_diff = False
    for t in range(x.shape[1]):
        p_on, g_on, a_on, pub_on = dec_on.step(x[:, t])
        p_off, g_off, a_off, pub_off = dec_off.step(x[:, t])
        dec_toggle.edit_enabled = (t % 2 == 0)
        p_tog, g_tog, a_tog, pub_tog = dec_toggle.step(x[:, t])

        # Unedited base feeds memory -> gate and address are identical regardless of edit_enabled.
        assert torch.allclose(g_on, g_off, atol=1e-6)
        assert torch.allclose(a_on, a_off, atol=1e-6)
        assert torch.allclose(g_on, g_tog, atol=1e-6)
        assert torch.allclose(a_on, a_tog, atol=1e-6)

        pos = torch.full((2,), t, dtype=torch.long)
        exp_p_on = Predictor.distribution(full_edit, x, pos=pos)[:, 0, :]
        exp_p_off = Predictor.distribution(full_noedit, x, pos=pos)[:, 0, :]

        assert torch.allclose(pub_on, full_edit[0][:, t].exp(), atol=1e-5)
        assert torch.allclose(pub_off, full_noedit[0][:, t].exp(), atol=1e-5)
        assert torch.allclose(p_on, exp_p_on, atol=1e-5)
        assert torch.allclose(p_off, exp_p_off, atol=1e-5)
        assert dec_off.study_gate is None and dec_off.study_strength is None
        assert dec_on.study_gate is not None

        if t % 2 == 0:
            assert torch.allclose(p_tog, p_on, atol=1e-6)
            assert torch.allclose(pub_tog, pub_on, atol=1e-6)
            assert dec_toggle.study_gate is not None
        else:
            assert torch.allclose(p_tog, p_off, atol=1e-6)
            assert torch.allclose(pub_tog, pub_off, atol=1e-6)
            assert dec_toggle.study_gate is None and dec_toggle.study_strength is None

        if not torch.allclose(pub_on, pub_off, atol=1e-5):
            saw_diff = True
    assert saw_diff


def test_reset_batch_isolation_lightweight_cache_and_lazy_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    m = _init_study("study_select_4_16_gridpast", seed=505)
    x_a = _mixed_tokens(2, 10, vocab=m.vocab, seed=71)
    x_b = _mixed_tokens(2, 10, vocab=m.vocab, seed=83)

    # 1. Reset clears all Study caches and diagnostics cleanly.
    dec = Decoder(m, batch_size=2, bias=-0.4, edit=True)
    for t in range(10):
        dec.step(x_a[:, t])
    assert dec.study_gate is not None and dec.study_strength is not None

    dec.reset()
    assert dec.pos == 0 and dec.study_gate is None and dec.study_strength is None

    fresh = Decoder(m, batch_size=2, bias=-0.4, edit=True)
    for t in range(10):
        out_r = dec.step(x_b[:, t])
        out_f = fresh.step(x_b[:, t])
        for u, v in zip(out_r, out_f):
            assert torch.equal(u, v)
        assert torch.equal(dec.study_gate, fresh.study_gate)
        if t > 0:
            assert torch.equal(dec.study_strength, fresh.study_strength)

    # 2. Batch-row isolation: changing row 1 never affects row 0.
    x_alt = x_b.clone()
    x_alt[1] = (x_b[1] + 9) % m.vocab
    d1 = Decoder(m, batch_size=2, bias=0.0, edit=True)
    d2 = Decoder(m, batch_size=2, bias=0.0, edit=True)
    for t in range(10):
        r1 = d1.step(x_b[:, t])
        r2 = d2.step(x_alt[:, t])
        for u, v in zip(r1, r2):
            assert torch.allclose(u[0], v[0], atol=1e-6)
        assert torch.allclose(d1.study_gate[0], d2.study_gate[0], atol=1e-6)
        if t > 0:
            assert torch.allclose(d1.study_strength[0], d2.study_strength[0], atol=1e-6)

    # 3. Lightweight cache bound: extra Study state per batch is O(V + K + E + span), not O(V * span).
    for sub in ("dense", "gridpast"):
        m_base = Predictor(sub, **SMALL_KW).eval()
        m_st = _init_study(f"study_select_4_16_{sub}", seed=506)
        dec_base = Decoder(m_base, batch_size=2)
        dec_st = Decoder(m_st, batch_size=2)
        extra_bytes = dec_st.cache_bytes() - dec_base.cache_bytes()
        assert dec_st.cache_bytes() == sum(b.numel() * b.element_size() for b in dec_st._caches)
        # Upper bound: K + V (only for dense) + (parts + 1) + parts * span fp32 elements per batch.
        max_elems_per_batch = (
            m_st.study_dim
            + (m_st.vocab if m_st.parts == 0 else 0)
            + (m_st.parts + 1 + m_st.parts * m_st.span if m_st.parts > 0 else 0)
        )
        assert 0 < extra_bytes <= 2 * max_elems_per_batch * 4

    # 4. Lazy import: Predictor-only usage works even if study and hybrid modules are unavailable.
    m_pred = Predictor("gridpast1", **SMALL_KW).eval()
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "study", None)
        mp.setitem(sys.modules, "hybrid", None)
        dec_pred = Decoder(m_pred, batch_size=1)
        p, g, a, pub = dec_pred.step(torch.tensor([3], dtype=torch.long))
    assert p.shape == (1, SMALL_KW["vocab"]) and g.shape == (1, 2) and a.shape == (1, 1, 1)

    # 5. Exact class check rejects Study subclass and train mode.
    class _SubStudy(Study):
        pass

    sub_m = _SubStudy("study_post_2_8_dense", **SMALL_KW).eval()
    with pytest.raises(TypeError):
        Decoder(sub_m, batch_size=1)
    m.train()
    with pytest.raises(RuntimeError):
        Decoder(m, batch_size=1)
    m.eval()


@pytest.mark.parametrize("arm", ["study_select_4_16_gridpast", "study_post_4_16_dense"])
def test_cpu_bf16_autocast_study_decoder(arm: str) -> None:
    m = _init_study(arm, seed=606)
    x = _mixed_tokens(2, 10, vocab=m.vocab, seed=91)

    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        _, full_rev, full_info = m.traces(x)
        dec = Decoder(m, batch_size=2, bias=-0.5, edit=True)
        for t in range(x.shape[1]):
            p, gate, addr, public = dec.step(x[:, t])
            assert p.dtype == torch.float32 and torch.isfinite(p).all()
            assert gate.dtype == torch.float32 and torch.isfinite(gate).all()
            assert addr.dtype == torch.float32 and torch.isfinite(addr).all()
            assert public.dtype == torch.float32 and torch.isfinite(public).all()
            assert torch.allclose(p.sum(dim=-1), torch.ones(2), atol=1e-4)
            assert torch.allclose(public, full_rev[0][:, t].exp(), atol=5e-3)
            assert dec.study_gate is not None
            assert torch.allclose(dec.study_gate, full_info["r"][:, t], atol=5e-3)


def test_next_token_study_read_forecast_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tok = _DummyTok(vocab=24)
    prefix = "1 3 12 1 2 3 12"

    for arm in ("study_select_4_16_gridpast", "study_post_2_8_dense"):
        m = _init_study(arm, seed=707)
        reports = {}
        for mode in ("raw", "fixed", "public", "no_edit"):
            rc = next_token.forecast(m, tok, prefix, steps=3, top=4, mode=mode, cached=True)
            rf = next_token.forecast(m, tok, prefix, steps=3, top=4, mode=mode, cached=False)
            reports[mode] = (rc, rf)
            assert rc["greedy_completion"] == rf["greedy_completion"]
            assert len(rc["steps"]) == 3
            for sc, sf in zip(rc["steps"], rf["steps"]):
                assert sc["input_length"] == sf["input_length"]
                assert np.allclose(sc["gate"], sf["gate"], atol=1e-5)
                if mode == "no_edit":
                    assert "study_gate" not in sc and "study_gate" not in sf
                else:
                    assert "study_gate" in sc and "study_gate" in sf
                    assert len(sc["study_gate"]) == m.study_experts
                    assert np.allclose(sc["study_gate"], sf["study_gate"], atol=1e-5)
                if mode == "public":
                    assert sc["gate"] == [1.0] + [0.0] * m.parts
                for dc, df in zip(sc["next"], sf["next"]):
                    assert dc["id"] == df["id"]
                    assert abs(dc["p"] - df["p"]) < 2e-5
                    assert abs(dc["vocab"] - df["vocab"]) < 2e-5
                    assert abs(dc["address"] - df["address"]) < 2e-5

        # no_edit disables Study (changes vocab probs) while keeping readout active if parts > 0.
        raw_step0 = reports["raw"][0]["steps"][0]
        ne_step0 = reports["no_edit"][0]["steps"][0]
        if m.parts > 0:
            assert sum(ne_step0["gate"][1:]) > 0.0
        assert any(
            d1["id"] != d2["id"] or abs(d1["vocab"] - d2["vocab"]) > 1e-4
            for d1, d2 in zip(raw_step0["next"], ne_step0["next"])
        )

    # Test next_token.read() bundle loading + main() JSON CLI for both cached and --full.
    m_bundle = _init_study("study_select_4_16_gridpast1", seed=808)
    bundle = tmp_path / "study_bundle"
    bundle.mkdir()
    arch = dict(arm="study_select_4_16_gridpast1", **SMALL_KW)
    weights = {
        k: v.detach().cpu().numpy()
        for k, v in m_bundle.state_dict().items()
        if k != "lm_head.weight"
    }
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
    assert type(loaded) is Study and not loaded.training
    assert loaded_tok.get_vocab_size() == 24

    cli_outs = []
    prev_threads = torch.get_num_threads()
    try:
        for extra in ([], ["--full"]):
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "next_token.py",
                    prefix,
                    "--model",
                    str(bundle),
                    "--mode",
                    "raw",
                    "--steps",
                    "2",
                    "--top",
                    "3",
                    *extra,
                ],
            )
            next_token.main()
            cli_outs.append(json.loads(capsys.readouterr().out))
    finally:
        torch.set_num_threads(prev_threads)

    assert cli_outs[0]["greedy_completion"] == cli_outs[1]["greedy_completion"]
    for sc, sf in zip(cli_outs[0]["steps"], cli_outs[1]["steps"]):
        assert np.allclose(sc["gate"], sf["gate"], atol=1e-5)
        assert np.allclose(sc["study_gate"], sf["study_gate"], atol=1e-5)
        for dc, df in zip(sc["next"], sf["next"]):
            assert dc["id"] == df["id"] and abs(dc["p"] - df["p"]) < 2e-5
