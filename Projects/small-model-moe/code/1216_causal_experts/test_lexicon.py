from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_MODULE_DIR = str(Path(__file__).resolve().parent)
if _MODULE_DIR not in sys.path:
    sys.path.insert(0, _MODULE_DIR)

from expert import Predictor
from lexicon import Lexicon

_ALL_MODES = ("free", "g4", "g0", "r16", "rm32", "mix32", "add32")
_RESERVED_PREFIXES = ("blocks", "norm", "tok_emb", "lm_head")


def _sample_xy(bsz: int = 2, seq_len: int = 8, vocab: int = 48) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(2026)
    x = torch.randint(0, vocab, (bsz, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (bsz, seq_len), generator=g, dtype=torch.long)
    return x, y


@pytest.mark.parametrize("mode", _ALL_MODES)
def test_seed_alignment_tied_weights_param_names_and_initial_rms(mode: str) -> None:
    kw = dict(vocab=256, dim=64, layers=1, heads=4, span=16, rank=16)
    saved = torch.get_rng_state()
    try:
        ref = Predictor("gridpast1", **kw)
        torch.set_rng_state(saved)
        lex = Lexicon(f"lex_{mode}_gridpast1", **kw)
    finally:
        torch.set_rng_state(saved)

    assert lex.arm == f"lex_{mode}_gridpast1"
    assert lex.parts == ref.parts == 1
    assert lex.lm_head.weight is lex.tok_emb.weight

    # All parent parameters match Predictor bit-for-bit at init.
    ref_sd = ref.state_dict()
    lex_sd = lex.state_dict()
    for key, val in ref_sd.items():
        assert torch.equal(val, lex_sd[key]), f"parent mismatch on {key} for {mode}"

    # Added parameters must not start with reserved parent prefixes.
    added_names = set(dict(lex.named_parameters())) - set(dict(ref.named_parameters()))
    for name in added_names:
        assert not name.startswith(_RESERVED_PREFIXES), f"reserved prefix in {name}"

    # Initial read(arange(V)) RMS is ~0.02 and dtype matches tok_emb.weight.
    table = lex.read(torch.arange(256, dtype=torch.long))
    assert table.shape == (256, 64)
    assert table.dtype == lex.tok_emb.weight.dtype
    rms = float(table.pow(2).mean().sqrt().item())
    assert 0.01 < rms < 0.035, f"unexpected init RMS {rms} for {mode}"


def test_initial_free_g4_g0_match_predictor_predictions() -> None:
    kw = dict(vocab=48, dim=32, layers=2, heads=4, span=16, rank=16)
    x, y = _sample_xy(bsz=2, seq_len=8, vocab=48)

    saved = torch.get_rng_state()
    try:
        ref = Predictor("past1", **kw)
        models = {}
        for mode in ("free", "g4", "g0"):
            torch.set_rng_state(saved)
            models[mode] = Lexicon(f"lex_{mode}_past1", **kw)
    finally:
        torch.set_rng_state(saved)

    ref_emb = ref.tok_emb(x)
    ref_base, ref_gate, ref_addr = ref.predict(x)
    ref_loss = ref(x, y)

    for mode, m in models.items():
        assert torch.equal(m.read(x), ref_emb), f"read mismatch for {mode}"
        base, gate, addr = m.predict(x)
        assert torch.equal(base, ref_base), f"base mismatch for {mode}"
        assert gate is not None and ref_gate is not None and torch.equal(gate, ref_gate)
        assert addr is not None and ref_addr is not None and torch.equal(addr, ref_addr)
        assert torch.equal(m(x, y), ref_loss)


def test_gradient_separation_read_input_vs_lm_head_output() -> None:
    kw = dict(vocab=32, dim=32, layers=1, heads=4, span=16, rank=16)
    x, _ = _sample_xy(bsz=2, seq_len=6, vocab=32)
    g_rng = torch.Generator().manual_seed(91)
    w_in = torch.randn((2, 6, 32), generator=g_rng)
    h_const = torch.randn((2, 6, 32), generator=g_rng)
    w_out = torch.randn((2, 6, 32), generator=g_rng)

    saved = torch.get_rng_state()
    try:
        ref = Predictor("dense", **kw)
        models = {}
        for mode in ("free", "g0", "g4", "r16", "rm16", "mix16", "add16"):
            torch.set_rng_state(saved)
            models[mode] = Lexicon(f"lex_{mode}_dense", **kw)
    finally:
        torch.set_rng_state(saved)

    # Reference input-only and output-only gradients on tok_emb.weight.
    (ref.tok_emb(x) * w_in).sum().backward()
    assert ref.tok_emb.weight.grad is not None
    g_in_ref = ref.tok_emb.weight.grad.clone()
    assert g_in_ref.abs().sum() > 0

    ref.zero_grad(set_to_none=True)
    (ref.lm_head(h_const) * w_out).sum().backward()
    assert ref.tok_emb.weight.grad is not None
    g_out_ref = ref.tok_emb.weight.grad.clone()
    assert g_out_ref.abs().sum() > 0

    # 1. Input-only loss: verify exact gradient scaling/detachment on tok_emb vs lex params.
    for mode, m in models.items():
        m.zero_grad(set_to_none=True)
        out_in = m.read(x)
        if mode == "g0":
            assert not out_in.requires_grad
            assert m.tok_emb.weight.grad is None
            continue
        (out_in * w_in).sum().backward()
        if mode == "free":
            assert m.tok_emb.weight.grad is None
            assert m.lex_emb.grad is not None and torch.allclose(m.lex_emb.grad, g_in_ref, atol=1e-6)
        elif mode == "g4":
            assert m.tok_emb.weight.grad is not None
            assert torch.allclose(m.tok_emb.weight.grad, 4.0 * g_in_ref, atol=1e-6)
        elif mode in ("r16", "rm16", "mix16"):
            assert m.tok_emb.weight.grad is None
            assert m.lex_code.grad is not None and m.lex_code.grad.abs().sum() > 0
            assert m.lex_proj.weight.grad is not None and m.lex_proj.weight.grad.abs().sum() > 0
            if mode == "mix16":
                assert m.lex_gate.grad is not None and m.lex_gate.grad.abs().sum() > 0
        else:  # add16
            assert not hasattr(m, "lex_gate")
            assert m.tok_emb.weight.grad is not None
            assert torch.allclose(
                m.tok_emb.weight.grad,
                math.sqrt(0.5) * g_in_ref,
                atol=1e-6,
            )
            assert m.lex_code.grad is not None and m.lex_code.grad.abs().sum() > 0

    # 2. Combined read + lm_head loss: output-side gradient is always 1x on tok_emb.weight.
    for mode, m in models.items():
        m.zero_grad(set_to_none=True)
        loss = (m.read(x) * w_in).sum() + (m.lm_head(h_const) * w_out).sum()
        loss.backward()
        assert m.tok_emb.weight.grad is not None
        if mode in ("free", "g0", "r16", "rm16", "mix16"):
            assert torch.allclose(m.tok_emb.weight.grad, g_out_ref, atol=1e-5)
        elif mode == "g4":
            assert torch.allclose(m.tok_emb.weight.grad, 4.0 * g_in_ref + g_out_ref, atol=1e-5)
        else:  # add16
            assert torch.allclose(
                m.tok_emb.weight.grad,
                math.sqrt(0.5) * g_in_ref + g_out_ref,
                atol=1e-5,
            )


def test_mix_gate_and_rm_layer_norm_formulas() -> None:
    x = torch.tensor([[1, 3, 5, 1], [2, 3, 7, 5]], dtype=torch.long)  # tokens 0,4,6,8.. absent
    m_mix = Lexicon("lex_mix16_dense", vocab=16, dim=32, layers=1, heads=4, span=16, rank=16)
    with torch.no_grad():
        m_mix.lex_gate.copy_(torch.linspace(-1.5, 1.5, 16).unsqueeze(-1))

    got = m_mix.read(x)
    z = F.embedding(x, m_mix.lex_code) @ m_mix.lex_proj.weight.T
    tied = m_mix.tok_emb(x).detach()
    p = torch.sigmoid(m_mix.lex_gate[x])
    expected = (p * z + (1.0 - p) * tied) / torch.sqrt(p.square() + (1.0 - p).square())
    assert torch.allclose(got, expected, atol=1e-6)

    g_rng = torch.Generator().manual_seed(17)
    w = torch.randn(got.shape, dtype=got.dtype, device=got.device, generator=g_rng)
    (got * w).sum().backward()
    assert m_mix.lex_gate.grad is not None
    present = {1, 2, 3, 5, 7}
    for tok in range(16):
        if tok in present:
            assert m_mix.lex_gate.grad[tok].abs().item() > 0
        else:
            assert m_mix.lex_gate.grad[tok].item() == 0.0

    # rmK applies parameter-free layer_norm over K before projection.
    m_rm = Lexicon("lex_rm16_dense", vocab=16, dim=32, layers=1, heads=4, span=16, rank=16)
    rm_got = m_rm.read(x)
    rm_exp = F.layer_norm(F.embedding(x, m_rm.lex_code), (16,)) @ m_rm.lex_proj.weight.T
    assert torch.allclose(rm_got, rm_exp, atol=1e-6)


@pytest.mark.parametrize("mode", _ALL_MODES)
def test_materializable_table_equivalence_and_no_training_cache(mode: str) -> None:
    m = Lexicon(f"lex_{mode}_dense", vocab=32, dim=32, layers=1, heads=4, span=16, rank=16)
    x, _ = _sample_xy(bsz=2, seq_len=6, vocab=32)

    table = m.read(torch.arange(32, dtype=torch.long))
    assert table.shape == (32, 32)
    assert torch.allclose(F.embedding(x, table), m.read(x), atol=1e-6)

    # Modifying parameters immediately affects read(x) (no stale training cache).
    before = m.read(x).detach().clone()
    with torch.no_grad():
        if hasattr(m, "lex_emb"):
            m.lex_emb.add_(0.5)
        elif hasattr(m, "lex_code"):
            # Perturb a single column so F.layer_norm in rmK cannot cancel a constant shift.
            m.lex_code[:, 0].add_(1.0)
        else:
            m.tok_emb.weight.add_(0.5)
    after = m.read(x).detach()
    assert not torch.allclose(before, after)


@pytest.mark.parametrize("mode", _ALL_MODES)
def test_empty_inputs_causality_and_all_finite_grads(mode: str) -> None:
    x, y = _sample_xy(bsz=2, seq_len=8, vocab=32)
    m = Lexicon(f"lex_{mode}_gridpast1", vocab=32, dim=32, layers=1, heads=4, span=16, rank=16)

    # Empty batch, empty time, and empty 1D read.
    assert m.read(torch.empty((0,), dtype=torch.long)).shape == (0, 32)
    assert m.encode(torch.empty((0, 4), dtype=torch.long)).shape == (0, 4, 32)
    assert m.encode(torch.empty((2, 0), dtype=torch.long)).shape == (2, 0, 32)

    # Causality: changing x[:, 4:] does not alter prefix [:4].
    x_fut = x.clone()
    x_fut[:, 4:] = (x[:, 4:] + 9) % 32
    assert torch.allclose(m.encode(x)[:, :4], m.encode(x_fut)[:, :4], atol=1e-5)
    assert torch.allclose(m.predict(x)[0][:, :4], m.predict(x_fut)[0][:, :4], atol=1e-5)

    # Full forward/backward: every parameter has finite gradients.
    loss = m(x, y).mean()
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None, f"missing grad on {mode}:{name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad on {mode}:{name}"
    assert m.tok_emb.weight.grad.abs().sum() > 0


def test_invalid_arms_and_modes() -> None:
    kw = dict(vocab=32, dim=32, layers=1, heads=4, span=16, rank=16)
    for bad in (
        "lex_unknown_dense",
        "lex_r0_dense",
        "lex_rm0_dense",
        "lex_mix0_dense",
        "lex_add0_dense",
        "lex_r_dense",
        "lex_rm_dense",
        "lex_mix_dense",
        "lex_add_dense",
        "lex_g2_dense",
        "lex_r01_dense",
        "lex_free_badreadout",
        "other_free_dense",
        "lex_free",
    ):
        with pytest.raises(ValueError):
            Lexicon(bad, **kw)
    with pytest.raises(TypeError):
        Lexicon(123, **kw)  # type: ignore[arg-type]
