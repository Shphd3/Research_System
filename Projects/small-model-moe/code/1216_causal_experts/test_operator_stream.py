"""CPU unit tests for incremental Decoder support on OperatorMemory and FairLayers wrappers."""
from __future__ import annotations

import sys
import types

import pytest
import torch

from expert import Predictor
from fair_layers import FairLayers
from operator_memory import OperatorMemory
from stream import Decoder
from study import Study

SMALL_KW = dict(vocab=26, dim=32, layers=4, heads=4, span=20, rank=16)


class _FairPred(FairLayers, Predictor):
    pass


class _FairStudy(FairLayers, Study):
    pass


class _FairOp(FairLayers, OperatorMemory):
    pass


def _randomize_params(m: Predictor, seed: int = 101) -> None:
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
        if hasattr(m, "study_u"):
            m.study_u.copy_(torch.randn(m.study_u.shape, generator=g) * 0.25)
            m.study_w.weight.copy_(torch.randn(m.study_w.weight.shape, generator=g) * 0.3)
            m.study_w.bias.copy_(torch.randn(m.study_w.bias.shape, generator=g) * 0.3)
        if hasattr(m, "salient_u"):
            m.salient_u.copy_(torch.randn(m.salient_u.shape, generator=g) * 0.25)
            m.salient_w.weight.copy_(torch.randn(m.salient_w.weight.shape, generator=g) * 0.3)
            m.salient_w.bias.copy_(torch.randn(m.salient_w.bias.shape, generator=g) * 0.3)
        if getattr(m, "query_write_a", None) is not None:
            m.query_write_a.fill_(0.32)
            m.query_write_b.fill_(-0.21)
        if getattr(m, "query_q", None) is not None:
            m.query_q.copy_(torch.randn(m.query_q.shape, generator=g) * 0.25)
            m.query_k.copy_(torch.linspace(-0.2, 0.6, 9))
        if getattr(m, "operator_both", None) is not None:
            m.operator_both.weight.copy_(torch.randn(m.operator_both.weight.shape, generator=g) * 0.3)
            m.operator_both.bias.copy_(torch.randn(m.operator_both.bias.shape, generator=g) * 0.25)
        if getattr(m, "operator_a", None) is not None and getattr(m, "operator_init", None) != "fixed":
            m.operator_a.add_(torch.randn(m.operator_a.shape, generator=g) * 0.15)
        if hasattr(m, "intra_bias"):
            m.intra_bias.copy_(torch.randn(m.intra_bias.shape, generator=g) * 0.15)


def _mixed_tokens(bsz: int, seq_len: int, vocab: int = 26, seed: int = 13) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 6, (bsz, seq_len), generator=g, dtype=torch.long)
    if seq_len >= 10:
        for b in range(bsz):
            x[b, 2] = (11 + b) % vocab
            x[b, 6] = (15 + b) % vocab
            x[b, 9] = x[b, 2]
    return x


@pytest.mark.parametrize(
    ("arm", "bias"),
    [
        ("operator_gated_both_unit_4_7_gridpast1", -1.1),
        ("operator_gated_diff_free_3_6_gridpast", 0.85),
        ("operator_post_local_fixed_4_8_gridpast1", -0.6),
        ("operator_sig_both_unit_2_5_dense", 0.0),
        ("operator_flat_diff_free_4_6_dense", 0.0),
        ("operator_flat_local_fixed_1_5_gridpast", 1.2),
        ("operator_post_both_unit_4_6_dense", 0.0),
    ],
)
def test_operator_memory_streaming_matches_full_traces_and_bias_isolation(
    arm: str, bias: float
) -> None:
    bsz, seq_len = 2, 14  # > 9 to verify sliding 9-lag query buffer eviction
    torch.manual_seed(201)
    m = OperatorMemory(arm, **SMALL_KW)
    _randomize_params(m, seed=202)
    m.eval()

    x = _mixed_tokens(bsz, seq_len, vocab=m.vocab, seed=31)
    with torch.no_grad():
        _, full_rev, full_info = m.traces(x)
        res_base, res_gate, res_addr = full_rev

    dec = Decoder(m, batch_size=bsz, bias=bias, edit=True)
    dec_zero = Decoder(m, batch_size=bsz, bias=0.0, edit=True)
    shift = torch.tensor([0.0] + [bias] * m.parts)

    # Record preallocated cache identities to verify zero reassignment across steps.
    init_ptrs = [buf.data_ptr() for buf in dec._caches]
    init_bytes = dec.cache_bytes()

    for t in range(seq_len):
        p, gate, addr, public = dec.step(x[:, t])
        _, _, _, public_z = dec_zero.step(x[:, t])
        L = t + 1

        exp_public = res_base[:, t].exp()
        assert torch.allclose(public, exp_public, atol=1e-5)
        # External bias must never pollute public probs, operator_gate, or operator_weight.
        assert torch.allclose(public, public_z, atol=1e-6)
        assert dec.operator_gate is not None and dec.operator_weight is not None
        assert dec.operator_gate.shape == (bsz, m.salient_experts + 1)
        assert dec.operator_weight.shape == (bsz,)
        assert torch.allclose(dec.operator_gate, full_info["r"][:, t], atol=1e-5)
        assert torch.allclose(dec.operator_weight, full_info["weight"][:, t], atol=1e-5)
        assert torch.allclose(dec.operator_gate, dec_zero.operator_gate, atol=1e-6)
        assert torch.allclose(dec.operator_weight, dec_zero.operator_weight, atol=1e-6)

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

    assert [buf.data_ptr() for buf in dec._caches] == init_ptrs
    assert dec.cache_bytes() == init_bytes == sum(b.numel() * b.element_size() for b in dec._caches)


@pytest.mark.parametrize("balance", ["raw", "bal", "aux"])
@pytest.mark.parametrize(
    ("wrapper_cls", "head_arm", "prefixed_arm"),
    [
        (_FairPred, "gridpast1", "aligned_fair_gridpast1"),
        (_FairStudy, "study_select_4_16_gridpast1", "fair_study_select_4_16_gridpast1"),
        (_FairOp, "operator_gated_both_unit_4_8_gridpast1", "aligned_fair_operator_gated_both_unit_4_8_gridpast1"),
        (_FairOp, "operator_post_diff_free_3_6_dense", "aligned_operator_post_diff_free_3_6_dense"),
    ],
)
def test_fair_layers_plain_top_wrappers_match_full_and_respect_bias_and_patch(
    monkeypatch: pytest.MonkeyPatch,
    balance: str,
    wrapper_cls,
    head_arm: str,
    prefixed_arm: str,
) -> None:
    torch.manual_seed(303)
    m = wrapper_cls(head_arm, **SMALL_KW)
    m.head_arm = head_arm
    m.arm = prefixed_arm
    m.install_fair(style="top", feature="plain", balance=balance)
    _randomize_params(m, seed=304)
    with torch.no_grad():
        m.fair_live[0, 2] = False
    m.eval()

    bsz, seq_len = 2, 12
    x = _mixed_tokens(bsz, seq_len, vocab=m.vocab, seed=43)
    with torch.no_grad():
        full_parts = m.predict(x)
        if isinstance(m, OperatorMemory):
            _, _, full_info = m.traces(x)
        elif isinstance(m, Study):
            _, _, full_info = m.traces(x)
        else:
            full_info = None

    # Count lm_head calls (must be 1 per step) and patch _fair_moe_ffn (like sparse_dispatch).
    lm_calls = 0
    moe_seq_lens: list[int] = []
    orig_moe = m._fair_moe_ffn

    def _patched_moe(self, ffn, x_in, key, moe_idx):
        moe_seq_lens.append(int(x_in.shape[1]))
        return orig_moe(ffn, x_in, key, moe_idx)

    m._fair_moe_ffn = types.MethodType(_patched_moe, m)

    def _lm_hook(_mod, _i, _o):
        nonlocal lm_calls
        lm_calls += 1

    handle = m.lm_head.register_forward_hook(_lm_hook)
    # Forbid calling full-prefix methods during streaming.
    for attr in ("encode", "predict", "address", "memory"):
        monkeypatch.setattr(m, attr, lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no full prefix")))

    try:
        dec = Decoder(m, batch_size=bsz, bias=-0.75, edit=True)
        shift = torch.tensor([0.0] + [-0.75] * m.parts)
        for t in range(seq_len):
            lm_calls = 0
            p, gate, addr, public = dec.step(x[:, t])
            assert lm_calls == 1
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
            if isinstance(m, OperatorMemory):
                assert torch.allclose(dec.operator_gate, full_info["r"][:, t], atol=1e-5)
                assert torch.allclose(dec.operator_weight, full_info["weight"][:, t], atol=1e-5)
            elif isinstance(m, Study):
                assert torch.allclose(dec.study_gate, full_info["r"][:, t], atol=1e-5)
    finally:
        handle.remove()

    # Every _fair_moe_ffn call processed only the single new token (seq_len == 1).
    assert moe_seq_lens == [1] * (seq_len * len(m.intra_layers))


def test_edit_toggle_reset_batch_isolation_and_no_full_recompute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(404)
    m = OperatorMemory("operator_gated_both_unit_4_8_gridpast1", **SMALL_KW)
    _randomize_params(m, seed=405)
    m.eval()

    x_a = _mixed_tokens(2, 12, vocab=m.vocab, seed=51)
    x_b = _mixed_tokens(2, 12, vocab=m.vocab, seed=67)
    with torch.no_grad():
        full_on = m.predict(x_a)
        full_off = m.predict(x_a, disable=("salient",))

    for attr in ("encode", "predict", "traces", "_run", "address", "memory", "_read_route"):
        monkeypatch.setattr(m, attr, lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no full prefix")))

    dec_on = Decoder(m, batch_size=2, bias=0.0, edit=True)
    dec_off = Decoder(m, batch_size=2, bias=0.0, edit=False)
    dec_tog = Decoder(m, batch_size=2, bias=0.0, edit=True)

    saw_diff = False
    for t in range(x_a.shape[1]):
        p_on, g_on, a_on, pub_on = dec_on.step(x_a[:, t])
        p_off, g_off, a_off, pub_off = dec_off.step(x_a[:, t])
        dec_tog.edit_enabled = (t % 2 == 0)
        p_tog, g_tog, a_tog, pub_tog = dec_tog.step(x_a[:, t])

        assert torch.allclose(g_on, g_off, atol=1e-6)
        assert torch.allclose(a_on, a_off, atol=1e-6)
        assert torch.allclose(pub_on, full_on[0][:, t].exp(), atol=1e-5)
        assert torch.allclose(pub_off, full_off[0][:, t].exp(), atol=1e-5)
        assert dec_off.operator_gate is None and dec_off.operator_weight is None
        assert dec_on.operator_gate is not None and dec_on.operator_weight is not None

        if t % 2 == 0:
            assert torch.allclose(p_tog, p_on, atol=1e-6)
            assert dec_tog.operator_gate is not None
        else:
            assert torch.allclose(p_tog, p_off, atol=1e-6)
            assert dec_tog.operator_gate is None and dec_tog.operator_weight is None

        if not torch.allclose(pub_on, pub_off, atol=1e-5):
            saw_diff = True
    assert saw_diff

    # Reset clears caches & diagnostics and matches a fresh Decoder bit-for-bit.
    dec_on.reset()
    assert dec_on.pos == 0 and dec_on.operator_gate is None and dec_on.operator_weight is None
    fresh = Decoder(m, batch_size=2, bias=0.0, edit=True)
    for t in range(x_b.shape[1]):
        r1 = dec_on.step(x_b[:, t])
        r2 = fresh.step(x_b[:, t])
        for u, v in zip(r1, r2):
            assert torch.equal(u, v)
        assert torch.equal(dec_on.operator_gate, fresh.operator_gate)
        assert torch.equal(dec_on.operator_weight, fresh.operator_weight)

    # Batch-row isolation.
    x_alt = x_b.clone()
    x_alt[1] = (x_b[1] + 7) % m.vocab
    d1 = Decoder(m, batch_size=2, bias=0.0, edit=True)
    d2 = Decoder(m, batch_size=2, bias=0.0, edit=True)
    for t in range(x_b.shape[1]):
        o1 = d1.step(x_b[:, t])
        o2 = d2.step(x_alt[:, t])
        for u, v in zip(o1, o2):
            assert torch.allclose(u[0], v[0], atol=1e-6)
        assert torch.allclose(d1.operator_gate[0], d2.operator_gate[0], atol=1e-6)
        assert torch.allclose(d1.operator_weight[0], d2.operator_weight[0], atol=1e-6)


def test_reject_unsupported_combinations_and_preserve_portable_lazy_imports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. OperatorMemory query='base' rejected.
    m_base = OperatorMemory("operator_gated_base_unit_4_8_gridpast1", **SMALL_KW).eval()
    with pytest.raises(ValueError):
        Decoder(m_base, batch_size=1)

    # 2. FairLayers non-plain / non-top / uninstalled rejected.
    m_uninst = _FairPred("gridpast1", **SMALL_KW).eval()
    with pytest.raises(ValueError):
        Decoder(m_uninst, batch_size=1)

    m_par = _FairPred("gridpast1", **SMALL_KW).install_fair(style="parallel", feature="plain", balance="raw").eval()
    with pytest.raises(ValueError):
        Decoder(m_par, batch_size=1)

    m_wide = _FairPred("gridpast1", **SMALL_KW).install_fair(style="top", feature="wide", balance="raw").eval()
    with pytest.raises(ValueError):
        Decoder(m_wide, batch_size=1)

    # 3. Subclasses of Study / OperatorMemory / FairLayers (grouped / feature_memory / register) rejected.
    class _SubStudy(Study):
        pass

    class _SubOp(OperatorMemory):
        pass

    class _SubFair(FairLayers):
        pass

    class _BadGrouped(_SubFair, Predictor):
        pass

    with pytest.raises(TypeError):
        Decoder(_SubStudy("study_post_4_16_dense", **SMALL_KW).eval(), batch_size=1)
    with pytest.raises(TypeError):
        Decoder(_SubOp("operator_gated_both_unit_4_8_dense", **SMALL_KW).eval(), batch_size=1)
    with pytest.raises(TypeError):
        Decoder(_BadGrouped("dense", **SMALL_KW).install_fair("top", "plain", "raw").eval(), batch_size=1)

    # 4. Eval mode safeguard.
    m_train = _FairOp("operator_gated_both_unit_4_8_dense", **SMALL_KW).install_fair("top", "plain", "raw")
    with pytest.raises(RuntimeError):
        Decoder(m_train, batch_size=1)

    # 5. Portable Predictor-only and Study-only deployments work without extra modules.
    m_pred = Predictor("gridpast1", **SMALL_KW).eval()
    m_study = Study("study_post_4_16_gridpast1", **SMALL_KW).eval()
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "hybrid", None)
        mp.setitem(sys.modules, "operator_memory", None)
        mp.setitem(sys.modules, "fair_layers", None)
        mp.setitem(sys.modules, "study", None)
        d_p = Decoder(m_pred, batch_size=1)
        assert d_p.step(torch.tensor([2], dtype=torch.long))[0].shape == (1, SMALL_KW["vocab"])

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "hybrid", None)
        mp.setitem(sys.modules, "operator_memory", None)
        mp.setitem(sys.modules, "fair_layers", None)
        d_s = Decoder(m_study, batch_size=1)
        assert d_s.step(torch.tensor([2], dtype=torch.long))[0].shape == (1, SMALL_KW["vocab"])
