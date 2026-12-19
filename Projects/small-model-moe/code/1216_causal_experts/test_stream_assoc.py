"""CPU unit tests for incremental O(B*E*K) KV-cached decoding of Associative models."""
from __future__ import annotations

import sys

import pytest
import torch

from associative import Associative
from expert import Predictor
from fair_layers import FairLayers
from grouped_layers import GroupedLayers
from stream import Decoder

SMALL_KW = dict(vocab=26, dim=32, layers=4, heads=4, span=20, rank=16)


def _randomize_assoc(m: Associative, seed: int = 101) -> Associative:
    g = torch.Generator().manual_seed(seed + 17)
    with torch.no_grad():
        if m.parts > 0:
            m.mem_slope.copy_(torch.randn(m.parts, generator=g) * 0.35 + 0.25)
            m.route_head.bias.copy_(torch.randn(m.parts + 1, generator=g) * 0.45)
        if m.grid:
            m.offsets.copy_(torch.randn(m.offsets.shape, generator=g) * 0.3)
        if m.feedback:
            m.gain.copy_(torch.linspace(0.7, 1.35, m.parts))
            m.trust.copy_(torch.linspace(0.4, 0.85, m.parts))
        if m.sharp:
            m.reliability.copy_(torch.linspace(0.3, 0.65, m.parts))
        m.study_u.copy_(torch.randn(m.study_u.shape, generator=g) * 0.25)
        m.study_w.weight.copy_(torch.randn(m.study_w.weight.shape, generator=g) * 0.3)
        m.study_w.bias.copy_(torch.randn(m.study_w.bias.shape, generator=g) * 0.35)
        if m.assoc_write == "select":
            m.write_threshold.copy_(torch.tensor([0.9]))
            m.write_slope.copy_(torch.tensor([2.1]))
        m.assoc_knet.weight.copy_(torch.randn(m.assoc_knet.weight.shape, generator=g) * 0.35)
        m.assoc_knet.bias.copy_(torch.randn(m.assoc_knet.bias.shape, generator=g) * 0.25)
        m.assoc_qnet.weight.copy_(torch.randn(m.assoc_qnet.weight.shape, generator=g) * 0.35)
        m.assoc_qnet.bias.copy_(torch.randn(m.assoc_qnet.bias.shape, generator=g) * 0.25)
        # Strongly asymmetric B_e to detect any row/col transpose bug.
        asym = torch.triu(torch.randn(m.assoc_b.shape, generator=g), diagonal=1) * 0.45
        m.assoc_b.add_(asym)
        m.assoc_beta.fill_(0.35)
        if hasattr(m, "intra_bias"):
            m.intra_bias.copy_(torch.randn(m.intra_bias.shape, generator=g) * 0.12)
    m.eval()
    return m


def _init_assoc(arm: str, seed: int = 101, **kw) -> Associative:
    cfg = dict(SMALL_KW, **kw)
    torch.manual_seed(seed)
    return _randomize_assoc(Associative(arm, **cfg), seed=seed)


def _mixed_tokens(bsz: int, seq_len: int, vocab: int = 26, seed: int = 13) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 6, (bsz, seq_len), generator=g, dtype=torch.long)
    if seq_len >= 8:
        for b in range(bsz):
            x[b, 2] = (11 + b) % vocab
            x[b, 5] = (15 + b) % vocab
            x[b, 7] = x[b, 2]
    return x


@pytest.mark.parametrize(
    ("arm", "bias"),
    [
        ("assoc_select_both_center_8_16_gridpast1", -1.25),
        ("assoc_select_prev_raw_8_16_gridpast", 0.75),
        ("assoc_select_event_tied_4_12_dense", 0.0),
        ("assoc_post_prev_center_8_16_dense", 0.0),
        ("assoc_post_both_raw_4_12_gridpast1", -0.6),
        ("assoc_post_event_tied_2_10_gridpast", 0.9),
        ("assoc_count_both_center_8_16_dense", 0.0),
        ("assoc_count_prev_raw_4_12_gridpast1", -1.0),
        ("assoc_count_event_center_2_10_gridpast", 0.5),
    ],
)
def test_all_assoc_modes_subs_and_bias_match_full_model(arm: str, bias: float) -> None:
    bsz, seq_len = 2, 13
    m = _init_assoc(arm, seed=201)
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
        # External bias must never pollute Associative state or revised public probs.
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
        assert dec.assoc_keys is not None and torch.allclose(dec.assoc_keys, full_info["keys"][:, t], atol=1e-5)
        assert dec.assoc_queries is not None and torch.allclose(dec.assoc_queries, full_info["queries"][:, t], atol=1e-5)
        assert dec.assoc_values is not None and torch.allclose(dec.assoc_values, full_info["values"][:, t], atol=1e-5)
        assert dec.study_gate is not None and torch.allclose(dec.study_gate, full_info["r"][:, t], atol=1e-5)

        if m.assoc_pool == "center" and t == 0:
            assert torch.equal(dec.assoc_values, torch.zeros_like(dec.assoc_values))

        if m.assoc_write == "select" and t > 0:
            assert dec.study_strength is not None
            assert torch.allclose(dec.study_strength, full_info["strength"][:, t - 1], atol=1e-5)
            assert dec_zero.study_strength is not None
            assert torch.allclose(dec.study_strength, dec_zero.study_strength, atol=1e-6)
        else:
            assert dec.study_strength is None


@pytest.mark.parametrize("key_mode", ["prev", "event", "both"])
@pytest.mark.parametrize("pool", ["raw", "center", "tied"])
@pytest.mark.parametrize("sub", ["dense", "gridpast1"])
def test_T1_first_step_matches_full_and_exact_zero_center(
    key_mode: str, pool: str, sub: str
) -> None:
    m = _init_assoc(f"assoc_select_{key_mode}_{pool}_8_16_{sub}", seed=303)
    x = torch.tensor([[4], [17]], dtype=torch.long)

    with torch.no_grad():
        _, full_rev, full_info = m.traces(x)
        exp_p = Predictor.distribution(full_rev, x)[:, 0, :]

    dec = Decoder(m, batch_size=2, bias=0.0, edit=True)
    p, gate, addr, public = dec.step(x[:, 0])

    assert torch.allclose(public, full_rev[0][:, 0].exp(), atol=1e-5)
    assert torch.allclose(p, exp_p, atol=1e-5)
    assert dec.assoc_keys is not None and torch.allclose(dec.assoc_keys, full_info["keys"][:, 0], atol=1e-5)
    assert dec.assoc_queries is not None and torch.allclose(dec.assoc_queries, full_info["queries"][:, 0], atol=1e-5)
    assert dec.assoc_values is not None and torch.allclose(dec.assoc_values, full_info["values"][:, 0], atol=1e-5)
    assert dec.study_gate is not None and torch.allclose(dec.study_gate, full_info["r"][:, 0], atol=1e-5)
    assert dec.study_strength is None
    if pool == "center":
        assert torch.equal(dec.assoc_values, torch.zeros_like(dec.assoc_values))
    if m.parts == 0:
        assert gate.shape == (2, 1) and addr.shape == (2, 0, 1)
    else:
        assert gate.shape == (2, 2) and addr.shape == (2, 1, 1)


def test_edit_toggle_no_recompute_reset_batch_isolation_and_cache_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    m = _init_assoc("assoc_select_both_center_8_16_gridpast1", seed=404)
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
        assert (
            dec_off.assoc_keys is None
            and dec_off.assoc_queries is None
            and dec_off.assoc_values is None
            and dec_off.study_gate is None
            and dec_off.study_strength is None
        )
        if t % 2 == 0:
            assert torch.allclose(p_tog, p_on, atol=1e-6)
            assert torch.allclose(pub_tog, pub_on, atol=1e-6)
            assert dec_toggle.assoc_values is not None
        else:
            assert torch.allclose(p_tog, p_off, atol=1e-6)
            assert torch.allclose(pub_tog, pub_off, atol=1e-6)
            assert dec_toggle.assoc_values is None

        if not torch.allclose(pub_on, pub_off, atol=1e-5):
            saw_diff = True
    assert saw_diff

    # Reset clears all caches and diagnostics cleanly.
    x_b = _mixed_tokens(2, 10, vocab=m.vocab, seed=83)
    dec_on.reset()
    assert dec_on.pos == 0
    assert (
        dec_on.assoc_keys is None
        and dec_on.assoc_queries is None
        and dec_on.assoc_values is None
        and dec_on.study_gate is None
        and dec_on.study_strength is None
    )
    fresh = Decoder(m, batch_size=2, bias=0.0, edit=True)
    for t in range(10):
        out_r = dec_on.step(x_b[:, t])
        out_f = fresh.step(x_b[:, t])
        for u, v in zip(out_r, out_f):
            assert torch.equal(u, v)
        assert torch.equal(dec_on.assoc_keys, fresh.assoc_keys)
        assert torch.equal(dec_on.assoc_queries, fresh.assoc_queries)
        assert torch.equal(dec_on.assoc_values, fresh.assoc_values)

    # Batch-row isolation: mutating row 1 never affects row 0.
    x_alt = x_b.clone()
    x_alt[1] = (x_b[1] + 7) % m.vocab
    d1 = Decoder(m, batch_size=2)
    d2 = Decoder(m, batch_size=2)
    for t in range(10):
        r1 = d1.step(x_b[:, t])
        r2 = d2.step(x_alt[:, t])
        for u, v in zip(r1, r2):
            assert torch.allclose(u[0], v[0], atol=1e-6)
        assert torch.allclose(d1.assoc_values[0], d2.assoc_values[0], atol=1e-6)

    # O(B * E * K) cache bound and lazy import check.
    for sub in ("dense", "gridpast1"):
        m_base = Predictor(sub, **SMALL_KW).eval()
        m_as = _init_assoc(f"assoc_select_both_center_8_16_{sub}", seed=505)
        dec_base = Decoder(m_base, batch_size=2)
        dec_as = Decoder(m_as, batch_size=2)
        extra_bytes = dec_as.cache_bytes() - dec_base.cache_bytes()
        max_elems_per_batch = (
            m_as.assoc_dim
            + m_as.assoc_experts * m_as.assoc_dim
            + m_as.assoc_experts
            + (m_as.vocab + m_as.dim if m_as.parts == 0 else 0)
            + (m_as.parts + 1 + m_as.parts * m_as.span if m_as.parts > 0 else 0)
        )
        assert 0 < extra_bytes <= 2 * max_elems_per_batch * 4

    m_pred = Predictor("gridpast1", **SMALL_KW).eval()
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "associative", None)
        dec_pred = Decoder(m_pred, batch_size=1)
        p, g, a, pub = dec_pred.step(torch.tensor([3], dtype=torch.long))
    assert p.shape == (1, SMALL_KW["vocab"]) and g.shape == (1, 2) and a.shape == (1, 1, 1)


@pytest.mark.parametrize("wrapper", ["fair", "grouped"])
@pytest.mark.parametrize(
    "head_arm",
    [
        "assoc_select_both_center_8_16_gridpast1",
        "assoc_post_prev_raw_4_12_dense",
    ],
)
def test_fair_and_grouped_mro_wrappers_and_sparse(wrapper: str, head_arm: str) -> None:
    torch.manual_seed(606)
    if wrapper == "fair":
        cls = type("FairAssociative", (FairLayers, Associative), {})
        m = cls(head_arm, **SMALL_KW)
        m.install_fair(style="top", feature="plain", balance="bal")
        m.head_arm = head_arm
        m.arm = f"aligned_fair_top_plain_bal_{head_arm}"
    else:
        cls = type("GroupedAssociative", (GroupedLayers, Associative), {})
        m = cls(head_arm, **SMALL_KW)
        m.install_grouped(groups=4, style="top", feature="plain", balance="bal", weight="soft")
        m.head_arm = head_arm
        m.arm = f"aligned_grouped_4_top_plain_bal_soft_{head_arm}"
    _randomize_assoc(m, seed=606)

    x = _mixed_tokens(2, 10, vocab=m.vocab, seed=61)
    with torch.no_grad():
        _, full_rev, full_info = m.traces(x)

    dec = Decoder(m, batch_size=2, bias=-0.5, edit=True)
    shift = torch.tensor([0.0] + [-0.5] * m.parts)
    dense_steps: list[tuple[torch.Tensor, torch.Tensor]] = []
    for t in range(x.shape[1]):
        p, gate, addr, public = dec.step(x[:, t])
        dense_steps.append((p.clone(), public.clone()))
        L = t + 1
        assert len(dec.last_ffn_routes) == len(m._intra_layer_to_idx)
        exp_public = full_rev[0][:, t].exp()
        assert torch.allclose(public, exp_public, atol=1e-5)
        if m.parts == 0:
            assert torch.allclose(p, exp_public, atol=1e-5)
        else:
            exp_gate = torch.softmax(full_rev[1][:, t].clamp_min(1e-35).log() + shift, dim=-1)
            exp_addr = full_rev[2][:, :, t, :L]
            w = (exp_addr * exp_gate[:, 1:].unsqueeze(-1)).sum(dim=1)
            exp_p = (exp_gate[:, :1] * exp_public).scatter_add(-1, x[:, :L], w)
            assert torch.allclose(p, exp_p, atol=1e-5)
        assert dec.assoc_values is not None
        assert torch.allclose(dec.assoc_values, full_info["values"][:, t], atol=1e-5)

    # Verify sparse dispatch compatibility against saved dense streaming outputs.
    try:
        from sparse_dispatch import enable_sparse
    except ImportError:
        return
    enable_sparse(m, True)
    try:
        dec_sp = Decoder(m, batch_size=2, bias=-0.5, edit=True)
        for t in range(x.shape[1]):
            p_s, _, _, pub_s = dec_sp.step(x[:, t])
            p_d, pub_d = dense_steps[t]
            assert torch.allclose(p_s, p_d, atol=1e-5)
            assert torch.allclose(pub_s, pub_d, atol=1e-5)
    finally:
        enable_sparse(m, False)


def test_rejects_hooks_subclasses_and_bad_configs() -> None:
    m = _init_assoc("assoc_select_both_center_8_16_gridpast1", seed=707)

    # Subclass of Associative must be rejected.
    class _SubAssoc(Associative):
        pass

    sub_m = _SubAssoc("assoc_select_both_center_4_12_dense", **SMALL_KW).eval()
    with pytest.raises(TypeError):
        Decoder(sub_m, batch_size=1)

    # Monkeypatched context_features / context_fit / recall_fit hooks must be rejected.
    for hook in ("context_features", "context_fit", "recall_fit"):
        m_hook = _init_assoc("assoc_select_both_center_4_12_dense", seed=708)
        setattr(m_hook, hook, lambda *a, **kw: None)
        with pytest.raises(ValueError, match=hook):
            Decoder(m_hook, batch_size=1)

    # Train mode, lookback, invalid arm, bad batch_size / bias / edit rejected.
    m.train()
    with pytest.raises(RuntimeError):
        Decoder(m, batch_size=1)
    m.eval()

    m.blocks[0].attn.lookback = 4
    with pytest.raises(ValueError, match="lookback"):
        Decoder(m, batch_size=1)
    m.blocks[0].attn.lookback = None

    orig_arm = m.arm
    m.arm = "assoc_select_both_center_1_16_gridpast1"
    with pytest.raises(ValueError):
        Decoder(m, batch_size=1)
    m.arm = orig_arm

    with pytest.raises(ValueError):
        Decoder(m, batch_size=0)
    with pytest.raises(ValueError):
        Decoder(m, batch_size=1, bias=float("nan"))
    with pytest.raises(TypeError):
        Decoder(m, batch_size=1, edit=1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "arm",
    [
        "assoc_select_both_center_8_16_gridpast1",
        "assoc_post_prev_raw_4_12_dense",
    ],
)
def test_bf16_autocast_assoc_decoder(arm: str) -> None:
    m = _init_assoc(arm, seed=808)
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
            assert dec.assoc_values is not None
            if m.assoc_pool == "center" and t == 0:
                assert torch.equal(dec.assoc_values, torch.zeros_like(dec.assoc_values))
            else:
                assert torch.allclose(dec.assoc_values, full_info["values"][:, t], atol=5e-3)
