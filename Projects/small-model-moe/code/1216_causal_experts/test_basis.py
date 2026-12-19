from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_MODULE_DIR = str(Path(__file__).resolve().parent)
if _MODULE_DIR not in sys.path:
    sys.path.insert(0, _MODULE_DIR)

from basis import Basis
from expert import Predictor


def _sample_xy(bsz: int = 2, seq_len: int = 8, vocab: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(2026)
    x = torch.randint(0, vocab, (bsz, seq_len), generator=g, dtype=torch.long)
    y = torch.randint(0, vocab, (bsz, seq_len), generator=g, dtype=torch.long)
    return x, y


def test_arm_parsing_ranks_shapes_and_seed_parity() -> None:
    # Rank rules: d=256 -> 160, d=128 -> 172, small models -> d.
    m256 = Basis("basis_0_plain_dense", vocab=32, dim=256, layers=1, heads=4, span=16, rank=16)
    m128 = Basis("basis_0_plain_dense", vocab=32, dim=128, layers=1, heads=4, span=16, rank=16)
    m32 = Basis("basis_0_plain_dense", vocab=32, dim=32, layers=1, heads=4, span=16, rank=16)
    assert m256.basis_rank == 160 and m256.basis_a.out_features == 160
    assert m128.basis_rank == 172 and m128.basis_a.out_features == 172
    assert m32.basis_rank == 32 and m32.basis_a.out_features == 32

    # Plain mode has no selector or basis_c, and gate() returns None.
    assert not hasattr(m32, "basis_c")
    assert not hasattr(m32, "basis_token")
    assert not hasattr(m32, "basis_pool")
    assert not hasattr(m32, "basis_dist")
    x, _ = _sample_xy(bsz=2, seq_len=6, vocab=32)
    h = m32.encode(x)
    assert m32.gate(x, h) is None
    assert m32.arm == "basis_0_plain_dense"
    assert m32.parts == 0

    # Same-seed parity: backbone + readout weights match Predictor(readout) bit-for-bit.
    saved = torch.get_rng_state()
    try:
        ref = Predictor("past1", vocab=32, dim=32, layers=2, heads=4, span=16, rank=16)
        torch.set_rng_state(saved)
        b_plain = Basis("basis_0_plain_past1", vocab=32, dim=32, layers=2, heads=4, span=16, rank=16)
        torch.set_rng_state(saved)
        b_mix = Basis("basis_4_mix_past1", vocab=32, dim=32, layers=2, heads=4, span=16, rank=16)
    finally:
        torch.set_rng_state(saved)

    assert b_plain.parts == ref.parts == 1 and b_mix.parts == ref.parts == 1
    assert b_mix.arm == "basis_4_mix_past1"
    ref_sd = ref.state_dict()
    for key, val in ref_sd.items():
        assert torch.equal(val, b_plain.state_dict()[key]), f"plain mismatch on {key}"
        assert torch.equal(val, b_mix.state_dict()[key]), f"mix mismatch on {key}"

    # Verify all supported readout arms and shapes.
    for arm, exp_parts in (
        ("basis_4_token_dense", 0),
        ("basis_4_pool_one", 1),
        ("basis_4_learn_past1", 1),
        ("basis_4_mix_gridpast1", 1),
    ):
        m = Basis(arm, vocab=32, dim=32, layers=1, heads=4, span=16, rank=16)
        assert m.parts == exp_parts
        base, mem_gate, addr = m.predict(x)
        assert base.shape == (2, 6, 32) and base.dtype == torch.float32
        g = m.gate(x, m.encode(x))
        assert g is not None and g.shape == (2, 6, 4) and g.dtype == torch.float32
        if exp_parts == 0:
            assert mem_gate is None and addr is None
        else:
            assert mem_gate is not None and mem_gate.shape == (2, 6, exp_parts + 1)
            assert addr is not None and addr.shape == (2, exp_parts, 6, 6)

    # Invalid arm strings must raise ValueError / TypeError.
    for bad in (
        "basis_1_token_dense",
        "basis_0_token_dense",
        "basis_4_plain_dense",
        "basis_4_badmode_dense",
        "basis_4_mix_badreadout",
        "other_4_mix_dense",
        "basis_4_mix",
    ):
        with pytest.raises(ValueError):
            Basis(bad, vocab=32, dim=32, layers=1, heads=4, span=16, rank=16)
    with pytest.raises(TypeError):
        Basis(123, vocab=32, dim=32, layers=1, heads=4, span=16, rank=16)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "arm",
    [
        "basis_0_plain_past1",
        "basis_4_token_past1",
        "basis_4_pool_past1",
        "basis_4_learn_past1",
        "basis_4_mix_past1",
    ],
)
def test_causality_prefix_truncation_and_future_perturbation(arm: str) -> None:
    m = Basis(arm, vocab=32, dim=32, layers=2, heads=4, span=16, rank=16)
    if hasattr(m, "basis_dist"):
        with torch.no_grad():
            m.basis_dist.copy_(torch.linspace(0.5, -1.5, 16))

    x, _ = _sample_xy(bsz=2, seq_len=10, vocab=32)
    h_full = m.encode(x)
    g_full = m.gate(x, h_full)
    r_full = m.residual(h_full, x)
    base_full, mg_full, addr_full = m.predict(x)

    # 1. Prefix truncation equivalence.
    cut = 5
    h_cut = m.encode(x[:, :cut])
    g_cut = m.gate(x[:, :cut], h_cut)
    r_cut = m.residual(h_cut, x[:, :cut])
    base_cut, mg_cut, addr_cut = m.predict(x[:, :cut])

    assert torch.allclose(r_cut, r_full[:, :cut], atol=1e-5)
    assert torch.allclose(base_cut, base_full[:, :cut], atol=1e-5)
    assert mg_cut is not None and mg_full is not None
    assert addr_cut is not None and addr_full is not None
    assert torch.allclose(mg_cut, mg_full[:, :cut], atol=1e-5)
    assert torch.allclose(addr_cut, addr_full[:, :, :cut, :cut], atol=1e-5)
    if g_full is not None:
        assert g_cut is not None
        assert torch.allclose(g_cut, g_full[:, :cut], atol=1e-5)

    # 2. Altering all future tokens x[:, cut:] must not affect prefix [:cut].
    x_fut = x.clone()
    x_fut[:, cut:] = (x[:, cut:] + 11) % 32
    h_fut = m.encode(x_fut)
    g_fut = m.gate(x_fut, h_fut)
    r_fut = m.residual(h_fut, x_fut)
    base_fut, mg_fut, addr_fut = m.predict(x_fut)

    assert torch.allclose(r_fut[:, :cut], r_full[:, :cut], atol=1e-5)
    assert torch.allclose(base_fut[:, :cut], base_full[:, :cut], atol=1e-5)
    assert mg_fut is not None and addr_fut is not None
    assert torch.allclose(mg_fut[:, :cut], mg_full[:, :cut], atol=1e-5)
    assert torch.allclose(addr_fut[:, :, :cut, :cut], addr_full[:, :, :cut, :cut], atol=1e-5)
    if g_full is not None:
        assert g_fut is not None
        assert torch.allclose(g_fut[:, :cut], g_full[:, :cut], atol=1e-5)


@pytest.mark.parametrize("mode", ["pool", "learn", "mix"])
def test_naive_step_by_step_logsumexp_reference(mode: str) -> None:
    m = Basis(f"basis_4_{mode}_dense", vocab=32, dim=32, layers=1, heads=4, span=16, rank=16)
    g_rng = torch.Generator().manual_seed(7)
    with torch.no_grad():
        # Include moderately large weights and distance biases to verify numerical stability.
        m.basis_pool.weight.copy_(torch.randn((4, 32), generator=g_rng) * 1.2)
        if hasattr(m, "basis_dist"):
            m.basis_dist.copy_(torch.randn((16,), generator=g_rng) * 2.0)

    x, _ = _sample_xy(bsz=2, seq_len=9, vocab=32)
    h = m.encode(x)
    got = m.gate(x, h)
    assert got is not None

    # Explicit float64 nested-loop reference.
    emb64 = m.tok_emb(x).detach().double()
    normed64 = F.layer_norm(emb64, (32,))
    k64 = F.linear(normed64, m.basis_pool.weight.detach().double())  # [B, T, E]
    d64 = m.basis_dist.detach().double() if hasattr(m, "basis_dist") else torch.zeros(16, dtype=torch.float64)

    bsz, seq_len, n_exp = k64.shape
    ctx_ref = torch.empty((bsz, seq_len, n_exp), dtype=torch.float64)
    for t in range(seq_len):
        terms = []
        for i in range(t + 1):
            terms.append(k64[:, i, :] + d64[t - i])
        ctx_ref[:, t, :] = torch.logsumexp(torch.stack(terms, dim=0), dim=0)

    logits_ref = ctx_ref
    if mode == "mix":
        tok_ref = F.linear(
            h.detach().double(),
            m.basis_token.weight.detach().double(),
            m.basis_token.bias.detach().double(),
        )
        logits_ref = logits_ref + tok_ref
    expected = torch.softmax(logits_ref, dim=-1).float()

    assert torch.allclose(got, expected, atol=1e-5)
    assert torch.allclose(got.sum(dim=-1), torch.ones((bsz, seq_len)), atol=1e-6)


def test_uniform_plain_equivalence_explicit_mix_and_disable_flags() -> None:
    saved = torch.get_rng_state()
    try:
        m_plain = Basis("basis_0_plain_dense", vocab=32, dim=32, layers=1, heads=4, span=16, rank=16)
        torch.set_rng_state(saved)
        m_mix = Basis("basis_4_mix_dense", vocab=32, dim=32, layers=1, heads=4, span=16, rank=16)
    finally:
        torch.set_rng_state(saved)

    # Ensure A, B, and backbone match between m_plain and m_mix.
    assert torch.equal(m_plain.basis_a.weight, m_mix.basis_a.weight)
    assert torch.equal(m_plain.basis_b.weight, m_mix.basis_b.weight)

    x, _ = _sample_xy(bsz=2, seq_len=6, vocab=32)
    h = m_mix.encode(x)

    # 1. Uniform gate degenerates exactly to plain B(A h).
    res_uni = m_mix.residual(h, x, disable=("uniform",))
    res_plain = m_plain.residual(h, x)
    assert torch.allclose(res_uni, res_plain, atol=1e-6)
    base_uni, _, _ = m_mix.predict(x, disable=("uniform",))
    base_plain, _, _ = m_plain.predict(x)
    assert torch.allclose(base_uni, base_plain, atol=1e-5)

    # 2. Equivalence with explicit per-expert weighted sum sum_e pi_e * B(A h * (1 + c_e)).
    pi = m_mix.gate(x, h)
    assert pi is not None
    c_centered = m_mix.basis_c - m_mix.basis_c.mean(dim=0, keepdim=True)
    u = m_mix.basis_a(h)
    explicit = sum(
        pi[..., e : e + 1] * m_mix.basis_b(u * (1.0 + c_centered[e]))
        for e in range(4)
    )
    assert torch.allclose(m_mix.residual(h, x), explicit, atol=1e-5)

    # 3. 'vector' disables the entire residual increment.
    assert torch.equal(m_mix.residual(h, x, disable=("vector",)), torch.zeros_like(h))
    base_novec, _, _ = m_mix.predict(x, disable=("vector",))
    assert torch.allclose(base_novec, m_mix.lm_head(h).float().log_softmax(-1), atol=1e-6)

    # 4. 'context', 'token', 'rotate', 'hard_top', and 'memory' disable interventions.
    g_tok_only = m_mix.gate(x, h, disable=("context",))
    assert g_tok_only is not None
    assert torch.allclose(g_tok_only, torch.softmax(m_mix.basis_token(h).float(), dim=-1), atol=1e-6)

    g_ctx_only = m_mix.gate(x, h, disable=("token",))
    assert g_ctx_only is not None
    assert torch.allclose(g_ctx_only, torch.softmax(m_mix._causal_context_logits(x), dim=-1), atol=1e-6)

    g_both_off = m_mix.gate(x, h, disable=("context", "token"))
    assert g_both_off is not None
    assert torch.allclose(g_both_off, torch.full_like(pi, 0.25), atol=1e-6)

    g_rot = m_mix.gate(x, h, disable=("rotate",))
    assert g_rot is not None
    assert torch.allclose(g_rot, torch.roll(pi, shifts=1, dims=-1), atol=1e-6)

    g_hard = m_mix.gate(x, h, disable=("hard_top",))
    assert g_hard is not None
    assert torch.equal(g_hard, F.one_hot(pi.argmax(dim=-1), num_classes=4).float())

    m_past = Basis("basis_4_mix_past1", vocab=32, dim=32, layers=1, heads=4, span=16, rank=16)
    base_nomem, mg_nomem, addr_nomem = m_past.predict(x, disable=("memory",))
    assert base_nomem.shape == (2, 6, 32) and mg_nomem is None and addr_nomem is None


@pytest.mark.parametrize("mode", ["token", "pool", "learn", "mix"])
def test_gradients_prob_normalization_and_tok_emb_gate_grad(mode: str) -> None:
    x, y = _sample_xy(bsz=2, seq_len=7, vocab=32)
    m = Basis(f"basis_4_{mode}_past1", vocab=32, dim=32, layers=1, heads=4, span=16, rank=16)

    # Full distribution normalization over vocab via Predictor.distribution.
    pred = m.predict(x)
    dist = Predictor.distribution(pred, x)
    assert dist.shape == (2, 7, 32)
    assert torch.allclose(dist.sum(dim=-1), torch.ones((2, 7)), atol=1e-5)

    # End-to-end forward loss backward updates backbone, readout, basis_a/b/c, and selector.
    loss = m(x, y).mean()
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None, f"missing grad for {mode}:{name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad for {mode}:{name}"
    assert m.tok_emb.weight.grad.abs().sum() > 0
    assert m.basis_a.weight.grad.abs().sum() > 0
    assert m.basis_b.weight.grad.abs().sum() > 0
    assert m.basis_c.grad.abs().sum() > 0
    if hasattr(m, "basis_token"):
        assert m.basis_token.weight.grad.abs().sum() > 0
    if hasattr(m, "basis_pool"):
        assert m.basis_pool.weight.grad.abs().sum() > 0
    if hasattr(m, "basis_dist"):
        assert m.basis_dist.grad[:7].abs().sum() > 0

    # Isolated gate gradient into tok_emb for context-based selectors (detached h).
    if mode in ("pool", "learn", "mix"):
        m.zero_grad(set_to_none=True)
        h_det = m.encode(x).detach()
        m.zero_grad(set_to_none=True)
        g = m.gate(x, h_det)
        assert g is not None
        weights = torch.tensor([1.0, -0.5, 0.25, -0.75])
        (g * weights).sum().backward()
        assert m.tok_emb.weight.grad is not None and m.tok_emb.weight.grad.abs().sum() > 0
        assert m.basis_pool.weight.grad is not None and m.basis_pool.weight.grad.abs().sum() > 0


def test_cpu_bf16_autocast_and_empty_boundaries() -> None:
    x, y = _sample_xy(bsz=2, seq_len=6, vocab=32)
    m = Basis("basis_4_mix_past1", vocab=32, dim=32, layers=1, heads=4, span=16, rank=16)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        pred = m.predict(x)
        dist = Predictor.distribution(pred, x)
        assert torch.allclose(dist.sum(dim=-1), torch.ones((2, 6)), atol=1e-4)
        loss = m(x, y).mean()

    assert torch.isfinite(loss)
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad BF16 grad on {name}"

    # T=1 and T=0 boundaries.
    base1, _, _ = m.predict(x[:, :1])
    assert base1.shape == (2, 1, 32)
    assert torch.allclose(base1.exp().sum(dim=-1), torch.ones((2, 1)), atol=1e-5)

    empty_x = torch.empty((2, 0), dtype=torch.long)
    empty_h = torch.empty((2, 0, 32))
    g0 = m.gate(empty_x, empty_h)
    assert g0 is not None and g0.shape == (2, 0, 4)
    assert m.residual(empty_h, empty_x).shape == (2, 0, 32)
