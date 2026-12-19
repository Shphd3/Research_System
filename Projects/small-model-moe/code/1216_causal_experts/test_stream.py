from __future__ import annotations

import pytest
import torch

from expert import Predictor
from stream import Decoder


def _make_model(arm: str, *, vocab: int = 24, dim: int = 32, layers: int = 2, heads: int = 4, span: int = 16, rank: int = 16) -> Predictor:
    m = Predictor(arm, vocab=vocab, dim=dim, layers=layers, heads=heads, span=span, rank=rank)
    g = torch.Generator().manual_seed(101)
    with torch.no_grad():
        if m.parts > 0:
            m.mem_slope.copy_(torch.randn(m.parts, generator=g) * 0.4 + 0.3)
            m.route_head.bias.copy_(torch.randn(m.parts + 1, generator=g) * 0.5)
        if m.grid:
            m.offsets.copy_(torch.randn(m.offsets.shape, generator=g) * 0.35)
        if m.feedback:
            m.gain.copy_(torch.full((m.parts,), 1.3))
            m.trust.copy_(torch.full((m.parts,), 0.8))
        if m.sharp:
            m.reliability.copy_(torch.full((m.parts,), 0.6))
    m.eval()
    return m


def _make_repeated_tokens(bsz: int, seq_len: int, seed: int = 7) -> torch.Tensor:
    # Restrict values to 0..7 so repeats happen frequently across lags 1..9.
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 8, (bsz, seq_len), generator=g, dtype=torch.long)


@pytest.mark.parametrize("arm", ["dense", "one", "grid1", "gridpast1"])
@pytest.mark.parametrize("batch_size", [1, 3])
def test_step_by_step_matches_full_predictor(arm: str, batch_size: int) -> None:
    m = _make_model(arm)
    x = _make_repeated_tokens(batch_size, seq_len=14, seed=11 + batch_size)

    with torch.no_grad():
        full_pred = m.predict(x)
        full_base, full_gate, full_addr = full_pred

    dec = Decoder(m, batch_size=batch_size, bias=0.0)
    for t in range(x.shape[1]):
        p, gate, addr, public = dec.step(x[:, t])
        L = t + 1
        assert p.shape == (batch_size, m.vocab) and p.dtype == torch.float32
        assert public.shape == (batch_size, m.vocab) and public.dtype == torch.float32
        assert gate.shape == (batch_size, 1 + m.parts) and gate.dtype == torch.float32
        assert addr.shape == (batch_size, m.parts, L) and addr.dtype == torch.float32

        assert torch.allclose(p.sum(dim=-1), torch.ones(batch_size), atol=1e-5)
        assert torch.allclose(public.sum(dim=-1), torch.ones(batch_size), atol=1e-5)
        assert torch.allclose(gate.sum(dim=-1), torch.ones(batch_size), atol=1e-6)

        exp_public = full_base[:, t].exp()
        assert torch.allclose(public, exp_public, atol=1e-5)

        pos = torch.full((batch_size,), t, dtype=torch.long)
        exp_p = Predictor.distribution(full_pred, x, pos=pos)[:, 0, :]
        assert torch.allclose(p, exp_p, atol=1e-5)

        if m.parts == 0:
            assert torch.equal(gate, torch.ones((batch_size, 1)))
        else:
            assert full_gate is not None and full_addr is not None
            assert torch.allclose(gate, full_gate[:, t], atol=1e-5)
            assert torch.allclose(addr, full_addr[:, :, t, :L], atol=1e-5)


@pytest.mark.parametrize("arm", ["one", "gridpast1"])
@pytest.mark.parametrize("bias", [1.75, -1.25])
def test_bias_log_odds_matches_exact_formula(arm: str, bias: float) -> None:
    m = _make_model(arm)
    x = _make_repeated_tokens(2, seq_len=12, seed=23)

    with torch.no_grad():
        full_base, full_gate, full_addr = m.predict(x)
        assert full_gate is not None and full_addr is not None

    dec = Decoder(m, batch_size=2, bias=bias)
    dec_zero = Decoder(m, batch_size=2, bias=0.0)

    for t in range(x.shape[1]):
        p, gate, addr, public = dec.step(x[:, t])
        _, gate0, _, _ = dec_zero.step(x[:, t])
        L = t + 1

        # Shifting readout log-odds by bias transforms gate via softmax(log(gate0) + [0, bias]).
        shift = torch.tensor([0.0] + [bias] * m.parts)
        exp_gate = torch.softmax(full_gate[:, t].clamp_min(1e-35).log() + shift, dim=-1)
        assert torch.allclose(gate, exp_gate, atol=1e-5)

        weight = (full_addr[:, :, t, :L] * exp_gate[:, 1:].unsqueeze(-1)).sum(dim=1)
        exp_p = (exp_gate[:, :1] * public).scatter_add(-1, x[:, :L], weight)
        assert torch.allclose(p, exp_p, atol=1e-5)
        if bias > 0:
            assert (gate[:, 1] > gate0[:, 1]).all()
        else:
            assert (gate[:, 1] < gate0[:, 1]).all()


def test_reset_span_limit_cache_bytes_trusted_and_errors() -> None:
    m_dense = _make_model("dense", span=6)
    m_one = _make_model("one", span=6)
    m_gp = _make_model("gridpast1", span=6)

    d_dense = Decoder(m_dense, batch_size=2)
    d_one = Decoder(m_one, batch_size=2)
    d_gp = Decoder(m_gp, batch_size=2)

    # cache_bytes() counts only cache tensors and grows from dense -> one -> gridpast1.
    assert d_dense.cache_bytes() > 0
    assert d_dense.cache_bytes() < d_one.cache_bytes() < d_gp.cache_bytes()

    # Exact reset reproducibility and span overflow protection.
    x = _make_repeated_tokens(2, seq_len=6, seed=31)
    first_pass = [d_gp.step(x[:, t]) for t in range(6)]
    with pytest.raises(ValueError):
        d_gp.step(x[:, 0])  # length 7 > span 6

    d_gp.reset()
    assert d_gp.pos == 0
    second_pass = [d_gp.step(x[:, t]) for t in range(6)]
    for (p1, g1, a1, pub1), (p2, g2, a2, pub2) in zip(first_pass, second_pass):
        assert torch.equal(p1, p2)
        assert torch.equal(g1, g2)
        assert torch.equal(a1, a2)
        assert torch.equal(pub1, pub2)

    # trusted_inputs=True path executes cleanly.
    m_gp.trusted_inputs = True
    d_gp.reset()
    p_t, _, _, _ = d_gp.step(x[:, 0])
    assert torch.equal(p_t, first_pass[0][0])
    m_gp.trusted_inputs = False

    # Training mode rejected in __init__ and step().
    m_gp.train()
    with pytest.raises(RuntimeError):
        Decoder(m_gp, batch_size=2)
    with pytest.raises(RuntimeError):
        d_gp.step(x[:, 1])
    m_gp.eval()

    # Exact Predictor type required (subclasses rejected).
    class _SubPredictor(Predictor):
        pass

    sub = _SubPredictor("dense", vocab=24, dim=32, layers=1, heads=4, span=8, rank=16)
    sub.eval()
    with pytest.raises(TypeError):
        Decoder(sub, batch_size=2)

    # Unsupported arms rejected.
    for bad_arm in ("four", "past1", "local1", "grid"):
        bad_m = Predictor(bad_arm, vocab=24, dim=32, layers=1, heads=4, span=8, rank=16)
        bad_m.eval()
        with pytest.raises(ValueError):
            Decoder(bad_m, batch_size=2)

    # Invalid batch_size, bias, token shape/dtype/range.
    with pytest.raises(ValueError):
        Decoder(m_dense, batch_size=0)
    with pytest.raises(ValueError):
        Decoder(m_dense, batch_size=2, bias=float("nan"))
    d_dense.reset()
    with pytest.raises(ValueError):
        d_dense.step(torch.zeros((3,), dtype=torch.long))
    with pytest.raises(TypeError):
        d_dense.step(torch.zeros((2,), dtype=torch.float32))
    with pytest.raises(ValueError):
        d_dense.step(torch.tensor([0, m_dense.vocab], dtype=torch.long))


def test_bf16_autocast_cpu_and_optional_gpu() -> None:
    m = _make_model("gridpast1", span=16)
    x = _make_repeated_tokens(2, seq_len=12, seed=41)

    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        full_pred = m.predict(x)
        dec = Decoder(m, batch_size=2, bias=0.0)
        for t in range(x.shape[1]):
            p, gate, addr, public = dec.step(x[:, t])
            pos = torch.full((2,), t, dtype=torch.long)
            exp_p = Predictor.distribution(full_pred, x, pos=pos)[:, 0, :]
            assert torch.allclose(p.sum(dim=-1), torch.ones(2), atol=1e-4)
            assert torch.allclose(p, exp_p, atol=2e-2)
            assert torch.allclose(gate, full_pred[1][:, t], atol=2e-2)
            assert torch.allclose(addr, full_pred[2][:, :, t, : t + 1], atol=2e-2)

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        m_gpu = _make_model("gridpast1", span=16).cuda()
        m_gpu.trusted_inputs = True
        x_gpu = x.cuda()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            full_gpu = m_gpu.predict(x_gpu)
            dec_gpu = Decoder(m_gpu, batch_size=2, bias=0.0)
            for t in range(x_gpu.shape[1]):
                p, gate, addr, _ = dec_gpu.step(x_gpu[:, t])
                pos = torch.full((2,), t, dtype=torch.long, device=x_gpu.device)
                exp_p = Predictor.distribution(full_gpu, x_gpu, pos=pos)[:, 0, :]
                assert torch.allclose(p.sum(dim=-1), torch.ones(2, device=x_gpu.device), atol=1e-4)
                assert torch.allclose(p, exp_p, atol=2e-2)
                assert torch.allclose(gate, full_gpu[1][:, t], atol=2e-2)
                assert torch.allclose(addr, full_gpu[2][:, :, t, : t + 1], atol=2e-2)
