from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from phrase import Phrase


def _ref_rms(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)


def test_buffers_no_params_rng_isolation_and_repeated_calibration():
    D, V, bins = 12, 32, 256
    cpu_rng_before = torch.get_rng_state()
    cuda_rng_before = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    m1 = Phrase(D, V, kind="pair", history="mask", seed=317, bins=bins)
    assert torch.equal(torch.get_rng_state(), cpu_rng_before)
    if cuda_rng_before is not None:
        assert all(
            torch.equal(a, b) for a, b in zip(torch.cuda.get_rng_state_all(), cuda_rng_before)
        )

    assert list(m1.parameters()) == []
    assert set(m1.state_dict().keys()) == {"left", "right", "seen"}
    assert m1.left.shape == (D, D) and m1.right.shape == (D, D)
    assert m1.seen.shape == (bins,) and m1.seen.dtype == torch.bool
    assert not m1.seen.any()

    eye = torch.eye(D, dtype=torch.float32)
    torch.testing.assert_close(m1.left.T @ m1.left, eye, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(m1.right.T @ m1.right, eye, rtol=1e-5, atol=1e-5)
    assert not torch.allclose(m1.left, m1.right)

    m2 = Phrase(D, V, kind="pair", history="mask", seed=317, bins=bins)
    m3 = Phrase(D, V, kind="pair", history="mask", seed=318, bins=bins)
    assert torch.equal(m1.left, m2.left) and torch.equal(m1.right, m2.right)
    assert not torch.allclose(m1.left, m3.left)

    # T=1 calibrate adds NO dummy pair for pair/sum/self, but DOES add token for word
    m1.calibrate(torch.tensor([[5], [7]], dtype=torch.int64))
    assert not m1.seen.any()

    m_word = Phrase(D, V, kind="word", history="mask", seed=317, bins=bins)
    m_word.calibrate(torch.tensor([[5], [7]], dtype=torch.int64))
    assert int(m_word.seen.sum().item()) == 2
    assert m_word.seen[5].item() and m_word.seen[7].item()

    # Repeated calibration unions keys monotonically and is idempotent; forward never mutates seen
    batch1 = torch.tensor([[1, 2, 3]], dtype=torch.int64)
    batch2 = torch.tensor([[3, 4]], dtype=torch.int64)
    m1.calibrate(batch1)
    snap1 = m1.seen.clone()
    assert int(snap1.sum().item()) == 2  # (1,2) and (2,3)
    m1.calibrate(batch1)
    assert torch.equal(m1.seen, snap1)
    m1.calibrate(batch2)
    assert int(m1.seen.sum().item()) == 3  # adds (3,4)
    snap2 = m1.seen.clone()

    tok = torch.randn(1, 3, D)
    cpu_mid = torch.get_rng_state()
    _ = m1(tok, torch.tensor([[9, 10, 11]], dtype=torch.int64))
    assert torch.equal(m1.seen, snap2)
    assert torch.equal(torch.get_rng_state(), cpu_mid)


def test_manual_all_kinds_histories_unit_norm_and_t1():
    torch.manual_seed(23)
    B, T, D, V, bins = 2, 5, 10, 20, 512
    tok = torch.randn(B, T, D, dtype=torch.float64)
    cal_ids = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64)
    ids = torch.tensor([[1, 2, 5, 6, 1], [4, 2, 3, 1, 5]], dtype=torch.int64)

    for kind in ("pair", "sum", "self", "word"):
        for history in ("mask", "allow", "reverse"):
            m = Phrase(D, V, kind=kind, history=history, seed=317, bins=bins).double()
            m.calibrate(cal_ids)

            out = m(tok, ids)
            assert out.shape == (B, T, D) and out.dtype == torch.float64

            # Independent manual reference
            r_tok = _ref_rms(tok)
            a = r_tok @ m.left
            b = r_tok @ m.right
            z_ref = torch.zeros_like(tok)
            if kind == "word":
                z_ref = r_tok
            else:
                for t in range(1, T):
                    if kind == "pair":
                        z_ref[:, t] = a[:, t] * b[:, t - 1]
                    elif kind == "sum":
                        z_ref[:, t] = a[:, t] + b[:, t - 1]
                    else:
                        z_ref[:, t] = a[:, t] * b[:, t]
            u_ref = _ref_rms(z_ref) / math.sqrt(D)

            seen_ref = set()
            if kind == "word":
                for row in cal_ids.tolist():
                    for val in row:
                        seen_ref.add(val % bins)
            else:
                for row in cal_ids.tolist():
                    for t in range(1, len(row)):
                        seen_ref.add((row[t - 1] * V + row[t]) % bins)

            out_ref = u_ref.clone()
            for bi in range(B):
                for ti in range(T):
                    if kind != "word" and ti == 0:
                        out_ref[bi, ti] = 0.0
                        continue
                    key = (int(ids[bi, ti]) % bins) if kind == "word" else ((int(ids[bi, ti - 1]) * V + int(ids[bi, ti])) % bins)
                    is_seen = key in seen_ref
                    if (history == "mask" and is_seen) or (history == "reverse" and not is_seen):
                        out_ref[bi, ti] = 0.0

            torch.testing.assert_close(out, out_ref, rtol=1e-12, atol=1e-12)

            # Check unit norm on active non-zero vectors
            norms = out.norm(dim=-1)
            active = norms > 0.1
            if active.any():
                torch.testing.assert_close(
                    norms[active], torch.ones_like(norms[active]), rtol=1e-4, atol=1e-4
                )

            # T=1 edge case
            out_t1 = m(tok[:, :1], ids[:, :1])
            assert out_t1.shape == (B, 1, D)
            if kind != "word":
                assert torch.equal(out_t1, torch.zeros_like(out_t1))
            else:
                torch.testing.assert_close(out_t1, out[:, :1], rtol=1e-12, atol=1e-12)

        # Exact zero vector input -> exact zero output and finite gradients
        m_z = Phrase(D, V, kind=kind, history="allow", seed=317, bins=bins).double()
        tok_zero = torch.zeros(B, T, D, dtype=torch.float64, requires_grad=True)
        out_z = m_z(tok_zero, ids)
        assert torch.equal(out_z, torch.zeros_like(tok_zero))
        out_z.sum().backward()
        assert tok_zero.grad is not None and torch.isfinite(tok_zero.grad).all()


def test_seen_words_novel_pair_and_no_cross_row_contamination():
    torch.manual_seed(41)
    D, V, bins = 12, 30, 1024
    # Calibrate on rows [[1, 2], [3, 4]]: ONLY pairs (1,2) and (3,4) are seen!
    # Cross-row boundary (2,3) and novel pairs of seen words (1,4), (3,2), (2,1) must NOT be seen.
    cal = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64)
    # Test sequences: [1,2] seen, [3,4] seen, [2,3] cross-row unseen, [1,4] novel unseen, [2,1] reversed unseen
    test_ids = torch.tensor([[1, 2], [3, 4], [2, 3], [1, 4], [2, 1]], dtype=torch.int64)
    tok = torch.randn(5, 2, D, dtype=torch.float64)

    for kind in ("pair", "sum", "self"):
        m_mask = Phrase(D, V, kind=kind, history="mask", seed=317, bins=bins).double()
        m_rev = Phrase(D, V, kind=kind, history="reverse", seed=317, bins=bins).double()
        m_all = Phrase(D, V, kind=kind, history="allow", seed=317, bins=bins).double()
        m_mask.calibrate(cal)
        m_rev.calibrate(cal)
        m_all.calibrate(cal)

        o_mask = m_mask(tok, test_ids)
        o_rev = m_rev(tok, test_ids)
        o_all = m_all(tok, test_ids)

        # Position 0 is always 0
        assert torch.equal(o_mask[:, 0], torch.zeros(5, D, dtype=torch.float64))
        assert torch.equal(o_rev[:, 0], torch.zeros(5, D, dtype=torch.float64))
        assert torch.equal(o_all[:, 0], torch.zeros(5, D, dtype=torch.float64))

        # Seen pairs (rows 0, 1): zeroed by mask, kept by reverse
        assert torch.equal(o_mask[:2, 1], torch.zeros(2, D, dtype=torch.float64))
        torch.testing.assert_close(o_rev[:2, 1], o_all[:2, 1], rtol=1e-12, atol=1e-12)
        assert (o_rev[:2, 1].norm(dim=-1) > 0.99).all()

        # Cross-row (row 2) and novel pairs of seen words (rows 3, 4): kept by mask, zeroed by reverse
        torch.testing.assert_close(o_mask[2:, 1], o_all[2:, 1], rtol=1e-12, atol=1e-12)
        assert (o_mask[2:, 1].norm(dim=-1) > 0.99).all()
        assert torch.equal(o_rev[2:, 1], torch.zeros(3, D, dtype=torch.float64))

    # Hash collision with tiny bins=4 drops colliding unseen pair under history='mask'
    m_col = Phrase(D, V, kind="pair", history="mask", seed=317, bins=4).double()
    m_col.calibrate(torch.tensor([[0, 1]], dtype=torch.int64))  # bin (0*30 + 1) % 4 = 1
    # Unseen pair (0, 5) collides into bin (0*30 + 5) % 4 = 1 -> masked to 0
    o_col = m_col(tok[:1], torch.tensor([[0, 5]], dtype=torch.int64))
    assert torch.equal(o_col[:, 1], torch.zeros(1, D, dtype=torch.float64))


def test_prefix_causality_forward_and_backward():
    torch.manual_seed(59)
    B, T_full, D, V = 2, 8, 8, 25
    tok = torch.randn(B, T_full, D, dtype=torch.float64)
    ids = torch.randint(0, V, (B, T_full), dtype=torch.int64)
    cal = torch.randint(0, V, (3, 4), dtype=torch.int64)

    for kind in ("pair", "sum", "self", "word"):
        for history in ("mask", "allow", "reverse"):
            m = Phrase(D, V, kind=kind, history=history, seed=317, bins=256).double()
            m.calibrate(cal)
            out_full = m(tok, ids)

            for t1 in (1, 2, 4, 7):
                out_pre = m(tok[:, :t1], ids[:, :t1])
                torch.testing.assert_close(out_pre, out_full[:, :t1], rtol=1e-12, atol=1e-12)

                tok_p = tok.clone()
                ids_p = ids.clone()
                tok_p[:, t1:] += 4.0
                ids_p[:, t1:] = (ids_p[:, t1:] + 3) % V
                out_p = m(tok_p, ids_p)
                torch.testing.assert_close(out_p[:, :t1], out_full[:, :t1], rtol=0.0, atol=0.0)

            tok_g = tok.clone().requires_grad_(True)
            m(tok_g, ids)[:, :3].square().sum().backward()
            assert torch.equal(tok_g.grad[:, 3:], torch.zeros_like(tok_g.grad[:, 3:]))


def test_double_gradcheck_and_bf16_autocast():
    torch.manual_seed(73)
    B, T, D, V = 1, 5, 6, 20
    cal = torch.tensor([[1, 2, 3]], dtype=torch.int64)
    ids = torch.tensor([[1, 2, 4, 2, 3]], dtype=torch.int64)  # mixes seen (1,2),(2,3) and unseen (2,4),(4,2)

    for kind in ("pair", "sum", "self", "word"):
        for history in ("mask", "allow", "reverse"):
            m64 = Phrase(D, V, kind=kind, history=history, seed=317, bins=256).double()
            m64.calibrate(cal)
            tok64 = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
            assert torch.autograd.gradcheck(
                lambda t: m64(t, ids), (tok64,), eps=1e-6, atol=1e-5, rtol=1e-4
            )

    # CPU BF16 autocast: FP32 tok matches non-autocast FP32; BF16 tok keeps BF16 dtype & finite grads
    tok32 = torch.randn(2, T, 10)
    ids2 = ids.expand(2, T).clone()
    for kind in ("pair", "sum", "self", "word"):
        m = Phrase(10, V, kind=kind, history="mask", seed=317, bins=256)
        m.calibrate(cal)
        ref32 = m(tok32, ids2)

        t32_g = tok32.clone().requires_grad_(True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out_f32 = m(t32_g, ids2)
            loss_f32 = out_f32.square().mean()
        assert out_f32.dtype == torch.float32
        torch.testing.assert_close(out_f32, ref32, rtol=1e-6, atol=1e-6)
        loss_f32.backward()
        assert t32_g.grad is not None and torch.isfinite(t32_g.grad).all()

        tbf_g = tok32.to(dtype=torch.bfloat16).clone().requires_grad_(True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out_bf = m(tbf_g, ids2)
            loss_bf = out_bf.float().square().mean()
        assert out_bf.dtype == torch.bfloat16
        torch.testing.assert_close(out_bf.float(), ref32, rtol=3e-2, atol=3e-2)
        loss_bf.backward()
        assert tbf_g.grad is not None and torch.isfinite(tbf_g.grad).all()


def test_invalid_arguments():
    with pytest.raises(ValueError):
        Phrase(0, 10)
    with pytest.raises(ValueError):
        Phrase(8, 0)
    with pytest.raises(ValueError):
        Phrase(8, 10, kind="bad")
    with pytest.raises(ValueError):
        Phrase(8, 10, history="bad")
    with pytest.raises(ValueError):
        Phrase(8, 10, seed=-1)
    with pytest.raises(ValueError):
        Phrase(8, 10, bins=0)

    m = Phrase(8, 10)
    with pytest.raises(ValueError):
        m.calibrate(torch.tensor([1, 2], dtype=torch.int64))
    with pytest.raises(TypeError):
        m.calibrate(torch.tensor([[1, 2]], dtype=torch.int32))
    with pytest.raises(ValueError):
        m(torch.randn(1, 3, 7), torch.zeros(1, 3, dtype=torch.int64))
    with pytest.raises(ValueError):
        m(torch.randn(1, 3, 8), torch.zeros(1, 2, dtype=torch.int64))


if __name__ == "__main__":
    test_buffers_no_params_rng_isolation_and_repeated_calibration()
    test_manual_all_kinds_histories_unit_norm_and_t1()
    test_seen_words_novel_pair_and_no_cross_row_contamination()
    test_prefix_causality_forward_and_backward()
    test_double_gradcheck_and_bf16_autocast()
    test_invalid_arguments()
    print("All phrase tests passed.")
