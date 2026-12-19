from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from block_bias import prior


def _ref_prior(
    q: torch.Tensor,
    k: torch.Tensor,
    T: int,
    stride: int,
    *,
    gain: float = 1.0,
    mode: str = "causal",
) -> torch.Tensor:
    """Explicit elementwise loop reference in float64."""
    B, H, _, D = q.shape
    qf = q.to(torch.float64)
    kf = k.to(torch.float64)
    inv_sqrt_d = 1.0 / math.sqrt(D)
    out = torch.empty((B, H, T, T), dtype=torch.float64, device=q.device)
    for b in range(B):
        for h in range(H):
            for i in range(T):
                u = (i + 1) // stride - 1
                for j in range(T):
                    if j > i:
                        out[b, h, i, j] = float("-inf")
                        continue
                    v = j // stride
                    if mode == "same":
                        val = 0.0
                    elif mode == "causal":
                        if v <= u:
                            val = gain * float(torch.dot(qf[b, h, u], kf[b, h, v])) * inv_sqrt_d
                        else:
                            val = 0.0
                    elif mode == "opposite":
                        if v <= u:
                            val = -gain * float(torch.dot(qf[b, h, u], kf[b, h, v])) * inv_sqrt_d
                        else:
                            val = 0.0
                    elif mode == "previous":
                        if v <= u and v > 0:
                            val = gain * float(torch.dot(qf[b, h, u], kf[b, h, v - 1])) * inv_sqrt_d
                        else:
                            val = 0.0
                    elif mode == "past_query":
                        if v <= u and u > 0:
                            val = gain * float(torch.dot(qf[b, h, u - 1], kf[b, h, v])) * inv_sqrt_d
                        else:
                            val = 0.0
                    else:
                        raise AssertionError(f"Unexpected mode {mode}")
                    out[b, h, i, j] = val
    return out


def test_all_modes_elementwise_loop_reference_and_boundaries():
    torch.manual_seed(17)
    modes = ("causal", "previous", "past_query", "same", "opposite")
    configs = [
        (1, 1),   # T=1, single completed block
        (1, 4),   # T=1 < stride, no completed block
        (3, 4),   # T < stride, multi-token, no completed block
        (4, 4),   # J=1 exact, no previous block
        (6, 3),   # J=2 exact multiple
        (7, 3),   # J=3 non-multiple, incomplete last block
        (10, 4),  # J=3 non-multiple
    ]

    for T, stride in configs:
        J = math.ceil(T / stride)
        B, H, D = 2, 3, 5
        q = torch.randn(B, H, J, D, dtype=torch.float64)
        k = torch.randn(B, H, J, D, dtype=torch.float64)
        idx = torch.arange(T)
        legal = idx[:, None] >= idx[None, :]
        future = ~legal

        for gain in (1.3, -0.7, 0.0):
            results = {}
            for mode in modes:
                got = prior(q, k, T, stride, gain=gain, mode=mode)
                ref = _ref_prior(q, k, T, stride, gain=gain, mode=mode)
                assert got.shape == (B, H, T, T)
                assert got.dtype == torch.float64
                if future.any():
                    assert torch.isneginf(got[..., future]).all()
                torch.testing.assert_close(got[..., legal], ref[..., legal], rtol=1e-12, atol=1e-12)
                results[mode] = got

            # opposite is exact negation of causal on legal positions; future remains -inf
            torch.testing.assert_close(
                results["opposite"][..., legal],
                -results["causal"][..., legal],
                rtol=1e-12,
                atol=1e-12,
            )
            # same is zero on all legal positions
            assert torch.equal(
                results["same"][..., legal],
                torch.zeros_like(results["same"][..., legal]),
            )


def test_prefix_causality_and_per_row_legal_weighted_backward():
    torch.manual_seed(31)
    modes = ("causal", "previous", "past_query", "same", "opposite")

    for T, stride in ((3, 4), (7, 3), (8, 4)):
        J = math.ceil(T / stride)
        B, H, D = 2, 2, 4
        q0 = torch.randn(B, H, J, D, dtype=torch.float64)
        k0 = torch.randn(B, H, J, D, dtype=torch.float64)
        idx = torch.arange(T)
        legal = idx[:, None] >= idx[None, :]

        for mode in modes:
            # 1) Every query row i: weighted sum over legal entries j <= i gives zero grad for all blocks > u(i)
            for i in range(T):
                u = (i + 1) // stride - 1
                q = q0.clone().requires_grad_(True)
                k = k0.clone().requires_grad_(True)
                out = prior(q, k, T, stride, gain=1.25, mode=mode)
                assert out.requires_grad is True

                w_row = torch.randn(B, H, i + 1, dtype=torch.float64)
                loss = (out[:, :, i, : i + 1] * w_row).sum()
                loss.backward()

                assert q.grad is not None and k.grad is not None
                assert torch.isfinite(q.grad).all() and torch.isfinite(k.grad).all()
                if u + 1 < J:
                    assert torch.equal(
                        q.grad[:, :, u + 1 :, :],
                        torch.zeros_like(q.grad[:, :, u + 1 :, :]),
                    )
                    assert torch.equal(
                        k.grad[:, :, u + 1 :, :],
                        torch.zeros_like(k.grad[:, :, u + 1 :, :]),
                    )
                if mode == "same":
                    assert torch.equal(q.grad, torch.zeros_like(q))
                    assert torch.equal(k.grad, torch.zeros_like(k))

                # Forward prefix invariance to perturbing all blocks > u(i)
                if u + 1 < J:
                    q_p = q0.clone()
                    k_p = k0.clone()
                    q_p[:, :, u + 1 :, :] += 10.0
                    k_p[:, :, u + 1 :, :] -= 7.5
                    out_p = prior(q_p, k_p, T, stride, gain=1.25, mode=mode)
                    pre_legal = idx[: i + 1, None] >= idx[None, : i + 1]
                    torch.testing.assert_close(
                        out_p[:, :, : i + 1, : i + 1][..., pre_legal],
                        out.detach()[:, :, : i + 1, : i + 1][..., pre_legal],
                        rtol=0.0,
                        atol=0.0,
                    )

            # 2) Full legal-entry weighted backward matches double-precision gradcheck
            q_gc = q0.clone().requires_grad_(True)
            k_gc = k0.clone().requires_grad_(True)
            w_all = torch.randn(B, H, int(legal.sum().item()), dtype=torch.float64)
            assert torch.autograd.gradcheck(
                lambda q_, k_: (prior(q_, k_, T, stride, gain=0.9, mode=mode)[..., legal] * w_all).sum(),
                (q_gc, k_gc),
                eps=1e-6,
                atol=1e-6,
                rtol=1e-5,
            )


def test_dtypes_autocast_and_sdpa_end_to_end():
    torch.manual_seed(59)
    B, H, T, stride, D, d_dec = 2, 3, 7, 3, 6, 8
    J = math.ceil(T / stride)  # 3 (block 2 incomplete)
    idx = torch.arange(T)
    legal = idx[:, None] >= idx[None, :]

    # Dtype alignment (bf16, float32, float64) and CPU bf16 autocast behavior
    q32 = torch.randn(B, H, J, D, dtype=torch.float32)
    k32 = torch.randn(B, H, J, D, dtype=torch.float32)

    out64 = prior(q32.double(), k32.double(), T, stride, gain=1.1, mode="causal")
    assert out64.dtype == torch.float64

    out32 = prior(q32, k32, T, stride, gain=1.1, mode="causal")
    assert out32.dtype == torch.float32

    out_bf = prior(q32.bfloat16(), k32.bfloat16(), T, stride, gain=1.1, mode="causal")
    assert out_bf.dtype == torch.bfloat16
    torch.testing.assert_close(out_bf[..., legal].float(), out32[..., legal], rtol=3e-2, atol=3e-2)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_ac_32 = prior(q32, k32, T, stride, gain=1.1, mode="causal")
        out_ac_bf = prior(q32.bfloat16(), k32.bfloat16(), T, stride, gain=1.1, mode="causal")
    assert out_ac_32.dtype == torch.float32
    assert out_ac_bf.dtype == torch.bfloat16
    torch.testing.assert_close(out_ac_32[..., legal], out32[..., legal], rtol=3e-2, atol=3e-2)

    # End-to-end SDPA forward & backward comparison against manual attention across all modes
    for T_cur, stride_cur in ((7, 3), (2, 4)):
        J_cur = math.ceil(T_cur / stride_cur)
        qd0 = torch.randn(B, H, T_cur, d_dec, dtype=torch.float64)
        kd0 = torch.randn(B, H, T_cur, d_dec, dtype=torch.float64)
        vd0 = torch.randn(B, H, T_cur, d_dec, dtype=torch.float64)
        qc0 = torch.randn(B, H, J_cur, D, dtype=torch.float64)
        kc0 = torch.randn(B, H, J_cur, D, dtype=torch.float64)
        w_out = torch.randn(B, H, T_cur, d_dec, dtype=torch.float64)

        for mode in ("causal", "previous", "past_query", "same", "opposite"):
            qd = qd0.clone().requires_grad_(True)
            kd = kd0.clone().requires_grad_(True)
            vd = vd0.clone().requires_grad_(True)
            qc = qc0.clone().requires_grad_(True)
            kc = kc0.clone().requires_grad_(True)

            bias = prior(qc, kc, T_cur, stride_cur, gain=0.8, mode=mode)
            y_sdpa = F.scaled_dot_product_attention(qd, kd, vd, attn_mask=bias, is_causal=False)
            (y_sdpa * w_out).sum().backward()

            # Manual reference attention & backward
            qd_r = qd0.clone().requires_grad_(True)
            kd_r = kd0.clone().requires_grad_(True)
            vd_r = vd0.clone().requires_grad_(True)
            qc_r = qc0.clone().requires_grad_(True)
            kc_r = kc0.clone().requires_grad_(True)

            bias_r = prior(qc_r, kc_r, T_cur, stride_cur, gain=0.8, mode=mode)
            logits_r = torch.matmul(qd_r, kd_r.transpose(-1, -2)) / math.sqrt(d_dec) + bias_r
            y_ref = torch.matmul(torch.softmax(logits_r, dim=-1), vd_r)
            (y_ref * w_out).sum().backward()

            torch.testing.assert_close(y_sdpa, y_ref, rtol=1e-11, atol=1e-11)
            for got_g, ref_g in (
                (qd.grad, qd_r.grad),
                (kd.grad, kd_r.grad),
                (vd.grad, vd_r.grad),
                (qc.grad, qc_r.grad),
                (kc.grad, kc_r.grad),
            ):
                assert got_g is not None and ref_g is not None
                torch.testing.assert_close(got_g, ref_g, rtol=1e-10, atol=1e-10)

            # Last block is incomplete for both (7, 3) and (2, 4) -> strictly zero gradient
            assert torch.equal(qc.grad[:, :, -1, :], torch.zeros_like(qc.grad[:, :, -1, :]))
            assert torch.equal(kc.grad[:, :, -1, :], torch.zeros_like(kc.grad[:, :, -1, :]))

            if mode == "same":
                y_plain = F.scaled_dot_product_attention(qd0, kd0, vd0, is_causal=True)
                torch.testing.assert_close(y_sdpa.detach(), y_plain, rtol=1e-11, atol=1e-11)
                assert torch.equal(qc.grad, torch.zeros_like(qc))
                assert torch.equal(kc.grad, torch.zeros_like(kc))

    # End-to-end BF16 SDPA under CPU autocast
    qd_bf = torch.randn(B, H, T, d_dec, dtype=torch.bfloat16, requires_grad=True)
    kd_bf = torch.randn(B, H, T, d_dec, dtype=torch.bfloat16, requires_grad=True)
    vd_bf = torch.randn(B, H, T, d_dec, dtype=torch.bfloat16, requires_grad=True)
    qc_bf = torch.randn(B, H, J, D, dtype=torch.bfloat16, requires_grad=True)
    kc_bf = torch.randn(B, H, J, D, dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        b_bf = prior(qc_bf, kc_bf, T, stride, gain=0.8, mode="causal")
        y_bf = F.scaled_dot_product_attention(qd_bf, kd_bf, vd_bf, attn_mask=b_bf, is_causal=False)
        loss_bf = y_bf.float().square().mean()
    assert b_bf.dtype == torch.bfloat16
    loss_bf.backward()
    for t in (qd_bf, kd_bf, vd_bf, qc_bf, kc_bf):
        assert t.grad is not None and torch.isfinite(t.grad).all()
    assert torch.equal(qc_bf.grad[:, :, -1, :], torch.zeros_like(qc_bf.grad[:, :, -1, :]))
    assert torch.equal(kc_bf.grad[:, :, -1, :], torch.zeros_like(kc_bf.grad[:, :, -1, :]))


def test_invalid_arguments():
    q = torch.randn(2, 2, 3, 4)
    k = torch.randn(2, 2, 3, 4)

    # T and stride
    with pytest.raises(ValueError):
        prior(q, k, 0, 3)
    with pytest.raises(ValueError):
        prior(q, k, -1, 3)
    with pytest.raises(ValueError):
        prior(q, k, True, 3)
    with pytest.raises(ValueError):
        prior(q, k, 7, 0)
    with pytest.raises(ValueError):
        prior(q, k, 7, False)

    # gain and mode
    with pytest.raises(ValueError):
        prior(q, k, 7, 3, gain=float("nan"))
    with pytest.raises(ValueError):
        prior(q, k, 7, 3, gain=float("inf"))
    with pytest.raises(ValueError):
        prior(q, k, 7, 3, gain=True)
    with pytest.raises(ValueError):
        prior(q, k, 7, 3, mode="bad")
    with pytest.raises(ValueError):
        prior(q, k, 7, 3, mode=None)

    # shapes and dtypes
    with pytest.raises(ValueError):
        prior(q, k, 6, 3)  # J=3 != ceil(6/3)=2
    with pytest.raises(ValueError):
        prior(q[:, :, :2, :], k, 7, 3)
    with pytest.raises(ValueError):
        prior(q.reshape(4, 3, 4), k.reshape(4, 3, 4), 7, 3)
    with pytest.raises(ValueError):
        prior(q, k.double(), 7, 3)
    with pytest.raises(TypeError):
        prior(torch.zeros(2, 2, 3, 4, dtype=torch.int64), torch.zeros(2, 2, 3, 4, dtype=torch.int64), 7, 3)
    with pytest.raises(ValueError):
        prior(torch.empty(0, 2, 3, 4), torch.empty(0, 2, 3, 4), 7, 3)


if __name__ == "__main__":
    test_all_modes_elementwise_loop_reference_and_boundaries()
    test_prefix_causality_and_per_row_legal_weighted_backward()
    test_dtypes_autocast_and_sdpa_end_to_end()
    test_invalid_arguments()
    print("All block_bias tests passed.")
