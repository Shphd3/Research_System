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

from revised_value import delayed


def _ref_delayed(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mature: torch.Tensor,
    lag: int,
) -> torch.Tensor:
    """Explicit elementwise loop reference in float64."""
    B, H, T, D = q.shape
    Dv = v.shape[-1]
    inv_sqrt_d = 1.0 / math.sqrt(D)
    rows_b = []
    for b in range(B):
        rows_h = []
        for h in range(H):
            rows_i = []
            for i in range(T):
                logits = torch.stack(
                    [torch.dot(q[b, h, i], k[b, h, j]) * inv_sqrt_d for j in range(i + 1)]
                )
                probs = F.softmax(logits, dim=0)
                acc = torch.zeros(Dv, dtype=q.dtype, device=q.device)
                for j in range(i + 1):
                    src = mature[b, h, j] if (j + lag <= i) else v[b, h, j]
                    acc = acc + probs[j] * src
                rows_i.append(acc)
            rows_h.append(torch.stack(rows_i, dim=0))
        rows_b.append(torch.stack(rows_h, dim=0))
    return torch.stack(rows_b, dim=0)


def test_elementwise_reference_sdpa_consistency_and_edge_shapes():
    torch.manual_seed(13)
    # Covers T=1 (lag > T for lag=2), T=2 (lag == T), multi-head, Dv > D and Dv < D
    configs = [
        (2, 3, 1, 5, 7),
        (2, 2, 2, 4, 6),
        (2, 3, 6, 5, 9),
        (1, 4, 5, 8, 4),
    ]
    for B, H, T, D, Dv in configs:
        q = torch.randn(B, H, T, D, dtype=torch.float64)
        k = torch.randn(B, H, T, D, dtype=torch.float64)
        v = torch.randn(B, H, T, Dv, dtype=torch.float64)
        mature = torch.randn(B, H, T, Dv, dtype=torch.float64)
        sdpa_ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        for lag in (0, 1, 2):
            got = delayed(q, k, v, mature, lag=lag)
            ref = _ref_delayed(q, k, v, mature, lag=lag)
            assert got.shape == (B, H, T, Dv) and got.dtype == torch.float64
            torch.testing.assert_close(got, ref, rtol=1e-12, atol=1e-12)

            # When mature == v, output must match standard causal SDPA identically
            same = delayed(q, k, v, v, lag=lag)
            torch.testing.assert_close(same, sdpa_ref, rtol=1e-12, atol=1e-12)


def test_strict_causality_mature_lag_zero_grad_and_prefix_invariance():
    torch.manual_seed(29)
    B, H, T, D, Dv = 2, 3, 6, 5, 7
    q0 = torch.randn(B, H, T, D, dtype=torch.float64)
    k0 = torch.randn(B, H, T, D, dtype=torch.float64)
    v0 = torch.randn(B, H, T, Dv, dtype=torch.float64)
    m0 = torch.randn(B, H, T, Dv, dtype=torch.float64)

    for lag in (0, 1, 2):
        out_full = delayed(q0, k0, v0, m0, lag=lag)

        # Prefix truncation invariance across T=1, lag>T, lag==T, and longer prefixes
        for t1 in (1, 2, 3, 5):
            out_pre = delayed(
                q0[:, :, :t1], k0[:, :, :t1], v0[:, :, :t1], m0[:, :, :t1], lag=lag
            )
            torch.testing.assert_close(out_pre, out_full[:, :, :t1], rtol=1e-12, atol=1e-12)

        # Per-query strict causality for forward perturbation and exact zero backward gradient
        for i in range(T):
            q = q0.clone().requires_grad_(True)
            k = k0.clone().requires_grad_(True)
            v = v0.clone().requires_grad_(True)
            m = m0.clone().requires_grad_(True)

            out = delayed(q, k, v, m, lag=lag)
            w_i = torch.randn(B, H, Dv, dtype=torch.float64)
            (out[:, :, i, :] * w_i).sum().backward()

            # All mature[j] with j > i - lag must have strictly zero gradient
            first_blocked_m = max(0, i - lag + 1)
            assert m.grad is not None and torch.isfinite(m.grad).all()
            if first_blocked_m < T:
                assert torch.equal(
                    m.grad[:, :, first_blocked_m:, :],
                    torch.zeros_like(m.grad[:, :, first_blocked_m:, :]),
                )

            # Future k[j] (j > i) and future/matured v[j] have strictly zero gradient
            if i + 1 < T:
                assert torch.equal(k.grad[:, :, i + 1 :, :], torch.zeros_like(k.grad[:, :, i + 1 :, :]))
                if v.grad is not None:
                    assert torch.equal(v.grad[:, :, i + 1 :, :], torch.zeros_like(v.grad[:, :, i + 1 :, :]))
            if lag == 0:
                assert v.grad is None
            elif i - lag >= 0:
                assert torch.equal(
                    v.grad[:, :, : i - lag + 1, :],
                    torch.zeros_like(v.grad[:, :, : i - lag + 1, :]),
                )

            # Perturbing blocked mature[j > i - lag] and future q/k/v[j > i] leaves prefix [:i+1] bitwise identical
            qp, kp, vp, mp = q0.clone(), k0.clone(), v0.clone(), m0.clone()
            if i + 1 < T:
                qp[:, :, i + 1 :, :] += 100.0
                kp[:, :, i + 1 :, :] -= 80.0
                vp[:, :, i + 1 :, :] += 50.0
            if first_blocked_m < T:
                mp[:, :, first_blocked_m:, :] += 120.0
            out_p = delayed(qp, kp, vp, mp, lag=lag)
            torch.testing.assert_close(
                out_p[:, :, : i + 1, :], out_full[:, :, : i + 1, :], rtol=0.0, atol=0.0
            )


def test_double_gradcheck_and_backward_matches_reference():
    torch.manual_seed(47)
    for B, H, T, D, Dv in ((1, 2, 4, 4, 6), (1, 2, 1, 4, 6)):
        for lag in (0, 1, 2):
            q = torch.randn(B, H, T, D, dtype=torch.float64, requires_grad=True)
            k = torch.randn(B, H, T, D, dtype=torch.float64, requires_grad=True)
            v = torch.randn(B, H, T, Dv, dtype=torch.float64, requires_grad=True)
            m = torch.randn(B, H, T, Dv, dtype=torch.float64, requires_grad=True)

            assert torch.autograd.gradcheck(
                lambda q_, k_, v_, m_: delayed(q_, k_, v_, m_, lag=lag),
                (q, k, v, m),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-4,
            )

            # Exact gradient comparison against differentiable loop reference
            t_fast = [t.detach().clone().requires_grad_(True) for t in (q, k, v, m)]
            t_ref = [t.detach().clone().requires_grad_(True) for t in (q, k, v, m)]
            g_out = torch.randn(B, H, T, Dv, dtype=torch.float64)
            (delayed(*t_fast, lag=lag) * g_out).sum().backward()
            (_ref_delayed(*t_ref, lag=lag) * g_out).sum().backward()
            for tf, tr in zip(t_fast, t_ref):
                if tr.grad is None:
                    assert tf.grad is None or torch.equal(tf.grad, torch.zeros_like(tf))
                else:
                    torch.testing.assert_close(tf.grad, tr.grad, rtol=1e-11, atol=1e-11)


def test_bf16_and_autocast_dtypes_and_grads():
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        torch.manual_seed(61)
        B, H, T, D, Dv = 2, 3, 6, 6, 10
        q32 = torch.randn(B, H, T, D, device=dev, dtype=torch.float32)
        k32 = torch.randn(B, H, T, D, device=dev, dtype=torch.float32)
        v32 = torch.randn(B, H, T, Dv, device=dev, dtype=torch.float32)
        m32 = torch.randn(B, H, T, Dv, device=dev, dtype=torch.float32)

        for lag in (0, 1, 2):
            ref = delayed(q32, k32, v32, m32, lag=lag)

            # 1) Pure bfloat16 inputs (and under bf16 autocast) -> returns bfloat16, matches FP32 ref
            for use_ac in (False, True):
                tensors_bf = [t.bfloat16().clone().requires_grad_(True) for t in (q32, k32, v32, m32)]
                with torch.amp.autocast(device_type=dev, dtype=torch.bfloat16, enabled=use_ac):
                    out_bf = delayed(*tensors_bf, lag=lag)
                    loss_bf = out_bf.float().square().mean()
                assert out_bf.dtype == torch.bfloat16
                torch.testing.assert_close(out_bf.float(), ref, rtol=5e-2, atol=5e-2)
                loss_bf.backward()
                for idx, t in enumerate(tensors_bf):
                    if lag == 0 and idx == 2:
                        continue
                    assert t.grad is not None and torch.isfinite(t.grad).all()
                if lag > 0:
                    m_grad = tensors_bf[3].grad
                    assert torch.equal(
                        m_grad[:, :, T - lag :, :],
                        torch.zeros_like(m_grad[:, :, T - lag :, :]),
                    )

            # 2) Float32 inputs under bf16 autocast -> returns float32 (matches input dtype)
            tensors_32 = [t.clone().requires_grad_(True) for t in (q32, k32, v32, m32)]
            with torch.amp.autocast(device_type=dev, dtype=torch.bfloat16):
                out_32 = delayed(*tensors_32, lag=lag)
                loss_32 = out_32.square().mean()
            assert out_32.dtype == torch.float32
            torch.testing.assert_close(out_32, ref, rtol=5e-2, atol=5e-2)
            loss_32.backward()
            for idx, t in enumerate(tensors_32):
                if lag == 0 and idx == 2:
                    continue
                assert t.grad is not None and torch.isfinite(t.grad).all()


def test_invalid_arguments():
    q = torch.randn(2, 2, 4, 6)
    k = torch.randn(2, 2, 4, 6)
    v = torch.randn(2, 2, 4, 8)
    m = torch.randn(2, 2, 4, 8)

    for bad_lag in (-1, 3, True, False, 1.0, "1"):
        with pytest.raises(ValueError):
            delayed(q, k, v, m, lag=bad_lag)

    with pytest.raises(TypeError):
        delayed(q.long(), k.long(), v.long(), m.long(), lag=1)
    with pytest.raises(ValueError):
        delayed(q[:, :, :3, :], k, v, m, lag=1)
    with pytest.raises(ValueError):
        delayed(q, k, v[:, :, :3, :], m[:, :, :3, :], lag=1)
    with pytest.raises(ValueError):
        delayed(q, k, v, m[:, :, :, :7], lag=1)
    with pytest.raises(ValueError):
        delayed(q.reshape(4, 4, 6), k.reshape(4, 4, 6), v.reshape(4, 4, 8), m.reshape(4, 4, 8), lag=1)
    with pytest.raises(ValueError):
        delayed(q, k, v, m.double(), lag=1)
    with pytest.raises(ValueError):
        delayed(torch.empty(0, 2, 4, 6), torch.empty(0, 2, 4, 6), torch.empty(0, 2, 4, 8), torch.empty(0, 2, 4, 8), lag=1)


if __name__ == "__main__":
    test_elementwise_reference_sdpa_consistency_and_edge_shapes()
    test_strict_causality_mature_lag_zero_grad_and_prefix_invariance()
    test_double_gradcheck_and_backward_matches_reference()
    test_bf16_and_autocast_dtypes_and_grads()
    test_invalid_arguments()
    print("All revised_value tests passed.")
