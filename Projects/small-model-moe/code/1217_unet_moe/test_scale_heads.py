import math
import pytest
import torch
import torch.nn.functional as F

from per_layer import _apply_rotary
from scale_heads import POOLS, scale_read


def _make_rope(
    T: int,
    D: int,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.arange(T, dtype=torch.float64, device=device)
    j = torch.arange(0, D, 2, dtype=torch.float64, device=device)
    inv_freq = torch.pow(10000.0, -j / float(D))
    angles = pos[:, None] * inv_freq[None, :]
    return torch.cos(angles).to(dtype=dtype), torch.sin(angles).to(dtype=dtype)


def _rotate_vec(vec: torch.Tensor, cos_row: torch.Tensor, sin_row: torch.Tensor) -> torch.Tensor:
    # vec: [D], cos_row/sin_row: [D // 2]
    even = vec[0::2]
    odd = vec[1::2]
    out_even = even * cos_row - odd * sin_row
    out_odd = even * sin_row + odd * cos_row
    return torch.stack((out_even, out_odd), dim=-1).flatten()


def _explicit_causal_attn(
    q_seq: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
) -> torch.Tensor:
    # q_seq, k_seq, v_seq: [L, D] float64
    L, D = q_seq.shape
    scale = 1.0 / math.sqrt(D)
    out = torch.empty((L, D), dtype=torch.float64, device=q_seq.device)
    for i in range(L):
        logits = torch.stack([torch.dot(q_seq[i], k_seq[j]) * scale for j in range(i + 1)])
        probs = F.softmax(logits, dim=0)
        out[i] = (probs.unsqueeze(-1) * v_seq[: i + 1]).sum(dim=0)
    return out


def _ref_scale_read_fp64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    count: int,
    step: int,
    pool: str,
) -> torch.Tensor:
    q64 = q.to(dtype=torch.float64)
    k64 = k.to(dtype=torch.float64)
    v64 = v.to(dtype=torch.float64)
    cos64 = None if cos is None else cos.to(dtype=torch.float64)
    sin64 = None if sin is None else sin.to(dtype=torch.float64)

    B, H, T, D = q64.shape
    fine_heads = H - count
    out = torch.zeros((B, H, T, D), dtype=torch.float64, device=q.device)

    for b in range(B):
        for h in range(H):
            if h < fine_heads or step == 1:
                if cos64 is not None:
                    q_seq = torch.stack([_rotate_vec(q64[b, h, t], cos64[t], sin64[t]) for t in range(T)])
                    k_seq = torch.stack([_rotate_vec(k64[b, h, t], cos64[t], sin64[t]) for t in range(T)])
                else:
                    q_seq = q64[b, h]
                    k_seq = k64[b, h]
                out[b, h] = _explicit_causal_attn(q_seq, k_seq, v64[b, h])
            else:
                n_blocks = T // step
                if n_blocks == 0:
                    continue
                q_blocks = []
                k_blocks = []
                v_blocks = []
                for blk in range(n_blocks):
                    start = blk * step
                    end = start + step
                    end_pos = end - 1
                    if pool == "mean":
                        qb = q64[b, h, start:end].mean(dim=0)
                        kb = k64[b, h, start:end].mean(dim=0)
                        vb = v64[b, h, start:end].mean(dim=0)
                    else:
                        qb = q64[b, h, end_pos]
                        kb = k64[b, h, end_pos]
                        vb = v64[b, h, end_pos]
                    if cos64 is not None:
                        qb = _rotate_vec(qb, cos64[end_pos], sin64[end_pos])
                        kb = _rotate_vec(kb, cos64[end_pos], sin64[end_pos])
                    q_blocks.append(qb)
                    k_blocks.append(kb)
                    v_blocks.append(vb)
                y_blocks = _explicit_causal_attn(
                    torch.stack(q_blocks), torch.stack(k_blocks), torch.stack(v_blocks)
                )
                for t in range(T):
                    blk_idx = (t + 1) // step - 1
                    if blk_idx >= 0:
                        out[b, h, t] = y_blocks[blk_idx]
    return out


@pytest.mark.parametrize("count", [0, 1, 2, 4])
@pytest.mark.parametrize("step", [1, 3, 4])
@pytest.mark.parametrize("pool", POOLS)
@pytest.mark.parametrize("use_rope", [True, False])
@pytest.mark.parametrize("T", [1, 3, 7, 8, 10])
def test_explicit_reference_all_configs(
    count: int,
    step: int,
    pool: str,
    use_rope: bool,
    T: int,
) -> None:
    B, H, D = 2, 4, 6
    gen = torch.Generator(device="cpu").manual_seed(100 + 7 * T + count + step)
    # Non-contiguous inputs
    q = torch.randn((B, T, H, D), generator=gen, dtype=torch.float64).transpose(1, 2)
    k = torch.randn((B, T, H, D), generator=gen, dtype=torch.float64).transpose(1, 2)
    v = torch.randn((B, T, H, D), generator=gen, dtype=torch.float64).transpose(1, 2)
    q_orig, k_orig, v_orig = q.clone(), k.clone(), v.clone()
    cos, sin = _make_rope(T, D, dtype=torch.float64) if use_rope else (None, None)

    cpu_before = torch.get_rng_state()
    out = scale_read(q, k, v, cos, sin, count=count, step=step, pool=pool)
    assert torch.equal(torch.get_rng_state(), cpu_before)

    # Inputs untouched
    assert torch.equal(q, q_orig) and torch.equal(k, k_orig) and torch.equal(v, v_orig)
    assert out.shape == (B, H, T, D) and out.dtype == torch.float64

    ref = _ref_scale_read_fp64(q, k, v, cos, sin, count=count, step=step, pool=pool)
    assert torch.allclose(out, ref, atol=1e-12, rtol=1e-12)

    # step=1 or count=0 must match full-resolution SDPA strictly
    if count == 0 or step == 1:
        q_r = _apply_rotary(q, cos, sin) if use_rope else q
        k_r = _apply_rotary(k, cos, sin) if use_rope else k
        full = F.scaled_dot_product_attention(q_r, k_r, v, is_causal=True)
        assert torch.equal(out, full)


def test_head_ordering_first_fine_last_coarse() -> None:
    B, H, T, D, count, step = 1, 4, 9, 8, 2, 4
    gen = torch.Generator(device="cpu").manual_seed(202)
    q = torch.randn((B, H, T, D), generator=gen, dtype=torch.float64)
    k = torch.randn((B, H, T, D), generator=gen, dtype=torch.float64)
    v = torch.randn((B, H, T, D), generator=gen, dtype=torch.float64)
    cos, sin = _make_rope(T, D, dtype=torch.float64)

    out = scale_read(q, k, v, cos, sin, count=count, step=step, pool="mean")
    full = scale_read(q, k, v, cos, sin, count=0, step=step, pool="mean")

    # First H - count heads match full resolution exactly
    assert torch.allclose(out[:, : H - count], full[:, : H - count], atol=1e-13, rtol=1e-13)
    # Last count heads are zero before first completed block (0..step-2) and differ from full resolution
    assert torch.equal(out[:, H - count :, : step - 1, :], torch.zeros((B, count, step - 1, D), dtype=torch.float64))
    assert not torch.allclose(out[:, H - count :], full[:, H - count :], atol=1e-4)
    # Positions 3..6 share block 0 output on coarse heads
    assert torch.equal(out[:, H - count :, 3, :], out[:, H - count :, 4, :])
    assert torch.equal(out[:, H - count :, 3, :], out[:, H - count :, 6, :])


@pytest.mark.parametrize("pool", POOLS)
@pytest.mark.parametrize("count", [1, 4])
def test_short_sequence_t_lt_step_backward_and_pool_grads(pool: str, count: int) -> None:
    B, H, D, step = 2, 4, 6, 4
    gen = torch.Generator(device="cpu").manual_seed(303 + count)

    # T < step (T=1 and T=3): backward must reach q, k, v cleanly with allow_unused=False
    for T in (1, 3):
        q = torch.randn((B, H, T, D), generator=gen, dtype=torch.float64, requires_grad=True)
        k = torch.randn((B, H, T, D), generator=gen, dtype=torch.float64, requires_grad=True)
        v = torch.randn((B, H, T, D), generator=gen, dtype=torch.float64, requires_grad=True)
        cos, sin = _make_rope(T, D, dtype=torch.float64)

        out = scale_read(q, k, v, cos, sin, count=count, step=step, pool=pool)
        assert torch.equal(out[:, H - count :], torch.zeros((B, count, T, D), dtype=torch.float64))

        gq, gk, gv = torch.autograd.grad(out.pow(2).sum(), (q, k, v), allow_unused=False)
        for g in (gq, gk, gv):
            assert torch.isfinite(g).all()
            assert torch.equal(g[:, H - count :], torch.zeros_like(g[:, H - count :]))

    # T=10 (not divisible by step=4): compare grads with independent reference and verify tail/pool sparsity
    T = 10
    q0 = torch.randn((B, H, T, D), generator=gen, dtype=torch.float64)
    k0 = torch.randn((B, H, T, D), generator=gen, dtype=torch.float64)
    v0 = torch.randn((B, H, T, D), generator=gen, dtype=torch.float64)
    g_out = torch.randn((B, H, T, D), generator=gen, dtype=torch.float64)
    cos, sin = _make_rope(T, D, dtype=torch.float64)

    qa, ka, va = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    ya = scale_read(qa, ka, va, cos, sin, count=count, step=step, pool=pool)
    (ya * g_out).sum().backward()

    qb, kb, vb = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    yb = _ref_scale_read_fp64(qb, kb, vb, cos, sin, count=count, step=step, pool=pool)
    (yb * g_out).sum().backward()

    assert torch.allclose(qa.grad, qb.grad, atol=1e-11, rtol=1e-11)
    assert torch.allclose(ka.grad, kb.grad, atol=1e-11, rtol=1e-11)
    assert torch.allclose(va.grad, vb.grad, atol=1e-11, rtol=1e-11)

    # Trailing incomplete tokens (8, 9) must have zero grad on coarse heads
    assert torch.equal(qa.grad[:, H - count :, 8:, :], torch.zeros((B, count, 2, D), dtype=torch.float64))
    assert torch.equal(ka.grad[:, H - count :, 8:, :], torch.zeros((B, count, 2, D), dtype=torch.float64))
    assert torch.equal(va.grad[:, H - count :, 8:, :], torch.zeros((B, count, 2, D), dtype=torch.float64))

    if pool == "last":
        # Non-block-end tokens (0,1,2,4,5,6) have zero grad on coarse heads; block-end (3,7) have non-zero grad
        for pos in (0, 1, 2, 4, 5, 6):
            assert torch.equal(va.grad[:, H - count :, pos, :], torch.zeros((B, count, D), dtype=torch.float64))
        assert va.grad[:, H - count :, 3, :].abs().max() > 0
        assert va.grad[:, H - count :, 7, :].abs().max() > 0
    else:
        assert va.grad[:, H - count :, 0, :].abs().max() > 0


@pytest.mark.parametrize("pool", POOLS)
def test_prefix_causality_forward_and_backward(pool: str) -> None:
    B, H, T, D, count, step = 2, 4, 10, 6, 2, 4
    gen = torch.Generator(device="cpu").manual_seed(404)
    q = torch.randn((B, H, T, D), generator=gen, dtype=torch.float64)
    k = torch.randn((B, H, T, D), generator=gen, dtype=torch.float64)
    v = torch.randn((B, H, T, D), generator=gen, dtype=torch.float64)
    cos, sin = _make_rope(T, D, dtype=torch.float64)

    base = scale_read(q, k, v, cos, sin, count=count, step=step, pool=pool)

    for cut in range(1, T):
        q2, k2, v2 = q.clone(), k.clone(), v.clone()
        q2[:, :, cut:, :] = torch.randn((B, H, T - cut, D), generator=gen, dtype=torch.float64)
        k2[:, :, cut:, :] = torch.randn((B, H, T - cut, D), generator=gen, dtype=torch.float64)
        v2[:, :, cut:, :] = torch.randn((B, H, T - cut, D), generator=gen, dtype=torch.float64)
        alt = scale_read(q2, k2, v2, cos, sin, count=count, step=step, pool=pool)
        assert torch.allclose(base[:, :, :cut, :], alt[:, :, :cut, :], atol=1e-12, rtol=1e-12)

        qg = q.clone().requires_grad_(True)
        kg = k.clone().requires_grad_(True)
        vg = v.clone().requires_grad_(True)
        out_g = scale_read(qg, kg, vg, cos, sin, count=count, step=step, pool=pool)
        out_g[:, :, :cut, :].pow(2).sum().backward()
        assert torch.equal(qg.grad[:, :, cut:, :], torch.zeros_like(qg.grad[:, :, cut:, :]))
        assert torch.equal(kg.grad[:, :, cut:, :], torch.zeros_like(kg.grad[:, :, cut:, :]))
        assert torch.equal(vg.grad[:, :, cut:, :], torch.zeros_like(vg.grad[:, :, cut:, :]))


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
@pytest.mark.parametrize("count", [0, 2, 4])
@pytest.mark.parametrize("T", [2, 9])
def test_bf16_and_autocast_devices(device_type: str, count: int, T: int) -> None:
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device(device_type)
    B, H, D, step = 2, 4, 8, 4
    gen = torch.Generator(device="cpu").manual_seed(505 + T + count)

    # Native BF16 q,k,v with FP64 RoPE buffers (matching PerLayer._rope_cos/_rope_sin)
    q = torch.randn((B, H, T, D), generator=gen, dtype=torch.bfloat16).to(device).requires_grad_(True)
    k = torch.randn((B, H, T, D), generator=gen, dtype=torch.bfloat16).to(device).requires_grad_(True)
    v = torch.randn((B, H, T, D), generator=gen, dtype=torch.bfloat16).to(device).requires_grad_(True)
    cos, sin = _make_rope(T, D, dtype=torch.float64, device=device)

    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
        out = scale_read(q, k, v, cos, sin, count=count, step=step, pool="mean")

    assert out.shape == (B, H, T, D)
    assert out.dtype == torch.bfloat16
    assert out.device == q.device
    assert torch.isfinite(out).all()

    out.float().sum().backward()
    for g in (q.grad, k.grad, v.grad):
        assert g is not None and torch.isfinite(g).all()


def test_invalid_args_shapes_dtypes_and_devices() -> None:
    q = torch.randn(2, 4, 6, 8)
    k = torch.randn(2, 4, 6, 8)
    v = torch.randn(2, 4, 6, 8)
    cos, sin = _make_rope(6, 8, dtype=torch.float32)

    with pytest.raises(ValueError):
        scale_read("bad", k, v, cos, sin, count=1)
    with pytest.raises(ValueError):
        scale_read(q[:, 0], k[:, 0], v[:, 0], cos, sin, count=1)
    with pytest.raises(ValueError):
        scale_read(q, torch.randn(2, 4, 5, 8), v, cos, sin, count=1)
    with pytest.raises(ValueError):
        scale_read(q.long(), k.long(), v.long(), cos, sin, count=1)
    with pytest.raises(ValueError):
        scale_read(q, k.double(), v, cos, sin, count=1)
    with pytest.raises(ValueError):
        scale_read(torch.empty(2, 4, 0, 8), torch.empty(2, 4, 0, 8), torch.empty(2, 4, 0, 8), None, None, count=1)
    with pytest.raises(ValueError):
        scale_read(q, k, v, cos, sin, count=-1)
    with pytest.raises(ValueError):
        scale_read(q, k, v, cos, sin, count=5)
    with pytest.raises(ValueError):
        scale_read(q, k, v, cos, sin, count=True)
    with pytest.raises(ValueError):
        scale_read(q, k, v, cos, sin, count=1, step=0)
    with pytest.raises(ValueError):
        scale_read(q, k, v, cos, sin, count=1, step=True)
    with pytest.raises(ValueError):
        scale_read(q, k, v, cos, sin, count=1, pool="max")
    with pytest.raises(ValueError):
        scale_read(q, k, v, cos, None, count=1)
    with pytest.raises(ValueError):
        scale_read(q, k, v, None, sin, count=1)
    with pytest.raises(ValueError):
        scale_read(q, k, v, cos[:5], sin[:5], count=1)
    with pytest.raises(ValueError):
        scale_read(q, k, v, cos.float(), sin.double(), count=1)
    with pytest.raises(ValueError):
        scale_read(q, k, v, cos.long(), sin.long(), count=1)
    # Odd D with rotary
    q_odd = torch.randn(2, 4, 6, 7)
    with pytest.raises(ValueError):
        scale_read(q_odd, q_odd, q_odd, torch.ones(6, 3), torch.zeros(6, 3), count=1)
    if torch.cuda.is_available():
        with pytest.raises(ValueError):
            scale_read(q, k, v, cos.cuda(), sin.cuda(), count=1)
        with pytest.raises(ValueError):
            scale_read(q, k.cuda(), v, None, None, count=1)
