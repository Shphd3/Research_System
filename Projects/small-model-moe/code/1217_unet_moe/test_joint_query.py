import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from joint_query import BoundQuery, MODES


def _make_linear(dim: int, seed: int, dtype: torch.dtype = torch.float64) -> nn.Linear:
    lin = nn.Linear(dim, dim, bias=False, dtype=dtype)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        lin.weight.copy_(torch.randn((dim, dim), generator=gen, dtype=dtype))
    return lin


@pytest.mark.parametrize("heads", [1, 2, 4])
@pytest.mark.parametrize("mode", MODES)
def test_init_reassemble_no_extra_params_and_rng(heads: int, mode: str) -> None:
    dim = 16
    lin = _make_linear(dim, seed=101 + heads, dtype=torch.float64)
    orig_w = lin.weight.detach().clone()

    cpu_before = torch.get_rng_state()
    cuda_before = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    bq = BoundQuery(lin, heads=heads, mode=mode)
    assert torch.equal(torch.get_rng_state(), cpu_before)
    if cuda_before is not None:
        for b, a in zip(cuda_before, torch.cuda.get_rng_state_all()):
            assert torch.equal(b, a)

    assert set(dict(bq.named_parameters()).keys()) == {"fine", "context"}
    assert list(bq.named_buffers()) == []
    assert list(bq.named_children()) == []
    assert bq.fine.ndim == 2 and bq.fine.shape == (dim // 2, dim)
    assert bq.context.ndim == 2 and bq.context.shape == (dim // 2, dim)
    assert bq.fine.dtype == torch.float64 and bq.context.dtype == torch.float64
    assert bq.fine.device == lin.weight.device and bq.context.device == lin.weight.device
    assert sum(p.numel() for p in bq.parameters()) == dim * dim

    # Independent storage from source linear
    with torch.no_grad():
        lin.weight.zero_()
    assert torch.equal(bq.reassemble(), orig_w)

    # Independent learning rates per parameter group
    fine_before = bq.fine.detach().clone()
    ctx_before = bq.context.detach().clone()
    gen = torch.Generator(device="cpu").manual_seed(11)
    x = torch.randn((2, 4, dim), generator=gen, dtype=torch.float64)
    ctx = torch.randn((2, 4, dim), generator=gen, dtype=torch.float64)
    opt = torch.optim.SGD([{"params": [bq.fine], "lr": 0.0}, {"params": [bq.context], "lr": 0.1}])
    bq(x, ctx).pow(2).sum().backward()
    opt.step()
    assert torch.equal(bq.fine, fine_before)
    assert not torch.equal(bq.context, ctx_before)


@pytest.mark.parametrize("heads", [1, 2, 4])
def test_stack_same_source_matches_original_linear_and_noncontiguous(heads: int) -> None:
    B, T, dim = 2, 5, 16
    lin = _make_linear(dim, seed=202, dtype=torch.float64)
    bq = BoundQuery(lin, heads=heads, mode="stack")

    gen = torch.Generator(device="cpu").manual_seed(203)
    x = torch.randn((B, dim, T), generator=gen, dtype=torch.float64).transpose(1, 2)
    assert not x.is_contiguous()

    out = bq(x, x)
    ref = lin(x)
    assert out.shape == (B, T, dim) and out.dtype == torch.float64
    assert torch.allclose(out, ref, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("heads", [1, 2, 4])
def test_bind_qk_dot_identity_and_noncontiguous(heads: int) -> None:
    B, T, dim = 2, 5, 16
    d_head = dim // heads
    half = d_head // 2
    lin = _make_linear(dim, seed=303 + heads, dtype=torch.float64)
    bq = BoundQuery(lin, heads=heads, mode="bind")

    gen = torch.Generator(device="cpu").manual_seed(304)
    x = torch.randn((B, dim, T), generator=gen, dtype=torch.float64).transpose(1, 2)
    ctx = torch.randn((B, dim, T), generator=gen, dtype=torch.float64).transpose(1, 2)
    k = torch.randn((B, T, heads, d_head), generator=gen, dtype=torch.float64).transpose(1, 2)
    assert not x.is_contiguous() and not ctx.is_contiguous()

    q = bq(x, ctx).reshape(B, T, heads, d_head).transpose(1, 2)  # [B, H, T, d_head]
    dots = torch.matmul(q, k.transpose(-2, -1))  # [B, H, T, T]

    # Independent component-wise sum: sum_m u_m * (k_left_m + tanh(v_m) * k_right_m)
    u = F.linear(x, bq.fine).reshape(B, T, heads, half).transpose(1, 2)  # [B, H, T, half]
    v = F.linear(ctx, bq.context).reshape(B, T, heads, half).transpose(1, 2)
    k_left = k[..., :half]
    k_right = k[..., half:]

    ref_dots = torch.empty((B, heads, T, T), dtype=torch.float64)
    for b in range(B):
        for h in range(heads):
            for i in range(T):
                u_i = u[b, h, i]
                tv_i = torch.tanh(v[b, h, i])
                for j in range(T):
                    eff_k = k_left[b, h, j] + tv_i * k_right[b, h, j]
                    ref_dots[b, h, i, j] = (u_i * eff_k).sum()

    assert torch.allclose(dots, ref_dots, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("heads", [2, 4])
def test_bind_zero_u_blocks_arbitrary_context_votes(heads: int) -> None:
    B, T, dim = 2, 5, 16
    d_head = dim // heads
    lin = _make_linear(dim, seed=404, dtype=torch.float64)
    bq_bind = BoundQuery(lin, heads=heads, mode="bind")
    bq_stack = BoundQuery(lin, heads=heads, mode="stack")

    gen = torch.Generator(device="cpu").manual_seed(405)
    x_zero = torch.zeros((B, T, dim), dtype=torch.float64)
    ctx_a = torch.randn((B, T, dim), generator=gen, dtype=torch.float64) * 50.0
    ctx_b = torch.randn((B, T, dim), generator=gen, dtype=torch.float64) * 50.0
    k = torch.randn((B, heads, T, d_head), generator=gen, dtype=torch.float64)
    val = torch.randn((B, heads, T, d_head), generator=gen, dtype=torch.float64)

    q_bind_a = bq_bind(x_zero, ctx_a).reshape(B, T, heads, d_head).transpose(1, 2)
    q_bind_b = bq_bind(x_zero, ctx_b).reshape(B, T, heads, d_head).transpose(1, 2)
    assert torch.equal(q_bind_a, torch.zeros_like(q_bind_a))
    assert torch.equal(q_bind_b, torch.zeros_like(q_bind_b))

    y_bind_a = F.scaled_dot_product_attention(q_bind_a, k, val, is_causal=True)
    y_bind_b = F.scaled_dot_product_attention(q_bind_b, k, val, is_causal=True)
    # Uniform causal average of val[0..i] regardless of arbitrary context
    ref_uniform = torch.stack([val[:, :, : i + 1, :].mean(dim=2) for i in range(T)], dim=2)
    assert torch.allclose(y_bind_a, ref_uniform, atol=1e-13, rtol=1e-13)
    assert torch.allclose(y_bind_b, ref_uniform, atol=1e-13, rtol=1e-13)

    # Contrast: stack allows context to vote even when u == 0
    q_stack_a = bq_stack(x_zero, ctx_a).reshape(B, T, heads, d_head).transpose(1, 2)
    y_stack_a = F.scaled_dot_product_attention(q_stack_a, k, val, is_causal=True)
    assert not torch.allclose(y_stack_a, ref_uniform, atol=1e-4)


@pytest.mark.parametrize("mode", MODES)
def test_gradients_match_end_to_end_reference_and_gradcheck(mode: str) -> None:
    B, T, dim, heads = 2, 4, 12, 3
    d_head = dim // heads
    half = d_head // 2
    lin = _make_linear(dim, seed=505, dtype=torch.float64)
    bq = BoundQuery(lin, heads=heads, mode=mode)

    gen = torch.Generator(device="cpu").manual_seed(506)
    x0 = torch.randn((B, T, dim), generator=gen, dtype=torch.float64)
    ctx0 = torch.randn((B, T, dim), generator=gen, dtype=torch.float64)
    k0 = torch.randn((B, heads, T, d_head), generator=gen, dtype=torch.float64)
    val0 = torch.randn((B, heads, T, d_head), generator=gen, dtype=torch.float64)
    g_out = torch.randn((B, heads, T, d_head), generator=gen, dtype=torch.float64)

    # End-to-end SDPA with BoundQuery
    x_a = x0.clone().requires_grad_(True)
    ctx_a = ctx0.clone().requires_grad_(True)
    q_a = bq(x_a, ctx_a).reshape(B, T, heads, d_head).transpose(1, 2)
    y_a = F.scaled_dot_product_attention(q_a, k0, val0, is_causal=True)
    (y_a * g_out).sum().backward()

    # Independent reference computation directly from cloned weights
    x_b = x0.clone().requires_grad_(True)
    ctx_b = ctx0.clone().requires_grad_(True)
    w_f = bq.fine.detach().clone().requires_grad_(True)
    w_c = bq.context.detach().clone().requires_grad_(True)
    u_b = (x_b @ w_f.T).reshape(B, T, heads, half)
    v_b = (ctx_b @ w_c.T).reshape(B, T, heads, half)
    q_b = torch.cat((u_b, v_b if mode == "stack" else u_b * torch.tanh(v_b)), dim=-1).transpose(1, 2)
    y_b = F.scaled_dot_product_attention(q_b, k0, val0, is_causal=True)
    (y_b * g_out).sum().backward()

    assert torch.allclose(y_a, y_b, atol=1e-13, rtol=1e-13)
    assert torch.allclose(x_a.grad, x_b.grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(ctx_a.grad, ctx_b.grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(bq.fine.grad, w_f.grad, atol=1e-12, rtol=1e-12)
    assert torch.allclose(bq.context.grad, w_c.grad, atol=1e-12, rtol=1e-12)

    # Finite-difference gradcheck in float64
    def fn(x_i: torch.Tensor, c_i: torch.Tensor, wf_i: torch.Tensor, wc_i: torch.Tensor) -> torch.Tensor:
        return torch.func.functional_call(bq, {"fine": wf_i, "context": wc_i}, (x_i, c_i))

    inputs = (
        x0[:1, :3].clone().requires_grad_(True),
        ctx0[:1, :3].clone().requires_grad_(True),
        bq.fine.detach().clone().requires_grad_(True),
        bq.context.detach().clone().requires_grad_(True),
    )
    assert torch.autograd.gradcheck(fn, inputs, eps=1e-6, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
@pytest.mark.parametrize("mode", MODES)
def test_low_precision_bf16_and_autocast(device_type: str, mode: str) -> None:
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device(device_type)
    B, T, dim, heads = 2, 5, 16, 4
    gen = torch.Generator(device="cpu").manual_seed(606)

    # Autocast BF16 with FP32 weights
    lin_f32 = _make_linear(dim, seed=607, dtype=torch.float32).to(device)
    bq_f32 = BoundQuery(lin_f32, heads=heads, mode=mode)
    x_f32 = torch.randn((B, T, dim), generator=gen, dtype=torch.float32).to(device).requires_grad_(True)
    ctx_f32 = torch.randn((B, T, dim), generator=gen, dtype=torch.float32).to(device).requires_grad_(True)

    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
        out_amp = bq_f32(x_f32, ctx_f32)
    assert out_amp.dtype == torch.bfloat16
    assert torch.isfinite(out_amp).all()
    out_amp.float().sum().backward()
    for t in (x_f32.grad, ctx_f32.grad, bq_f32.fine.grad, bq_f32.context.grad):
        assert t is not None and torch.isfinite(t).all()

    # Native BF16 weights and inputs
    lin_bf = _make_linear(dim, seed=608, dtype=torch.bfloat16).to(device)
    bq_bf = BoundQuery(lin_bf, heads=heads, mode=mode)
    x_bf = torch.randn((B, T, dim), generator=gen, dtype=torch.bfloat16).to(device).requires_grad_(True)
    ctx_bf = torch.randn((B, T, dim), generator=gen, dtype=torch.bfloat16).to(device).requires_grad_(True)
    out_bf = bq_bf(x_bf, ctx_bf)
    assert out_bf.dtype == torch.bfloat16
    assert torch.isfinite(out_bf).all()
    out_bf.float().sum().backward()
    for t in (x_bf.grad, ctx_bf.grad, bq_bf.fine.grad, bq_bf.context.grad):
        assert t is not None and torch.isfinite(t).all()


def test_invalid_args_and_shapes() -> None:
    with pytest.raises(ValueError):
        BoundQuery("not_linear", heads=2, mode="bind")
    with pytest.raises(ValueError):
        BoundQuery(nn.Linear(8, 8, bias=True), heads=2, mode="bind")
    with pytest.raises(ValueError):
        BoundQuery(nn.Linear(8, 12, bias=False), heads=2, mode="bind")
    with pytest.raises(ValueError):
        BoundQuery(nn.Linear(8, 8, bias=False), heads=0, mode="bind")
    with pytest.raises(ValueError):
        BoundQuery(nn.Linear(8, 8, bias=False), heads=True, mode="bind")
    with pytest.raises(ValueError):
        BoundQuery(nn.Linear(10, 10, bias=False), heads=3, mode="bind")
    with pytest.raises(ValueError):
        BoundQuery(nn.Linear(12, 12, bias=False), heads=4, mode="bind")  # head_dim=3 odd
    with pytest.raises(ValueError):
        BoundQuery(nn.Linear(8, 8, bias=False), heads=2, mode="bad")

    bq = BoundQuery(nn.Linear(8, 8, bias=False), heads=2, mode="bind")
    x = torch.randn(2, 4, 8)
    with pytest.raises(ValueError):
        bq(x[:, 0], x[:, 0])
    with pytest.raises(ValueError):
        bq(x, torch.randn(2, 5, 8))
    with pytest.raises(ValueError):
        bq(torch.randn(2, 4, 6), torch.randn(2, 4, 6))
