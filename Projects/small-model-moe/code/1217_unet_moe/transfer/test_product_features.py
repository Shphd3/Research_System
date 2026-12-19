import math
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from product_features import make_key, normalized_step_, read_delta


def _randn(shape, dtype, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_make_key_product_inner_product_equals_factor_product(dtype):
    content = _randn((6, 32), dtype, 101)
    context = _randn((6, 16), dtype, 102)

    key = make_key(content, context, mode="product", keep=512)
    assert key.shape == (6, 512)
    assert key.dtype == dtype
    assert key.device == content.device

    u = F.normalize(F.layer_norm(context, (16,)), p=2.0, dim=-1)
    v = F.normalize(F.layer_norm(content, (32,)), p=2.0, dim=-1)

    gram = key @ key.T
    expected = (u @ u.T) * (v @ v.T)
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    assert torch.allclose(gram, expected, atol=tol, rtol=tol)
    assert torch.allclose(key.norm(dim=-1), torch.ones(6, dtype=dtype), atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_make_key_sum_and_content_modes(dtype):
    content = _randn((5, 32), dtype, 201)
    context_a = _randn((5, 16), dtype, 202)
    context_b = _randn((5, 16), dtype, 203)
    tol = 1e-12 if dtype == torch.float64 else 1e-5

    key_sum = make_key(content, context_a, mode="sum", keep=512)
    u = F.layer_norm(context_a, (16,))
    v = F.layer_norm(content, (32,))
    raw_sum = F.gelu((u[:, :, None] + v[:, None, :]) / math.sqrt(2.0)).reshape(5, 512)
    expected_sum = F.normalize(raw_sum, p=2.0, dim=-1)
    assert torch.allclose(key_sum, expected_sum, atol=tol, rtol=tol)

    content_g = content.clone().requires_grad_(True)
    context_g = context_a.clone().requires_grad_(True)
    key_c_a = make_key(content_g, context_g, mode="content", keep=512)
    key_c_b = make_key(content, context_b, mode="content", keep=512)
    expected_c = F.normalize(v.repeat(1, 16), p=2.0, dim=-1)
    assert torch.allclose(key_c_a, expected_c, atol=tol, rtol=tol)
    assert torch.allclose(key_c_a, key_c_b, atol=tol, rtol=tol)

    loss = (key_c_a * _randn((5, 512), dtype, 204)).sum()
    loss.backward()
    assert content_g.grad is not None and torch.isfinite(content_g.grad).all()
    assert context_g.grad is None


@pytest.mark.parametrize("mode", ["product", "sum", "content"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_make_key_keep_pruning_ties_and_gradients(mode, dtype):
    content = _randn((4, 32), dtype, 301).requires_grad_(True)
    context = _randn((4, 16), dtype, 302).requires_grad_(True)
    tol = 1e-12 if dtype == torch.float64 else 1e-5

    key = make_key(content, context, mode=mode, keep=192)
    assert key.requires_grad
    assert ((key != 0).sum(dim=-1) <= 192).all()
    assert torch.allclose(key.norm(dim=-1), torch.ones(4, dtype=dtype), atol=tol, rtol=tol)

    weights = _randn((4, 512), dtype, 303)
    (key * weights).sum().backward()
    assert content.grad is not None and torch.isfinite(content.grad).all()
    assert content.grad.abs().sum() > 0
    if mode == "content":
        assert context.grad is None
    else:
        assert context.grad is not None and torch.isfinite(context.grad).all()
        assert context.grad.abs().sum() > 0

    # Equal-magnitude tie case (content has repeated +/-1 values)
    tie_content = torch.tensor(
        [[1.0 if i % 2 == 0 else -1.0 for i in range(32)]], dtype=dtype
    )
    tie_context = torch.tensor(
        [[1.0 if i % 2 == 0 else -1.0 for i in range(16)]], dtype=dtype
    )
    tie_key = make_key(tie_content, tie_context, mode=mode, keep=192)
    assert torch.isfinite(tie_key).all()
    assert int((tie_key != 0).sum().item()) == 192
    assert torch.allclose(tie_key.norm(dim=-1), torch.ones(1, dtype=dtype), atol=tol, rtol=tol)


def test_make_key_gradcheck_and_keep192_analytic_grad():
    content = _randn((2, 32), torch.float64, 351).requires_grad_(True)
    context = _randn((2, 16), torch.float64, 352).requires_grad_(True)
    for mode in ("product", "sum"):
        assert torch.autograd.gradcheck(
            lambda c, x: make_key(c, x, mode=mode, keep=512),
            (content, context),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )
    assert torch.autograd.gradcheck(
        lambda c: make_key(c, context.detach(), mode="content", keep=512),
        (content,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    # Exact analytical gradient check for keep=192 against fixed-mask reference
    w = _randn((2, 512), torch.float64, 353)
    for mode in ("product", "sum", "content"):
        c1 = content.detach().clone().requires_grad_(True)
        x1 = context.detach().clone().requires_grad_(True)
        key = make_key(c1, x1, mode=mode, keep=192)
        (key * w).sum().backward()

        c2 = content.detach().clone().requires_grad_(True)
        x2 = context.detach().clone().requires_grad_(True)
        v = F.layer_norm(c2, (32,))
        if mode == "content":
            raw = v.repeat(1, 16)
        else:
            u = F.layer_norm(x2, (16,))
            if mode == "product":
                raw = (u[:, :, None] * v[:, None, :]).reshape(2, 512)
            else:
                raw = F.gelu((u[:, :, None] + v[:, None, :]) / math.sqrt(2.0)).reshape(2, 512)
        mask = (key.detach() != 0).to(torch.float64)
        key_ref = F.normalize(raw * mask, p=2.0, dim=-1)
        (key_ref * w).sum().backward()

        assert torch.allclose(c1.grad, c2.grad, atol=1e-12, rtol=1e-12)
        if mode == "content":
            assert x1.grad is None and x2.grad is None
        else:
            assert torch.allclose(x1.grad, x2.grad, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("mode", ["product", "sum", "content"])
@pytest.mark.parametrize("keep", [192, 512])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_make_key_all_zeros_no_nan_and_mixed_batch(mode, keep, dtype):
    zeros_c = torch.zeros((2, 32), dtype=dtype, requires_grad=True)
    zeros_x = torch.zeros((2, 16), dtype=dtype, requires_grad=True)
    key_zero = make_key(zeros_c, zeros_x, mode=mode, keep=keep)
    assert torch.equal(key_zero, torch.zeros((2, 512), dtype=dtype))
    assert not torch.isnan(key_zero).any()
    assert key_zero.requires_grad

    (key_zero * _randn((2, 512), dtype, 401)).sum().backward()
    assert zeros_c.grad is not None and torch.isfinite(zeros_c.grad).all()
    if mode != "content":
        assert zeros_x.grad is not None and torch.isfinite(zeros_x.grad).all()

    # Mixed batch: row 0 all zeros, row 1 random non-zero
    mixed_c = torch.cat([torch.zeros((1, 32), dtype=dtype), _randn((1, 32), dtype, 402)], dim=0)
    mixed_x = torch.cat([torch.zeros((1, 16), dtype=dtype), _randn((1, 16), dtype, 403)], dim=0)
    key_mixed = make_key(mixed_c, mixed_x, mode=mode, keep=keep)
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    assert torch.equal(key_mixed[0], torch.zeros(512, dtype=dtype))
    assert torch.allclose(key_mixed[1].norm(), torch.ones((), dtype=dtype), atol=tol, rtol=tol)


@pytest.mark.parametrize("mode", ["product", "sum", "content"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_read_delta_dense_vs_sparse_forward_and_param_grads(mode, dtype):
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    keep = 192

    content_d = _randn((5, 32), dtype, 501).requires_grad_(True)
    context_d = _randn((5, 16), dtype, 502).requires_grad_(True)
    bank_d = _randn((512, 32), dtype, 503).requires_grad_(True)
    decoder_d = _randn((17, 32), dtype, 504).requires_grad_(True)

    content_s = content_d.detach().clone().requires_grad_(True)
    context_s = context_d.detach().clone().requires_grad_(True)
    bank_s = bank_d.detach().clone().requires_grad_(True)
    decoder_s = decoder_d.detach().clone().requires_grad_(True)

    key_d = make_key(content_d, context_d, mode=mode, keep=keep)
    key_s = make_key(content_s, context_s, mode=mode, keep=keep)

    key_s_snapshot = key_s.detach().clone()
    bank_s_snapshot = bank_s.detach().clone()
    decoder_s_snapshot = decoder_s.detach().clone()

    out_d = read_delta(key_d, bank_d, decoder_d, sparse=False, keep=keep)
    out_s = read_delta(key_s, bank_s, decoder_s, sparse=True, keep=keep)

    # Inputs untouched
    assert torch.equal(key_s.detach(), key_s_snapshot)
    assert torch.equal(bank_s.detach(), bank_s_snapshot)
    assert torch.equal(decoder_s.detach(), decoder_s_snapshot)

    assert out_d.shape == (5, 17)
    assert out_s.shape == (5, 17)
    assert torch.allclose(out_s, out_d, atol=tol, rtol=tol)

    manual = (key_d.detach() @ bank_d.detach()) @ F.normalize(decoder_d.detach(), dim=-1).T
    assert torch.allclose(out_d, manual, atol=tol, rtol=tol)

    grad_out = _randn((5, 17), dtype, 505)
    (out_d * grad_out).sum().backward()
    (out_s * grad_out).sum().backward()

    assert torch.allclose(bank_s.grad, bank_d.grad, atol=tol, rtol=tol)
    assert torch.allclose(decoder_s.grad, decoder_d.grad, atol=tol, rtol=tol)
    assert torch.allclose(content_s.grad, content_d.grad, atol=tol, rtol=tol)
    if mode != "content":
        assert torch.allclose(context_s.grad, context_d.grad, atol=tol, rtol=tol)


def test_read_delta_sparse_skips_unselected_bank_rows():
    dtype = torch.float64
    content = _randn((2, 32), dtype, 601)
    context = _randn((2, 16), dtype, 602)
    key = make_key(content, context, mode="product", keep=192)
    bank_clean = _randn((512, 32), dtype, 603)
    decoder = _randn((9, 32), dtype, 604)

    active = (key != 0).any(dim=0)
    assert not active.all()
    bank_poisoned = bank_clean.clone()
    bank_poisoned[~active] = float("nan")

    out_expected = read_delta(key, bank_clean, decoder, sparse=False, keep=192)
    out_sparse = read_delta(key, bank_poisoned, decoder, sparse=True, keep=192)
    assert torch.isfinite(out_sparse).all()
    assert torch.allclose(out_sparse, out_expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shrink", [0.0, 0.25])
@pytest.mark.parametrize("lr_shape", [(), (1,)])
def test_normalized_step_hand_calculation_and_grad_preserved(dtype, shrink, lr_shape):
    bank0 = _randn((512, 32), dtype, 701)
    grad0 = _randn((512, 32), dtype, 702)
    bank = torch.nn.Parameter(bank0.clone())
    bank.grad = grad0.clone()

    lr_val = 0.15
    gain = 0.3
    batch = 12
    lr_scale = torch.full(lr_shape, lr_val, dtype=dtype)

    ptr_before = bank.data_ptr()
    grad_id_before = id(bank.grad)

    ret = normalized_step_(bank, lr_scale, gain=gain, batch=batch, shrink=shrink)
    assert ret is bank
    assert bank.data_ptr() == ptr_before
    assert bank.is_leaf and bank.requires_grad
    assert bank.grad is not None and id(bank.grad) == grad_id_before
    assert torch.equal(bank.grad, grad0)

    expected = (
        (1.0 - shrink * lr_val) * bank0.to(torch.float64)
        - gain * batch * lr_val * grad0.to(torch.float64)
    ).to(dtype)
    tol = 1e-14 if dtype == torch.float64 else 1e-6
    assert torch.allclose(bank.detach(), expected, atol=tol, rtol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_and_cuda_graph_compatibility():
    device = torch.device("cuda")
    content = _randn((4, 32), torch.float32, 801).to(device)
    context = _randn((4, 16), torch.float32, 802).to(device)
    decoder = _randn((11, 32), torch.float32, 803).to(device)
    bank0 = _randn((512, 32), torch.float32, 804).to(device)
    grad0 = _randn((512, 32), torch.float32, 805).to(device)

    key = make_key(content, context, mode="product", keep=192)
    assert key.device == content.device
    out_d = read_delta(key, bank0, decoder, sparse=False, keep=192)
    out_s = read_delta(key, bank0, decoder, sparse=True, keep=192)
    assert out_d.device == content.device
    assert out_s.device == content.device
    assert torch.allclose(out_s, out_d, atol=1e-5, rtol=1e-5)

    bank = torch.nn.Parameter(bank0.clone())
    bank.grad = grad0.clone()
    lr_scale = torch.tensor(0.1, dtype=torch.float32, device=device)

    # Warmup before CUDA Graph capture
    normalized_step_(bank, lr_scale, gain=0.2, batch=8, shrink=0.05)
    bank.data.copy_(bank0)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        normalized_step_(bank, lr_scale, gain=0.2, batch=8, shrink=0.05)

    # Replay with updated lr_scale in-place
    bank.data.copy_(bank0)
    lr_scale.fill_(0.25)
    g.replay()
    torch.cuda.synchronize()

    expected = (1.0 - 0.05 * 0.25) * bank0 - (0.2 * 8 * 0.25) * grad0
    assert torch.allclose(bank.detach(), expected, atol=1e-6, rtol=1e-6)
    assert torch.equal(bank.grad, grad0)


def test_invalid_inputs():
    c = torch.randn(3, 32)
    x = torch.randn(3, 16)
    k = make_key(c, x)
    b = torch.randn(512, 32)
    d = torch.randn(7, 32)

    # make_key invalid inputs
    with pytest.raises(TypeError):
        make_key([[0.0] * 32], x)
    with pytest.raises(ValueError):
        make_key(torch.randn(3, 31), x)
    with pytest.raises(ValueError):
        make_key(c, torch.randn(3, 15))
    with pytest.raises(ValueError):
        make_key(c, torch.randn(2, 16))
    with pytest.raises(ValueError):
        make_key(c.to(torch.float16), x.to(torch.float16))
    with pytest.raises(ValueError):
        make_key(c.to(torch.float64), x)
    with pytest.raises(ValueError):
        make_key(c, x, mode="unknown")
    with pytest.raises(ValueError):
        make_key(c, x, keep=0)
    with pytest.raises(ValueError):
        make_key(c, x, keep=513)
    with pytest.raises(TypeError):
        make_key(c, x, keep=True)

    # read_delta invalid inputs
    with pytest.raises(ValueError):
        read_delta(torch.randn(3, 511), b, d)
    with pytest.raises(ValueError):
        read_delta(k, torch.randn(512, 16), d)
    with pytest.raises(ValueError):
        read_delta(k, b, torch.randn(7, 16))
    with pytest.raises(ValueError):
        read_delta(k, b.to(torch.float64), d)
    with pytest.raises(ValueError):
        read_delta(k.to(torch.bfloat16), b.to(torch.bfloat16), d.to(torch.bfloat16))
    with pytest.raises(TypeError):
        read_delta(k, b, d, sparse=1)
    with pytest.raises(ValueError):
        read_delta(k, b, d, sparse=True, keep=0)
    with pytest.raises(ValueError):
        read_delta(k, b, d, sparse=True, keep=513)

    # normalized_step_ invalid inputs
    lr = torch.tensor(0.1)
    with pytest.raises(ValueError):
        normalized_step_(torch.randn(512, 32), lr, gain=0.1, batch=4)  # requires_grad=False

    non_leaf = torch.randn(512, 32, requires_grad=True) * 2.0
    with pytest.raises(ValueError):
        normalized_step_(non_leaf, lr, gain=0.1, batch=4)

    no_grad_bank = torch.nn.Parameter(torch.randn(512, 32))
    with pytest.raises(ValueError):
        normalized_step_(no_grad_bank, lr, gain=0.1, batch=4)  # grad is None

    bad_shape_bank = torch.nn.Parameter(torch.randn(256, 32))
    bad_shape_bank.grad = torch.randn(256, 32)
    with pytest.raises(ValueError):
        normalized_step_(bad_shape_bank, lr, gain=0.1, batch=4)

    bad_dtype_bank = torch.nn.Parameter(torch.randn(512, 32, dtype=torch.bfloat16))
    bad_dtype_bank.grad = torch.randn(512, 32, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        normalized_step_(bad_dtype_bank, lr, gain=0.1, batch=4)

    bank = torch.nn.Parameter(torch.randn(512, 32))
    bank.grad = torch.randn(512, 32)
    with pytest.raises(TypeError):
        normalized_step_(bank, 0.1, gain=0.1, batch=4)  # non-tensor lr_scale
    with pytest.raises(ValueError):
        normalized_step_(bank, torch.ones(2), gain=0.1, batch=4)
    with pytest.raises(ValueError):
        normalized_step_(bank, torch.tensor(1, dtype=torch.int64), gain=0.1, batch=4)
    with pytest.raises(ValueError):
        normalized_step_(bank, lr, gain=-0.1, batch=4)
    with pytest.raises(ValueError):
        normalized_step_(bank, lr, gain=float("nan"), batch=4)
    with pytest.raises(ValueError):
        normalized_step_(bank, lr, gain=0.1, batch=0)
    with pytest.raises(TypeError):
        normalized_step_(bank, lr, gain=0.1, batch=True)
    with pytest.raises(ValueError):
        normalized_step_(bank, lr, gain=0.1, batch=4, shrink=-0.1)
    with pytest.raises(ValueError):
        normalized_step_(bank, lr, gain=0.1, batch=4, shrink=float("inf"))
