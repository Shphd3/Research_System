import math
import pytest
import torch

from context_gain import ContextGain, SITES, SOURCES


def _hand_forward_fp64(
    mod: ContextGain,
    coarse: torch.Tensor,
    fine: torch.Tensor,
    merged: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = {"coarse": coarse, "fine": fine, "merged": merged}[mod.source].to(dtype=torch.float64)
    up = mod.up.to(dtype=torch.float64)
    down = mod.down.to(dtype=torch.float64)
    B, T, D = x.shape
    H, d, W = mod.heads, mod.head_dim, mod.width

    code = torch.zeros((B, T, H, W), dtype=torch.float64)
    gain = torch.zeros((B, T, D), dtype=torch.float64)

    for b in range(B):
        for t in range(T):
            for h in range(H):
                xh = x[b, t, h * d : (h + 1) * d]
                xh_norm = xh / torch.sqrt((xh * xh).mean() + 1e-6)
                pre = xh_norm @ up[h]
                act = torch.clamp(pre, min=0.0)
                if 0 < mod.k < W:
                    _, idx = torch.topk(act, k=mod.k, largest=True, sorted=False)
                    sparse = torch.zeros_like(act)
                    for pos in idx.tolist():
                        sparse[pos] = act[pos]
                else:
                    sparse = act
                # Divisor is W (not k)
                rms_w = torch.sqrt((sparse * sparse).sum() / float(W) + 1e-6)
                ch = sparse / rms_w
                code[b, t, h] = ch
                proj_h = ch @ down[h]
                gain[b, t, h * d : (h + 1) * d] = 1.0 + torch.tanh(proj_h)

    return gain, code


def test_init_params_and_identity() -> None:
    B, T, D, H, W = 2, 4, 12, 3, 6
    d = D // H
    gen = torch.Generator(device="cpu").manual_seed(11)
    coarse = torch.randn((B, T, D), generator=gen)
    fine = torch.randn((B, T, D), generator=gen)
    merged = torch.randn((B, T, D), generator=gen)
    q = torch.randn((B, T, D), generator=gen)
    read = torch.randn((B, T, D), generator=gen)

    for source in SOURCES:
        for site in SITES:
            for k in (0, 2, W):
                mod = ContextGain(D, H, W, k, source, site)
                assert set(dict(mod.named_parameters()).keys()) == {"up", "down"}
                assert list(mod.named_buffers()) == []
                assert list(mod.named_children()) == []
                assert mod.up.shape == (H, d, W)
                assert mod.down.shape == (H, W, d)
                bound = 1.0 / math.sqrt(d)
                assert mod.up.min().item() >= -bound - 1e-7
                assert mod.up.max().item() <= bound + 1e-7
                assert torch.equal(mod.down, torch.zeros(H, W, d))

                gain, code_none = mod(coarse, fine, merged, trace=False)
                gain_tr, code = mod(coarse, fine, merged, trace=True)
                assert code_none is None
                assert code is not None and code.shape == (B, T, H, W)
                assert torch.equal(gain, gain_tr)
                assert torch.equal(gain, torch.ones((B, T, D)))
                assert torch.equal(mod.query(q, gain), q)
                assert torch.equal(mod.value(read, gain), read)


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("k", [0, 2, 6])
def test_fp64_hand_calculation_per_head(source: str, k: int) -> None:
    B, T, D, H, W = 2, 4, 12, 3, 6
    gen = torch.Generator(device="cpu").manual_seed(22 + k)
    # Non-contiguous [B, T, D] inputs
    coarse = torch.randn((B, D, T), generator=gen, dtype=torch.float64).transpose(1, 2)
    fine = torch.randn((B, D, T), generator=gen, dtype=torch.float64).transpose(1, 2)
    merged = torch.randn((B, D, T), generator=gen, dtype=torch.float64).transpose(1, 2)
    assert not coarse.is_contiguous()

    mod = ContextGain(D, H, W, k, source, "both").double()
    with torch.no_grad():
        mod.down.copy_(torch.randn(mod.down.shape, generator=gen, dtype=torch.float64) * 0.4)

    gain, code = mod(coarse, fine, merged, trace=True)
    ref_gain, ref_code = _hand_forward_fp64(mod, coarse, fine, merged)
    assert code is not None
    assert gain.dtype == torch.float64 and code.dtype == torch.float64
    assert torch.allclose(code, ref_code, atol=1e-13, rtol=1e-13)
    assert torch.allclose(gain, ref_gain, atol=1e-13, rtol=1e-13)

    if 0 < k < W:
        assert ((code > 0).sum(dim=-1) <= k).all()
        # Explicitly verify divisor is W rather than k using a deterministic active vector
        mod_w = ContextGain(D, H, W, k, source, "both").double()
        with torch.no_grad():
            mod_w.up.zero_()
            mod_w.up[:, 0, 0] = 2.0
            mod_w.up[:, 0, 1] = 1.0
        x_det = torch.zeros((1, 1, D), dtype=torch.float64)
        for h in range(H):
            x_det[0, 0, h * (D // H)] = 1.0
        _, code_det = mod_w(x_det, x_det, x_det, trace=True)
        assert code_det is not None
        mean_over_w = code_det.pow(2).mean(dim=-1)
        mean_over_k = code_det.pow(2).sum(dim=-1) / float(k)
        assert torch.allclose(mean_over_w, torch.ones_like(mean_over_w), atol=1e-5)
        assert torch.allclose(mean_over_k, torch.full_like(mean_over_k, float(W) / float(k)), atol=1e-4)

    if k == 0:
        mod_full = ContextGain(D, H, W, W, source, "both").double()
        with torch.no_grad():
            mod_full.up.copy_(mod.up)
            mod_full.down.copy_(mod.down)
        gain_full, code_full = mod_full(coarse, fine, merged, trace=True)
        assert torch.allclose(gain, gain_full, atol=1e-14, rtol=1e-14)
        assert code_full is not None and torch.allclose(code, code_full, atol=1e-14, rtol=1e-14)

    # Zero vector after ReLU stays exact zero with finite gradients
    mod_zero = ContextGain(D, H, W, k, source, "both").double()
    with torch.no_grad():
        mod_zero.up.fill_(-1.0)
        mod_zero.down.copy_(mod.down)
    pos_in = torch.ones((B, T, D), dtype=torch.float64, requires_grad=True)
    g_z, c_z = mod_zero(pos_in, pos_in, pos_in, trace=True)
    assert c_z is not None
    assert torch.equal(c_z, torch.zeros_like(c_z))
    assert torch.equal(g_z, torch.ones_like(g_z))
    g_z.sum().backward()
    assert torch.isfinite(mod_zero.down.grad).all()
    assert torch.isfinite(mod_zero.up.grad).all()


@pytest.mark.parametrize("source", SOURCES)
def test_source_isolation_and_no_cross_token_causality(source: str) -> None:
    B, T, D, H, W, k = 2, 5, 12, 3, 6, 2
    gen = torch.Generator(device="cpu").manual_seed(33)
    coarse = torch.randn((B, T, D), generator=gen, dtype=torch.float64)
    fine = torch.randn((B, T, D), generator=gen, dtype=torch.float64)
    merged = torch.randn((B, T, D), generator=gen, dtype=torch.float64)

    mod = ContextGain(D, H, W, k, source, "both").double()
    with torch.no_grad():
        mod.down.copy_(torch.randn(mod.down.shape, generator=gen, dtype=torch.float64) * 0.5)

    g0, c0 = mod(coarse, fine, merged, trace=True)
    assert c0 is not None

    # Mutating non-selected inputs changes nothing
    alt = {"coarse": coarse.clone(), "fine": fine.clone(), "merged": merged.clone()}
    for name in SOURCES:
        if name != source:
            alt[name] = torch.randn((B, T, D), generator=gen, dtype=torch.float64)
    g_other, c_other = mod(alt["coarse"], alt["fine"], alt["merged"], trace=True)
    assert torch.equal(g0, g_other)
    assert c_other is not None and torch.equal(c0, c_other)

    # Mutating future tokens leaves prefix bitwise identical (no cross-token mixing)
    cut = 3
    alt_fut = {"coarse": coarse.clone(), "fine": fine.clone(), "merged": merged.clone()}
    alt_fut[source][:, cut:, :] = torch.randn((B, T - cut, D), generator=gen, dtype=torch.float64)
    g_fut, c_fut = mod(alt_fut["coarse"], alt_fut["fine"], alt_fut["merged"], trace=True)
    assert c_fut is not None
    assert torch.equal(g0[:, :cut, :], g_fut[:, :cut, :])
    assert torch.equal(c0[:, :cut, :, :], c_fut[:, :cut, :, :])

    # Backward from single position t0 affects only t0 of selected source
    t0 = 2
    in_g = {
        "coarse": coarse.clone().requires_grad_(True),
        "fine": fine.clone().requires_grad_(True),
        "merged": merged.clone().requires_grad_(True),
    }
    g_b, _ = mod(in_g["coarse"], in_g["fine"], in_g["merged"])
    g_b[:, t0, :].pow(2).sum().backward()
    for name in SOURCES:
        if name != source:
            assert in_g[name].grad is None
        else:
            grad = in_g[name].grad
            assert grad is not None
            assert grad[:, t0, :].abs().max() > 0
            for t in range(T):
                if t != t0:
                    assert torch.equal(grad[:, t, :], torch.zeros_like(grad[:, t, :]))


@pytest.mark.parametrize("site", SITES)
def test_gradients_at_init_and_after_one_step(site: str) -> None:
    B, T, D, H, W, k = 2, 4, 12, 3, 6, 2
    gen = torch.Generator(device="cpu").manual_seed(44)
    coarse = torch.randn((B, T, D), generator=gen)
    fine = torch.randn((B, T, D), generator=gen)
    merged = torch.randn((B, T, D), generator=gen)
    q_in = torch.randn((B, T, D), generator=gen)
    v_in = torch.randn((B, T, D), generator=gen)

    mod = ContextGain(D, H, W, k, "coarse", site)
    opt = torch.optim.SGD(mod.parameters(), lr=0.5)

    # Step 0 (initialization: down == 0)
    c0 = coarse.clone().requires_grad_(True)
    f0 = fine.clone().requires_grad_(True)
    m0 = merged.clone().requires_grad_(True)
    q0 = q_in.clone().requires_grad_(True)
    v0 = v_in.clone().requires_grad_(True)

    gain0, _ = mod(c0, f0, m0)
    q_out0 = mod.query(q0, gain0)
    v_out0 = mod.value(v0, gain0)
    if site == "q":
        assert v_out0 is v0
    elif site == "v":
        assert q_out0 is q0

    loss0 = (q_out0.pow(2).sum() if site in ("q", "both") else 0.0) + (
        v_out0.pow(2).sum() if site in ("v", "both") else 0.0
    )
    loss0.backward()

    assert mod.down.grad is not None and mod.down.grad.abs().max() > 0
    assert mod.up.grad is not None and torch.equal(mod.up.grad, torch.zeros_like(mod.up))
    assert c0.grad is not None and torch.equal(c0.grad, torch.zeros_like(c0))
    assert f0.grad is None and m0.grad is None

    up_before = mod.up.detach().clone()
    opt.step()
    assert torch.equal(mod.up, up_before)
    assert mod.down.abs().max() > 0

    # Step 1 (after one optimizer step: down != 0 -> up and source receive non-zero grads)
    opt.zero_grad()
    c1 = coarse.clone().requires_grad_(True)
    f1 = fine.clone().requires_grad_(True)
    m1 = merged.clone().requires_grad_(True)
    q1 = q_in.clone().requires_grad_(True)
    v1 = v_in.clone().requires_grad_(True)

    gain1, _ = mod(c1, f1, m1)
    assert (gain1 - 1.0).abs().max() > 1e-4
    q_out1 = mod.query(q1, gain1)
    v_out1 = mod.value(v1, gain1)

    loss1 = (q_out1.pow(2).sum() if site in ("q", "both") else 0.0) + (
        v_out1.pow(2).sum() if site in ("v", "both") else 0.0
    )
    loss1.backward()

    assert mod.down.grad is not None and mod.down.grad.abs().max() > 0
    assert mod.up.grad is not None and mod.up.grad.abs().max() > 0
    assert c1.grad is not None and c1.grad.abs().max() > 0
    assert f1.grad is None and m1.grad is None


def test_gain_range_bounds() -> None:
    B, T, D, H, W, k = 2, 4, 8, 2, 4, 2
    gen = torch.Generator(device="cpu").manual_seed(55)
    x = torch.randn((B, T, D), generator=gen, requires_grad=True)

    mod = ContextGain(D, H, W, k, "merged", "both")
    with torch.no_grad():
        mod.down.copy_(torch.randn(mod.down.shape, generator=gen) * 0.5)
    gain_mod, _ = mod(x, x, x)
    assert (gain_mod > 0.0).all() and (gain_mod < 2.0).all()

    # Extreme finite down weights saturate smoothly into [0, 2] with finite grads
    with torch.no_grad():
        mod.down.copy_(torch.randn(mod.down.shape, generator=gen) * 500.0)
    gain_ext, _ = mod(x, x, x)
    assert torch.isfinite(gain_ext).all()
    assert (gain_ext >= 0.0).all() and (gain_ext <= 2.0).all()
    gain_ext.sum().backward()
    assert torch.isfinite(mod.down.grad).all()
    assert torch.isfinite(mod.up.grad).all()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("site", SITES)
def test_cpu_autocast_bf16_and_dtype_preservation(site: str) -> None:
    B, T, D, H, W, k = 2, 4, 12, 3, 6, 2
    gen = torch.Generator(device="cpu").manual_seed(66)

    mod = ContextGain(D, H, W, k, "fine", site)
    with torch.no_grad():
        mod.down.copy_(torch.randn(mod.down.shape, generator=gen) * 0.3)

    coarse = torch.randn((B, T, D), generator=gen, dtype=torch.float32)
    fine = torch.randn((B, T, D), generator=gen, dtype=torch.bfloat16).requires_grad_(True)
    merged = torch.randn((B, T, D), generator=gen, dtype=torch.bfloat16)
    q_bf = torch.randn((B, T, D), generator=gen, dtype=torch.bfloat16).requires_grad_(True)
    v_bf = torch.randn((B, T, D), generator=gen, dtype=torch.bfloat16).requires_grad_(True)
    q_f32 = torch.randn((B, T, D), generator=gen, dtype=torch.float32)
    v_f32 = torch.randn((B, T, D), generator=gen, dtype=torch.float32)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        gain, code = mod(coarse, fine, merged, trace=True)
        q_out_bf = mod.query(q_bf, gain)
        v_out_bf = mod.value(v_bf, gain)
        q_out_f32 = mod.query(q_f32, gain)
        v_out_f32 = mod.value(v_f32, gain)

    assert code is not None
    assert gain.dtype == torch.float32 and code.dtype == torch.float32
    assert q_out_bf.dtype == torch.bfloat16 and v_out_bf.dtype == torch.bfloat16
    assert q_out_f32.dtype == torch.float32 and v_out_f32.dtype == torch.float32
    assert torch.isfinite(gain).all() and torch.isfinite(code).all()

    loss = q_out_bf.float().sum() + v_out_bf.float().sum()
    loss.backward()
    assert torch.isfinite(mod.down.grad).all() and torch.isfinite(mod.up.grad).all()
    assert fine.grad is not None and torch.isfinite(fine.grad).all()

    # float64 stays float64 even inside CPU BF16 autocast
    mod64 = ContextGain(D, H, W, k, "fine", site).double()
    with torch.no_grad():
        mod64.down.copy_(mod.down.double())
    x64 = torch.randn((B, T, D), generator=gen, dtype=torch.float64)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        g64, c64 = mod64(x64, x64, x64, trace=True)
        q64 = mod64.query(x64, g64)
        v64 = mod64.value(x64, g64)
    assert c64 is not None
    assert g64.dtype == torch.float64 and c64.dtype == torch.float64
    assert q64.dtype == torch.float64 and v64.dtype == torch.float64


def test_invalid_args_and_shapes() -> None:
    with pytest.raises(ValueError):
        ContextGain(0, 2, 4, 1, "coarse", "q")
    with pytest.raises(ValueError):
        ContextGain(True, 1, 4, 1, "coarse", "q")
    with pytest.raises(ValueError):
        ContextGain(8, 0, 4, 1, "coarse", "q")
    with pytest.raises(ValueError):
        ContextGain(8, True, 4, 1, "coarse", "q")
    with pytest.raises(ValueError):
        ContextGain(10, 3, 4, 1, "coarse", "q")
    with pytest.raises(ValueError):
        ContextGain(8, 2, 0, 0, "coarse", "q")
    with pytest.raises(ValueError):
        ContextGain(8, 2, True, 0, "coarse", "q")
    with pytest.raises(ValueError):
        ContextGain(8, 2, 4, -1, "coarse", "q")
    with pytest.raises(ValueError):
        ContextGain(8, 2, 4, 5, "coarse", "q")
    with pytest.raises(ValueError):
        ContextGain(8, 2, 4, True, "coarse", "q")
    with pytest.raises(ValueError):
        ContextGain(8, 2, 4, False, "coarse", "q")
    with pytest.raises(ValueError):
        ContextGain(8, 2, 4, 2, "unknown", "q")
    with pytest.raises(ValueError):
        ContextGain(8, 2, 4, 2, "coarse", "kv")

    mod = ContextGain(8, 2, 4, 2, "coarse", "both")
    x = torch.randn(2, 3, 8)
    with pytest.raises(ValueError):
        mod(x[:, 0], x[:, 0], x[:, 0])
    with pytest.raises(ValueError):
        mod(x, torch.randn(2, 4, 8), x)
    with pytest.raises(ValueError):
        mod(torch.randn(2, 3, 6), torch.randn(2, 3, 6), torch.randn(2, 3, 6))
    with pytest.raises(ValueError):
        mod.query(torch.randn(2, 3, 6), torch.ones(2, 3, 6))
    with pytest.raises(ValueError):
        mod.query(x, torch.ones(2, 4, 8))
    with pytest.raises(ValueError):
        mod.value(x[:, 0], torch.ones(2, 8))
