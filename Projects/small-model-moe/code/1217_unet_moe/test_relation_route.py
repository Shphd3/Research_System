import math
import pytest
import torch

from relation_route import FEATURES, RelationRoute


def _hand_encode_fp64(
    need: torch.Tensor,
    read: torch.Tensor,
    k: int,
    feature: str,
) -> torch.Tensor:
    n64 = need.to(dtype=torch.float64)
    r64 = read.to(dtype=torch.float64)
    B, T, d = n64.shape
    out = torch.empty((B, T, 4 * d), dtype=torch.float64, device=need.device)
    s2 = math.sqrt(2.0)

    for b in range(B):
        for t in range(T):
            nv = n64[b, t]
            rv = r64[b, t]
            a = nv / torch.sqrt((nv * nv).mean() + 1e-6)
            b_vec = rv / torch.sqrt((rv * rv).mean() + 1e-6)
            if feature == "relation":
                raw = torch.cat((a * b_vec, -(a * b_vec), (a - b_vec) / s2, (b_vec - a) / s2), dim=0)
            else:
                raw = torch.cat((a, -a, b_vec, -b_vec), dim=0)
            act = torch.clamp(raw, min=0.0)
            if 0 < k < 4 * d:
                _, idx = torch.topk(act, k=k, largest=True, sorted=False)
                sparse = torch.zeros_like(act)
                for pos in idx.tolist():
                    sparse[pos] = act[pos]
            else:
                sparse = act
            # Final RMSNorm over entire 4d vector
            rms = torch.sqrt((sparse * sparse).sum() / float(4 * d) + 1e-6)
            out[b, t] = sparse / rms
    return out


def test_init_zero_no_rng_and_equal_params() -> None:
    dim, experts = 6, 4
    cpu_before = torch.get_rng_state()
    cuda_before = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    mods = [
        RelationRoute(dim, experts, k=k, feature=feat)
        for feat in FEATURES
        for k in (0, 1, 5, 4 * dim)
    ]

    assert torch.equal(torch.get_rng_state(), cpu_before)
    if cuda_before is not None:
        for b, a in zip(cuda_before, torch.cuda.get_rng_state_all()):
            assert torch.equal(b, a)

    gen = torch.Generator(device="cpu").manual_seed(11)
    need = torch.randn((2, 4, dim), generator=gen)
    read = torch.randn((2, 4, dim), generator=gen)

    for mod in mods:
        assert set(dict(mod.named_parameters()).keys()) == {"weight"}
        assert list(mod.named_buffers()) == []
        assert list(mod.named_children()) == []
        assert mod.weight.shape == (experts, 4 * dim)
        assert sum(p.numel() for p in mod.parameters()) == 4 * dim * experts
        assert torch.equal(mod.weight, torch.zeros((experts, 4 * dim)))
        out = mod(need, read)
        assert out.shape == (2, 4, experts)
        assert torch.equal(out, torch.zeros((2, 4, experts)))


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("k", [0, 1, 5, 24])
def test_formula_signs_and_hand_calculation(feature: str, k: int) -> None:
    B, T, d, E = 2, 4, 6, 5
    gen = torch.Generator(device="cpu").manual_seed(22 + k)
    need = torch.randn((B, d, T), generator=gen, dtype=torch.float64).transpose(1, 2)
    read = torch.randn((B, d, T), generator=gen, dtype=torch.float64).transpose(1, 2)
    assert not need.is_contiguous() and not read.is_contiguous()

    mod = RelationRoute(d, E, k=k, feature=feature).double()
    with torch.no_grad():
        mod.weight.copy_(torch.randn((E, 4 * d), generator=gen, dtype=torch.float64) * 0.4)

    feat = mod.encode(need, read)
    ref_feat = _hand_encode_fp64(need, read, k=k, feature=feature)
    assert feat.dtype == torch.float64
    assert torch.allclose(feat, ref_feat, atol=1e-13, rtol=1e-13)

    logits = mod(need, read)
    ref_logits = ref_feat @ mod.weight.T
    assert logits.dtype == torch.float64
    assert torch.allclose(logits, ref_logits, atol=1e-13, rtol=1e-13)


def test_relation_and_separate_sign_semantics() -> None:
    d, E = 4, 3
    rel = RelationRoute(d, E, k=0, feature="relation")
    sep = RelationRoute(d, E, k=0, feature="separate")

    v = torch.tensor([[[1.0, -2.0, 0.5, -0.5]]], dtype=torch.float64)

    # need == read: only a*b block [0:d] is positive; -a*b, a-b, b-a blocks are strictly zero
    same = rel.encode(v, v)
    assert (same[..., :d] > 0).all()
    assert torch.equal(same[..., d:], torch.zeros_like(same[..., d:]))

    # need == -read: a*b block [0:d] is zero; -a*b block [d:2d] is positive; diff blocks match sign of v
    opp = rel.encode(v, -v)
    assert torch.equal(opp[..., :d], torch.zeros_like(opp[..., :d]))
    assert (opp[..., d : 2 * d] > 0).all()
    assert (opp[..., 2 * d : 3 * d] > 0).tolist() == (v > 0).tolist()
    assert (opp[..., 3 * d : 4 * d] > 0).tolist() == (v < 0).tolist()

    # separate blocks match ReLU(a), ReLU(-a), ReLU(b), ReLU(-b)
    v2 = torch.tensor([[[-1.0, 2.0, -0.5, 1.5]]], dtype=torch.float64)
    s_feat = sep.encode(v, v2)
    assert (s_feat[..., :d] > 0).tolist() == (v > 0).tolist()
    assert (s_feat[..., d : 2 * d] > 0).tolist() == (v < 0).tolist()
    assert (s_feat[..., 2 * d : 3 * d] > 0).tolist() == (v2 > 0).tolist()
    assert (s_feat[..., 3 * d : 4 * d] > 0).tolist() == (v2 < 0).tolist()


@pytest.mark.parametrize("feature", FEATURES)
def test_sparsity_boundaries_and_full_4d_norm(feature: str) -> None:
    B, T, d, E = 2, 3, 6, 4
    gen = torch.Generator(device="cpu").manual_seed(33)
    need = torch.randn((B, T, d), generator=gen, dtype=torch.float64)
    read = torch.randn((B, T, d), generator=gen, dtype=torch.float64)

    m_dense = RelationRoute(d, E, k=0, feature=feature)
    m_full = RelationRoute(d, E, k=4 * d, feature=feature)
    m_k1 = RelationRoute(d, E, k=1, feature=feature)
    m_k3 = RelationRoute(d, E, k=3, feature=feature)

    f_dense = m_dense.encode(need, read)
    f_full = m_full.encode(need, read)
    assert torch.allclose(f_dense, f_full, atol=1e-14, rtol=1e-14)

    f_k1 = m_k1.encode(need, read)
    assert ((f_k1 > 0).sum(dim=-1) <= 1).all()
    assert torch.equal(f_k1[f_k1 == 0], torch.zeros_like(f_k1[f_k1 == 0]))

    f_k3 = m_k3.encode(need, read)
    assert ((f_k3 > 0).sum(dim=-1) <= 3).all()

    # Deterministic check that final RMSNorm divides by 4*d (not k)
    x_det = torch.tensor([[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]], dtype=torch.float64)
    f_det = m_k3.encode(x_det, x_det)
    mean_over_4d = f_det.pow(2).mean(dim=-1)
    mean_over_k = f_det.pow(2).sum(dim=-1) / 3.0
    assert torch.allclose(mean_over_4d, torch.ones_like(mean_over_4d), atol=1e-5)
    assert torch.allclose(mean_over_k, torch.full_like(mean_over_k, float(4 * d) / 3.0), atol=1e-4)


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("k", [0, 3, 16])
def test_zero_inputs_no_nan_and_finite_grads(feature: str, k: int) -> None:
    B, T, d, E = 2, 3, 4, 4
    mod = RelationRoute(d, E, k=k, feature=feature).double()
    gen = torch.Generator(device="cpu").manual_seed(44)
    with torch.no_grad():
        mod.weight.copy_(torch.randn((E, 4 * d), generator=gen, dtype=torch.float64) * 0.5)

    z_n = torch.zeros((B, T, d), dtype=torch.float64, requires_grad=True)
    z_r = torch.zeros((B, T, d), dtype=torch.float64, requires_grad=True)
    feat = mod.encode(z_n, z_r)
    logits = mod(z_n, z_r)
    assert torch.equal(feat, torch.zeros((B, T, 4 * d), dtype=torch.float64))
    assert torch.equal(logits, torch.zeros((B, T, E), dtype=torch.float64))
    logits.sum().backward()
    assert torch.isfinite(mod.weight.grad).all()
    assert torch.isfinite(z_n.grad).all() and torch.isfinite(z_r.grad).all()

    # One side zero, other side non-zero
    mod.zero_grad()
    nz = torch.randn((B, T, d), generator=gen, dtype=torch.float64, requires_grad=True)
    z2 = torch.zeros((B, T, d), dtype=torch.float64, requires_grad=True)
    out2 = mod(nz, z2)
    assert torch.isfinite(out2).all()
    out2.sum().backward()
    assert torch.isfinite(mod.weight.grad).all()
    assert torch.isfinite(nz.grad).all() and torch.isfinite(z2.grad).all()


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
@pytest.mark.parametrize("feature", FEATURES)
def test_mixed_dtypes_and_bf16_autocast(device_type: str, feature: str) -> None:
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device(device_type)
    B, T, d, E = 2, 4, 6, 4
    gen = torch.Generator(device="cpu").manual_seed(55)

    mod = RelationRoute(d, E, k=4, feature=feature).to(device)
    with torch.no_grad():
        mod.weight.copy_(torch.randn((E, 4 * d), generator=gen).to(device) * 0.3)

    # Both float64 -> float64
    n64 = torch.randn((B, T, d), generator=gen, dtype=torch.float64).to(device)
    r64 = torch.randn((B, T, d), generator=gen, dtype=torch.float64).to(device)
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
        e64 = mod.encode(n64, r64)
        y64 = mod(n64, r64)
    assert e64.dtype == torch.float64 and y64.dtype == torch.float64

    # Mixed (float64, float32) -> float32
    r32 = r64.float()
    assert mod.encode(n64, r32).dtype == torch.float32
    assert mod(n64, r32).dtype == torch.float32
    assert mod(r32, n64).dtype == torch.float32

    # Mixed (bfloat16, float32) and (bfloat16, bfloat16) under BF16 autocast -> float32
    n_bf = n64.to(dtype=torch.bfloat16).detach().requires_grad_(True)
    r_f32 = r32.detach().requires_grad_(True)
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
        e_mix = mod.encode(n_bf, r_f32)
        y_mix = mod(n_bf, r_f32)
    assert e_mix.dtype == torch.float32 and y_mix.dtype == torch.float32
    assert torch.isfinite(y_mix).all()
    y_mix.sum().backward()
    for t in (mod.weight.grad, n_bf.grad, r_f32.grad):
        assert t is not None and torch.isfinite(t).all()


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("k", [0, 5])
def test_gradients_init_nonzero_gradcheck_and_causality(feature: str, k: int) -> None:
    B, T, d, E = 1, 5, 4, 3
    gen = torch.Generator(device="cpu").manual_seed(66 + k)
    need0 = torch.randn((B, T, d), generator=gen, dtype=torch.float64)
    read0 = torch.randn((B, T, d), generator=gen, dtype=torch.float64)

    # Step 0 (zero weight): weight gets non-zero grad, inputs get zero grad
    mod = RelationRoute(d, E, k=k, feature=feature).double()
    n0 = need0.clone().requires_grad_(True)
    r0 = read0.clone().requires_grad_(True)
    w_loss = torch.randn((B, T, E), generator=gen, dtype=torch.float64)
    (mod(n0, r0) * w_loss).sum().backward()
    assert mod.weight.grad is not None and mod.weight.grad.abs().max() > 0
    assert n0.grad is not None and torch.equal(n0.grad, torch.zeros_like(n0))
    assert r0.grad is not None and torch.equal(r0.grad, torch.zeros_like(r0))

    # Non-zero weight: gradcheck and strict per-token causality
    with torch.no_grad():
        mod.weight.copy_(torch.randn((E, 4 * d), generator=gen, dtype=torch.float64) * 0.4)

    def fn(ni: torch.Tensor, ri: torch.Tensor, wi: torch.Tensor) -> torch.Tensor:
        return torch.func.functional_call(mod, {"weight": wi}, (ni, ri))

    assert torch.autograd.gradcheck(
        fn,
        (
            need0[:, :3].clone().requires_grad_(True),
            read0[:, :3].clone().requires_grad_(True),
            mod.weight.detach().clone().requires_grad_(True),
        ),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    # Causality: mutating tokens >= cut leaves prefix bitwise identical
    cut = 3
    need_alt = need0.clone()
    read_alt = read0.clone()
    need_alt[:, cut:, :] = torch.randn((B, T - cut, d), generator=gen, dtype=torch.float64)
    read_alt[:, cut:, :] = torch.randn((B, T - cut, d), generator=gen, dtype=torch.float64)
    assert torch.equal(mod.encode(need0, read0)[:, :cut, :], mod.encode(need_alt, read_alt)[:, :cut, :])
    assert torch.equal(mod(need0, read0)[:, :cut, :], mod(need_alt, read_alt)[:, :cut, :])

    # Backward from single position t0 affects only t0
    t0 = 2
    ng = need0.clone().requires_grad_(True)
    rg = read0.clone().requires_grad_(True)
    mod.zero_grad()
    mod(ng, rg)[:, t0, :].pow(2).sum().backward()
    assert ng.grad[:, t0, :].abs().max() > 0
    assert rg.grad[:, t0, :].abs().max() > 0
    for t in range(T):
        if t != t0:
            assert torch.equal(ng.grad[:, t, :], torch.zeros_like(ng.grad[:, t, :]))
            assert torch.equal(rg.grad[:, t, :], torch.zeros_like(rg.grad[:, t, :]))


def test_invalid_args_and_shapes() -> None:
    with pytest.raises(ValueError):
        RelationRoute(0, 4)
    with pytest.raises(ValueError):
        RelationRoute(True, 4)
    with pytest.raises(ValueError):
        RelationRoute(4, 0)
    with pytest.raises(ValueError):
        RelationRoute(4, False)
    with pytest.raises(ValueError):
        RelationRoute(4, 3, k=-1)
    with pytest.raises(ValueError):
        RelationRoute(4, 3, k=17)
    with pytest.raises(ValueError):
        RelationRoute(4, 3, k=True)
    with pytest.raises(ValueError):
        RelationRoute(4, 3, k=False)
    with pytest.raises(ValueError):
        RelationRoute(4, 3, feature="unknown")

    mod = RelationRoute(4, 3, k=2, feature="relation")
    x = torch.randn(2, 3, 4)
    with pytest.raises(ValueError):
        mod.encode(x[:, 0], x[:, 0])
    with pytest.raises(ValueError):
        mod.encode(x, torch.randn(2, 4, 4))
    with pytest.raises(ValueError):
        mod.encode(torch.randn(2, 3, 5), torch.randn(2, 3, 5))
    with pytest.raises(ValueError):
        mod(x.long(), x.long())
