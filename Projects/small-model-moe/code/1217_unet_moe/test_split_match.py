import math
import pytest
import torch
from torch import nn

from split_match import MODES, SplitProjection, attend


def _ref_attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cut: int,
    mode: str,
    floor: float = 0.125,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, T, d = q.shape
    dv = v.shape[-1]
    q64 = q.to(dtype=torch.float64)
    k64 = k.to(dtype=torch.float64)
    v64 = v.to(dtype=torch.float64)

    probs = torch.zeros((B, H, T, T), dtype=torch.float64, device=q.device)
    read = torch.zeros((B, H, T, dv), dtype=torch.float64, device=v.device)

    for b in range(B):
        for h in range(H):
            for i in range(T):
                c_row = []
                f_row = []
                for j in range(i + 1):
                    c_ij = torch.dot(q64[b, h, i, :cut], k64[b, h, j, :cut]) / math.sqrt(cut)
                    f_ij = torch.dot(q64[b, h, i, cut:], k64[b, h, j, cut:]) / math.sqrt(d - cut)
                    c_row.append(c_ij)
                    f_row.append(f_ij)
                c_vec = torch.stack(c_row)
                f_vec = torch.stack(f_row)

                if mode == "support":
                    # Shift f_vec for numerical safety in direct mass formula
                    f_shift = f_vec - f_vec.max()
                    mass = torch.exp(f_shift) * (floor + (1.0 - floor) * torch.sigmoid(c_vec))
                    p_vec = mass / mass.sum()
                elif mode == "global":
                    m_max = torch.maximum(c_vec.max(), f_vec.max())
                    mass = torch.exp(c_vec - m_max) + torch.exp(f_vec - m_max)
                    p_vec = mass / mass.sum()
                elif mode == "fine":
                    f_shift = f_vec - f_vec.max()
                    mass = torch.exp(f_shift)
                    p_vec = mass / mass.sum()
                elif mode == "dot":
                    dot_vec = torch.stack(
                        [torch.dot(q64[b, h, i], k64[b, h, j]) / math.sqrt(d) for j in range(i + 1)]
                    )
                    dot_shift = dot_vec - dot_vec.max()
                    mass = torch.exp(dot_shift)
                    p_vec = mass / mass.sum()
                else:
                    raise AssertionError(f"unexpected mode {mode}")

                probs[b, h, i, : i + 1] = p_vec
                read[b, h, i] = (p_vec.unsqueeze(-1) * v64[b, h, : i + 1]).sum(dim=0)

    return read, probs


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dv", [3, 13])
def test_joint_probs_float64_and_different_dv(mode: str, dv: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(101)
    B, H, T, d, cut = 2, 3, 6, 10, 4
    q = torch.randn((B, H, T, d), generator=gen, dtype=torch.float64)
    k = torch.randn((B, H, T, d), generator=gen, dtype=torch.float64)
    v = torch.randn((B, H, T, dv), generator=gen, dtype=torch.float64)

    read, probs = attend(q, k, v, cut=cut, mode=mode, floor=0.2, trace=True)
    read_no_trace, probs_none = attend(q, k, v, cut=cut, mode=mode, floor=0.2, trace=False)
    ref_read, ref_probs = _ref_attend(q, k, v, cut=cut, mode=mode, floor=0.2)

    assert probs_none is None
    assert probs is not None
    assert read.shape == (B, H, T, dv) and read.dtype == torch.float64
    assert probs.shape == (B, H, T, T) and probs.dtype == torch.float64
    assert torch.equal(read, read_no_trace)
    assert torch.allclose(probs, ref_probs, atol=1e-13, rtol=1e-13)
    assert torch.allclose(read, ref_read, atol=1e-13, rtol=1e-13)
    assert torch.allclose(probs.sum(dim=-1), torch.ones((B, H, T), dtype=torch.float64), atol=1e-13)

    if mode == "global":
        # Verify global joint softmax != average of two separate softmaxes
        mask = torch.ones((T, T), dtype=torch.bool).triu(diagonal=1)
        c = (q[..., :cut] @ k[..., :cut].transpose(-2, -1)) / math.sqrt(cut)
        f = (q[..., cut:] @ k[..., cut:].transpose(-2, -1)) / math.sqrt(d - cut)
        avg_probs = 0.5 * (
            torch.softmax(c.masked_fill(mask, float("-inf")), dim=-1)
            + torch.softmax(f.masked_fill(mask, float("-inf")), dim=-1)
        )
        assert (probs - avg_probs).abs().max() > 1e-2


def test_support_constant_coarse_matches_fine() -> None:
    gen = torch.Generator(device="cpu").manual_seed(202)
    B, H, T, d, cut, dv = 2, 3, 7, 8, 3, 5
    q = torch.randn((B, H, T, d), generator=gen, dtype=torch.float64)
    k = torch.randn((B, H, T, d), generator=gen, dtype=torch.float64)
    v = torch.randn((B, H, T, dv), generator=gen, dtype=torch.float64)

    # Make coarse key identical across all positions t so c[b, h, i, j] depends only on (b, h, i)
    k[:, :, :, :cut] = k[:, :, :1, :cut].expand(B, H, T, cut)

    read_sup, probs_sup = attend(q, k, v, cut=cut, mode="support", floor=0.125, trace=True)
    read_fine, probs_fine = attend(q, k, v, cut=cut, mode="fine", floor=0.125, trace=True)

    assert probs_sup is not None and probs_fine is not None
    assert torch.allclose(probs_sup, probs_fine, atol=1e-13, rtol=1e-13)
    assert torch.allclose(read_sup, read_fine, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("floor", [0.125, 0.25, 0.05])
def test_support_extreme_wrong_coarse_reversal_bound(floor: float) -> None:
    # Construct two keys j=0, j=1 visible at query i=1 with extreme opposing coarse scores:
    # c[1, 0] = -100 (strongly disfavored by coarse), c[1, 1] = +100 (strongly favored by coarse).
    # Fine difference df = f[1, 0] - f[1, 1] has exact reversal threshold log(1 / floor).
    B, H, T, d, cut, dv = 1, 1, 2, 4, 2, 2
    bound = math.log(1.0 / floor)
    eps = 0.05

    def make_qk(df: float) -> tuple[torch.Tensor, torch.Tensor]:
        q = torch.zeros((B, H, T, d), dtype=torch.float64)
        k = torch.zeros((B, H, T, d), dtype=torch.float64)
        # Query i=1: q_c = [sqrt(cut), 0], q_f = [sqrt(d - cut), 0]
        q[0, 0, 1, 0] = math.sqrt(cut)
        q[0, 0, 1, cut] = math.sqrt(d - cut)
        # Key j=0: c = -100, f = df
        k[0, 0, 0, 0] = -100.0
        k[0, 0, 0, cut] = df
        # Key j=1: c = +100, f = 0
        k[0, 0, 1, 0] = 100.0
        k[0, 0, 1, cut] = 0.0
        return q, k

    v = torch.eye(T, dv, dtype=torch.float64).view(B, H, T, dv)

    # Just below threshold: wrong coarse still wins
    q_lo, k_lo = make_qk(bound - eps)
    _, p_lo = attend(q_lo, k_lo, v, cut=cut, mode="support", floor=floor, trace=True)
    assert p_lo is not None
    assert p_lo[0, 0, 1, 0] < p_lo[0, 0, 1, 1]
    assert math.isclose(math.log(p_lo[0, 0, 1, 0].item() / p_lo[0, 0, 1, 1].item()), -eps, rel_tol=1e-9, abs_tol=1e-9)

    # Just above threshold: fine overturns extreme wrong coarse
    q_hi, k_hi = make_qk(bound + eps)
    _, p_hi = attend(q_hi, k_hi, v, cut=cut, mode="support", floor=floor, trace=True)
    assert p_hi is not None
    assert p_hi[0, 0, 1, 0] > p_hi[0, 0, 1, 1]
    assert math.isclose(math.log(p_hi[0, 0, 1, 0].item() / p_hi[0, 0, 1, 1].item()), eps, rel_tol=1e-9, abs_tol=1e-9)

    # By contrast, unbounded dot cannot overturn c_diff = -200 with df = bound + eps
    _, p_dot = attend(q_hi, k_hi, v, cut=cut, mode="dot", floor=floor, trace=True)
    assert p_dot is not None
    assert p_dot[0, 0, 1, 0] < p_dot[0, 0, 1, 1]


@pytest.mark.parametrize("mode", MODES)
def test_future_invisibility_forward_and_backward(mode: str) -> None:
    gen = torch.Generator(device="cpu").manual_seed(303)
    B, H, T, d, cut, dv = 2, 3, 7, 8, 3, 5
    prefix = 4

    q = torch.randn((B, H, T, d), generator=gen, dtype=torch.float64)
    k = torch.randn((B, H, T, d), generator=gen, dtype=torch.float64)
    v = torch.randn((B, H, T, dv), generator=gen, dtype=torch.float64)

    q2, k2, v2 = q.clone(), k.clone(), v.clone()
    q2[:, :, prefix:, :] = torch.randn((B, H, T - prefix, d), generator=gen, dtype=torch.float64)
    k2[:, :, prefix:, :] = torch.randn((B, H, T - prefix, d), generator=gen, dtype=torch.float64)
    v2[:, :, prefix:, :] = torch.randn((B, H, T - prefix, dv), generator=gen, dtype=torch.float64)

    read1, probs1 = attend(q, k, v, cut=cut, mode=mode, trace=True)
    read2, probs2 = attend(q2, k2, v2, cut=cut, mode=mode, trace=True)
    assert probs1 is not None and probs2 is not None

    upper = torch.ones((T, T), dtype=torch.bool).triu(diagonal=1)
    assert torch.equal(probs1[:, :, upper], torch.zeros_like(probs1[:, :, upper]))
    assert torch.equal(read1[:, :, :prefix, :], read2[:, :, :prefix, :])
    assert torch.equal(probs1[:, :, :prefix, :prefix], probs2[:, :, :prefix, :prefix])

    q_g = q.clone().requires_grad_(True)
    k_g = k.clone().requires_grad_(True)
    v_g = v.clone().requires_grad_(True)
    read_g, _ = attend(q_g, k_g, v_g, cut=cut, mode=mode, trace=False)
    read_g[:, :, :prefix, :].pow(2).sum().backward()

    assert torch.equal(q_g.grad[:, :, prefix:, :], torch.zeros_like(q_g.grad[:, :, prefix:, :]))
    assert torch.equal(k_g.grad[:, :, prefix:, :], torch.zeros_like(k_g.grad[:, :, prefix:, :]))
    assert torch.equal(v_g.grad[:, :, prefix:, :], torch.zeros_like(v_g.grad[:, :, prefix:, :]))


def test_split_projection_reconstruction_inputs_and_grads() -> None:
    B, T, D, H, d, cut = 2, 5, 12, 3, 8, 3
    gen = torch.Generator(device="cpu").manual_seed(404)

    proj = nn.Linear(D, H * d, bias=False, dtype=torch.float64)
    with torch.no_grad():
        proj.weight.copy_(torch.randn((H * d, D), generator=gen, dtype=torch.float64))

    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    sp = SplitProjection(proj, heads=H, cut=cut)
    assert torch.equal(torch.get_rng_state(), cpu_rng)
    if cuda_rng is not None:
        for before, after in zip(cuda_rng, torch.cuda.get_rng_state_all()):
            assert torch.equal(before, after)

    assert sp.heads == H and sp.cut == cut
    assert sp.coarse.shape == (H * cut, D) and sp.coarse.dtype == torch.float64
    assert sp.fine.shape == (H * (d - cut), D) and sp.fine.dtype == torch.float64
    assert set(dict(sp.named_parameters()).keys()) == {"coarse", "fine"}
    assert list(sp.named_children()) == []

    # Reconstruct original weight bitwise
    rebuilt = torch.cat(
        (sp.coarse.view(H, cut, D), sp.fine.view(H, d - cut, D)), dim=1
    ).reshape(H * d, D)
    assert torch.equal(rebuilt, proj.weight)

    # Identical inputs reproduce original linear projection
    x = torch.randn((B, T, D), generator=gen, dtype=torch.float64)
    assert torch.allclose(sp(x, x), proj(x), atol=1e-14, rtol=1e-14)

    # Distinct inputs route strictly to coarse and fine slices
    xc = torch.randn((B, T, D), generator=gen, dtype=torch.float64, requires_grad=True)
    xf = torch.randn((B, T, D), generator=gen, dtype=torch.float64, requires_grad=True)
    out = sp(xc, xf).view(B, T, H, d)
    ref_c = proj(xc).view(B, T, H, d)[..., :cut]
    ref_f = proj(xf).view(B, T, H, d)[..., cut:]
    assert torch.allclose(out[..., :cut], ref_c, atol=1e-14, rtol=1e-14)
    assert torch.allclose(out[..., cut:], ref_f, atol=1e-14, rtol=1e-14)

    # Coarse-only loss produces zero grad on xf and fine
    out[..., :cut].pow(2).sum().backward()
    assert torch.equal(xf.grad, torch.zeros_like(xf))
    assert torch.equal(sp.fine.grad, torch.zeros_like(sp.fine))
    assert xc.grad.abs().max() > 0 and sp.coarse.grad.abs().max() > 0

    # Fine-only loss produces zero grad on xc and coarse
    sp.zero_grad()
    xc.grad = None
    xf.grad = None
    out2 = sp(xc, xf).view(B, T, H, d)
    out2[..., cut:].pow(2).sum().backward()
    assert torch.equal(xc.grad, torch.zeros_like(xc))
    assert torch.equal(sp.coarse.grad, torch.zeros_like(sp.coarse))
    assert xf.grad.abs().max() > 0 and sp.fine.grad.abs().max() > 0

    # Independent learning rates per parameter group
    sp.zero_grad()
    coarse_before = sp.coarse.detach().clone()
    fine_before = sp.fine.detach().clone()
    opt = torch.optim.SGD([{"params": [sp.coarse], "lr": 0.0}, {"params": [sp.fine], "lr": 0.1}])
    sp(xc.detach(), xf.detach()).pow(2).sum().backward()
    opt.step()
    assert torch.equal(sp.coarse, coarse_before)
    assert not torch.equal(sp.fine, fine_before)


@pytest.mark.parametrize("mode", MODES)
def test_gradcheck_attend_double(mode: str) -> None:
    gen = torch.Generator(device="cpu").manual_seed(505)
    B, H, T, d, cut, dv = 1, 2, 4, 5, 2, 3
    q = torch.randn((B, H, T, d), generator=gen, dtype=torch.float64, requires_grad=True)
    k = torch.randn((B, H, T, d), generator=gen, dtype=torch.float64, requires_grad=True)
    v = torch.randn((B, H, T, dv), generator=gen, dtype=torch.float64, requires_grad=True)

    def fn(q_i: torch.Tensor, k_i: torch.Tensor, v_i: torch.Tensor) -> torch.Tensor:
        read, _ = attend(q_i, k_i, v_i, cut=cut, mode=mode, floor=0.125, trace=False)
        return read

    assert torch.autograd.gradcheck(fn, (q, k, v), eps=1e-6, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_extreme_finite_values_stability(mode: str, dtype: torch.dtype) -> None:
    B, H, T, d, cut, dv = 1, 2, 4, 6, 3, 4
    scale = 1e3 if dtype == torch.bfloat16 else 1e4

    q = torch.tensor(
        [[[[1.0, -1.0, 1.0, 1.0, 1.0, -1.0]] * T] * H], dtype=dtype
    ) * scale
    k = torch.tensor(
        [
            [
                [
                    [1.0, 1.0, 1.0, -1.0, 1.0, 1.0],
                    [-1.0, 1.0, -1.0, 1.0, 1.0, -1.0],
                    [1.0, -1.0, 1.0, -1.0, -1.0, 1.0],
                    [-1.0, -1.0, -1.0, 1.0, 1.0, -1.0],
                ]
            ]
            * H
        ],
        dtype=dtype,
    ) * scale
    v = torch.linspace(-2.0, 2.0, B * H * T * dv, dtype=dtype).reshape(B, H, T, dv)

    q = q.clone().requires_grad_(True)
    k = k.clone().requires_grad_(True)
    v = v.clone().requires_grad_(True)

    read, probs = attend(q, k, v, cut=cut, mode=mode, floor=0.125, trace=True)
    assert probs is not None
    assert read.dtype == dtype
    assert torch.isfinite(read).all()
    assert torch.isfinite(probs).all()
    assert torch.allclose(probs.sum(dim=-1), torch.ones((B, H, T), dtype=probs.dtype), atol=1e-5)

    read.float().sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert k.grad is not None and torch.isfinite(k.grad).all()
    assert v.grad is not None and torch.isfinite(v.grad).all()


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
@pytest.mark.parametrize("mode", MODES)
def test_autocast_bf16_and_dtype_preservation(device_type: str, mode: str) -> None:
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device(device_type)
    gen = torch.Generator(device="cpu").manual_seed(606)
    B, H, T, d, cut, dv = 2, 2, 5, 8, 3, 6

    q_bf = torch.randn((B, H, T, d), generator=gen, dtype=torch.bfloat16).to(device).requires_grad_(True)
    k_bf = torch.randn((B, H, T, d), generator=gen, dtype=torch.bfloat16).to(device).requires_grad_(True)
    v_bf = torch.randn((B, H, T, dv), generator=gen, dtype=torch.bfloat16).to(device).requires_grad_(True)

    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
        read_bf, probs_bf = attend(q_bf, k_bf, v_bf, cut=cut, mode=mode, trace=True)
    assert probs_bf is not None
    assert read_bf.dtype == torch.bfloat16
    assert probs_bf.dtype == torch.float32
    assert torch.isfinite(read_bf).all()
    read_bf.float().sum().backward()
    assert torch.isfinite(q_bf.grad).all() and torch.isfinite(k_bf.grad).all() and torch.isfinite(v_bf.grad).all()

    # float64 must not be downgraded inside autocast
    q64 = torch.randn((B, H, T, d), generator=gen, dtype=torch.float64).to(device)
    k64 = torch.randn((B, H, T, d), generator=gen, dtype=torch.float64).to(device)
    v64 = torch.randn((B, H, T, dv), generator=gen, dtype=torch.float64).to(device)
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
        read64, probs64 = attend(q64, k64, v64, cut=cut, mode=mode, trace=True)
    assert probs64 is not None
    assert read64.dtype == torch.float64 and probs64.dtype == torch.float64


def test_bias_rejection_and_invalid_cut_and_mode() -> None:
    proj_bias = nn.Linear(8, 12, bias=True)
    with pytest.raises(ValueError):
        SplitProjection(proj_bias, heads=3, cut=2)

    proj_ok = nn.Linear(8, 12, bias=False)
    with pytest.raises(ValueError):
        SplitProjection(proj_ok, heads=0, cut=1)
    with pytest.raises(ValueError):
        SplitProjection(proj_ok, heads=True, cut=1)
    with pytest.raises(ValueError):
        SplitProjection(proj_ok, heads=5, cut=1)
    with pytest.raises(ValueError):
        SplitProjection(proj_ok, heads=3, cut=0)
    with pytest.raises(ValueError):
        SplitProjection(proj_ok, heads=3, cut=4)
    with pytest.raises(ValueError):
        SplitProjection(proj_ok, heads=3, cut=-1)
    with pytest.raises(ValueError):
        SplitProjection(proj_ok, heads=3, cut=True)

    sp = SplitProjection(proj_ok, heads=3, cut=2)
    with pytest.raises(ValueError):
        sp(torch.randn(2, 4, 8), torch.randn(2, 5, 8))

    q = torch.randn(2, 3, 4, 6)
    k = torch.randn(2, 3, 4, 6)
    v = torch.randn(2, 3, 4, 5)
    with pytest.raises(ValueError):
        attend(q, k, v, cut=0, mode="support")
    with pytest.raises(ValueError):
        attend(q, k, v, cut=6, mode="support")
    with pytest.raises(ValueError):
        attend(q, k, v, cut=-2, mode="support")
    with pytest.raises(ValueError):
        attend(q, k, v, cut=True, mode="support")
    with pytest.raises(ValueError):
        attend(q, k, v, cut=2, mode="bad_mode")
    with pytest.raises(ValueError):
        attend(q, k, v, cut=2, mode="support", floor=0.0)
    with pytest.raises(ValueError):
        attend(q, k, v, cut=2, mode="support", floor=-0.1)
    with pytest.raises(ValueError):
        attend(q, k, v, cut=2, mode="support", floor=1.5)
    with pytest.raises(ValueError):
        attend(q, k, v, cut=2, mode="support", floor=float("nan"))
    with pytest.raises(ValueError):
        attend(q, k, v, cut=2, mode="support", floor=True)
    with pytest.raises(ValueError):
        attend(q, torch.randn(2, 3, 5, 6), v, cut=2, mode="support")
    with pytest.raises(ValueError):
        attend(q, k, torch.randn(2, 2, 4, 5), cut=2, mode="support")
    with pytest.raises(ValueError):
        attend(torch.randn(2, 3, 0, 6), torch.randn(2, 3, 0, 6), torch.randn(2, 3, 0, 5), cut=2, mode="support")
