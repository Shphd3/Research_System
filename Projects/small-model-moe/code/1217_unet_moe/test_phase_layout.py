import pytest
import torch

from phase_layout import MODES, partition


def _make_base_tables(
    span: int,
    head_dim: int,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.arange(span, dtype=torch.float64, device=device)
    j = torch.arange(0, head_dim, 2, dtype=torch.float64, device=device)
    inv_freq = torch.pow(10000.0, -j / float(head_dim))
    angles = pos[:, None] * inv_freq[None, :]
    return torch.cos(angles).to(dtype=dtype), torch.sin(angles).to(dtype=dtype)


def _apply_per_head_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    # x: [B, H, T, d_head], cos/sin: [H, T, d_head // 2]
    c = cos.unsqueeze(0)
    s = sin.unsqueeze(0)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def _ref_partition(
    cos: torch.Tensor,
    sin: torch.Tensor,
    heads: int,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    span, pairs = cos.shape
    out_cos = torch.ones((heads, span, pairs), dtype=cos.dtype, device=cos.device)
    out_sin = torch.zeros((heads, span, pairs), dtype=sin.dtype, device=sin.device)
    half_p = pairs // 2
    half_h = heads // 2

    for h in range(heads):
        for t in range(span):
            for p in range(pairs):
                if mode == "all":
                    out_cos[h, t, p] = cos[t, p]
                    out_sin[h, t, p] = sin[t, p]
                elif mode == "none":
                    pass
                elif mode == "fine":
                    if p < half_p:
                        out_cos[h, t, p] = cos[t, 2 * p]
                        out_sin[h, t, p] = sin[t, 2 * p]
                elif mode == "context":
                    if p >= half_p:
                        out_cos[h, t, p] = cos[t, 2 * (p - half_p)]
                        out_sin[h, t, p] = sin[t, 2 * (p - half_p)]
                elif mode == "heads":
                    if h < half_h:
                        out_cos[h, t, p] = cos[t, p]
                        out_sin[h, t, p] = sin[t, p]
                elif mode == "interleave":
                    if p % 2 == 0:
                        out_cos[h, t, p] = cos[t, p]
                        out_sin[h, t, p] = sin[t, p]
                elif mode == "checker":
                    if (h + p) % 2 == 0:
                        out_cos[h, t, p] = cos[t, p]
                        out_sin[h, t, p] = sin[t, p]
                elif mode == "edges":
                    if h == 0 or (0 < h < heads - 1 and (h + p) % 2 == 0):
                        out_cos[h, t, p] = cos[t, p]
                        out_sin[h, t, p] = sin[t, p]
                else:
                    raise AssertionError(f"unexpected mode {mode}")
    return out_cos, out_sin


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("heads,head_dim", [(2, 4), (4, 8), (6, 12)])
def test_values_counts_contiguity_and_immutability(mode: str, heads: int, head_dim: int) -> None:
    span = 9
    pairs = head_dim // 2
    cos, sin = _make_base_tables(span, head_dim, dtype=torch.float64)
    # Also exercise non-contiguous input tables
    cos_nc = cos.T.contiguous().T
    sin_nc = sin.T.contiguous().T
    assert not cos_nc.is_contiguous() and not sin_nc.is_contiguous()
    cos_orig = cos.clone()
    sin_orig = sin.clone()

    cpu_before = torch.get_rng_state()
    cuda_before = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    out_cos, out_sin = partition(cos_nc, sin_nc, heads=heads, mode=mode)
    assert torch.equal(torch.get_rng_state(), cpu_before)
    if cuda_before is not None:
        for b, a in zip(cuda_before, torch.cuda.get_rng_state_all()):
            assert torch.equal(b, a)

    # Original tables untouched
    assert torch.equal(cos_nc, cos_orig)
    assert torch.equal(sin_nc, sin_orig)

    assert out_cos.shape == (heads, span, pairs)
    assert out_sin.shape == (heads, span, pairs)
    assert out_cos.dtype == torch.float64 and out_sin.dtype == torch.float64
    assert out_cos.is_contiguous() and out_sin.is_contiguous()

    ref_cos, ref_sin = _ref_partition(cos, sin, heads=heads, mode=mode)
    assert torch.equal(out_cos, ref_cos)
    assert torch.equal(out_sin, ref_sin)

    # Count rotated pairs at t=1 (all base frequencies non-zero)
    rotated = (out_cos[:, 1, :] != 1.0) | (out_sin[:, 1, :] != 0.0)
    expected_count = {
        "fine": heads * (pairs // 2),
        "context": heads * (pairs // 2),
        "heads": (heads // 2) * pairs,
        "interleave": heads * (pairs // 2),
        "all": heads * pairs,
        "none": 0,
        "checker": heads * (pairs // 2),
        "edges": heads * (pairs // 2),
    }[mode]
    assert int(rotated.sum().item()) == expected_count

    if mode in ("heads", "checker", "edges"):
        assert rotated.sum(dim=0).tolist() == [heads // 2] * pairs
        whole_heads = {"heads": heads // 2, "checker": 0, "edges": 1}[mode]
        assert int(rotated.all(dim=1).sum()) == whole_heads
        assert int((~rotated.any(dim=1)).sum()) == whole_heads
    if mode == "edges" and heads == 2:
        heads_cos, heads_sin = partition(cos_nc, sin_nc, heads=heads, mode="heads")
        assert torch.equal(out_cos, heads_cos)
        assert torch.equal(out_sin, heads_sin)


def test_fine_context_identical_frequencies_and_unrotated_identities() -> None:
    span, heads, head_dim = 10, 4, 12
    pairs = head_dim // 2
    half_p = pairs // 2
    half_d = head_dim // 2
    half_h = heads // 2
    cos, sin = _make_base_tables(span, head_dim, dtype=torch.float64)

    fc, fs = partition(cos, sin, heads=heads, mode="fine")
    cc, cs = partition(cos, sin, heads=heads, mode="context")
    hc, hs = partition(cos, sin, heads=heads, mode="heads")
    ic, is_ = partition(cos, sin, heads=heads, mode="interleave")
    nc, ns = partition(cos, sin, heads=heads, mode="none")

    # fine and context use the exact same frequency subset (columns 0, 2, ..., P-2)
    assert torch.equal(fc[:, :, :half_p], cc[:, :, half_p:])
    assert torch.equal(fs[:, :, :half_p], cs[:, :, half_p:])
    assert torch.equal(fc[:, :, :half_p], cos[:, 0::2].unsqueeze(0).expand(heads, span, half_p))
    assert torch.equal(fs[:, :, :half_p], sin[:, 0::2].unsqueeze(0).expand(heads, span, half_p))
    assert torch.equal(ic[:, :, 0::2], fc[:, :, :half_p])
    assert torch.equal(is_[:, :, 0::2], fs[:, :, :half_p])

    # Apply even-odd paired rotation and confirm unrotated subspaces stay bitwise identical
    gen = torch.Generator(device="cpu").manual_seed(77)
    x = torch.randn((2, heads, span, head_dim), generator=gen, dtype=torch.float64)

    y_fine = _apply_per_head_rope(x, fc, fs)
    assert torch.equal(y_fine[..., half_d:], x[..., half_d:])
    assert not torch.allclose(y_fine[:, :, 1:, :half_d], x[:, :, 1:, :half_d])

    y_ctx = _apply_per_head_rope(x, cc, cs)
    assert torch.equal(y_ctx[..., :half_d], x[..., :half_d])
    assert not torch.allclose(y_ctx[:, :, 1:, half_d:], x[:, :, 1:, half_d:])

    y_heads = _apply_per_head_rope(x, hc, hs)
    assert torch.equal(y_heads[:, half_h:, :, :], x[:, half_h:, :, :])
    assert not torch.allclose(y_heads[:, :half_h, 1:, :], x[:, :half_h, 1:, :])

    y_inter = _apply_per_head_rope(x, ic, is_)
    for pair_idx in range(pairs):
        lo, hi = 2 * pair_idx, 2 * pair_idx + 2
        if pair_idx % 2 == 1:
            assert torch.equal(y_inter[..., lo:hi], x[..., lo:hi])
        else:
            assert not torch.allclose(y_inter[:, :, 1:, lo:hi], x[:, :, 1:, lo:hi])

    y_none = _apply_per_head_rope(x, nc, ns)
    assert torch.equal(y_none, x)


@pytest.mark.parametrize("mode", MODES)
def test_prefix_consistency_and_relative_shift_invariance(mode: str) -> None:
    span, heads, head_dim = 12, 4, 8
    cos, sin = _make_base_tables(span, head_dim, dtype=torch.float64)
    full_c, full_s = partition(cos, sin, heads=heads, mode=mode)

    # Full-length slice matches prefix partition bitwise for all T in 1..span
    for T in (1, 3, 7, span):
        pref_c, pref_s = partition(cos[:T], sin[:T], heads=heads, mode=mode)
        assert torch.equal(full_c[:, :T, :], pref_c)
        assert torch.equal(full_s[:, :T, :], pref_s)

    # Translating Q and K by the same position shift leaves QK dot products invariant
    gen = torch.Generator(device="cpu").manual_seed(88)
    q_vec = torch.randn((1, heads, 1, head_dim), generator=gen, dtype=torch.float64).expand(1, heads, span, head_dim)
    k_vec = torch.randn((1, heads, 1, head_dim), generator=gen, dtype=torch.float64).expand(1, heads, span, head_dim)

    q_rot = _apply_per_head_rope(q_vec, full_c, full_s)
    k_rot = _apply_per_head_rope(k_vec, full_c, full_s)
    scores = torch.matmul(q_rot, k_rot.transpose(-2, -1))  # [1, H, span, span]

    for delta in range(-(span - 1), span):
        diag = torch.diagonal(scores, offset=delta, dim1=-2, dim2=-1)
        assert torch.allclose(diag, diag[..., :1].expand_as(diag), atol=1e-12, rtol=1e-12)

    if mode == "none":
        assert torch.allclose(scores, scores[:, :, :1, :1].expand_as(scores), atol=1e-12, rtol=1e-12)
    elif mode == "heads":
        half_h = heads // 2
        # Unrotated heads have constant scores across all positions; rotated heads vary with delta
        unrot = scores[:, half_h:, :, :]
        assert torch.allclose(unrot, unrot[:, :, :1, :1].expand_as(unrot), atol=1e-12, rtol=1e-12)
        rot = scores[:, :half_h, :, :]
        assert not torch.allclose(rot, rot[:, :, :1, :1].expand_as(rot), atol=1e-4)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", MODES)
def test_dtype_device_and_autocast_preservation(
    device_type: str,
    dtype: torch.dtype,
    mode: str,
) -> None:
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device(device_type)
    cos, sin = _make_base_tables(8, 8, dtype=dtype, device=device)

    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
        out_cos, out_sin = partition(cos, sin, heads=4, mode=mode)

    assert out_cos.dtype == dtype and out_sin.dtype == dtype
    assert out_cos.device == cos.device and out_sin.device == sin.device
    assert out_cos.is_contiguous() and out_sin.is_contiguous()


def test_invalid_inputs() -> None:
    cos, sin = _make_base_tables(6, 8, dtype=torch.float32)

    with pytest.raises(ValueError):
        partition("bad", sin, heads=2, mode="fine")
    with pytest.raises(ValueError):
        partition(cos.unsqueeze(0), sin.unsqueeze(0), heads=2, mode="fine")
    with pytest.raises(ValueError):
        partition(cos, sin[:4], heads=2, mode="fine")
    with pytest.raises(ValueError):
        partition(cos.long(), sin.long(), heads=2, mode="fine")
    with pytest.raises(ValueError):
        partition(cos.float(), sin.double(), heads=2, mode="fine")
    with pytest.raises(ValueError):
        partition(torch.empty(0, 4), torch.empty(0, 4), heads=2, mode="fine")
    with pytest.raises(ValueError):
        partition(torch.empty(6, 0), torch.empty(6, 0), heads=2, mode="fine")
    with pytest.raises(ValueError):
        partition(torch.ones(6, 3), torch.zeros(6, 3), heads=2, mode="fine")  # head_dim=6 not div by 4
    with pytest.raises(ValueError):
        partition(cos, sin, heads=0, mode="fine")
    with pytest.raises(ValueError):
        partition(cos, sin, heads=3, mode="fine")
    with pytest.raises(ValueError):
        partition(cos, sin, heads=True, mode="fine")
    with pytest.raises(ValueError):
        partition(cos, sin, heads=2, mode="unknown")
