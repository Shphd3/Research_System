from dataclasses import dataclass
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ph_gqa import joint_q, last_read


@dataclass
class _MockConfig:
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float = 10000.0


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        xf = x.to(dtype=w_dtype)
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.to(dtype=w_dtype)).to(dtype=x.dtype)


class _MockGQAAttn(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        kv_heads: int,
        head_dim: int,
        theta: float = 10000.0,
        bias: bool = False,
        seed: int = 123,
    ) -> None:
        super().__init__()
        self.c = _MockConfig(
            num_attention_heads=heads,
            num_key_value_heads=kv_heads,
            head_dim=head_dim,
            rope_theta=theta,
        )
        self.q = nn.Linear(dim, heads * head_dim, bias=bias)
        self.k = nn.Linear(dim, kv_heads * head_dim, bias=bias)
        self.v = nn.Linear(dim, kv_heads * head_dim, bias=bias)
        self.o = nn.Linear(heads * head_dim, dim, bias=bias)
        self.qnorm = _RMSNorm(head_dim)
        self.knorm = _RMSNorm(head_dim)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            for lin in (self.q, self.k, self.v, self.o):
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=gen) * 0.2)
            self.qnorm.weight.copy_(1.0 + 0.1 * torch.randn(head_dim, generator=gen))
            self.knorm.weight.copy_(1.0 + 0.1 * torch.randn(head_dim, generator=gen))


def _split_half_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    theta: float,
) -> torch.Tensor:
    # Real split-half RoPE pairing (i, i + d/2) for x [B, h, T, d], positions [B, T]
    d = x.shape[-1]
    half = d // 2
    orig_dtype = x.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        inv_freq = torch.pow(
            float(theta),
            -torch.arange(0, d, 2, device=x.device, dtype=torch.float64) / float(d),
        )
        angles = positions.to(dtype=torch.float64).unsqueeze(-1) * inv_freq  # [B, T, d/2]
        cos = torch.cos(angles).to(dtype=work_dtype).unsqueeze(1)  # [B, 1, T, d/2]
        sin = torch.sin(angles).to(dtype=work_dtype).unsqueeze(1)
        xf = x.to(dtype=work_dtype)
        x1 = xf[..., :half]
        x2 = xf[..., half:]
        out = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.to(dtype=orig_dtype)


def _oracle_last_read(
    attn: _MockGQAAttn,
    fine: torch.Tensor,
    deep: torch.Tensor,
    lexical: torch.Tensor,
    positions: torch.Tensor,
    allowed: torch.Tensor | None,
    *,
    split: bool,
    half: bool,
) -> torch.Tensor:
    H = attn.c.num_attention_heads
    K = attn.c.num_key_value_heads
    d = attn.c.head_dim
    theta = attn.c.rope_theta
    B, T, _ = deep.shape
    quarter = d // 4

    if split:
        # Oracle computes two full Q projections and picks quarters (0, 2) from fine, (1, 3) from deep
        q_fine_full = attn.q(fine).reshape(B, T, H, d)
        q_deep_full = attn.q(deep).reshape(B, T, H, d)
        q = torch.cat(
            (
                q_fine_full[..., 0:quarter],
                q_deep_full[..., quarter : 2 * quarter],
                q_fine_full[..., 2 * quarter : 3 * quarter],
                q_deep_full[..., 3 * quarter : 4 * quarter],
            ),
            dim=-1,
        )
    else:
        q = attn.q(deep).reshape(B, T, H, d)

    q = attn.qnorm(q).transpose(1, 2)
    k = attn.knorm(attn.k(deep).reshape(B, T, K, d)).transpose(1, 2)
    v = attn.v(lexical).reshape(B, T, K, d).transpose(1, 2)

    if half:
        q = torch.cat((_split_half_rope(q[:, : H // 2], positions, theta), q[:, H // 2 :]), dim=1)
        k = torch.cat((_split_half_rope(k[:, : K // 2], positions, theta), k[:, K // 2 :]), dim=1)
    else:
        q = _split_half_rope(q, positions, theta)
        k = _split_half_rope(k, positions, theta)

    k = k.repeat_interleave(H // K, dim=1)
    v = v.repeat_interleave(H // K, dim=1)
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0.0, is_causal=allowed is None)
    return attn.o(y.transpose(1, 2).reshape(B, T, H * d))


def test_joint_q_layout_rope_pair_isolation_high_dim_and_gradcheck() -> None:
    # Non-square Q: H*d = 4*8 = 32 != D = 20, higher-dim batch [2, 3, 5, 20]
    B1, B2, T, D, H, d = 2, 3, 5, 20, 4, 8
    quarter = d // 4
    gen = torch.Generator(device="cpu").manual_seed(11)
    weight = torch.randn((H * d, D), generator=gen, dtype=torch.float64, requires_grad=True)
    fine = torch.randn((B1, B2, T, D), generator=gen, dtype=torch.float64, requires_grad=True)
    deep = torch.randn((B1, B2, T, D), generator=gen, dtype=torch.float64, requires_grad=True)

    # Identical inputs fine == deep reproduce full linear projection
    q_same = joint_q(weight, deep, deep, H, d)
    q_ref_full = F.linear(deep, weight).reshape(B1, B2, T, H, d)
    assert q_same.shape == (B1, B2, T, H, d)
    assert torch.allclose(q_same, q_ref_full, atol=1e-13, rtol=1e-13)

    # After split-half RoPE, frequency pairs (0..d/4-1) depend ONLY on fine; (d/4..d/2-1) depend ONLY on deep
    fine3 = fine[0].detach().clone().requires_grad_(True)  # [B2, T, D]
    deep3 = deep[0].detach().clone().requires_grad_(True)
    q_split = joint_q(weight, fine3, deep3, H, d).transpose(1, 2)  # [B2, H, T, d]
    positions = torch.arange(T, dtype=torch.long).unsqueeze(0).expand(B2, T)
    q_rot = _split_half_rope(q_split, positions, 10000.0)

    # First half of frequency pairs: coords [0:quarter] and [2*quarter:3*quarter] -> zero grad to deep3
    (q_rot[..., :quarter].pow(2).sum() + q_rot[..., 2 * quarter : 3 * quarter].pow(2).sum()).backward(retain_graph=True)
    assert fine3.grad.abs().max() > 0
    assert torch.equal(deep3.grad, torch.zeros_like(deep3))

    # Second half of frequency pairs: coords [quarter:2*quarter] and [3*quarter:4*quarter] -> zero grad to fine3
    fine3.grad = None
    deep3.grad = None
    (
        q_rot[..., quarter : 2 * quarter].pow(2).sum() + q_rot[..., 3 * quarter : 4 * quarter].pow(2).sum()
    ).backward()
    assert deep3.grad.abs().max() > 0
    assert torch.equal(fine3.grad, torch.zeros_like(fine3))

    # Finite-difference gradcheck in float64 on joint_q
    w_small = torch.randn((2 * 8, 6), generator=gen, dtype=torch.float64, requires_grad=True)
    f_small = torch.randn((1, 3, 6), generator=gen, dtype=torch.float64, requires_grad=True)
    d_small = torch.randn((1, 3, 6), generator=gen, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda wi, fi, di: joint_q(wi, fi, di, 2, 8),
        (w_small, f_small, d_small),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


@pytest.mark.parametrize("D,H,K,d", [(20, 4, 2, 8), (24, 6, 2, 4), (16, 4, 4, 4)])
@pytest.mark.parametrize("T", [1, 5, 9])
@pytest.mark.parametrize("split,half", [(True, True), (True, False), (False, True), (False, False)])
def test_last_read_double_values_and_grads_against_oracle(
    D: int,
    H: int,
    K: int,
    d: int,
    T: int,
    split: bool,
    half: bool,
) -> None:
    B = 2
    attn = _MockGQAAttn(D, H, K, d, seed=100 + H + K + d).double()
    sd_before = {k: v.detach().clone() for k, v in attn.state_dict().items()}
    gen = torch.Generator(device="cpu").manual_seed(200 + T)

    fine0 = torch.randn((B, T, D), generator=gen, dtype=torch.float64)
    deep0 = torch.randn((B, T, D), generator=gen, dtype=torch.float64)
    lex0 = torch.randn((B, T, D), generator=gen, dtype=torch.float64)
    positions = torch.arange(T, dtype=torch.long).unsqueeze(0).expand(B, T) + torch.tensor([[0], [3]])
    g_out = torch.randn((B, T, D), generator=gen, dtype=torch.float64)

    # Test with allowed=None (is_causal=True)
    fa, da, la = fine0.clone().requires_grad_(True), deep0.clone().requires_grad_(True), lex0.clone().requires_grad_(True)
    attn.zero_grad()
    out_a = last_read(attn, fa, da, la, positions, None, _split_half_rope, split=split, half=half)
    (out_a * g_out).sum().backward()
    grads_a = {n: p.grad.detach().clone() for n, p in attn.named_parameters()}

    fb, db, lb = fine0.clone().requires_grad_(True), deep0.clone().requires_grad_(True), lex0.clone().requires_grad_(True)
    attn.zero_grad()
    out_b = _oracle_last_read(attn, fb, db, lb, positions, None, split=split, half=half)
    (out_b * g_out).sum().backward()
    grads_b = {n: p.grad.detach().clone() for n, p in attn.named_parameters()}

    assert out_a.shape == (B, T, D) and out_a.dtype == torch.float64
    assert torch.allclose(out_a, out_b, atol=1e-12, rtol=1e-12)
    assert torch.allclose(da.grad, db.grad, atol=1e-11, rtol=1e-11)
    assert torch.allclose(la.grad, lb.grad, atol=1e-11, rtol=1e-11)
    if split:
        assert torch.allclose(fa.grad, fb.grad, atol=1e-11, rtol=1e-11)
    else:
        assert fa.grad is None and fb.grad is None
    for name in grads_a:
        assert torch.allclose(grads_a[name], grads_b[name], atol=1e-11, rtol=1e-11)

    # Original attn weights untouched
    for k_name, v_val in attn.state_dict().items():
        assert torch.equal(v_val, sd_before[k_name])


def test_standard_attention_equivalence_when_mechanisms_disabled() -> None:
    B, T, D, H, K, d = 2, 6, 20, 4, 2, 8
    attn = _MockGQAAttn(D, H, K, d, seed=303).double()
    gen = torch.Generator(device="cpu").manual_seed(304)
    fine = torch.randn((B, T, D), generator=gen, dtype=torch.float64)
    deep = torch.randn((B, T, D), generator=gen, dtype=torch.float64)
    positions = torch.arange(T, dtype=torch.long).unsqueeze(0).expand(B, T)

    # Standard GQA attention using deep for Q, K, V and full RoPE
    q_std = _split_half_rope(attn.qnorm(attn.q(deep).reshape(B, T, H, d)).transpose(1, 2), positions, attn.c.rope_theta)
    k_std = _split_half_rope(attn.knorm(attn.k(deep).reshape(B, T, K, d)).transpose(1, 2), positions, attn.c.rope_theta)
    v_std = attn.v(deep).reshape(B, T, K, d).transpose(1, 2)
    y_std = F.scaled_dot_product_attention(
        q_std,
        k_std.repeat_interleave(H // K, dim=1),
        v_std.repeat_interleave(H // K, dim=1),
        is_causal=True,
    )
    out_std = attn.o(y_std.transpose(1, 2).reshape(B, T, H * d))

    out_off = last_read(attn, fine, deep, deep, positions, None, _split_half_rope, split=False, half=False)
    assert torch.allclose(out_off, out_std, atol=1e-13, rtol=1e-13)

    # Also when split=True with fine == deep and half=False, equals standard attention
    out_gg = last_read(attn, deep, deep, deep, positions, None, _split_half_rope, split=True, half=False)
    assert torch.allclose(out_gg, out_std, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("use_explicit_mask", [False, True])
def test_prefix_isolation_forward_and_backward(use_explicit_mask: bool) -> None:
    B, T, D, H, K, d = 2, 7, 20, 4, 2, 8
    attn = _MockGQAAttn(D, H, K, d, seed=404).double()
    gen = torch.Generator(device="cpu").manual_seed(405)
    fine = torch.randn((B, T, D), generator=gen, dtype=torch.float64)
    deep = torch.randn((B, T, D), generator=gen, dtype=torch.float64)
    lex = torch.randn((B, T, D), generator=gen, dtype=torch.float64)
    positions = torch.arange(T, dtype=torch.long).unsqueeze(0).expand(B, T)
    allowed = torch.ones((1, 1, T, T), dtype=torch.bool).tril() if use_explicit_mask else None

    base = last_read(attn, fine, deep, lex, positions, allowed, _split_half_rope, split=True, half=True)

    for cut in (1, 3, 6):
        f2, d2, l2 = fine.clone(), deep.clone(), lex.clone()
        f2[:, cut:, :] = torch.randn((B, T - cut, D), generator=gen, dtype=torch.float64)
        d2[:, cut:, :] = torch.randn((B, T - cut, D), generator=gen, dtype=torch.float64)
        l2[:, cut:, :] = torch.randn((B, T - cut, D), generator=gen, dtype=torch.float64)
        alt = last_read(attn, f2, d2, l2, positions, allowed, _split_half_rope, split=True, half=True)
        assert torch.allclose(base[:, :cut, :], alt[:, :cut, :], atol=1e-12, rtol=1e-12)

        fg, dg, lg = fine.clone().requires_grad_(True), deep.clone().requires_grad_(True), lex.clone().requires_grad_(True)
        out_g = last_read(attn, fg, dg, lg, positions, allowed, _split_half_rope, split=True, half=True)
        out_g[:, :cut, :].pow(2).sum().backward()
        assert torch.equal(fg.grad[:, cut:, :], torch.zeros_like(fg.grad[:, cut:, :]))
        assert torch.equal(dg.grad[:, cut:, :], torch.zeros_like(dg.grad[:, cut:, :]))
        assert torch.equal(lg.grad[:, cut:, :], torch.zeros_like(lg.grad[:, cut:, :]))


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_bf16_autocast_cpu_and_cuda(device_type: str) -> None:
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device(device_type)
    B, T, D, H, K, d = 2, 6, 20, 4, 2, 8
    attn = _MockGQAAttn(D, H, K, d, seed=505).to(device)
    gen = torch.Generator(device="cpu").manual_seed(506)

    fine = torch.randn((B, T, D), generator=gen, dtype=torch.bfloat16).to(device).requires_grad_(True)
    deep = torch.randn((B, T, D), generator=gen, dtype=torch.bfloat16).to(device).requires_grad_(True)
    lex = torch.randn((B, T, D), generator=gen, dtype=torch.bfloat16).to(device).requires_grad_(True)
    positions = torch.arange(T, dtype=torch.long, device=device).unsqueeze(0).expand(B, T)

    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
        out = last_read(attn, fine, deep, lex, positions, None, _split_half_rope, split=True, half=True)

    assert out.shape == (B, T, D)
    assert out.dtype == torch.bfloat16
    assert out.device == deep.device
    assert torch.isfinite(out).all()
    out.float().sum().backward()
    for t in (fine.grad, deep.grad, lex.grad, attn.q.weight.grad, attn.k.weight.grad, attn.v.weight.grad, attn.o.weight.grad):
        assert t is not None and torch.isfinite(t).all()


def test_invalid_args() -> None:
    w = torch.randn(16, 12)
    x = torch.randn(2, 4, 12)
    with pytest.raises(ValueError):
        joint_q(w, x, x, heads=0, head_dim=8)
    with pytest.raises(ValueError):
        joint_q(w, x, x, heads=True, head_dim=8)
    with pytest.raises(ValueError):
        joint_q(torch.randn(12, 12), x, x, heads=2, head_dim=6)  # not div by 4
    with pytest.raises(ValueError):
        joint_q(w, x, torch.randn(2, 5, 12), heads=2, head_dim=8)

    attn_ok = _MockGQAAttn(12, 4, 2, 8)
    pos = torch.arange(4, dtype=torch.long).unsqueeze(0).expand(2, 4)
    with pytest.raises(ValueError):
        last_read(_MockGQAAttn(12, 4, 2, 8, bias=True), x, x, x, pos, None, _split_half_rope)
    with pytest.raises(ValueError):
        last_read(_MockGQAAttn(12, 4, 3, 8), x, x, x, pos, None, _split_half_rope)  # odd K / H%K!=0
    with pytest.raises(ValueError):
        last_read(_MockGQAAttn(12, 3, 3, 8), x, x, x, pos, None, _split_half_rope)  # odd K
    with pytest.raises(ValueError):
        last_read(attn_ok, x, x, x, pos.float(), None, _split_half_rope)
    with pytest.raises(ValueError):
        last_read(attn_ok, x, x, x, pos, torch.ones(2, 4, 4, 4, dtype=torch.float32), _split_half_rope)
    with pytest.raises(ValueError):
        last_read(attn_ok, x, x, x, pos, torch.ones(1, 1, 1, 4, 4, dtype=torch.bool), _split_half_rope)
    with pytest.raises(ValueError):
        last_read(attn_ok, x, x, x, pos, None, _split_half_rope, split=1)
