"""Split-half RoPE compatible joint query and GQA last-layer attention for A0."""
from __future__ import annotations

from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F

__all__ = ["joint_q", "last_read"]


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def joint_q(
    weight: torch.Tensor,
    fine: torch.Tensor,
    deep: torch.Tensor,
    heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Project fine into quarters (0, 2) and deep into quarters (1, 3) of each head."""
    if not _is_int(heads) or heads < 1:
        raise ValueError(f"heads must be a positive int, got {heads!r}")
    if not _is_int(head_dim) or head_dim < 4 or head_dim % 4 != 0:
        raise ValueError(f"head_dim must be a positive multiple of 4, got {head_dim!r}")
    if weight.ndim != 2 or weight.shape[0] != heads * head_dim or weight.shape[1] < 1:
        raise ValueError(
            f"weight must have shape ({heads * head_dim}, D>=1), got {tuple(weight.shape)}"
        )
    D = weight.shape[1]
    if fine.ndim < 2 or deep.ndim < 2 or fine.shape != deep.shape or fine.shape[-1] != D:
        raise ValueError(
            f"fine and deep must share shape (*lead, {D}) with ndim >= 2, "
            f"got {tuple(fine.shape)} and {tuple(deep.shape)}"
        )

    quarter = head_dim // 4
    w4 = weight.reshape(heads, 4, quarter, D)
    w_fine = w4[:, 0::2, :, :].reshape(heads * 2 * quarter, D)
    w_deep = w4[:, 1::2, :, :].reshape(heads * 2 * quarter, D)

    lead = fine.shape[:-1]
    qf = F.linear(fine, w_fine).reshape(*lead, heads, 2, quarter)
    qd = F.linear(deep, w_deep).reshape(*lead, heads, 2, quarter)
    return torch.stack((qf, qd), dim=-2).reshape(*lead, heads, head_dim)


def last_read(
    attn: Any,
    fine: torch.Tensor,
    deep: torch.Tensor,
    lexical: torch.Tensor,
    positions: torch.Tensor,
    allowed: Optional[torch.Tensor],
    rotary: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor],
    *,
    split: bool = True,
    half: bool = True,
) -> torch.Tensor:
    """Run GQA attention with optional quarter-split joint Q, lexical V, and half-head RoPE."""
    if not isinstance(split, bool) or not isinstance(half, bool):
        raise ValueError(f"split and half must be bool, got {split!r} and {half!r}")
    if not callable(rotary):
        raise ValueError("rotary must be callable")

    cfg = attn.c
    H = cfg.num_attention_heads
    K = cfg.num_key_value_heads
    d = cfg.head_dim
    theta = cfg.rope_theta

    if not _is_int(H) or H < 1:
        raise ValueError(f"num_attention_heads must be a positive int, got {H!r}")
    if not _is_int(K) or K < 2 or K % 2 != 0:
        raise ValueError(f"num_key_value_heads must be a positive even int, got {K!r}")
    if H % K != 0:
        raise ValueError(f"num_attention_heads ({H}) must be divisible by num_key_value_heads ({K})")
    if not _is_int(d) or d < 4 or d % 4 != 0:
        raise ValueError(f"head_dim must be a positive multiple of 4, got {d!r}")
    if attn.q.bias is not None or attn.k.bias is not None or attn.v.bias is not None or attn.o.bias is not None:
        raise ValueError("attn.q, k, v, o must be bias-free")

    if fine.ndim != 3 or deep.ndim != 3 or lexical.ndim != 3:
        raise ValueError(
            f"fine, deep, lexical must be 3D [B, T, D], got "
            f"{tuple(fine.shape)}, {tuple(deep.shape)}, {tuple(lexical.shape)}"
        )
    if fine.shape != deep.shape or fine.shape != lexical.shape:
        raise ValueError(
            f"fine, deep, lexical must share shape [B, T, D], got "
            f"{tuple(fine.shape)}, {tuple(deep.shape)}, {tuple(lexical.shape)}"
        )
    B, T, _ = deep.shape
    if positions.ndim != 2 or positions.shape != (B, T) or positions.dtype != torch.long:
        raise ValueError(
            f"positions must be long tensor of shape {(B, T)}, got {tuple(positions.shape)} ({positions.dtype})"
        )
    if allowed is not None:
        if not isinstance(allowed, torch.Tensor) or allowed.dtype != torch.bool:
            raise ValueError("allowed must be None or a bool Tensor")
        if allowed.ndim > 4 or torch.broadcast_shapes(allowed.shape, (B, H, T, T)) != (B, H, T, T):
            raise ValueError(
                f"allowed shape {tuple(allowed.shape)} is not broadcastable to {(B, H, T, T)}"
            )

    if split:
        q = joint_q(attn.q.weight, fine, deep, H, d)
    else:
        q = attn.q(deep).reshape(B, T, H, d)
    q = attn.qnorm(q).transpose(1, 2)

    k = attn.knorm(attn.k(deep).reshape(B, T, K, d)).transpose(1, 2)
    v = attn.v(lexical).reshape(B, T, K, d).transpose(1, 2)

    if half:
        half_h = H // 2
        half_k = K // 2
        q = torch.cat((rotary(q[:, :half_h], positions, theta), q[:, half_h:]), dim=1)
        k = torch.cat((rotary(k[:, :half_k], positions, theta), k[:, half_k:]), dim=1)
    else:
        q = rotary(q, positions, theta)
        k = rotary(k, positions, theta)

    group = H // K
    if group > 1:
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)

    y = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=allowed,
        dropout_p=0.0,
        is_causal=allowed is None,
    )
    return attn.o(y.transpose(1, 2).reshape(B, T, H * d))
