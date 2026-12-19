"""Context manager to block direct attention reads of a column for later queries."""

from __future__ import annotations

from contextlib import contextmanager
import numbers
import torch
import torch.nn.functional as F

__all__ = ["hide_column"]


def _validate_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be a non-negative integer")
    ival = int(value)
    if ival < 0:
        raise ValueError(f"{name} must be non-negative, got {ival}")
    return ival


def _validate_qkv(
    query: object, key: object, value: object, enable_gqa: bool
) -> tuple[int, int]:
    if not (
        isinstance(query, torch.Tensor)
        and isinstance(key, torch.Tensor)
        and isinstance(value, torch.Tensor)
    ):
        raise ValueError("query, key, and value must be torch.Tensor instances")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("query, key, and value must be 4D tensors of shape [B, H, S, D]")

    bq, hq, sq, dq = query.shape
    bk, hk, sk, dk = key.shape
    bv, hv, sv, dv = value.shape

    if bq != bk or bq != bv or bq <= 0:
        raise ValueError("query, key, and value must share a positive batch size")
    if sq != sk or sq != sv or sq <= 0:
        raise ValueError(
            "Only square full-sequence self-attention (S_q == S_k == S_v > 0) is supported"
        )
    if dq != dk or dq <= 0 or dv <= 0:
        raise ValueError(
            "query and key must share a positive head dim and value dim must be positive"
        )
    if hk != hv or hq <= 0 or hk <= 0:
        raise ValueError("key and value must share a positive head count")
    if hq != hk and not (enable_gqa and hq % hk == 0):
        raise ValueError(
            "query, key, and value must share the same head count unless enable_gqa=True"
        )

    return bq, sq


def _build_masked_attn_mask(
    attn_mask: object,
    *,
    is_causal: bool,
    batch_size: int,
    seq_len: int,
    pos: int,
    device: torch.device,
) -> torch.Tensor:
    if not isinstance(is_causal, bool):
        raise ValueError("is_causal must be a bool")
    if attn_mask is not None and is_causal:
        raise ValueError("attn_mask cannot be combined with is_causal=True")

    if attn_mask is None:
        mask = torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)
        if is_causal:
            mask = mask.tril()
        mask[pos + 1 :, pos] = False
        return mask

    if not isinstance(attn_mask, torch.Tensor):
        raise ValueError("attn_mask must be a torch.Tensor or None")
    if attn_mask.shape not in ((seq_len, seq_len), (batch_size, 1, seq_len, seq_len)):
        raise ValueError(
            f"Unsupported attn_mask shape {tuple(attn_mask.shape)}; "
            f"expected {(seq_len, seq_len)} or {(batch_size, 1, seq_len, seq_len)}"
        )

    if attn_mask.dtype == torch.bool:
        new_mask = attn_mask.clone()
        new_mask[..., pos + 1 :, pos] = False
        return new_mask
    if attn_mask.is_floating_point():
        new_mask = attn_mask.clone()
        new_mask[..., pos + 1 :, pos] = float("-inf")
        return new_mask

    raise ValueError(f"Unsupported attn_mask dtype: {attn_mask.dtype}")


@contextmanager
def hide_column(pos: int, expected: int = 24):
    """Temporarily block queries strictly after ``pos`` from attending to key ``pos``."""
    pos_idx = _validate_int(pos, "pos")
    expected_calls = _validate_int(expected, "expected")

    orig_sdpa = F.scaled_dot_product_attention
    calls = 0

    def wrapped_sdpa(query, key, value, *, attn_mask=None, is_causal=False, **kwargs):
        nonlocal calls
        enable_gqa = bool(kwargs.get("enable_gqa", False))
        batch_size, seq_len = _validate_qkv(query, key, value, enable_gqa)
        if pos_idx >= seq_len:
            raise ValueError(
                f"pos={pos_idx} is out of range for sequence length {seq_len}"
            )
        new_mask = _build_masked_attn_mask(
            attn_mask,
            is_causal=is_causal,
            batch_size=batch_size,
            seq_len=seq_len,
            pos=pos_idx,
            device=query.device,
        )
        out = orig_sdpa(
            query,
            key,
            value,
            attn_mask=new_mask,
            is_causal=False,
            **kwargs,
        )
        calls += 1
        return out

    F.scaled_dot_product_attention = wrapped_sdpa
    try:
        yield
    finally:
        F.scaled_dot_product_attention = orig_sdpa

    if calls != expected_calls:
        raise RuntimeError(
            f"Expected {expected_calls} scaled_dot_product_attention calls, got {calls}"
        )
