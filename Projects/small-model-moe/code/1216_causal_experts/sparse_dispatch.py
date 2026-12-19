"""True token-sparse FFN dispatch for FairLayers and GroupedLayers models.

Floating-point associativity note:
Dense ``FairLayers._fair_moe_ffn`` / ``GroupedLayers._grouped_moe_ffn`` computes
``w_down(concat(w_0 * h_0, w_1 * h_1))`` in one fused ``H -> d`` GEMM before adding
``out23``, whereas sparse ``dispatch`` / ``grouped_dispatch`` evaluates only selected
token-expert slices and accumulates their outputs. Both are mathematically identical
by linearity, differing only up to floating-point reduction/addition order (typically
~1e-6 in FP32 and ~1e-2 in BF16).
"""
from __future__ import annotations

import types
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

try:
    from .fair_layers import FairLayers, _CHAIN_SCALE, _NUM_EXPERTS, _rms_norm
except ImportError:
    try:
        from fair_layers import FairLayers, _CHAIN_SCALE, _NUM_EXPERTS, _rms_norm
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from fair_layers import FairLayers, _CHAIN_SCALE, _NUM_EXPERTS, _rms_norm

_ORIG_ATTR = "_sparse_orig_fair_moe_ffn"
_ORIG_GROUPED_ATTR = "_sparse_orig_grouped_moe_ffn"
_ACTIVE_ATTR = "_sparse_enabled"
_SMALL_TOKEN_LIMIT = 4


def _get_grouped_cls():
    """Lazily import GroupedLayers so minimal bundles without grouped_layers.py stay usable."""
    try:
        from .grouped_layers import GroupedLayers
    except ImportError:
        try:
            from grouped_layers import GroupedLayers
        except ImportError:
            return None
    return GroupedLayers


def _is_grouped(m: object) -> bool:
    grouped_cls = _get_grouped_cls()
    return grouped_cls is not None and isinstance(m, grouped_cls)


def _expert(
    ffn: nn.Module,
    half: int,
    slot: int,
    x_sub: torch.Tensor,
) -> torch.Tensor:
    """Evaluate one half-width SwiGLU expert (slot 0 or 1) on selected token rows [N_e, d].

    Supports zero-row inputs ``[0, d]`` so unused experts still participate in the
    autograd graph and receive exact all-zero gradients instead of ``None``.
    """
    if slot == 0:
        w_g = ffn.w_gate.weight[:half]
        w_u = ffn.w_up.weight[:half]
        w_d = ffn.w_down.weight[:, :half]
    elif slot == 1:
        w_g = ffn.w_gate.weight[half:]
        w_u = ffn.w_up.weight[half:]
        w_d = ffn.w_down.weight[:, half:]
    else:
        raise ValueError(f"slot must be 0 or 1, got {slot!r}")

    hid = F.silu(F.linear(x_sub, w_g)) * F.linear(x_sub, w_u)
    return F.linear(hid, w_d)


def dispatch(
    m: FairLayers,
    ffn: nn.Module,
    x: torch.Tensor,
    gate: torch.Tensor,
    moe_idx: int,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute MoE FFN output [B, T, d] evaluating each expert only on its selected tokens.

    Does not run routing or mutate any model state. Supports ``top``, ``parallel``,
    and ``chain`` styles, AMP/BF16 autocast, and empty experts (zero-row matmul keeps
    unused weights attached with exact zero gradients).
    """
    if not isinstance(m, FairLayers):
        raise TypeError(f"m must be a FairLayers instance, got {type(m).__name__}")
    if _is_grouped(m):
        raise TypeError("use grouped_dispatch() for GroupedLayers instances")
    if not getattr(m, "_fair_installed", False):
        raise RuntimeError("install_fair() must be called on m before dispatch()")
    if isinstance(moe_idx, bool) or not isinstance(moe_idx, int):
        raise TypeError(f"moe_idx must be an int, got {type(moe_idx).__name__}")
    if not (0 <= moe_idx < len(m.intra_layers)):
        raise IndexError(
            f"moe_idx {moe_idx} out of range [0, {len(m.intra_layers) - 1}]"
        )
    if not isinstance(x, torch.Tensor) or not x.is_floating_point() or x.ndim != 3:
        raise ValueError("x must be a 3D floating-point tensor [B, T, d]")
    bsz, seq_len, dim = x.shape
    if not isinstance(gate, torch.Tensor) or not gate.is_floating_point():
        raise TypeError("gate must be a floating-point tensor [B, T, 4]")
    if gate.shape != (bsz, seq_len, _NUM_EXPERTS):
        raise ValueError(
            f"gate must have shape {(bsz, seq_len, _NUM_EXPERTS)}, got {tuple(gate.shape)}"
        )
    if gate.device != x.device:
        raise ValueError("gate and x must be on the same device")

    if mask is None:
        sel_mask = gate.ne(0.0)
    else:
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
            raise TypeError("mask must be a boolean tensor or None")
        if mask.shape != gate.shape:
            raise ValueError(f"mask shape {tuple(mask.shape)} must match gate {tuple(gate.shape)}")
        if mask.device != x.device:
            raise ValueError("mask and x must be on the same device")
        sel_mask = mask

    extra_ffn = m.intra_extra_ffns[moe_idx]
    half = ffn.hidden_dim // 2
    n_tok = bsz * seq_len

    x_flat = x.reshape(n_tok, dim)
    gate_flat = gate.reshape(n_tok, _NUM_EXPERTS)
    mask_flat = sel_mask.reshape(n_tok, _NUM_EXPERTS)

    if m.fair_style == "chain":
        if n_tok > 0 and mask_flat.device.type == "cpu" and not bool(mask_flat[:, 0].all().item()):
            raise ValueError("style='chain' requires expert 0 to be selected for every token")

        # Expert 0 runs on all N tokens to produce p0 and x_rest = x + 0.25 * RMS(p0).
        p0 = _expert(ffn, half, 0, x_flat)
        out_dtype = p0.dtype
        out_flat = p0 * gate_flat[:, 0:1].to(dtype=out_dtype)
        x_rest = (x_flat.float() + _CHAIN_SCALE * _rms_norm(p0)).to(dtype=x_flat.dtype)

        for expert_idx in (1, 2, 3):
            src_ffn = ffn if expert_idx == 1 else extra_ffn
            slot = 1 if expert_idx == 1 else expert_idx - 2
            idx_e = mask_flat[:, expert_idx].nonzero(as_tuple=False).squeeze(-1)
            x_e = x_rest.index_select(0, idx_e)
            y_e = _expert(src_ffn, half, slot, x_e)
            w_e = gate_flat.index_select(0, idx_e)[:, expert_idx : expert_idx + 1].to(
                dtype=out_dtype
            )
            out_flat = out_flat.index_add(0, idx_e, y_e * w_e)

        return out_flat.reshape(bsz, seq_len, dim)

    # top / parallel: dispatch each of the 4 experts strictly on its selected token rows.
    out_flat: Optional[torch.Tensor] = None
    out_dtype: Optional[torch.dtype] = None
    for expert_idx in range(_NUM_EXPERTS):
        src_ffn = ffn if expert_idx < 2 else extra_ffn
        slot = expert_idx if expert_idx < 2 else expert_idx - 2
        idx_e = mask_flat[:, expert_idx].nonzero(as_tuple=False).squeeze(-1)
        x_e = x_flat.index_select(0, idx_e)
        y_e = _expert(src_ffn, half, slot, x_e)
        if out_flat is None:
            out_dtype = y_e.dtype
            out_flat = torch.zeros((n_tok, dim), dtype=out_dtype, device=x.device)
        assert out_dtype is not None
        w_e = gate_flat.index_select(0, idx_e)[:, expert_idx : expert_idx + 1].to(dtype=out_dtype)
        out_flat = out_flat.index_add(0, idx_e, y_e * w_e)

    assert out_flat is not None
    return out_flat.reshape(bsz, seq_len, dim)


def _grouped_unit_expert(
    ffn: nn.Module,
    expert_idx: int,
    unit_dim: int,
    x_sub: torch.Tensor,
) -> torch.Tensor:
    """Evaluate one grouped SwiGLU slice ``[expert_idx * unit_dim : (expert_idx + 1) * unit_dim]``."""
    lo = expert_idx * unit_dim
    hi = lo + unit_dim
    w_g = ffn.w_gate.weight[lo:hi]
    w_u = ffn.w_up.weight[lo:hi]
    w_d = ffn.w_down.weight[:, lo:hi]
    hid = F.silu(F.linear(x_sub, w_g)) * F.linear(x_sub, w_u)
    return F.linear(hid, w_d)


def _grouped_token_expert(
    ffn: nn.Module,
    sel_idx: torch.Tensor,
    unit_dim: int,
    x_tok: torch.Tensor,
    w_tok: torch.Tensor,
) -> torch.Tensor:
    """Vectorized gather-and-compute for one token's selected small experts in one FFN."""
    num_slices = ffn.hidden_dim // unit_dim
    dim = x_tok.shape[-1]
    k = int(sel_idx.shape[0])
    w_g = (
        ffn.w_gate.weight.reshape(num_slices, unit_dim, dim)
        .index_select(0, sel_idx)
        .reshape(k * unit_dim, dim)
    )
    w_u = (
        ffn.w_up.weight.reshape(num_slices, unit_dim, dim)
        .index_select(0, sel_idx)
        .reshape(k * unit_dim, dim)
    )
    w_d = (
        ffn.w_down.weight.reshape(dim, num_slices, unit_dim)
        .index_select(1, sel_idx)
        .reshape(dim, k * unit_dim)
    )
    hid = F.silu(F.linear(x_tok, w_g)) * F.linear(x_tok, w_u)
    weighted = (hid.reshape(1, k, unit_dim) * w_tok.to(dtype=hid.dtype).view(1, k, 1)).reshape(
        1, k * unit_dim
    )
    return F.linear(weighted, w_d)


def _grouped_dispatch_ffn(
    src_ffn: nn.Module,
    x_flat: torch.Tensor,
    gate_src: torch.Tensor,
    mask_src: torch.Tensor,
    unit_dim: int,
) -> torch.Tensor:
    """Dispatch selected (token, slice) pairs for one FFN (2*G slices of width unit_dim)."""
    n_tok, dim = x_flat.shape
    if 0 < n_tok <= _SMALL_TOKEN_LIMIT:
        rows: list[torch.Tensor] = []
        for n in range(n_tok):
            sel_idx = mask_src[n].nonzero(as_tuple=False).squeeze(-1)
            w_tok = gate_src[n].index_select(0, sel_idx)
            rows.append(
                _grouped_token_expert(src_ffn, sel_idx, unit_dim, x_flat[n : n + 1], w_tok)
            )
        return rows[0] if n_tok == 1 else torch.cat(rows, dim=0)

    tok_idx, exp_idx = mask_src.nonzero(as_tuple=True)
    if tok_idx.numel() == 0:
        y0 = _grouped_unit_expert(src_ffn, 0, unit_dim, x_flat[:0])
        out = torch.zeros((n_tok, dim), dtype=y0.dtype, device=x_flat.device)
        w0 = gate_src[:0, 0:1].to(dtype=y0.dtype)
        return out.index_add(0, tok_idx, y0 * w0)

    order = torch.argsort(exp_idx)
    tok_sorted = tok_idx.index_select(0, order)
    exp_sorted = exp_idx.index_select(0, order)
    active_exps, exp_counts = torch.unique_consecutive(exp_sorted, return_counts=True)

    out_flat: Optional[torch.Tensor] = None
    out_dtype: Optional[torch.dtype] = None
    offset = 0
    for s_val, cnt_val in zip(active_exps.tolist(), exp_counts.tolist()):
        idx_s = tok_sorted[offset : offset + cnt_val]
        offset += cnt_val
        x_s = x_flat.index_select(0, idx_s)
        y_s = _grouped_unit_expert(src_ffn, s_val, unit_dim, x_s)
        if out_flat is None:
            out_dtype = y_s.dtype
            out_flat = torch.zeros((n_tok, dim), dtype=out_dtype, device=x_flat.device)
        assert out_dtype is not None
        w_s = gate_src.index_select(0, idx_s)[:, s_val : s_val + 1].to(dtype=out_dtype)
        out_flat = out_flat.index_add(0, idx_s, y_s * w_s)

    assert out_flat is not None
    return out_flat


def grouped_dispatch(
    m: FairLayers,
    ffn: nn.Module,
    x: torch.Tensor,
    gate: torch.Tensor,
    moe_idx: int,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute GroupedLayers MoE FFN output [B, T, d] using only selected (group, slot) slices.

    Does not run routing, mutate model state, or evaluate full dense FFN matrices.
    Uses vectorized row gathering for small token counts (decoding) and expert-grouped
    slice evaluation for larger batches, preserving exact gradients, AMP/BF16 dtypes,
    empty-expert zero gradients, and zero-weight-but-selected gate gradients.
    """
    if not _is_grouped(m):
        raise TypeError(f"m must be a GroupedLayers instance, got {type(m).__name__}")
    if not getattr(m, "_fair_installed", False) or not hasattr(m, "fair_groups"):
        raise RuntimeError("install_grouped() must be called on m before grouped_dispatch()")
    if isinstance(moe_idx, bool) or not isinstance(moe_idx, int):
        raise TypeError(f"moe_idx must be an int, got {type(moe_idx).__name__}")
    if not (0 <= moe_idx < len(m.intra_layers)):
        raise IndexError(
            f"moe_idx {moe_idx} out of range [0, {len(m.intra_layers) - 1}]"
        )
    if not isinstance(x, torch.Tensor) or not x.is_floating_point() or x.ndim != 3:
        raise ValueError("x must be a 3D floating-point tensor [B, T, d]")

    bsz, seq_len, dim = x.shape
    groups = int(m.fair_groups)
    if not isinstance(gate, torch.Tensor) or not gate.is_floating_point():
        raise TypeError("gate must be a floating-point tensor [B, T, G, 4]")
    if gate.shape != (bsz, seq_len, groups, _NUM_EXPERTS):
        raise ValueError(
            f"gate must have shape {(bsz, seq_len, groups, _NUM_EXPERTS)}, got {tuple(gate.shape)}"
        )
    if gate.device != x.device:
        raise ValueError("gate and x must be on the same device")

    if mask is None:
        sel_mask = gate.ne(0.0)
    else:
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
            raise TypeError("mask must be a boolean tensor or None")
        if mask.shape != gate.shape:
            raise ValueError(f"mask shape {tuple(mask.shape)} must match gate {tuple(gate.shape)}")
        if mask.device != x.device:
            raise ValueError("mask and x must be on the same device")
        sel_mask = mask

    hidden_dim = int(ffn.hidden_dim)
    if hidden_dim % (2 * groups) != 0:
        raise ValueError(
            f"FFN half-width ({hidden_dim // 2}) must be divisible by groups ({groups})"
        )
    unit_dim = hidden_dim // (2 * groups)
    extra_ffn = m.intra_extra_ffns[moe_idx]

    n_tok = bsz * seq_len
    x_flat = x.reshape(n_tok, dim)
    gate_01 = gate[..., :2].transpose(-2, -1).reshape(n_tok, 2 * groups)
    mask_01 = sel_mask[..., :2].transpose(-2, -1).reshape(n_tok, 2 * groups)
    gate_23 = gate[..., 2:].transpose(-2, -1).reshape(n_tok, 2 * groups)
    mask_23 = sel_mask[..., 2:].transpose(-2, -1).reshape(n_tok, 2 * groups)

    out01 = _grouped_dispatch_ffn(ffn, x_flat, gate_01, mask_01, unit_dim)
    out23 = _grouped_dispatch_ffn(extra_ffn, x_flat, gate_23, mask_23, unit_dim)
    return (out01 + out23).reshape(bsz, seq_len, dim)


def _sparse_fair_moe_ffn(
    self: FairLayers,
    ffn: nn.Module,
    x_in: torch.Tensor,
    key: torch.Tensor,
    moe_idx: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Fall back directly to dense FairLayers when eval override is active so arbitrary
    # gate overrides (non-Top-2 or dropping slot 0 in chain) are never silently ignored.
    if self.fair_override is not None:
        orig = getattr(self, _ORIG_ATTR, None)
        if orig is not None:
            return orig(ffn, x_in, key, moe_idx)
        return FairLayers._fair_moe_ffn(self, ffn, x_in, key, moe_idx)

    gate, selected, logits = self._route_detailed(key, moe_idx)
    out = dispatch(self, ffn, x_in, gate, moe_idx, mask=selected)
    return out, gate, selected, logits


def _sparse_grouped_moe_ffn(
    self: FairLayers,
    ffn: nn.Module,
    x_in: torch.Tensor,
    key: torch.Tensor,
    moe_idx: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Fall back directly to dense GroupedLayers when eval override is active so arbitrary
    # gate overrides (and eval-only / shape validation) behave identically.
    if self.fair_override is not None:
        orig = getattr(self, _ORIG_GROUPED_ATTR, None)
        if orig is not None:
            return orig(ffn, x_in, key, moe_idx)
        grouped_cls = _get_grouped_cls()
        assert grouped_cls is not None
        return grouped_cls._grouped_moe_ffn(self, ffn, x_in, key, moe_idx)

    gate, selected, logits = self._route_detailed(key, moe_idx)
    out = grouped_dispatch(self, ffn, x_in, gate, moe_idx, mask=selected)
    return out, gate, selected, logits


def enable_sparse(m: FairLayers, on: bool = True) -> FairLayers:
    """Attach (on=True) or remove (on=False) sparse MoE dispatch on FairLayers/GroupedLayers; idempotent."""
    if not isinstance(m, FairLayers):
        raise TypeError(f"m must be a FairLayers instance, got {type(m).__name__}")
    if not getattr(m, "_fair_installed", False):
        raise RuntimeError("install_fair()/install_grouped() must be called on m before enable_sparse()")
    if not isinstance(on, bool):
        raise TypeError(f"on must be a bool, got {type(on).__name__}")

    grouped = _is_grouped(m)
    method_name = "_grouped_moe_ffn" if grouped else "_fair_moe_ffn"
    orig_attr = _ORIG_GROUPED_ATTR if grouped else _ORIG_ATTR
    sparse_fn = _sparse_grouped_moe_ffn if grouped else _sparse_fair_moe_ffn

    currently_on = bool(getattr(m, _ACTIVE_ATTR, False))
    if on:
        if currently_on:
            return m
        setattr(m, orig_attr, m.__dict__.get(method_name, None))
        setattr(m, method_name, types.MethodType(sparse_fn, m))
        setattr(m, _ACTIVE_ATTR, True)
        return m

    if not currently_on:
        return m
    orig = getattr(m, orig_attr, None)
    if orig is None:
        m.__dict__.pop(method_name, None)
    else:
        setattr(m, method_name, orig)
    if hasattr(m, orig_attr):
        delattr(m, orig_attr)
    setattr(m, _ACTIVE_ATTR, False)
    return m
