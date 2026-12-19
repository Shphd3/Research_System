from __future__ import annotations

import contextlib
import math
import numbers
from typing import Tuple

import torch

__all__ = ["channel_queries", "channel_values"]

_VALID_MODES = frozenset({"joint", "base", "mean", "local", "position"})
_SPARSE_MODES = frozenset({"joint", "position", "mean"})
_AUTOCAST_DEVICE_TYPES = frozenset(
    {"cuda", "cpu", "xpu", "mps", "hpu", "ipu", "privateuseone"}
)


def _validate_float_tensor(x: object, name: str) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x).__name__}")
    if not x.is_floating_point():
        raise TypeError(
            f"{name} must be a floating-point tensor, got dtype {x.dtype}"
        )
    return x


def _validate_int_param(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{name} must be an int (not bool), got {type(value).__name__}"
        )
    return value


def _validate_alpha(alpha: object) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real):
        raise TypeError(
            f"alpha must be a finite non-negative real number (not bool), "
            f"got {type(alpha).__name__}"
        )
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or alpha_f < 0.0:
        raise ValueError(
            f"alpha must be a finite non-negative real number, got {alpha!r}"
        )
    return 0.0 if alpha_f == 0.0 else alpha_f


def _compute_dtype(*tensors: torch.Tensor) -> torch.dtype:
    if all(t.dtype == torch.float64 for t in tensors):
        return torch.float64
    return torch.float32


def _disable_autocast(device: torch.device):
    device_type = device.type
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        if device_type in _AUTOCAST_DEVICE_TYPES:
            return torch.amp.autocast(device_type=device_type, enabled=False)
        return contextlib.nullcontext()
    if device_type == "cuda":
        return torch.cuda.amp.autocast(enabled=False)
    if device_type == "cpu":
        return torch.cpu.amp.autocast(enabled=False)
    return contextlib.nullcontext()


def channel_queries(
    h: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    groups: int,
    mode: str,
    alpha: float,
    active: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-channel expert query distributions from grouped projections.

    Args:
        h: Floating-point tensor of shape [B, T, D].
        weight: Floating-point tensor of shape [E, D] on the same device as h, E >= 2.
        bias: Floating-point tensor of shape [E] on the same device as h.
        groups: Integer G >= 2 dividing D.
        mode: One of {'joint', 'base', 'mean', 'local', 'position'}.
        alpha: Non-negative finite real scalar controlling local deviation strength.
        active: 0 for dense (all groups), or 1 <= active <= G for top-active sparse
            selection (allowed only for 'joint', 'position', 'mean').

    Returns:
        Tuple (q, shared, selected) with shapes:
            q: [B, T, G, E]
            shared: [B, T, E]
            selected: [B, T, G] (torch.bool)
    """
    h = _validate_float_tensor(h, "h")
    weight = _validate_float_tensor(weight, "weight")
    bias = _validate_float_tensor(bias, "bias")

    if h.ndim != 3:
        raise ValueError(f"h must be 3D [B, T, D], got shape {tuple(h.shape)}")
    if weight.ndim != 2:
        raise ValueError(
            f"weight must be 2D [E, D], got shape {tuple(weight.shape)}"
        )
    if bias.ndim != 1:
        raise ValueError(
            f"bias must be 1D [E], got shape {tuple(bias.shape)}"
        )

    device = h.device
    if weight.device != device or bias.device != device:
        raise ValueError(
            f"h, weight, and bias must be on the same device, "
            f"got {h.device}, {weight.device}, {bias.device}"
        )

    B, T, D = h.shape
    E, D_w = weight.shape
    if D != D_w:
        raise ValueError(
            f"h last dim ({D}) must match weight last dim ({D_w})"
        )
    if bias.shape[0] != E:
        raise ValueError(
            f"bias length ({bias.shape[0]}) must match weight first dim ({E})"
        )
    if E < 2:
        raise ValueError(f"E must be >= 2, got {E}")

    G = _validate_int_param(groups, "groups")
    if G < 2:
        raise ValueError(f"groups must be >= 2, got {G}")
    if D <= 0 or D % G != 0:
        raise ValueError(
            f"D ({D}) must be positive and divisible by groups ({G})"
        )

    if not isinstance(mode, str):
        raise TypeError(f"mode must be a str, got {type(mode).__name__}")
    if mode not in _VALID_MODES:
        raise ValueError(
            f"Unknown mode {mode!r}; expected one of {sorted(_VALID_MODES)}"
        )

    alpha_f = _validate_alpha(alpha)

    active_k = _validate_int_param(active, "active")
    if active_k < 0 or active_k > G:
        raise ValueError(f"active must be in [0, {G}], got {active_k}")
    if active_k > 0 and mode not in _SPARSE_MODES:
        raise ValueError(f"active > 0 is not allowed for mode {mode!r}")

    dtype = _compute_dtype(h, weight, bias)
    d_g = D // G
    sqrt_g = math.sqrt(G)
    n_tokens = B * T

    with _disable_autocast(device):
        h_c = h.to(dtype=dtype)
        w_c = weight.to(dtype=dtype)
        b_c = bias.to(dtype=dtype)

        # Group-batched GEMM without constructing [B, T, E, D]:
        # [G, B*T, d_g] @ [G, d_g, E] -> [G, B*T, E] -> [B, T, G, E]
        h_g = h_c.reshape(n_tokens, G, d_g).transpose(0, 1)
        w_g = w_c.reshape(E, G, d_g).permute(1, 2, 0)
        z = torch.bmm(h_g, w_g).transpose(0, 1).reshape(B, T, G, E)

        l = z.sum(dim=-2)  # [B, T, E]
        shared = torch.softmax(l + b_c, dim=-1)  # [B, T, E]

        if mode == "base":
            selected = torch.ones((B, T, G), dtype=torch.bool, device=device)
            q = shared.unsqueeze(-2).expand(B, T, G, E).contiguous()
            return q, shared, selected

        if mode == "local":
            selected = torch.ones((B, T, G), dtype=torch.bool, device=device)
            q = torch.softmax(sqrt_g * z + b_c, dim=-1)
            return q, shared, selected

        L = sqrt_g * (z - l.unsqueeze(-2) / G)  # [B, T, G, E]
        denom = math.sqrt(1.0 + (alpha_f * alpha_f) * (1.0 - 1.0 / G))
        R = torch.softmax((l.unsqueeze(-2) + alpha_f * L) / denom + b_c, dim=-1)

        if active_k == 0:
            selected = torch.ones((B, T, G), dtype=torch.bool, device=device)
            R_eff = R
        else:
            with torch.no_grad():
                L_centered = L - L.mean(dim=-1, keepdim=True)
                score = (L_centered * L_centered).sum(dim=-1)  # [B, T, G]
                # Ascending stable sort on -score breaks ties in favor of smaller indices.
                order = torch.sort(
                    -score, dim=-1, descending=False, stable=True
                ).indices
                top_idx = order[..., :active_k]
                selected = torch.zeros(
                    (B, T, G), dtype=torch.bool, device=device
                )
                selected.scatter_(-1, top_idx, True)
            R_eff = torch.where(selected.unsqueeze(-1), R, shared.unsqueeze(-2))

        if mode == "joint":
            q = R_eff
        elif mode == "mean":
            q = R_eff.mean(dim=-2, keepdim=True).expand(B, T, G, E).contiguous()
        else:  # mode == "position"
            t_idx = torch.arange(T, device=device)
            g_idx = torch.arange(G, device=device)
            perm = (g_idx.unsqueeze(0) + t_idx.unsqueeze(1) + 1) % G  # [T, G]
            gather_idx = perm.reshape(1, T, G, 1).expand(B, T, G, E)
            q = torch.gather(R_eff, dim=2, index=gather_idx)

        return q, shared, selected


def channel_values(
    q: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    """Mix expert values per contiguous channel group using per-group weights q.

    Args:
        q: Floating-point tensor of shape [B, T, G, E].
        values: Floating-point tensor of shape [B, T, E, K] on the same device as q,
            with K divisible by G.

    Returns:
        Floating-point tensor of shape [B, T, K].
    """
    q = _validate_float_tensor(q, "q")
    values = _validate_float_tensor(values, "values")

    if q.ndim != 4:
        raise ValueError(f"q must be 4D [B, T, G, E], got shape {tuple(q.shape)}")
    if values.ndim != 4:
        raise ValueError(
            f"values must be 4D [B, T, E, K], got shape {tuple(values.shape)}"
        )

    device = q.device
    if values.device != device:
        raise ValueError(
            f"q and values must be on the same device, "
            f"got {q.device} and {values.device}"
        )

    B, T, G, E = q.shape
    B_v, T_v, E_v, K = values.shape
    if B != B_v or T != T_v:
        raise ValueError(
            f"q batch/time dims ({B}, {T}) must match values ({B_v}, {T_v})"
        )
    if E != E_v:
        raise ValueError(
            f"q expert dim ({E}) must match values expert dim ({E_v})"
        )
    if G < 2:
        raise ValueError(f"G must be >= 2, got {G}")
    if E < 2:
        raise ValueError(f"E must be >= 2, got {E}")
    if K <= 0 or K % G != 0:
        raise ValueError(
            f"K ({K}) must be positive and divisible by G ({G})"
        )

    dtype = _compute_dtype(q, values)
    k_g = K // G
    n_tokens = B * T

    with _disable_autocast(device):
        q_c = q.to(dtype=dtype)
        v_c = values.to(dtype=dtype)

        q_bmm = q_c.reshape(n_tokens * G, 1, E)
        v_bmm = (
            v_c.reshape(n_tokens, E, G, k_g)
            .transpose(1, 2)
            .reshape(n_tokens * G, E, k_g)
        )
        mixed = torch.bmm(q_bmm, v_bmm).reshape(B, T, K)
        return mixed
