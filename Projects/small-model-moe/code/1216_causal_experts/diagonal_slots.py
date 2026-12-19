from __future__ import annotations

import contextlib

import torch

__all__ = ["diagonal_slots"]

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


def diagonal_slots(
    tokens: torch.Tensor,
    units: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    query: torch.Tensor,
    scale: torch.Tensor,
    operators: torch.Tensor,
) -> torch.Tensor:
    """Compute exact per-position direct-evidence slot scores for observed tokens.

    For each batch row b, position t, and first-occurrence position j <= t of
    tokens[b, j]:
        g[b, t, j] = scale[b, t] * sum_{i <= t, tokens[b, i] == tokens[b, j]} (
            weights[b, i] * sum_e query[b, t, e] * (keys[b, i, e] - m[b, t, e])
            * (units[b, i]^T @ operators[e] @ units[b, i])
        )
    where m[b, t, e] = sum_{i <= t} keys[b, i, e] / (t + 1). All entries with
    j > t or where j is not the first occurrence of tokens[b, j] in row b are 0.

    Args:
        tokens: Long (int64) tensor of shape [B, T] with arbitrary integer IDs.
        units: Floating-point tensor of shape [B, T, K].
        weights: Floating-point tensor of shape [B, T].
        keys: Floating-point tensor of shape [B, T, E].
        query: Floating-point tensor of shape [B, T, E].
        scale: Floating-point tensor of shape [B, T].
        operators: Floating-point tensor of shape [E, K, K] acting on column vectors.

    Returns:
        Floating-point tensor of shape [B, T, T] on the same device, computed
        with autocast disabled in float64 if all six floating inputs are float64,
        else float32.
    """
    if not isinstance(tokens, torch.Tensor):
        raise TypeError(
            f"tokens must be a torch.Tensor, got {type(tokens).__name__}"
        )
    if tokens.dtype != torch.int64:
        raise TypeError(
            f"tokens must have dtype torch.int64 (long), got {tokens.dtype}"
        )

    units = _validate_float_tensor(units, "units")
    weights = _validate_float_tensor(weights, "weights")
    keys = _validate_float_tensor(keys, "keys")
    query = _validate_float_tensor(query, "query")
    scale = _validate_float_tensor(scale, "scale")
    operators = _validate_float_tensor(operators, "operators")

    device = tokens.device
    for name, tensor in (
        ("units", units),
        ("weights", weights),
        ("keys", keys),
        ("query", query),
        ("scale", scale),
        ("operators", operators),
    ):
        if tensor.device != device:
            raise ValueError(
                f"All inputs must be on the same device; tokens is on {device}, "
                f"{name} is on {tensor.device}"
            )

    if tokens.ndim != 2:
        raise ValueError(
            f"tokens must be 2D [B, T], got shape {tuple(tokens.shape)}"
        )
    if units.ndim != 3:
        raise ValueError(
            f"units must be 3D [B, T, K], got shape {tuple(units.shape)}"
        )
    if weights.ndim != 2:
        raise ValueError(
            f"weights must be 2D [B, T], got shape {tuple(weights.shape)}"
        )
    if keys.ndim != 3:
        raise ValueError(
            f"keys must be 3D [B, T, E], got shape {tuple(keys.shape)}"
        )
    if query.ndim != 3:
        raise ValueError(
            f"query must be 3D [B, T, E], got shape {tuple(query.shape)}"
        )
    if scale.ndim != 2:
        raise ValueError(
            f"scale must be 2D [B, T], got shape {tuple(scale.shape)}"
        )
    if operators.ndim != 3:
        raise ValueError(
            f"operators must be 3D [E, K, K], got shape {tuple(operators.shape)}"
        )

    B, T = tokens.shape
    K = units.shape[2]
    E = keys.shape[2]

    if B <= 0 or T <= 0 or K <= 0 or E <= 0:
        raise ValueError(
            f"All dimensions B, T, E, K must be positive, "
            f"got B={B}, T={T}, E={E}, K={K}"
        )

    if units.shape != (B, T, K):
        raise ValueError(
            f"units shape {tuple(units.shape)} must match {(B, T, K)}"
        )
    if weights.shape != (B, T):
        raise ValueError(
            f"weights shape {tuple(weights.shape)} must match {(B, T)}"
        )
    if keys.shape != (B, T, E):
        raise ValueError(
            f"keys shape {tuple(keys.shape)} must match {(B, T, E)}"
        )
    if query.shape != (B, T, E):
        raise ValueError(
            f"query shape {tuple(query.shape)} must match {(B, T, E)}"
        )
    if scale.shape != (B, T):
        raise ValueError(
            f"scale shape {tuple(scale.shape)} must match {(B, T)}"
        )
    if operators.shape != (E, K, K):
        raise ValueError(
            f"operators shape {tuple(operators.shape)} must match {(E, K, K)}"
        )

    dtype = _compute_dtype(units, weights, keys, query, scale, operators)
    n_tokens = B * T

    with _disable_autocast(device):
        u_c = units.to(dtype=dtype)
        w_c = weights.to(dtype=dtype)
        k_c = keys.to(dtype=dtype)
        q_c = query.to(dtype=dtype)
        s_c = scale.to(dtype=dtype)
        op_c = operators.to(dtype=dtype)

        # 1) Diagonal bilinear scores diag[b, i, e] = U[b, i]^T @ A[e] @ U[b, i]
        #    via a single GEMM: [B*T, K] @ [K, E*K] -> [B*T, E, K], avoiding B*T*E*K*K.
        u_flat = u_c.reshape(n_tokens, K)
        op_flat = op_c.permute(2, 0, 1).reshape(K, E * K)
        au = torch.mm(u_flat, op_flat).reshape(n_tokens, E, K)
        diag = (au * u_flat.unsqueeze(1)).sum(dim=-1).reshape(B, T, E)

        # 2) Causal shift by first-step key leaves (k_i - m_t) invariant while
        #    making constant-key rows exactly zero without cancellation error.
        k_shift = k_c - k_c[:, :1, :]
        counts = torch.arange(1, T + 1, device=device, dtype=dtype).reshape(1, T, 1)
        m_shift = k_shift.cumsum(dim=1) / counts

        # 3) Factor H[b, t, i] = sum_e q[b, t, e] (k[b, i, e] - m[b, t, e]) diag[b, i, e] w[b, i]
        #    into two [B, T, E] @ [B, E, T] bmm calls, avoiding [B, T, T, E].
        dw = diag * w_c.unsqueeze(-1)
        kdw = k_shift * dw
        qm = q_c * m_shift
        H = torch.bmm(q_c, kdw.transpose(1, 2)) - torch.bmm(qm, dw.transpose(1, 2))

        # 4) Causal mask i <= t, then aggregate by first-occurrence token match [B, T, T].
        H_causal = torch.tril(H)

        with torch.no_grad():
            eq = tokens.unsqueeze(2) == tokens.unsqueeze(1)  # [B, T, T]: (b, i, j)
            has_earlier = torch.triu(eq, diagonal=1).any(dim=1)  # [B, T]
            is_first = ~has_earlier  # [B, T]
            match = (eq & is_first.unsqueeze(1)).to(dtype=dtype)  # [B, T, T]

        g = torch.bmm(H_causal, match) * s_c.unsqueeze(-1)
        return g
