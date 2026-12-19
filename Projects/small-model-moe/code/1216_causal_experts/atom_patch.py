"""Target-blind greedy sparse-atom routing counterfactuals and Walsh-Hadamard basis rotation."""
from __future__ import annotations

import math

import torch


def _is_power_of_two(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def _fwht_last(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard transform along the last dim (length M = 2^p) in FP32."""
    m = x.shape[-1]
    y = x.float().clone()
    if m == 1:
        return y
    lead = y.shape[:-1]
    step = 1
    while step < m:
        y_view = y.reshape(*lead, m // (2 * step), 2, step)
        a = y_view[..., 0, :]
        b = y_view[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*lead, m)
        step *= 2
    return y * (1.0 / math.sqrt(float(m)))


def rotate(
    values: torch.Tensor,
    directions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Synchronously rotate ``values [N, M]`` and ``directions [M, L]`` via orthonormal FWHT.

    Requires ``M = 2^p`` (``p >= 0``), avoids materializing any ``M x M`` matrix, never
    mutates inputs, runs in FP32 with autocast disabled, and strictly preserves
    ``values @ directions`` as well as row norms of ``values`` and column norms of ``directions``.
    """
    if not isinstance(values, torch.Tensor) or not values.is_floating_point():
        raise TypeError("values must be a floating-point torch.Tensor")
    if not isinstance(directions, torch.Tensor) or not directions.is_floating_point():
        raise TypeError("directions must be a floating-point torch.Tensor")
    if values.ndim != 2:
        raise ValueError(f"values must have shape [N, M], got {tuple(values.shape)}")
    if directions.ndim != 2:
        raise ValueError(f"directions must have shape [M, L], got {tuple(directions.shape)}")
    if values.device != directions.device:
        raise ValueError("values and directions must be on the same device")
    dim_m = values.shape[1]
    if directions.shape[0] != dim_m:
        raise ValueError(
            f"directions first dim ({directions.shape[0]}) must match values M ({dim_m})"
        )
    if not _is_power_of_two(dim_m):
        raise ValueError(f"M must be a power of 2 for Walsh-Hadamard rotate(), got {dim_m}")

    with torch.autocast(device_type=values.device.type, enabled=False):
        rot_values = _fwht_last(values)
        rot_directions = _fwht_last(directions.transpose(0, 1)).transpose(0, 1).contiguous()
        return rot_values, rot_directions


def greedy(
    delta: torch.Tensor,
    values: torch.Tensor,
    directions: torch.Tensor,
    k: int = 4,
) -> dict[str, torch.Tensor]:
    """Greedily patch up to ``k`` distinct atoms per row without refitting magnitudes or peeking at targets.

    Args:
        delta: Centered receiver-minus-donor routing logit difference ``[N, L]``.
        values: Receiver-minus-donor feature activation difference ``[N, M]``.
        directions: Decoder atom effects on routing logits ``[M, L]``.
        k: Maximum number of greedy steps (``k >= 0``).

    Returns:
        Dict with FP32/long tensors:
        - ``indices``: ``[N, k]`` long selected atom IDs (``-1`` when no positive improvement).
        - ``updates``: ``[N, k, L]`` FP32 per-step individual atom contributions (not cumulative).
        - ``gain``: ``[N, k]`` FP32 per-step reduction ``remaining[:, s] - remaining[:, s + 1]``.
        - ``remaining``: ``[N, k + 1]`` FP32 initial and post-step residual squared norms.
    """
    if not isinstance(delta, torch.Tensor) or not delta.is_floating_point():
        raise TypeError("delta must be a floating-point torch.Tensor")
    if not isinstance(values, torch.Tensor) or not values.is_floating_point():
        raise TypeError("values must be a floating-point torch.Tensor")
    if not isinstance(directions, torch.Tensor) or not directions.is_floating_point():
        raise TypeError("directions must be a floating-point torch.Tensor")
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError(f"k must be a non-negative int, got {k!r}")
    if delta.ndim != 2:
        raise ValueError(f"delta must have shape [N, L], got {tuple(delta.shape)}")
    if values.ndim != 2:
        raise ValueError(f"values must have shape [N, M], got {tuple(values.shape)}")
    if directions.ndim != 2:
        raise ValueError(f"directions must have shape [M, L], got {tuple(directions.shape)}")
    if values.device != delta.device or directions.device != delta.device:
        raise ValueError("delta, values, and directions must be on the same device")

    n_rows, dim_l = delta.shape
    n_val, dim_m = values.shape
    m_dir, l_dir = directions.shape
    if n_val != n_rows:
        raise ValueError(f"values first dim ({n_val}) must match delta N ({n_rows})")
    if m_dir != dim_m:
        raise ValueError(f"directions first dim ({m_dir}) must match values M ({dim_m})")
    if l_dir != dim_l:
        raise ValueError(f"directions second dim ({l_dir}) must match delta L ({dim_l})")

    device = delta.device
    with torch.autocast(device_type=device.type, enabled=False):
        resid = delta.float().clone()
        val_f = values.float()
        dir_f = directions.float()

        indices = torch.full((n_rows, k), -1, dtype=torch.long, device=device)
        updates = torch.zeros((n_rows, k, dim_l), dtype=torch.float32, device=device)
        gain = torch.zeros((n_rows, k), dtype=torch.float32, device=device)
        remaining = torch.zeros((n_rows, k + 1), dtype=torch.float32, device=device)

        init_rem = resid.square().sum(dim=-1)
        remaining[:, 0] = init_rem

        if k == 0 or n_rows == 0 or dim_m == 0 or dim_l == 0:
            if k > 0:
                remaining[:, 1:] = init_rem.unsqueeze(-1)
            return dict(indices=indices, updates=updates, gain=gain, remaining=remaining)

        dir_norm_sq = dir_f.square().sum(dim=-1)  # [M]
        penalty = val_f.square() * dir_norm_sq.unsqueeze(0)  # [N, M]
        used = torch.zeros((n_rows, dim_m), dtype=torch.bool, device=device)
        active = torch.ones((n_rows,), dtype=torch.bool, device=device)
        neg_one = torch.full((n_rows,), -1, dtype=torch.long, device=device)
        zero_upd = torch.zeros_like(resid)
        neg_inf = float("-inf")
        dir_t = dir_f.T  # [L, M]

        for step in range(k):
            proj = torch.matmul(resid, dir_t)  # [N, M], avoids [N, M, L]
            cand_gain = (2.0 * val_f * proj - penalty).masked_fill(used, neg_inf)

            # argmax breaks exact ties to the smallest atom ID without host scalar syncs.
            best_idx = cand_gain.argmax(dim=-1)  # [N]
            best_gain = cand_gain.gather(1, best_idx.unsqueeze(-1)).squeeze(-1)  # [N]

            take = active & (best_gain > 0.0)
            active = take

            indices[:, step] = torch.where(take, best_idx, neg_one)

            prev_used = used.gather(1, best_idx.unsqueeze(-1))
            used.scatter_(1, best_idx.unsqueeze(-1), prev_used | take.unsqueeze(-1))

            picked_v = val_f.gather(1, best_idx.unsqueeze(-1))  # [N, 1]
            picked_d = dir_f.index_select(0, best_idx)  # [N, L]
            step_upd = torch.where(take.unsqueeze(-1), picked_v * picked_d, zero_upd)
            updates[:, step, :] = step_upd

            resid = resid - step_upd
            prev_rem = remaining[:, step]
            new_rem = torch.where(take, resid.square().sum(dim=-1), prev_rem)
            remaining[:, step + 1] = new_rem
            gain[:, step] = prev_rem - new_rem

        return dict(indices=indices, updates=updates, gain=gain, remaining=remaining)
