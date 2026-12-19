from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.special import gammaln
import torch
from torch import nn
import torch.nn.functional as F

_VALID_MODES = ("soft", "top2", "top1", "fixed", "dense")


def _validate_positive_int(name: str, value: int, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _validate_finite_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value}")
    return out


def _validate_counts(counts: np.ndarray) -> np.ndarray:
    arr = np.asarray(counts)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"counts must be a numeric array, got dtype {arr.dtype}")
    if np.issubdtype(arr.dtype, np.complexfloating):
        raise TypeError(f"counts must be real-valued, got dtype {arr.dtype}")
    if arr.ndim != 3:
        raise ValueError(f"counts must be 3D [C, D, D], got shape {arr.shape}")
    _, d0, d1 = arr.shape
    if d0 != d1 or d0 < 1:
        raise ValueError(f"counts last two dims must be square with D >= 1, got shape {arr.shape}")
    out = arr.astype(np.float64, copy=False)
    if out.size > 0:
        if not np.isfinite(out).all():
            raise ValueError("counts must contain only finite values")
        if (out < 0.0).any():
            raise ValueError("counts must be non-negative")
    return out


def _log_marginal(mat: np.ndarray, alpha: float) -> float:
    """Dirichlet-Multinomial log marginal likelihood L(X) for a single [D, D] matrix."""
    d = mat.shape[0]
    d_alpha = d * alpha
    row_sums = mat.sum(axis=1)
    term_rows = gammaln(d_alpha) - gammaln(d_alpha + row_sums)
    term_cells = gammaln(alpha + mat) - gammaln(alpha)
    return float(term_rows.sum() + term_cells.sum())


def _log_marginal_batch(mats: np.ndarray, alpha: float) -> np.ndarray:
    """Vectorized L(X) over a 3D batch [M, D, D] (avoids any 4D temporary tensor)."""
    d = mats.shape[1]
    d_alpha = d * alpha
    row_sums = mats.sum(axis=2)
    term_rows = (gammaln(d_alpha) - gammaln(d_alpha + row_sums)).sum(axis=1)
    term_cells = (gammaln(alpha + mats) - gammaln(alpha)).sum(axis=(1, 2))
    return term_rows + term_cells


def partition(
    counts: np.ndarray,
    alpha: float = 0.03,
    min_gain: float = 0.5,
) -> np.ndarray:
    """Agglomeratively cluster context transition counts by marginal likelihood gain.

    Contexts with zero off-diagonal counts receive -1 (public path only).
    Remaining contexts start as singleton clusters and greedily merge the pair
    (i < j) with maximum gain L(A+B) - L(A) - L(B) while strictly > min_gain,
    breaking ties by lexicographically earliest cluster index. Final cluster IDs
    are assigned 0..E-1 ordered by each cluster's minimum original context index.
    """
    x_all = _validate_counts(counts)
    alpha_f = _validate_finite_float("alpha", alpha)
    if alpha_f <= 0.0:
        raise ValueError(f"alpha must be > 0, got {alpha_f}")
    min_gain_f = _validate_finite_float("min_gain", min_gain)

    c_count, dim, _ = x_all.shape
    result = np.full((c_count,), -1, dtype=np.int64)
    if c_count == 0 or dim == 1:
        return result

    off_diag = ~np.eye(dim, dtype=bool)
    active_contexts = np.flatnonzero((x_all[:, off_diag] > 0.0).any(axis=1))
    k = int(active_contexts.size)
    if k == 0:
        return result
    if k == 1:
        result[active_contexts[0]] = 0
        return result

    # Each active slot i always preserves active_contexts[i] as its min original context index
    # because merges (i < j) always fold slot j into slot i.
    cluster_counts = x_all[active_contexts].copy()  # [k, D, D]
    cluster_scores = _log_marginal_batch(cluster_counts, alpha_f)  # [k]
    members: list[list[int]] = [[int(ctx)] for ctx in active_contexts]
    active = np.ones((k,), dtype=bool)

    # Upper-triangular pairwise gain matrix [k, k]; built row-by-row in 3D to avoid 4D tensors.
    gains = np.full((k, k), -np.inf, dtype=np.float64)
    for a in range(k - 1):
        merged = cluster_counts[a + 1 :] + cluster_counts[a]  # [k - 1 - a, D, D]
        merged_scores = _log_marginal_batch(merged, alpha_f)
        gains[a, a + 1 :] = merged_scores - cluster_scores[a] - cluster_scores[a + 1 :]

    while True:
        flat_idx = int(np.argmax(gains))
        i, j = divmod(flat_idx, k)
        best_gain = float(gains[i, j])
        if not (best_gain > min_gain_f):
            break

        # Merge slot j into slot i (i < j).
        cluster_counts[i] += cluster_counts[j]
        cluster_scores[i] = _log_marginal(cluster_counts[i], alpha_f)
        members[i].extend(members[j])
        members[j].clear()
        active[j] = False

        # Invalidate merged-away slot j and stale pairs for slot i.
        gains[j, :] = -np.inf
        gains[:, j] = -np.inf
        gains[i, :] = -np.inf
        gains[:, i] = -np.inf

        # Recompute gains only for pairs involving the updated cluster i.
        other_idx = np.flatnonzero(active)
        other_idx = other_idx[other_idx != i]
        if other_idx.size > 0:
            merged = cluster_counts[other_idx] + cluster_counts[i]  # [M, D, D]
            merged_scores = _log_marginal_batch(merged, alpha_f)
            new_gains = merged_scores - cluster_scores[i] - cluster_scores[other_idx]
            mask_lt = other_idx < i
            mask_gt = ~mask_lt
            if mask_lt.any():
                gains[other_idx[mask_lt], i] = new_gains[mask_lt]
            if mask_gt.any():
                gains[i, other_idx[mask_gt]] = new_gains[mask_gt]

    # Active slots are already ordered by min original context index.
    next_id = 0
    for slot in np.flatnonzero(active):
        for ctx in members[int(slot)]:
            result[ctx] = next_id
        next_id += 1
    return result


def bank(
    counts: np.ndarray,
    ids: np.ndarray,
    smoothing: float = 0.01,
    identity: float = 0.15,
) -> np.ndarray:
    """Aggregate counts by non-negative expert ID, smooth with identity prior, and row-normalize."""
    x_all = _validate_counts(counts)
    c_count, dim, _ = x_all.shape

    ids_arr = np.asarray(ids)
    if ids_arr.dtype == np.bool_ or not np.issubdtype(ids_arr.dtype, np.integer):
        raise TypeError(f"ids must be an integer array, got dtype {ids_arr.dtype}")
    if ids_arr.ndim != 1 or ids_arr.shape[0] != c_count:
        raise ValueError(f"ids must have shape ({c_count},), got {ids_arr.shape}")
    ids_i64 = ids_arr.astype(np.int64, copy=False)
    if ids_i64.size > 0 and (ids_i64 < -1).any():
        raise ValueError("ids must contain values >= -1")

    smooth_f = _validate_finite_float("smoothing", smoothing)
    if smooth_f < 0.0:
        raise ValueError(f"smoothing must be >= 0, got {smooth_f}")
    ident_f = _validate_finite_float("identity", identity)
    if ident_f < 0.0:
        raise ValueError(f"identity must be >= 0, got {ident_f}")

    valid_mask = ids_i64 >= 0
    if not valid_mask.any():
        return np.empty((0, dim, dim), dtype=np.float64)

    num_experts = int(ids_i64[valid_mask].max()) + 1
    agg = np.zeros((num_experts, dim, dim), dtype=np.float64)
    np.add.at(agg, ids_i64[valid_mask], x_all[valid_mask])

    agg += smooth_f
    agg += ident_f * np.eye(dim, dtype=np.float64)[None, :, :]
    row_sums = agg.sum(axis=-1, keepdims=True)
    if (row_sums <= 0.0).any():
        raise ValueError("row sums must be strictly positive for normalization")
    return agg / row_sums


class OperatorMoE(nn.Module):
    """Trainable context-routed transition-operator MoE with fixed identity bypass.

    Column 0 of ``router`` selects the fixed bypass transition ``0.99 * I + 0.01 / D``;
    columns 1..E select trainable experts ``softmax(ops[e, u, :])``.
    Routing depends only on context ``c`` (or explicit ``forced`` override).
    """

    def __init__(self, contexts: int, dim: int, experts: int, mode: str) -> None:
        super().__init__()
        self.contexts = _validate_positive_int("contexts", contexts, minimum=1)
        self.dim = _validate_positive_int("dim", dim, minimum=1)
        self.experts = _validate_positive_int("experts", experts, minimum=1)
        if not isinstance(mode, str) or mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
        self.mode = mode

        self.router = nn.Parameter(torch.randn(self.contexts, self.experts + 1) * 0.01)
        self.ops = nn.Parameter(torch.randn(self.experts, self.dim, self.dim) * 0.01)

        bypass = 0.99 * torch.eye(self.dim, dtype=torch.float32) + (0.01 / self.dim)
        self.register_buffer("bypass", bypass)

    def _validate_index_1d(
        self,
        tensor: torch.Tensor,
        name: str,
        low: int,
        high_exclusive: int,
        expected_len: Optional[int] = None,
    ) -> None:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
        if tensor.dtype != torch.long:
            raise TypeError(f"{name} must have dtype torch.long, got {tensor.dtype}")
        if tensor.ndim != 1:
            raise ValueError(f"{name} must be 1D, got shape {tuple(tensor.shape)}")
        if expected_len is not None and tensor.shape[0] != expected_len:
            raise ValueError(f"{name} must have length {expected_len}, got {tensor.shape[0]}")
        if tensor.device != self.router.device:
            raise ValueError(
                f"{name} device {tensor.device} does not match module device {self.router.device}"
            )
        if tensor.numel() > 0:
            min_v = int(tensor.min().item())
            max_v = int(tensor.max().item())
            if min_v < low or max_v >= high_exclusive:
                raise ValueError(
                    f"{name} values must be in [{low}, {high_exclusive - 1}], "
                    f"got range [{min_v}, {max_v}]"
                )

    def forward(
        self,
        c: torch.Tensor,
        u: torch.Tensor,
        forced: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._validate_index_1d(c, "c", 0, self.contexts)
        batch_size = int(c.shape[0])
        self._validate_index_1d(u, "u", 0, self.dim, expected_len=batch_size)

        if self.mode == "fixed" and forced is None:
            raise ValueError("forced must be provided when mode='fixed'")
        if forced is not None:
            self._validate_index_1d(forced, "forced", -1, self.experts, expected_len=batch_size)

        num_cols = self.experts + 1
        dtype = self.router.dtype
        device = self.router.device

        # Compute bypass [B, 1, D] and all expert probabilities [B, E, D] -> [B, E+1, D].
        bypass_probs = self.bypass.index_select(0, u).unsqueeze(1)
        expert_logits = self.ops[:, u, :].transpose(0, 1)
        expert_probs = torch.softmax(expert_logits, dim=-1)
        all_probs = torch.cat([bypass_probs, expert_probs], dim=1)

        if forced is not None:
            weights = F.one_hot(forced + 1, num_classes=num_cols).to(dtype=dtype)
        elif self.mode == "dense":
            weights = torch.zeros((batch_size, num_cols), dtype=dtype, device=device)
            weights[:, 1:] = 1.0 / self.experts
        elif self.mode == "soft":
            logits = self.router.index_select(0, c)
            weights = torch.softmax(logits, dim=-1)
        elif self.mode == "top2":
            logits = self.router.index_select(0, c)
            top2_vals, top2_idx = torch.topk(logits, k=2, dim=-1)
            top2_probs = torch.softmax(top2_vals, dim=-1)
            weights = torch.zeros_like(logits).scatter(1, top2_idx, top2_probs)
        else:  # self.mode == "top1"
            logits = self.router.index_select(0, c)
            soft_weights = torch.softmax(logits, dim=-1)
            top1_idx = logits.argmax(dim=-1)
            hard_weights = F.one_hot(top1_idx, num_classes=num_cols).to(dtype=dtype)
            # Exact one-hot forward (soft - soft.detach() == 0) with full-softmax STE backward.
            weights = hard_weights + (soft_weights - soft_weights.detach())

        prob = (weights.unsqueeze(-1) * all_probs).sum(dim=1)
        return prob, weights
