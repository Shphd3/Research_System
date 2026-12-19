from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

_VALID_MODES = ("soft", "top2")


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


def _validate_xy_array(arr_in: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(arr_in)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"{name} must be a numeric array, got dtype {arr.dtype}")
    if np.issubdtype(arr.dtype, np.complexfloating):
        raise TypeError(f"{name} must be real-valued, got dtype {arr.dtype}")
    if arr.ndim != 3:
        raise ValueError(f"{name} must be 3D [C, K, D], got shape {arr.shape}")
    if arr.shape[2] < 1:
        raise ValueError(f"{name} feature dim D must be >= 1, got shape {arr.shape}")
    out = arr.astype(np.float64, copy=False)
    if out.size > 0 and not np.isfinite(out).all():
        raise ValueError(f"{name} must contain only finite values")
    return out


def _gaussian_score_batch(
    s_xx: np.ndarray,
    s_xr: np.ndarray,
    noise: float,
    prior: float,
) -> np.ndarray:
    """Evaluate L = -D/2 * logdet(A) + prior/(2*noise^2) * sum(B * solve(A, B)) in batch.

    Args:
        s_xx: Accumulated X.T @ X matrices of shape [M, D, D].
        s_xr: Accumulated X.T @ (Y - X) matrices of shape [M, D, D].
        noise: Observation variance (> 0).
        prior: Prior variance (> 0).
    """
    dim = s_xx.shape[1]
    eye = np.eye(dim, dtype=np.float64)[None, :, :]
    a = eye + (prior / noise) * s_xx
    sign, logdet = np.linalg.slogdet(a)
    if (sign <= 0.0).any():
        raise ValueError("linear-Gaussian precision matrix A must be positive definite")
    sol = np.linalg.solve(a, s_xr)
    quad = np.sum(s_xr * sol, axis=(1, 2))
    return (-0.5 * dim) * logdet + (prior / (2.0 * noise * noise)) * quad


def residual_groups(
    x: np.ndarray,
    y: np.ndarray,
    noise: float = 0.2,
    prior: float = 0.35,
    gain: float = 0.5,
) -> np.ndarray:
    """Agglomeratively group contexts by linear-Gaussian residual marginal likelihood gain.

    Contexts where every record satisfies ``y == x`` receive ``-1`` (public bypass).
    Remaining contexts start as singleton clusters and greedily merge the pair
    ``(i < j)`` with maximum ``L(A+B) - L(A) - L(B)`` while strictly ``> gain``,
    breaking ties by earliest cluster index. Sufficient statistics ``X.T @ X`` and
    ``X.T @ (Y - X)`` are accumulated additively and scored in batch with
    ``slogdet`` and ``solve``. Final IDs ``0..E-1`` are ordered by each group's
    minimum original context index.
    """
    x_f = _validate_xy_array(x, "x")
    y_f = _validate_xy_array(y, "y")
    if x_f.shape != y_f.shape:
        raise ValueError(f"x and y must have the same shape, got {x_f.shape} and {y_f.shape}")

    noise_f = _validate_finite_float("noise", noise)
    if noise_f <= 0.0:
        raise ValueError(f"noise must be > 0, got {noise_f}")
    prior_f = _validate_finite_float("prior", prior)
    if prior_f <= 0.0:
        raise ValueError(f"prior must be > 0, got {prior_f}")
    gain_f = _validate_finite_float("gain", gain)

    c_count = x_f.shape[0]
    result = np.full((c_count,), -1, dtype=np.int64)
    if c_count == 0 or x_f.shape[1] == 0:
        return result

    active_contexts = np.flatnonzero(np.any(y_f != x_f, axis=(1, 2)))
    k = int(active_contexts.size)
    if k == 0:
        return result
    if k == 1:
        result[active_contexts[0]] = 0
        return result

    x_act = x_f[active_contexts]  # [k, K, D]
    r_act = y_f[active_contexts] - x_act  # [k, K, D]
    s_xx = np.matmul(x_act.swapaxes(1, 2), x_act)  # [k, D, D]
    s_xr = np.matmul(x_act.swapaxes(1, 2), r_act)  # [k, D, D]
    scores = _gaussian_score_batch(s_xx, s_xr, noise_f, prior_f)  # [k]

    # Merging (i < j) into slot i preserves active_contexts[i] as the min original context.
    members: list[list[int]] = [[int(ctx)] for ctx in active_contexts]
    active = np.ones((k,), dtype=bool)

    gains = np.full((k, k), -np.inf, dtype=np.float64)
    for a in range(k - 1):
        merged_xx = s_xx[a + 1 :] + s_xx[a]
        merged_xr = s_xr[a + 1 :] + s_xr[a]
        merged_scores = _gaussian_score_batch(merged_xx, merged_xr, noise_f, prior_f)
        gains[a, a + 1 :] = merged_scores - scores[a] - scores[a + 1 :]

    while True:
        flat_idx = int(np.argmax(gains))
        i, j = divmod(flat_idx, k)
        best_gain = float(gains[i, j])
        if not (best_gain > gain_f):
            break

        s_xx[i] += s_xx[j]
        s_xr[i] += s_xr[j]
        scores[i] = float(
            _gaussian_score_batch(s_xx[i : i + 1], s_xr[i : i + 1], noise_f, prior_f)[0]
        )
        members[i].extend(members[j])
        members[j].clear()
        active[j] = False

        gains[j, :] = -np.inf
        gains[:, j] = -np.inf
        gains[i, :] = -np.inf
        gains[:, i] = -np.inf

        other_idx = np.flatnonzero(active)
        other_idx = other_idx[other_idx != i]
        if other_idx.size > 0:
            merged_xx = s_xx[other_idx] + s_xx[i]
            merged_xr = s_xr[other_idx] + s_xr[i]
            merged_scores = _gaussian_score_batch(merged_xx, merged_xr, noise_f, prior_f)
            new_gains = merged_scores - scores[i] - scores[other_idx]
            mask_lt = other_idx < i
            mask_gt = ~mask_lt
            if mask_lt.any():
                gains[other_idx[mask_lt], i] = new_gains[mask_lt]
            if mask_gt.any():
                gains[i, other_idx[mask_gt]] = new_gains[mask_gt]

    next_id = 0
    for slot in np.flatnonzero(active):
        for ctx in members[int(slot)]:
            result[ctx] = next_id
        next_id += 1
    return result


class ResidualMoE(nn.Module):
    """Trainable residual attribute-correction MoE for active contexts.

    Each expert predicts bit logits ``2 * x + x @ delta[e]`` and contexts route
    over experts via ``soft`` (full log-softmax) or ``top2`` (renormalized over
    the top ``min(2, experts)`` logits, with remaining log-weights ``-inf``).
    """

    def __init__(self, contexts: int, dim: int, experts: int, mode: str) -> None:
        super().__init__()
        self.contexts = _validate_positive_int("contexts", contexts, minimum=1)
        self.dim = _validate_positive_int("dim", dim, minimum=1)
        self.experts = _validate_positive_int("experts", experts, minimum=1)
        if not isinstance(mode, str) or mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
        self.mode = mode

        self.router = nn.Parameter(torch.randn(self.contexts, self.experts) * 0.01)
        self.delta = nn.Parameter(torch.randn(self.experts, self.dim, self.dim) * 0.01)

    def _validate_c(self, c: torch.Tensor) -> None:
        if not isinstance(c, torch.Tensor):
            raise TypeError(f"c must be a torch.Tensor, got {type(c).__name__}")
        if c.dtype != torch.long:
            raise TypeError(f"c must have dtype torch.long, got {c.dtype}")
        if c.ndim != 1:
            raise ValueError(f"c must be 1D [B], got shape {tuple(c.shape)}")
        if c.device != self.router.device:
            raise ValueError(
                f"c device {c.device} does not match module device {self.router.device}"
            )
        if c.numel() > 0:
            min_v = int(c.min().item())
            max_v = int(c.max().item())
            if min_v < 0 or max_v >= self.contexts:
                raise ValueError(
                    f"c values must be in [0, {self.contexts - 1}], got [{min_v}, {max_v}]"
                )

    def _validate_matrix(self, tensor: torch.Tensor, name: str, batch_size: int) -> None:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
        if not tensor.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor, got {tensor.dtype}")
        if tensor.ndim != 2 or tensor.shape != (batch_size, self.dim):
            raise ValueError(
                f"{name} must have shape ({batch_size}, {self.dim}), got {tuple(tensor.shape)}"
            )
        if tensor.device != self.delta.device:
            raise ValueError(
                f"{name} device {tensor.device} does not match module device {self.delta.device}"
            )
        if tensor.dtype != self.delta.dtype:
            raise ValueError(
                f"{name} dtype {tensor.dtype} does not match module dtype {self.delta.dtype}"
            )
        if tensor.numel() > 0 and not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"{name} must contain only finite values")

    def forward(
        self,
        c: torch.Tensor,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._validate_c(c)
        batch_size = int(c.shape[0])
        self._validate_matrix(x, "x", batch_size)

        # logits[b, e, :] = 2 * x[b, :] + x[b, :] @ delta[e]
        residual = torch.matmul(x.unsqueeze(0), self.delta).transpose(0, 1)  # [B, E, D]
        logits = 2.0 * x.unsqueeze(1) + residual

        r = self.router.index_select(0, c)  # [B, E]
        if self.mode == "soft" or self.experts <= 2:
            logw = F.log_softmax(r, dim=-1)
        else:
            top_vals, top_idx = torch.topk(r, k=min(2, self.experts), dim=-1)
            top_logw = F.log_softmax(top_vals, dim=-1)
            logw = torch.full_like(r, float("-inf")).scatter(1, top_idx, top_logw)

        return logits, logw

    def log_prob(
        self,
        c: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        logits, logw = self.forward(c, x)
        self._validate_matrix(y, "y", int(c.shape[0]))
        bit_logp = F.logsigmoid(logits * y[:, None, :]).sum(dim=-1)  # [B, E]
        return torch.logsumexp(logw + bit_logp, dim=1)
