from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

_VALID_KINDS = ("outer", "mean", "mlp", "factor")
_BYPASS_SCALE = math.log(999.0)


def _validate_positive_int(name: str, value: int, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _validate_float_tensor(
    tensor: torch.Tensor,
    name: str,
    ndim: int,
    ref: torch.Tensor,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor, got {tensor.dtype}")
    if tensor.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {tuple(tensor.shape)}")
    if tensor.device != ref.device:
        raise ValueError(f"{name} device {tensor.device} does not match {ref.device}")
    if tensor.dtype != ref.dtype:
        raise ValueError(f"{name} dtype {tensor.dtype} does not match {ref.dtype}")
    if tensor.numel() > 0 and not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{name} must contain only finite values")


class HistoryRouter(nn.Module):
    """Permutation-invariant history encoder producing unnormalized route scores [C, E+1]."""

    def __init__(
        self,
        dim: int,
        experts: int,
        kind: str = "outer",
        width: int = 64,
    ) -> None:
        super().__init__()
        self.dim = _validate_positive_int("dim", dim, minimum=1)
        self.experts = _validate_positive_int("experts", experts, minimum=1)
        self.width = _validate_positive_int("width", width, minimum=1)
        if not isinstance(kind, str) or kind not in _VALID_KINDS:
            raise ValueError(f"kind must be one of {_VALID_KINDS}, got {kind!r}")
        self.kind = kind

        if kind == "outer":
            self.feature_size = self.dim * self.dim
        elif kind == "mean":
            self.feature_size = 2 * self.dim
        elif kind == "mlp":
            self.proj = nn.Linear(2 * self.dim, self.width)
            self.feature_size = self.width
        else:  # kind == "factor"
            self.proj_x = nn.Linear(self.dim, self.width, bias=False)
            self.proj_r = nn.Linear(self.dim, self.width, bias=False)
            self.feature_size = self.width

        self.head = nn.Linear(self.feature_size, self.experts + 1)
        with torch.no_grad():
            nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
            nn.init.normal_(self.head.bias, mean=0.0, std=0.01)

    def _validate_history(self, x: torch.Tensor, y: torch.Tensor) -> None:
        _validate_float_tensor(x, "x", 3, self.head.weight)
        _validate_float_tensor(y, "y", 3, self.head.weight)
        if x.shape != y.shape:
            raise ValueError(f"x and y must have identical shape, got {tuple(x.shape)} and {tuple(y.shape)}")
        if x.shape[2] != self.dim:
            raise ValueError(f"x, y last dim must be {self.dim}, got {x.shape[2]}")

    def _item_features(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Encode each history pair (x, y) independently into [C, K, feature_size]."""
        c_count, k_count, _ = x.shape
        if self.kind == "outer":
            diff = y - x
            return (x.unsqueeze(-1) * diff.unsqueeze(-2)).reshape(c_count, k_count, self.feature_size)
        if self.kind == "mean":
            return torch.cat([x, y], dim=-1)
        if self.kind == "mlp":
            return F.silu(self.proj(torch.cat([x, y], dim=-1)))
        # self.kind == "factor"
        return self.proj_x(x) * self.proj_r(y - x)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Pool all K history items by mean and return route logits [C, E+1]."""
        self._validate_history(x, y)
        c_count, k_count, _ = x.shape
        if k_count == 0:
            pooled = torch.zeros((c_count, self.feature_size), dtype=x.dtype, device=x.device)
        else:
            pooled = self._item_features(x, y).mean(dim=1)
        return self.head(pooled)

    def leave_one_out(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return [C, K, E+1] where position i pools only history items j != i."""
        self._validate_history(x, y)
        c_count, k_count, _ = x.shape
        if k_count <= 1:
            pooled = torch.zeros(
                (c_count, k_count, self.feature_size),
                dtype=x.dtype,
                device=x.device,
            )
            return self.head(pooled)

        feat = self._item_features(x, y)  # [C, K, F]
        # Exact zero-diagonal averaging matrix ensures item i has zero forward/backward contribution.
        off_diag = ~torch.eye(k_count, dtype=torch.bool, device=x.device)
        weights = off_diag.to(dtype=x.dtype) / float(k_count - 1)  # [K, K]
        pooled = torch.matmul(weights, feat)  # [C, K, F]
        return self.head(pooled)


class RoutedBank(nn.Module):
    """End-to-end bank combining fixed public bypass, residual experts, and HistoryRouter."""

    def __init__(
        self,
        dim: int,
        experts: int,
        kind: str = "outer",
        width: int = 64,
    ) -> None:
        super().__init__()
        self.dim = _validate_positive_int("dim", dim, minimum=1)
        self.experts = _validate_positive_int("experts", experts, minimum=1)
        self.width = _validate_positive_int("width", width, minimum=1)
        if not isinstance(kind, str) or kind not in _VALID_KINDS:
            raise ValueError(f"kind must be one of {_VALID_KINDS}, got {kind!r}")
        self.kind = kind

        # Initialize delta before HistoryRouter as specified.
        self.delta = nn.Parameter(torch.randn(self.experts, self.dim, self.dim) * 0.01)
        self.router = HistoryRouter(
            dim=self.dim,
            experts=self.experts,
            kind=self.kind,
            width=self.width,
        )

    def logits(self, q: torch.Tensor) -> torch.Tensor:
        """Compute bit logits [C, K, E+1, D] for queries q [C, K, D]."""
        _validate_float_tensor(q, "q", 3, self.delta)
        c_count, k_count, d_dim = q.shape
        if d_dim != self.dim:
            raise ValueError(f"q last dim must be {self.dim}, got {d_dim}")

        bypass = (_BYPASS_SCALE * q).unsqueeze(2)  # [C, K, 1, D]
        q_flat = q.reshape(-1, self.dim)  # [C*K, D]
        res_flat = torch.matmul(q_flat.unsqueeze(0), self.delta).transpose(0, 1)  # [C*K, E, D]
        residual = res_flat.reshape(c_count, k_count, self.experts, self.dim)
        expert_logits = 2.0 * q.unsqueeze(2) + residual  # [C, K, E, D]
        return torch.cat([bypass, expert_logits], dim=2)

    def forward(
        self,
        hx: torch.Tensor,
        hy: torch.Tensor,
        q: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits(q), router(hx, hy)); query labels are never accepted."""
        gate = self.router(hx, hy)
        if hx.shape[0] != q.shape[0]:
            raise ValueError(
                f"hx and q must have the same context count C, got {hx.shape[0]} and {q.shape[0]}"
            )
        return self.logits(q), gate


def route_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    top: int = 0,
) -> torch.Tensor:
    """Per-item full-code mixture negative log-likelihood [C, K] in log space.

    Args:
        logits: Per-route bit logits [C, K, E+1, D].
        y: Binary targets (+/-1) [C, K, D].
        gate: Unnormalized route scores [C, K, E+1] or [C, E+1].
        top: 0 for full softmax over all E+1 routes; >0 to renormalize within top-k routes.
    """
    if not isinstance(logits, torch.Tensor) or not logits.is_floating_point():
        raise TypeError("logits must be a floating-point torch.Tensor")
    if logits.ndim != 4:
        raise ValueError(f"logits must be 4D [C, K, E+1, D], got shape {tuple(logits.shape)}")
    c_count, k_count, num_routes, dim = logits.shape
    if num_routes < 1 or dim < 1:
        raise ValueError(f"logits must have E+1 >= 1 and D >= 1, got shape {tuple(logits.shape)}")
    if logits.numel() > 0 and not bool(torch.isfinite(logits).all().item()):
        raise ValueError("logits must contain only finite values")

    _validate_float_tensor(y, "y", 3, logits)
    if y.shape != (c_count, k_count, dim):
        raise ValueError(f"y must have shape {(c_count, k_count, dim)}, got {tuple(y.shape)}")

    if not isinstance(gate, torch.Tensor) or not gate.is_floating_point():
        raise TypeError("gate must be a floating-point torch.Tensor")
    if gate.device != logits.device or gate.dtype != logits.dtype:
        raise ValueError("gate device and dtype must match logits")
    if gate.ndim == 2:
        if gate.shape != (c_count, num_routes):
            raise ValueError(
                f"2D gate must have shape {(c_count, num_routes)}, got {tuple(gate.shape)}"
            )
    elif gate.ndim == 3:
        if gate.shape != (c_count, k_count, num_routes):
            raise ValueError(
                f"3D gate must have shape {(c_count, k_count, num_routes)}, got {tuple(gate.shape)}"
            )
    else:
        raise ValueError(f"gate must be 2D or 3D, got shape {tuple(gate.shape)}")
    if gate.numel() > 0 and not bool(torch.isfinite(gate).all().item()):
        raise ValueError("gate must contain only finite values")

    top_k = _validate_positive_int("top", top, minimum=0)

    if top_k == 0 or top_k >= num_routes:
        logw = F.log_softmax(gate, dim=-1)
    else:
        top_vals, top_idx = torch.topk(gate, k=top_k, dim=-1)
        top_logw = F.log_softmax(top_vals, dim=-1)
        logw = torch.full_like(gate, float("-inf")).scatter(-1, top_idx, top_logw)

    logw_3d = logw.unsqueeze(1) if logw.ndim == 2 else logw  # [C, 1 or K, E+1]
    bit_logp = F.logsigmoid(logits * y.unsqueeze(2)).sum(dim=-1)  # [C, K, E+1]
    return -torch.logsumexp(logw_3d + bit_logp, dim=-1)
