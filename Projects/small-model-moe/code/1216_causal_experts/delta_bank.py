"""Zero-initialized conditional delta operator bank with causal lag query features."""
from __future__ import annotations

import math
from typing import Union

import torch
from torch import nn
import torch.nn.functional as F

_LAG_WINDOW: int = 9
_VALID_KINDS: tuple[str, ...] = ("factor", "full")
_VALID_SOURCES: tuple[str, ...] = ("innovation", "event", "prediction", "constant")
_VALID_ACTIVATIONS: tuple[str, ...] = (
    "tanh",
    "linear",
    "relu",
    "sparse",
    "positive",
    "flat",
)


def _check_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


class DeltaBank(nn.Module):
    """Zero-initialized residual transformation bank driven by causal lag features.

    Parameters are created in a fixed order across all ``source`` and ``activation`` choices:
    ``query [V, R]``, ``lags [9]``, ``mix [R, M]``, followed by ``up [K, M]`` + ``down [M, K]``
    (``kind='factor'``) or ``bank [M, K, K]`` (``kind='full'``). Both ``down`` and ``bank``
    are zero-initialized so the module starts as an exact zero residual while preserving
    non-zero initial gradients on ``down`` / ``bank``.
    """

    def __init__(
        self,
        vocab: int,
        width: int,
        features: int = 248,
        rank: int = 8,
        kind: str = "factor",
        source: str = "innovation",
        activation: str = "tanh",
        topk: int = 32,
    ) -> None:
        super().__init__()
        self.vocab = _check_positive_int("vocab", vocab)
        self.width = _check_positive_int("width", width)
        self.features = _check_positive_int("features", features)
        self.rank = _check_positive_int("rank", rank)

        if kind not in _VALID_KINDS:
            raise ValueError(f"kind must be one of {_VALID_KINDS}, got {kind!r}")
        if source not in _VALID_SOURCES:
            raise ValueError(f"source must be one of {_VALID_SOURCES}, got {source!r}")
        if activation not in _VALID_ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {_VALID_ACTIVATIONS}, got {activation!r}"
            )
        if isinstance(topk, bool) or not isinstance(topk, int):
            raise ValueError(f"topk must be an int, got {topk!r}")
        if activation in ("sparse", "positive") and not (1 <= topk <= self.features):
            raise ValueError(
                f"topk must satisfy 1 <= topk <= features ({self.features}) "
                f"for activation={activation!r}, got {topk}"
            )

        self.kind = kind
        self.source = source
        self.activation = activation
        self.topk = topk

        # Fixed parameter allocation and initialization order.
        self.query = nn.Parameter(torch.empty(self.vocab, self.rank, dtype=torch.float32))
        self.lags = nn.Parameter(torch.full((_LAG_WINDOW,), 1.0 / 3.0, dtype=torch.float32))
        self.mix = nn.Parameter(torch.empty(self.rank, self.features, dtype=torch.float32))
        with torch.no_grad():
            nn.init.normal_(self.query, mean=0.0, std=0.02)
            nn.init.normal_(self.mix, mean=0.0, std=1.0 / math.sqrt(self.rank))

        if kind == "factor":
            self.up = nn.Parameter(torch.empty(self.width, self.features, dtype=torch.float32))
            self.down = nn.Parameter(torch.zeros(self.features, self.width, dtype=torch.float32))
            with torch.no_grad():
                nn.init.normal_(self.up, mean=0.0, std=1.0 / math.sqrt(self.width))
        else:  # "full"
            self.bank = nn.Parameter(
                torch.zeros(self.features, self.width, self.width, dtype=torch.float32)
            )

    def _compute_codes(
        self,
        x: torch.Tensor,
        lp_f: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len = x.shape
        if self.activation == "flat":
            return torch.ones(
                (bsz, seq_len, self.features), dtype=torch.float32, device=x.device
            )

        q_mat = self.query.float()  # [V, R]
        lags = self.lags.float()  # [9]

        if self.source == "constant":
            h_vec = 8.0 * lags.sum() * q_mat.mean(dim=0)  # [R]
            h = h_vec.view(1, 1, self.rank).expand(bsz, seq_len, self.rank)
        else:
            if self.source == "event":
                z = F.embedding(x, q_mat)  # [B, T, R]
            elif self.source == "prediction":
                p = lp_f.exp()  # [B, T, V]
                z = torch.matmul(p, q_mat)  # [B, T, R]
            else:  # "innovation"
                a = F.embedding(x, q_mat)  # [B, T, R]
                if seq_len > 1:
                    p_prev = lp_f[:, :-1, :].exp()
                    expected = torch.matmul(p_prev, q_mat)
                    z = torch.cat([a[:, :1, :], a[:, 1:, :] - expected], dim=1)
                else:
                    z = a

            z_pad = F.pad(z, (0, 0, _LAG_WINDOW - 1, 0))  # [B, T + 8, R]
            k_rev = lags.flip(0)  # [9]
            h = 8.0 * (z_pad.unfold(1, _LAG_WINDOW, 1) * k_rev).sum(dim=-1)  # [B, T, R]

        b = torch.matmul(h, self.mix.float())  # [B, T, M]

        act = self.activation
        if act == "tanh":
            return torch.tanh(b)
        if act == "linear":
            return b
        if act == "relu":
            return F.relu(b)
        if act == "sparse":
            t = torch.tanh(b)
            if self.topk < self.features:
                idx = torch.topk(t.abs(), k=self.topk, dim=-1).indices
                kept = torch.zeros_like(t).scatter(-1, idx, t.gather(-1, idx))
            else:
                kept = t
            return kept * math.sqrt(self.features / self.topk)
        # "positive"
        pos = F.relu(b)
        if self.topk < self.features:
            vals, idx = torch.topk(pos, k=self.topk, dim=-1)
            kept = torch.zeros_like(pos).scatter(-1, idx, vals)
        else:
            kept = pos
        return kept * math.sqrt(self.features / self.topk)

    def forward(
        self,
        x: torch.Tensor,
        lp: torch.Tensor,
        u: torch.Tensor,
        return_codes: bool = False,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Compute FP32 residual ``delta [B, T, K]`` (and optionally ``code [B, T, M]``)."""
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be a Tensor, got {type(x).__name__}")
        if not isinstance(lp, torch.Tensor):
            raise TypeError(f"lp must be a Tensor, got {type(lp).__name__}")
        if not isinstance(u, torch.Tensor):
            raise TypeError(f"u must be a Tensor, got {type(u).__name__}")
        if not isinstance(return_codes, bool):
            raise TypeError(f"return_codes must be a bool, got {type(return_codes).__name__}")

        if x.dtype != torch.long or x.ndim != 2:
            raise ValueError(
                f"x must be a 2D torch.long tensor [B, T], got shape={tuple(x.shape)}, dtype={x.dtype}"
            )
        if not lp.is_floating_point() or lp.ndim != 3:
            raise ValueError(
                f"lp must be a 3D floating-point tensor [B, T, V], got shape={tuple(lp.shape)}, dtype={lp.dtype}"
            )
        if not u.is_floating_point() or u.ndim != 3:
            raise ValueError(
                f"u must be a 3D floating-point tensor [B, T, K], got shape={tuple(u.shape)}, dtype={u.dtype}"
            )

        bsz, seq_len = x.shape
        if lp.shape != (bsz, seq_len, self.vocab):
            raise ValueError(
                f"lp must have shape {(bsz, seq_len, self.vocab)}, got {tuple(lp.shape)}"
            )
        if u.shape != (bsz, seq_len, self.width):
            raise ValueError(
                f"u must have shape {(bsz, seq_len, self.width)}, got {tuple(u.shape)}"
            )
        if lp.device != x.device or u.device != x.device:
            raise ValueError("x, lp, and u must be on the same device")

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            if seq_len == 0:
                delta = torch.zeros((bsz, 0, self.width), dtype=torch.float32, device=x.device)
                if return_codes:
                    code = torch.zeros(
                        (bsz, 0, self.features), dtype=torch.float32, device=x.device
                    )
                    return delta, code
                return delta

            lp_f = lp.detach().float()
            u_f = u.float()
            code = self._compute_codes(x, lp_f)  # [B, T, M] FP32

            if self.kind == "factor":
                up = self.up.float()  # [K, M]
                down = self.down.float()  # [M, K]
                delta = torch.matmul(torch.matmul(u_f, up) * code, down)  # [B, T, K]
            else:  # "full"
                # Single [B, T, K] @ [K, M*K] contraction without replicating bank per batch.
                bank_mat = (
                    self.bank.float()
                    .permute(1, 0, 2)
                    .reshape(self.width, self.features * self.width)
                )
                proj = torch.matmul(u_f, bank_mat).reshape(
                    bsz, seq_len, self.features, self.width
                )
                delta = (proj * code.unsqueeze(-1)).sum(dim=-2)  # [B, T, K]

            if return_codes:
                return delta, code
            return delta
