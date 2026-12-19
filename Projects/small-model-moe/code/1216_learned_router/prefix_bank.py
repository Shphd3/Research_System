from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

try:
    from . import learn
except ImportError:
    try:
        import learn
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        import learn

_VALID_PREFIX_KINDS = ("linear", "mlp")


class PrefixRouter(nn.Module):
    """Single-prefix router mapping h [N, context] -> route scores/log-probs [N, E+1]."""

    def __init__(
        self,
        context: int,
        experts: int,
        kind: str = "linear",
        split: bool = True,
        width: int = 64,
    ) -> None:
        super().__init__()
        self.context = learn._validate_positive_int("context", context, minimum=1)
        self.experts = learn._validate_positive_int("experts", experts, minimum=1)
        self.width = learn._validate_positive_int("width", width, minimum=1)
        if not isinstance(kind, str) or kind not in _VALID_PREFIX_KINDS:
            raise ValueError(f"kind must be one of {_VALID_PREFIX_KINDS}, got {kind!r}")
        if not isinstance(split, bool):
            raise TypeError(f"split must be a bool, got {type(split).__name__}")
        self.kind = kind
        self.split = split

        if kind == "linear":
            self.head = nn.Linear(self.context, self.experts + 1)
        else:  # kind == "mlp"
            self.proj = nn.Linear(self.context, self.width)
            self.head = nn.Linear(self.width, self.experts + 1)

        with torch.no_grad():
            nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
            nn.init.normal_(self.head.bias, mean=0.0, std=0.01)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Map current prefix vectors h [N, context] -> [N, E+1] with no cross-row state."""
        learn._validate_float_tensor(h, "h", 2, self.head.weight)
        if h.shape[1] != self.context:
            raise ValueError(f"h last dim must be {self.context}, got {h.shape[1]}")

        if self.kind == "linear":
            z = self.head(h)
        else:
            z = self.head(F.silu(self.proj(h)))

        if not self.split:
            return z

        # Two-level routing in log space:
        #   route 0 (bypass): log p0 = logsigmoid(z0)
        #   route e>=1:       log pe = logsigmoid(-z0) + log_softmax(z_experts)[e-1]
        z0 = z[:, :1]
        z_sub = z[:, 1:]
        log_p0 = F.logsigmoid(z0)
        log_p_sub = F.logsigmoid(-z0) + F.log_softmax(z_sub, dim=-1)
        return torch.cat([log_p0, log_p_sub], dim=-1)


class PrefixBank(learn.RoutedBank):
    """Single-prefix routed residual bank inheriting logits(q) from learn.RoutedBank."""

    def __init__(
        self,
        dim: int,
        experts: int,
        context: int,
        kind: str = "linear",
        split: bool = True,
        width: int = 64,
    ) -> None:
        # Bypass RoutedBank.__init__ so no unused HistoryRouter parameters are created.
        nn.Module.__init__(self)
        self.dim = learn._validate_positive_int("dim", dim, minimum=1)
        self.experts = learn._validate_positive_int("experts", experts, minimum=1)
        self.context = learn._validate_positive_int("context", context, minimum=1)
        self.width = learn._validate_positive_int("width", width, minimum=1)
        if not isinstance(kind, str) or kind not in _VALID_PREFIX_KINDS:
            raise ValueError(f"kind must be one of {_VALID_PREFIX_KINDS}, got {kind!r}")
        if not isinstance(split, bool):
            raise TypeError(f"split must be a bool, got {type(split).__name__}")
        self.kind = kind
        self.split = split

        # Initialize delta before router identically across split=True/False.
        self.delta = nn.Parameter(torch.randn(self.experts, self.dim, self.dim) * 0.01)
        self.router = PrefixRouter(
            context=self.context,
            experts=self.experts,
            kind=self.kind,
            split=self.split,
            width=self.width,
        )

    def forward(
        self,
        h: torch.Tensor,
        q: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits(q), router(h)) for prefix h [N, context] and queries q [N, K, D]."""
        gate = self.router(h)
        logits = self.logits(q)
        if h.shape[0] != q.shape[0]:
            raise ValueError(
                f"h and q must have the same batch size N, got {h.shape[0]} and {q.shape[0]}"
            )
        return logits, gate
