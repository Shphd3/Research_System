"""Decoupled readout strength and local-window expert query routing on top of Salient."""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

try:
    from .salient import Salient
except ImportError:
    try:
        from salient import Salient
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from salient import Salient

_VALID_WRITES = ("fixed", "flat", "temp", "sig")
_VALID_QUERIES = ("base", "split", "local", "diff", "lag")
_VALID_SUBS = ("dense", "gridpast1", "gridpast")
_LAG_WINDOW = 9


def _parse_queries_arm(arm: str) -> tuple[str, str, int, int, str]:
    if not isinstance(arm, str):
        raise TypeError(f"arm must be a str, got {type(arm).__name__}")
    parts = arm.split("_")
    if len(parts) != 6 or parts[0] != "queries":
        raise ValueError(
            f"arm must match 'queries_{{WRITE}}_{{QUERY}}_{{E}}_{{K}}_{{SUB}}', got {arm!r}"
        )
    write_mode, query_mode, e_str, k_str, sub = (
        parts[1],
        parts[2],
        parts[3],
        parts[4],
        parts[5],
    )
    if write_mode not in _VALID_WRITES:
        raise ValueError(f"WRITE must be one of {_VALID_WRITES}, got {write_mode!r}")
    if query_mode not in _VALID_QUERIES:
        raise ValueError(f"QUERY must be one of {_VALID_QUERIES}, got {query_mode!r}")
    if not e_str.isdigit() or e_str.startswith("0"):
        raise ValueError(f"E must be a positive integer, got {e_str!r}")
    if not k_str.isdigit() or k_str.startswith("0"):
        raise ValueError(f"K must be a positive integer, got {k_str!r}")
    if sub not in _VALID_SUBS:
        raise ValueError(f"SUB must be one of {_VALID_SUBS}, got {sub!r}")
    return write_mode, query_mode, int(e_str), int(k_str), sub


class Queries(Salient):
    """Salient variant separating readout strength ``c`` from expert choice ``q``.

    WRITE modes:
    - ``fixed`` / ``flat``: reuse parent ``Salient`` write weights directly.
    - ``temp``: ``w_i = exp(clamp(4 * a * s_i, -6, 6))`` (1 zero-init scalar ``a``, no gamma).
    - ``sig``: ``w_i = 2 * sigmoid(4 * (a * s_i + b))`` (2 zero-init scalars ``a, b``, no gamma).

    QUERY modes:
    - ``base``: parent ``Salient`` readout softmax ``r = softmax(salient_w(h))``.
    - ``split`` / ``local`` / ``diff`` / ``lag``: total strength
      ``c = sigmoid(-salient_w(h)[..., :1] + ln(E))`` and expert mixture ``[1 - c, c * q]``.
    """

    def __init__(self, arm: str, **kw) -> None:
        write_mode, query_mode, experts, dim_k, sub = _parse_queries_arm(arm)
        parent_write = write_mode if write_mode in ("fixed", "flat") else "flat"
        super().__init__(f"salient_{parent_write}_{experts}_{dim_k}_{sub}", **kw)
        self.arm = arm
        self.query_write = write_mode
        self.query_mode = query_mode

        if write_mode in ("temp", "sig"):
            self.query_write_a = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("query_write_a", None)

        if write_mode == "sig":
            self.query_write_b = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("query_write_b", None)

        if query_mode in ("local", "diff", "lag"):
            # Keep only the first row (skip logit) of salient_w without unused expert rows.
            orig_w = self.salient_w
            gate_w = nn.Linear(self.dim, 1, bias=True)
            with torch.no_grad():
                gate_w.weight.copy_(orig_w.weight[:1])
                gate_w.bias.copy_(orig_w.bias[:1])
            self.salient_w = gate_w

        if query_mode in ("local", "diff"):
            self.query_q = nn.Parameter(torch.empty(self.vocab, experts))
            with torch.no_grad():
                nn.init.normal_(self.query_q, mean=0.0, std=0.02)
            self.query_k = nn.Parameter(torch.full((_LAG_WINDOW,), 1.0 / 3.0))
        else:
            self.register_parameter("query_q", None)
            self.register_parameter("query_k", None)

        if query_mode == "lag":
            self.query_lag = nn.Parameter(torch.empty(self.vocab, _LAG_WINDOW * experts))
            with torch.no_grad():
                nn.init.normal_(self.query_lag, mean=0.0, std=0.02)
        else:
            self.register_parameter("query_lag", None)

    def _write_weights(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        common: tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
        disable_set: set[str],
        return_traces: bool,
    ) -> tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        if self.query_write in ("fixed", "flat") or "plainwrite" in disable_set:
            return super()._write_weights(x, h, common, disable_set, return_traces)

        _, gamma, excess, _ = super()._write_weights(
            x, h, common, disable_set, return_traces=True
        )
        assert excess is not None
        if self.query_write == "temp":
            assert self.query_write_a is not None
            weight = torch.exp(
                torch.clamp(4.0 * self.query_write_a.float() * excess, -6.0, 6.0)
            )
        else:  # "sig"
            assert self.query_write_a is not None and self.query_write_b is not None
            weight = 2.0 * torch.sigmoid(
                4.0 * (self.query_write_a.float() * excess + self.query_write_b.float())
            )
        return weight, gamma, excess, None

    def _read_route(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        common: tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
        disable_set: set[str],
    ) -> torch.Tensor:
        if self.query_mode == "base":
            return super()._read_route(h, x, common, disable_set)

        logits = self.salient_w(h).float()
        c = torch.sigmoid(-logits[..., :1] + math.log(self.salient_experts))

        if self.query_mode == "split":
            q = logits[..., 1:].softmax(dim=-1)
        elif self.query_mode in ("local", "diff"):
            assert self.query_q is not None and self.query_k is not None
            q_x = F.embedding(x, self.query_q).float()  # [B, T, E]
            if self.query_mode == "diff" and x.shape[1] > 1:
                p_prev = common[0][:, :-1, :].detach().exp()
                expected_q = torch.matmul(
                    p_prev.to(dtype=self.query_q.dtype), self.query_q
                ).float()
                u_tok = torch.cat([q_x[:, :1, :], q_x[:, 1:, :] - expected_q], dim=1)
            else:
                u_tok = q_x

            # Causal lag sum z_t = sum_{j=0..8} k_j * u_{t-j} in FP32 with zero left padding.
            u_pad = F.pad(u_tok, (0, 0, _LAG_WINDOW - 1, 0))  # [B, T + 8, E]
            k_rev = self.query_k.float().flip(0)
            z_q = (u_pad.unfold(1, _LAG_WINDOW, 1) * k_rev).sum(dim=-1)
            q = (8.0 * z_q).softmax(dim=-1)
        else:  # "lag"
            assert self.query_lag is not None
            bsz, seq_len = x.shape
            q_all = F.embedding(x, self.query_lag).float().view(
                bsz, seq_len, _LAG_WINDOW, self.salient_experts
            )
            q_pad = F.pad(q_all, (0, 0, 0, 0, _LAG_WINDOW - 1, 0))  # [B, T + 8, 9, E]
            z_q = q_pad[:, _LAG_WINDOW - 1 : _LAG_WINDOW - 1 + seq_len, 0, :]
            for lag in range(1, _LAG_WINDOW):
                start = _LAG_WINDOW - 1 - lag
                z_q = z_q + q_pad[:, start : start + seq_len, lag, :]
            z_q = z_q / 3.0
            q = (8.0 * z_q).softmax(dim=-1)

        return torch.cat([1.0 - c, c * q], dim=-1)
