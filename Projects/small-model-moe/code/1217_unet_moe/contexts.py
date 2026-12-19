"""Local-cue selector mapping fused context toward learned historical functional states."""
from __future__ import annotations

import math
from typing import Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["ContextChoice"]

_MODES = frozenset({"soft", "hard", "top2"})
_STRENGTHS = frozenset({"adaptive", "full", "energy"})


class ContextChoice(nn.Module):
    """Per-token causal context selector over an externally populated bank of functional states."""

    def __init__(
        self,
        dim: int,
        count: int,
        gain: float = 1.0,
        mode: str = "soft",
        strength: str = "adaptive",
    ):
        super().__init__()
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"dim must be a positive int, got {dim!r}")
        if isinstance(count, bool) or not isinstance(count, int) or count < 2:
            raise ValueError(f"count must be an int >= 2, got {count!r}")
        if isinstance(gain, bool) or not isinstance(gain, (int, float)):
            raise TypeError(f"gain must be a real number, got {type(gain).__name__}")
        gain_f = float(gain)
        if not math.isfinite(gain_f) or gain_f < 0.0:
            raise ValueError(f"gain must be finite and >= 0, got {gain!r}")
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {sorted(_MODES)}, got {mode!r}")
        if strength not in _STRENGTHS:
            raise ValueError(
                f"strength must be one of {sorted(_STRENGTHS)}, got {strength!r}"
            )

        self.dim = dim
        self.count = count
        self.gain = gain_f
        self.mode = mode
        self.strength = strength

        self.score = nn.Linear(dim, count, bias=False)
        nn.init.zeros_(self.score.weight)
        self.register_buffer("states", torch.zeros(count, dim))

    def forward(
        self,
        m: torch.Tensor,
        u: torch.Tensor,
        trace: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        s_raw = self.score(u)

        work_dtype = torch.float64 if m.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=m.device.type, enabled=False):
            s = s_raw.to(dtype=work_dtype) * self.gain
            q = F.softmax(s, dim=-1)

            if self.mode == "soft":
                w = q
            elif self.mode == "hard":
                idx = q.argmax(dim=-1)
                hard = F.one_hot(idx, num_classes=self.count).to(dtype=work_dtype)
                w = q + (hard - q).detach()
            else:  # self.mode == "top2"
                top_vals, top_idx = torch.topk(
                    s, k=2, dim=-1, largest=True, sorted=False
                )
                top_w = F.softmax(top_vals, dim=-1)
                w = torch.zeros_like(s).scatter(dim=-1, index=top_idx, src=top_w)

            with torch.no_grad():
                if self.strength == "adaptive":
                    a = (
                        (q.amax(dim=-1) * float(self.count) - 1.0)
                        / float(self.count - 1)
                    ).clamp(0.0, 1.0)
                elif self.strength == "full":
                    a = torch.ones(m.shape[:2], dtype=work_dtype, device=m.device)
                else:  # self.strength == "energy"
                    a = (s.square().mean(dim=-1).sqrt() * 2.0).clamp(0.0, 1.0)

        picked = torch.matmul(w.to(dtype=self.states.dtype), self.states)

        with torch.autocast(device_type=m.device.type, enabled=False):
            m_f = m.to(dtype=work_dtype)
            out = (
                m_f + a.unsqueeze(-1) * (picked.to(dtype=work_dtype) - m_f)
            ).to(dtype=m.dtype)

        if trace:
            return out, s, q, a
        return out

    @torch.no_grad()
    def project_(self, U: torch.Tensor) -> None:
        W = self.score.weight
        if U.ndim != 2 or U.shape[0] != self.dim:
            raise ValueError(f"U must have shape ({self.dim}, k), got {tuple(U.shape)}")
        if U.device != W.device or U.dtype != W.dtype:
            raise ValueError(
                f"U ({U.device}, {U.dtype}) must match score.weight ({W.device}, {W.dtype})"
            )
        if U.shape[1] == 0:
            return
        with torch.autocast(device_type=W.device.type, enabled=False):
            W.sub_((W @ U) @ U.T)
