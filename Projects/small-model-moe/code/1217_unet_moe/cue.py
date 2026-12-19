"""Causal prefix cue-retrieval module for context-conditioned MoE routing."""
from __future__ import annotations

import math
from typing import Dict, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["Cue"]

_SOURCES = frozenset({"fine", "coarse", "state", "word"})
_MIX_MODES = frozenset({"only", "state", "coarse"})


def _rms_norm(t: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig_dtype = t.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=t.device.type, enabled=False):
        tf = t.to(dtype=work_dtype)
        out = tf * torch.rsqrt(tf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return out.to(dtype=orig_dtype)


class Cue(nn.Module):
    """Single-head causal prefix attention over U-Net streams with learnable relative-distance bias."""

    def __init__(
        self,
        dim: int,
        span: int,
        width: int = 16,
        ask: str = "coarse",
        key: str = "fine",
        value: str = "word",
        decay: float = 0.0,
        mix: str = "only",
    ):
        super().__init__()
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"dim must be a positive int, got {dim!r}")
        if isinstance(span, bool) or not isinstance(span, int) or span < 1:
            raise ValueError(f"span must be a positive int, got {span!r}")
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise ValueError(f"width must be a positive int, got {width!r}")
        if ask not in _SOURCES:
            raise ValueError(f"ask must be one of {sorted(_SOURCES)}, got {ask!r}")
        if key not in _SOURCES:
            raise ValueError(f"key must be one of {sorted(_SOURCES)}, got {key!r}")
        if value not in _SOURCES:
            raise ValueError(f"value must be one of {sorted(_SOURCES)}, got {value!r}")
        if isinstance(decay, bool) or not isinstance(decay, (int, float)):
            raise TypeError(f"decay must be a real number, got {type(decay).__name__}")
        decay_f = float(decay)
        if not math.isfinite(decay_f) or decay_f < 0.0:
            raise ValueError(f"decay must be finite and >= 0, got {decay!r}")
        if mix not in _MIX_MODES:
            raise ValueError(f"mix must be one of {sorted(_MIX_MODES)}, got {mix!r}")

        self.dim = dim
        self.span = span
        self.width = width
        self.ask = ask
        self.key = key
        self.value = value
        self.decay = decay_f
        self.mix = mix

        self.q_proj = nn.Linear(dim, width, bias=False)
        self.k_proj = nn.Linear(dim, width, bias=False)
        self.relative = nn.Parameter(
            -decay_f * torch.arange(span, dtype=torch.float32)
        )

        pos = torch.arange(span)
        rel_idx = (pos[:, None] - pos[None, :]).clamp(min=0)
        causal_mask = torch.triu(torch.ones(span, span, dtype=torch.bool), diagonal=1)
        self.register_buffer("_rel_idx", rel_idx, persistent=False)
        self.register_buffer("_causal_mask", causal_mask, persistent=False)

    def forward(
        self,
        f: torch.Tensor,
        c: torch.Tensor,
        x: torch.Tensor,
        w: torch.Tensor,
        trace: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        T = x.shape[1]
        if T < 1 or T > self.span:
            raise ValueError(f"Sequence length T ({T}) must satisfy 1 <= T <= {self.span}")

        raw = {"fine": f, "coarse": c, "state": x, "word": w}
        normed: Dict[str, torch.Tensor] = {}

        def _get_norm(name: str) -> torch.Tensor:
            if name not in normed:
                normed[name] = _rms_norm(raw[name])
            return normed[name]

        q = self.q_proj(_get_norm(self.ask))
        k = self.k_proj(_get_norm(self.key))
        v = _get_norm(self.value)

        scores_raw = torch.bmm(q, k.transpose(1, 2))

        soft_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=x.device.type, enabled=False):
            rel = self.relative.to(dtype=soft_dtype)[self._rel_idx[:T, :T]]
            scores = scores_raw.to(dtype=soft_dtype) * (1.0 / math.sqrt(self.width)) + rel.unsqueeze(0)
            scores = scores.masked_fill(
                self._causal_mask[:T, :T].unsqueeze(0), float("-inf")
            )
            attn = F.softmax(scores, dim=-1)

        z = torch.bmm(attn.to(dtype=v.dtype), v).to(dtype=x.dtype)
        z_norm = _rms_norm(z)

        if self.mix == "only":
            out = z_norm
        else:
            other = _get_norm(self.mix).to(dtype=x.dtype)
            out = (z_norm + other) * (1.0 / math.sqrt(2.0))

        if trace:
            return out, attn
        return out
