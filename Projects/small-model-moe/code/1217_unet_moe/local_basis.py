"""Parameter-free orthogonal bigram/local feature basis for unseen word-combination adaptation."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["LocalBasis"]

_KINDS = frozenset({"product", "add", "self", "word", "ordered"})


class LocalBasis(nn.Module):
    """Fixed orthogonal random-projection local bigram feature extractor with causal exponential window."""

    def __init__(
        self,
        dim: int,
        window: int = 8,
        kind: str = "product",
        decay: float = 0.8,
        seed: int = 271,
    ):
        super().__init__()
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"dim must be a positive int, got {dim!r}")
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError(f"window must be a positive int, got {window!r}")
        if kind not in _KINDS:
            raise ValueError(f"kind must be one of {sorted(_KINDS)}, got {kind!r}")
        if isinstance(decay, bool) or not isinstance(decay, (int, float)):
            raise TypeError(f"decay must be a real number, got {type(decay).__name__}")
        decay_f = float(decay)
        if not math.isfinite(decay_f) or decay_f < 0.0 or decay_f > 1.0:
            raise ValueError(f"decay must be in [0, 1], got {decay!r}")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"seed must be a non-negative int, got {seed!r}")

        self.dim = dim
        self.window = window
        self.kind = kind
        self.decay = decay_f
        self.seed = seed

        gen = torch.Generator(device="cpu").manual_seed(seed)
        q_left, _ = torch.linalg.qr(
            torch.randn((dim, dim), generator=gen, dtype=torch.float32)
        )
        q_right, _ = torch.linalg.qr(
            torch.randn((dim, dim), generator=gen, dtype=torch.float32)
        )
        self.register_buffer("left", q_left)
        self.register_buffer("right", q_right)

        if decay_f == 0.0:
            decay_vec = torch.zeros(window, dtype=torch.float64)
            decay_vec[0] = 1.0
        else:
            decay_vec = decay_f ** torch.arange(window, dtype=torch.float64)
        conv_w = decay_vec.flip(-1).view(1, 1, window).repeat(dim, 1, 1).contiguous()
        self.register_buffer("_conv_weight", conv_w, persistent=False)

    def forward(self, tok: torch.Tensor) -> torch.Tensor:
        orig_dtype = tok.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32

        with torch.autocast(device_type=tok.device.type, enabled=False):
            t_f = tok.to(dtype=work_dtype)
            r_tok = t_f * torch.rsqrt(t_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

            if self.kind == "word":
                z = r_tok
            else:
                a = r_tok @ self.left.to(dtype=work_dtype)
                b = r_tok @ self.right.to(dtype=work_dtype)
                if self.kind == "self":
                    z = a * b
                else:
                    p = F.pad(b[:, :-1, :], (0, 0, 1, 0))
                    if self.kind == "product":
                        z = a * p
                    elif self.kind == "add":
                        z = a + p
                    else:  # self.kind == "ordered"
                        z = F.relu(a + p)

            if self.window == 1 or self.decay == 0.0:
                acc = z
            else:
                zp = F.pad(z.transpose(1, 2), (self.window - 1, 0))
                w = self._conv_weight.to(dtype=work_dtype)
                acc = F.conv1d(zp, w, groups=self.dim).transpose(1, 2)

            u = acc * torch.rsqrt(acc.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

        return u.to(dtype=orig_dtype)
