"""Input-only causal combination features with calibrated seen-key masking at the U-Net entry."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["Phrase"]

_KINDS = frozenset({"pair", "sum", "self", "word"})
_HISTORIES = frozenset({"mask", "allow", "reverse"})


def _rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class Phrase(nn.Module):
    """Parameter-free orthogonal bigram/unigram feature extractor with history key filtering."""

    def __init__(
        self,
        dim: int,
        vocab: int,
        kind: str = "pair",
        history: str = "mask",
        seed: int = 317,
        bins: int = 16384,
    ):
        super().__init__()
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"dim must be a positive int, got {dim!r}")
        if isinstance(vocab, bool) or not isinstance(vocab, int) or vocab < 1:
            raise ValueError(f"vocab must be a positive int, got {vocab!r}")
        if kind not in _KINDS:
            raise ValueError(f"kind must be one of {sorted(_KINDS)}, got {kind!r}")
        if history not in _HISTORIES:
            raise ValueError(f"history must be one of {sorted(_HISTORIES)}, got {history!r}")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"seed must be a non-negative int, got {seed!r}")
        if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
            raise ValueError(f"bins must be a positive int, got {bins!r}")

        self.dim = dim
        self.vocab = vocab
        self.kind = kind
        self.history = history
        self.seed = seed
        self.bins = bins

        gen = torch.Generator(device="cpu").manual_seed(seed)
        q_a, _ = torch.linalg.qr(
            torch.randn((dim, dim), generator=gen, dtype=torch.float32)
        )
        q_b, _ = torch.linalg.qr(
            torch.randn((dim, dim), generator=gen, dtype=torch.float32)
        )
        self.register_buffer("left", q_a)
        self.register_buffer("right", q_b)
        self.register_buffer("seen", torch.zeros(bins, dtype=torch.bool))

    @torch.no_grad()
    def calibrate(self, ids: torch.Tensor) -> None:
        if ids.ndim != 2 or ids.shape[0] < 1 or ids.shape[1] < 1:
            raise ValueError(f"ids must be non-empty 2D [N, T], got {tuple(ids.shape)}")
        if ids.dtype != torch.int64:
            raise TypeError(f"ids must have dtype int64, got {ids.dtype}")

        if self.kind == "word":
            keys = (ids % self.bins).reshape(-1)
            self.seen[keys.to(device=self.seen.device)] = True
            return

        if ids.shape[1] < 2:
            return
        keys = ((ids[:, :-1] * self.vocab + ids[:, 1:]) % self.bins).reshape(-1)
        self.seen[keys.to(device=self.seen.device)] = True

    def forward(self, tok: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        if tok.ndim != 3 or tok.shape[2] != self.dim:
            raise ValueError(f"tok must have shape [B, T, {self.dim}], got {tuple(tok.shape)}")
        if ids.shape != tok.shape[:2]:
            raise ValueError(f"ids shape {tuple(ids.shape)} must match {tuple(tok.shape[:2])}")

        orig_dtype = tok.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32

        with torch.autocast(device_type=tok.device.type, enabled=False):
            r_tok = _rms(tok.to(dtype=work_dtype))
            if self.kind == "word":
                z = r_tok
            else:
                a = r_tok @ self.left.to(dtype=work_dtype)
                b = r_tok @ self.right.to(dtype=work_dtype)
                if self.kind == "pair":
                    z = F.pad(a[:, 1:, :] * b[:, :-1, :], (0, 0, 1, 0))
                elif self.kind == "sum":
                    z = F.pad(a[:, 1:, :] + b[:, :-1, :], (0, 0, 1, 0))
                else:  # self.kind == "self"
                    z = F.pad(a[:, 1:, :] * b[:, 1:, :], (0, 0, 1, 0))

            u = _rms(z) * (1.0 / math.sqrt(float(self.dim)))

            if self.history != "allow":
                ids64 = ids.to(dtype=torch.int64)
                if self.kind == "word":
                    hit = self.seen[ids64 % self.bins]
                else:
                    keys_tail = (ids64[:, :-1] * self.vocab + ids64[:, 1:]) % self.bins
                    hit = F.pad(self.seen[keys_tail], (1, 0), value=False)
                keep = (~hit) if self.history == "mask" else hit
                u = torch.where(keep.unsqueeze(-1), u, u.new_zeros(()))

        return u.to(dtype=orig_dtype)
