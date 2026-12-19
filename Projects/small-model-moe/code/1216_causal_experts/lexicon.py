from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

try:
    from .expert import ARMS, Predictor
except ImportError:
    try:
        from expert import ARMS, Predictor
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from expert import ARMS, Predictor

_INV_SQRT2 = math.sqrt(0.5)


def _parse_positive_k(prefix: str, mode: str) -> int:
    suffix = mode[len(prefix) :]
    if not suffix or not suffix.isdigit() or suffix.startswith("0"):
        raise ValueError(f"invalid lexicon mode {mode!r}; expected {prefix}<positive int>")
    return int(suffix)


def _parse_lex_arm(arm: str) -> tuple[str, str, int, float, str]:
    """Parse 'lex_{mode}_{readout}' -> (mode, kind, k, grad_scale, readout)."""
    if not isinstance(arm, str):
        raise TypeError(f"arm must be a str, got {type(arm).__name__}")
    parts = arm.split("_")
    if len(parts) != 3 or parts[0] != "lex":
        raise ValueError(f"arm must match 'lex_{{mode}}_{{readout}}', got {arm!r}")
    mode, readout = parts[1], parts[2]
    if readout not in ARMS:
        raise ValueError(f"unsupported readout {readout!r}; expected one of {sorted(ARMS)}")

    if mode == "free":
        return mode, "free", 0, 1.0, readout
    if mode == "g0":
        return mode, "grad", 0, 0.0, readout
    if mode == "g4":
        return mode, "grad", 0, 4.0, readout
    if mode.startswith("rm"):
        return mode, "rm", _parse_positive_k("rm", mode), 1.0, readout
    if mode.startswith("mix"):
        return mode, "mix", _parse_positive_k("mix", mode), 1.0, readout
    if mode.startswith("add"):
        return mode, "add", _parse_positive_k("add", mode), 1.0, readout
    if mode.startswith("r"):
        return mode, "r", _parse_positive_k("r", mode), 1.0, readout
    raise ValueError(f"unsupported lexicon mode {mode!r}")


class Lexicon(Predictor):
    """Decoupled input token representation with preserved tied output projection and readout.

    Preserves all parent attributes (``blocks``, ``norm``, ``tok_emb``, ``lm_head`` and their
    weight tying, addressing, and prediction) while replacing only the input lookup inside
    ``encode(x)`` with ``self.read(x)``. Because ``read`` is strictly token-wise, it can be
    materialized before inference via ``self.read(torch.arange(vocab))`` without caching
    during training.
    """

    def __init__(self, arm: str, **kw) -> None:
        mode, kind, k_dim, grad_scale, readout = _parse_lex_arm(arm)
        super().__init__(readout, **kw)
        self.arm = arm

        self.lex_mode = mode
        self.lex_kind = kind
        self.lex_k = k_dim
        self.lex_grad_scale = grad_scale
        self.lex_readout = readout

        if kind == "free":
            self.lex_emb = nn.Parameter(self.tok_emb.weight.detach().clone())
        elif kind in ("r", "rm", "mix", "add"):
            self.lex_code = nn.Parameter(torch.randn(self.vocab, k_dim))
            self.lex_proj = nn.Linear(k_dim, self.dim, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.lex_proj.weight, mean=0.0, std=0.02 / math.sqrt(k_dim))
            if kind == "mix":
                self.lex_gate = nn.Parameter(torch.zeros(self.vocab, 1))

    def _validate_read_tokens(self, x: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
        if x.dtype != torch.long:
            raise TypeError(f"x must have dtype torch.long, got {x.dtype}")
        if x.ndim < 1:
            raise ValueError(f"x must have at least 1 dimension, got shape {tuple(x.shape)}")
        if x.device != self.tok_emb.weight.device:
            raise ValueError(
                f"x device {x.device} does not match model device {self.tok_emb.weight.device}"
            )
        if not self.trusted_inputs and x.numel() > 0:
            min_v = int(x.min().item())
            max_v = int(x.max().item())
            if min_v < 0 or max_v >= self.vocab:
                raise ValueError(
                    f"x token IDs must be in [0, {self.vocab - 1}], got [{min_v}, {max_v}]"
                )

    def read(self, x: torch.Tensor) -> torch.Tensor:
        """Token-wise input representation (*x.shape, D) matching tok_emb.weight.dtype."""
        self._validate_read_tokens(x)
        target_dtype = self.tok_emb.weight.dtype
        kind = self.lex_kind

        if kind == "free":
            out = F.embedding(x, self.lex_emb)
        elif kind == "grad":
            tied = self.tok_emb(x)
            if self.lex_grad_scale == 0.0:
                out = tied.detach()
            else:
                # Exact bit-identical forward (tied - tied.detach() == 0) with scaled input grad.
                out = tied.detach() + self.lex_grad_scale * (tied - tied.detach())
        elif kind == "r":
            code = F.embedding(x, self.lex_code)
            out = self.lex_proj(code)
        elif kind == "rm":
            code = F.embedding(x, self.lex_code)
            code = F.layer_norm(code, (self.lex_k,))
            out = self.lex_proj(code)
        elif kind == "mix":
            code = F.embedding(x, self.lex_code)
            z = self.lex_proj(code)
            tied = self.tok_emb(x).detach()
            p = torch.sigmoid(F.embedding(x, self.lex_gate))
            one_minus_p = 1.0 - p
            denom = torch.sqrt(p * p + one_minus_p * one_minus_p)
            out = (p * z + one_minus_p * tied) / denom
        else:  # kind == "add"
            code = F.embedding(x, self.lex_code)
            z = self.lex_proj(code)
            tied = self.tok_emb(x)
            # p = 0.5 fixed, tied path keeps gradients: (0.5*z + 0.5*tied) / sqrt(0.5).
            out = (0.5 * z + 0.5 * tied) / _INV_SQRT2

        return out.to(dtype=target_dtype)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Same flow as model.LM.encode with self.read(x) replacing self.tok_emb(x)."""
        self._validate_tokens(x, "x")
        bsz, seq_len = x.shape
        h = self.read(x)
        if bsz == 0 or seq_len == 0:
            return self.norm(h)
        cos = self.rope_cos[:, :, :seq_len, :]
        sin = self.rope_sin[:, :, :seq_len, :]
        for block in self.blocks:
            h = block(h, cos, sin)
        return self.norm(h)
