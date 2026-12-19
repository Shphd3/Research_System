from __future__ import annotations

import math
from typing import Iterable, Union

import torch
from torch import nn
import torch.nn.functional as F

_VALID_DISABLE = frozenset({"feedback", "uniform", "rotate", "identity", "top1"})


def _validate_int(name: str, value: int, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _validate_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value}")
    return out


class Tilt(nn.Module):
    """Causal posterior-updated vocabulary distribution tilting experts.

    Maintains E vocabulary log-ratio tables ``log_ratio[1:] = clamp(shift * scale, -7, 7)``
    prepended by a fixed zero public expert (index 0). Normalization and mixture
    combination use exactly two ``[B, T, V] <-> [V, E]`` FP32 matmuls without
    materializing ``[B, T, E, V]``. Causal log-likelihood-ratio feedback ``evidence``
    is computed in parallel under ``no_grad`` using a strictly lower-triangular
    decay matrix with non-negative exponents.
    """

    def __init__(
        self,
        vocab: int,
        dim: int,
        experts: int,
        history: bool = True,
        scale: float = 12.0,
        decay: float = 0.94,
    ) -> None:
        super().__init__()
        self.vocab = _validate_int("vocab", vocab, minimum=1)
        self.dim = _validate_int("dim", dim, minimum=1)
        self.experts = _validate_int("experts", experts, minimum=1)
        if not isinstance(history, bool):
            raise TypeError(f"history must be a bool, got {type(history).__name__}")
        self.history = history

        self.scale = _validate_float("scale", scale)
        if self.scale <= 0.0:
            raise ValueError(f"scale must be > 0, got {self.scale}")

        self.decay = _validate_float("decay", decay)
        if not (0.0 <= self.decay <= 1.0):
            raise ValueError(f"decay must be in [0, 1], got {self.decay}")

        self.shift = nn.Parameter(torch.empty(self.experts, self.vocab))
        self.router = nn.Linear(self.dim, self.experts + 1, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.shift, mean=0.0, std=0.4 / self.scale)
            nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
            self.router.bias.zero_()

        if self.history:
            self.strength: nn.Parameter | None = nn.Parameter(
                torch.full((self.experts + 1,), 0.5)
            )
        else:
            self.register_parameter("strength", None)

    def _validate_inputs(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        base: torch.Tensor,
        disable: Union[str, Iterable[str]],
    ) -> frozenset[str]:
        device = self.shift.device
        if not isinstance(x, torch.Tensor) or x.dtype != torch.long:
            raise TypeError("x must be a torch.long tensor")
        if x.ndim != 2:
            raise ValueError(f"x must be 2D [B, T], got shape {tuple(x.shape)}")
        if x.device != device:
            raise ValueError(f"x device {x.device} does not match module device {device}")
        if x.numel() > 0 and not getattr(self,'trusted_inputs',False):
            min_v = int(x.min().item())
            max_v = int(x.max().item())
            if min_v < 0 or max_v >= self.vocab:
                raise ValueError(
                    f"x token IDs must be in [0, {self.vocab - 1}], got [{min_v}, {max_v}]"
                )

        bsz, seq_len = x.shape
        if not isinstance(h, torch.Tensor) or not h.is_floating_point():
            raise TypeError("h must be a floating-point torch.Tensor")
        if h.shape != (bsz, seq_len, self.dim):
            raise ValueError(f"h must have shape {(bsz, seq_len, self.dim)}, got {tuple(h.shape)}")
        if h.device != device:
            raise ValueError(f"h device {h.device} does not match module device {device}")

        if not isinstance(base, torch.Tensor) or not base.is_floating_point():
            raise TypeError("base must be a floating-point torch.Tensor")
        if base.shape != (bsz, seq_len, self.vocab):
            raise ValueError(
                f"base must have shape {(bsz, seq_len, self.vocab)}, got {tuple(base.shape)}"
            )
        if base.device != device:
            raise ValueError(f"base device {base.device} does not match module device {device}")

        if isinstance(disable, str):
            disable_set = frozenset({disable})
        else:
            disable_set = frozenset(disable)
        unknown = disable_set - _VALID_DISABLE
        if unknown:
            raise ValueError(f"unknown disable option(s): {sorted(unknown)}")
        return disable_set

    def forward(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        base: torch.Tensor,
        disable: Union[str, Iterable[str]] = (),
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        disable_set = self._validate_inputs(x, h, base, disable)
        bsz, seq_len = x.shape
        num_routes = self.experts + 1
        device = base.device

        # Run tilting math in explicit FP32 with autocast disabled (PyTorch 2.3/2.8 safe).
        with torch.autocast(device_type=device.type, enabled=False):
            base_f = base.float()
            h_f = h.float()

            exp_log_ratio = torch.clamp(self.shift.float() * self.scale, -7.0, 7.0)  # [E, V]
            zero_lr = torch.zeros((1, self.vocab), dtype=torch.float32, device=device)
            log_ratio = torch.cat([zero_lr, exp_log_ratio], dim=0)  # [E+1, V]

            if bsz == 0 or seq_len == 0:
                empty_v = torch.empty((bsz, seq_len, self.vocab), dtype=torch.float32, device=device)
                empty_r = torch.empty((bsz, seq_len, num_routes), dtype=torch.float32, device=device)
                return empty_v, empty_r, empty_r.clone(), log_ratio, empty_r.clone()

            r_exp = torch.exp(exp_log_ratio)  # [E, V] in [exp(-7), exp(7)]
            p0 = torch.exp(base_f)  # [B, T, V]

            # Matmul 1: [B, T, V] @ [V, E] -> Z_e [B, T, E]; public log_z is fixed 0.
            z_exp = torch.matmul(p0, r_exp.T)
            log_z_exp = torch.log(z_exp.clamp_min(1e-30))
            zero_lz = torch.zeros((bsz, seq_len, 1), dtype=torch.float32, device=device)
            log_z = torch.cat([zero_lz, log_z_exp], dim=-1)  # [B, T, E+1]

            # Causal diagnostic evidence (always computed under no_grad, detached).
            with torch.no_grad():
                d = torch.zeros((bsz, seq_len, num_routes), dtype=torch.float32, device=device)
                if seq_len > 1:
                    d[:, 1:, :] = (
                        F.embedding(x[:, 1:], log_ratio.detach().T.contiguous())
                        - log_z[:, :-1, :].detach()
                    )
                    d[:, :, 0] = 0.0

                pos = torch.arange(seq_len, device=device)
                diff = pos[:, None] - pos[None, :]  # diff[t, i] = t - i
                lower = diff >= 0
                safe_exp = diff.clamp(min=0).to(dtype=torch.float32)
                decay_base = torch.tensor(self.decay, dtype=torch.float32, device=device)
                decay_mat = torch.where(
                    lower,
                    torch.pow(decay_base, safe_exp),
                    torch.zeros((seq_len, seq_len), dtype=torch.float32, device=device),
                )
                decay_mat[:, 0] = 0.0  # sum strictly over i = 1..t
                evidence = torch.matmul(decay_mat, d)  # [B, T, E+1]

            # Gate logits in FP32; ignore evidence if history=False or 'feedback' disabled.
            gate_logits = F.linear(
                h_f,
                self.router.weight.float(),
                self.router.bias.float(),
            )
            if self.history and "feedback" not in disable_set:
                assert self.strength is not None
                gate_logits = gate_logits + self.strength.float() * evidence.clamp(-12.0, 12.0)

            gate = torch.softmax(gate_logits, dim=-1)  # [B, T, E+1]

            if "uniform" in disable_set:
                non_pub = gate[..., 1:]
                mean_non_pub = non_pub.mean(dim=-1, keepdim=True).expand_as(non_pub)
                gate = torch.cat([gate[..., :1], mean_non_pub], dim=-1)
            if "rotate" in disable_set:
                rotated = torch.roll(gate[..., 1:], shifts=1, dims=-1)
                gate = torch.cat([gate[..., :1], rotated], dim=-1)
            if "top1" in disable_set:
                top_idx = gate.argmax(dim=-1)
                gate = F.one_hot(top_idx, num_classes=num_routes).to(dtype=torch.float32)
            if "identity" in disable_set:
                gate = torch.zeros_like(gate)
                gate[..., 0] = 1.0

            # Matmul 2: [B, T, E] @ [E, V] to form P(y) / P0(y) = gate_0 + sum_{e>=1} (gate_e / Z_e) R_e(y).
            coeff_exp = gate[..., 1:] * torch.exp(-log_z_exp)  # [B, T, E]
            mix_ratio = gate[..., :1] + torch.matmul(coeff_exp, r_exp)  # [B, T, V]
            logp = F.log_softmax(base_f + torch.log(mix_ratio.clamp_min(1e-30)), dim=-1)

        return logp, gate, evidence, log_ratio, log_z
