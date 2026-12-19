from __future__ import annotations

from typing import Iterable, Optional, Union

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

_GATE_MODES = ("token", "pool", "learn", "mix")


def _parse_basis_arm(arm: str) -> tuple[int, str, str]:
    if not isinstance(arm, str):
        raise TypeError(f"arm must be a str, got {type(arm).__name__}")
    parts = arm.split("_")
    if len(parts) != 4 or parts[0] != "basis":
        raise ValueError(f"arm must match 'basis_{{E}}_{{mode}}_{{readout}}', got {arm!r}")
    e_str, mode, readout = parts[1], parts[2], parts[3]
    if not e_str.isdigit():
        raise ValueError(f"expert count E must be a non-negative integer, got {e_str!r}")
    experts = int(e_str)
    if experts == 0:
        if mode != "plain":
            raise ValueError(f"E=0 requires mode='plain', got mode={mode!r}")
    elif experts >= 2:
        if mode not in _GATE_MODES:
            raise ValueError(f"E>=2 requires mode in {_GATE_MODES}, got mode={mode!r}")
    else:
        raise ValueError(f"E must be 0 (plain) or >= 2, got E={experts}")
    if readout not in ARMS:
        raise ValueError(f"unsupported readout {readout!r}; expected one of {sorted(ARMS)}")
    return experts, mode, readout


def _basis_rank_for_dim(dim: int) -> int:
    if dim == 256:
        return 160
    if dim == 128:
        return 172
    return dim


def _to_disable_set(disable: Union[str, Iterable[str]]) -> set[str]:
    if isinstance(disable, str):
        return {disable}
    return set(disable)


class Basis(Predictor):
    """Shared output correction basis modulated by a causal prefix gate.

    Inherits ``Predictor`` (and ``LM``) so the shared backbone and readout addressing
    initialize first with identical RNG state to ``Predictor(readout, **kw)``.
    Output increment ``y = B(A h * (1 + sum_e pi_e c_e))`` mixes experts before ``B``
    without materializing ``[B, T, E, r]``, and uses a single vocabulary projection.
    """

    def __init__(self, arm: str, **kw) -> None:
        experts, mode, readout = _parse_basis_arm(arm)
        super().__init__(readout, **kw)
        self.arm = arm

        self.basis_experts = experts
        self.basis_mode = mode
        self.basis_readout = readout
        self.basis_rank = _basis_rank_for_dim(self.dim)

        self.basis_a = nn.Linear(self.dim, self.basis_rank, bias=False)
        self.basis_b = nn.Linear(self.basis_rank, self.dim, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.basis_a.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.basis_b.weight, mean=0.0, std=0.02)

        if self.basis_experts >= 2:
            self.basis_c = nn.Parameter(torch.empty(self.basis_experts, self.basis_rank))
            with torch.no_grad():
                nn.init.normal_(self.basis_c, mean=0.0, std=0.45)

            if self.basis_mode in ("token", "mix"):
                self.basis_token = nn.Linear(self.dim, self.basis_experts, bias=True)
            if self.basis_mode in ("pool", "learn", "mix"):
                self.basis_pool = nn.Linear(self.dim, self.basis_experts, bias=False)
            if self.basis_mode in ("learn", "mix"):
                self.basis_dist = nn.Parameter(torch.zeros(self.span))

    def _causal_context_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Compute causal prefix logsumexp evidence [B, T, E] in FP32 without [B, T, T, E]."""
        bsz, seq_len = x.shape
        device = x.device
        with torch.autocast(device_type=device.type, enabled=False):
            emb = self.tok_emb(x).float()
            normed = F.layer_norm(emb, (self.dim,))
            k_logits = F.linear(normed, self.basis_pool.weight.float())  # [B, T, E]

            if self.basis_mode == "pool":
                return torch.logcumsumexp(k_logits, dim=1)

            # mode in ("learn", "mix"): log sum_{i<=t} exp(k[b, i, e] + d[t - i]).
            # Shift k by strictly causal position-0 reference k[:, :1] and d by causal prefix
            # cummax m_d[t] = max_{0<=delta<=t} d[delta], preventing overflow and future leakage.
            k0 = k_logits[:, :1, :].detach()  # [B, 1, E]
            k_shift = (k_logits - k0).clamp(-70.0, 70.0)
            exp_k = torch.exp(k_shift)  # [B, T, E]

            d_vec = self.basis_dist[:seq_len].float()  # [T]
            m_d = torch.cummax(d_vec.detach(), dim=0).values  # [T], strictly causal
            pos = torch.arange(seq_len, device=device)
            diff = pos[:, None] - pos[None, :]  # [T, T], diff[t, i] = t - i
            lower = diff >= 0
            safe_diff = diff.clamp(min=0)
            d_mat = torch.where(
                lower,
                torch.exp(d_vec[safe_diff] - m_d[:, None]),
                torch.zeros((seq_len, seq_len), dtype=torch.float32, device=device),
            )
            weighted = torch.matmul(d_mat, exp_k)  # [T, T] @ [B, T, E] -> [B, T, E]
            return k0 + m_d[None, :, None] + torch.log(weighted.clamp_min(1e-35))

    def gate(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        disable: Union[str, Iterable[str]] = (),
    ) -> Optional[torch.Tensor]:
        """Compute causal expert weights [B, T, E] (FP32) for non-plain modes; None for plain."""
        if self.basis_mode == "plain":
            return None

        self._validate_tokens(x, "x")
        self._validate_hidden(h)
        if x.shape != h.shape[:2]:
            raise ValueError(f"x shape {tuple(x.shape)} must match h[:2] {tuple(h.shape[:2])}")

        bsz, seq_len = x.shape
        device = h.device
        if bsz == 0 or seq_len == 0:
            return torch.empty((bsz, seq_len, self.basis_experts), dtype=torch.float32, device=device)

        disable_set = _to_disable_set(disable)

        with torch.autocast(device_type=device.type, enabled=False):
            logits = torch.zeros((bsz, seq_len, self.basis_experts), dtype=torch.float32, device=device)
            if self.basis_mode in ("token", "mix") and "token" not in disable_set:
                logits = logits + F.linear(
                    h.float(),
                    self.basis_token.weight.float(),
                    self.basis_token.bias.float(),
                )
            if self.basis_mode in ("pool", "learn", "mix") and "context" not in disable_set:
                logits = logits + self._causal_context_logits(x)

            pi = torch.softmax(logits, dim=-1)
            if "uniform" in disable_set:
                pi = torch.full_like(pi, 1.0 / self.basis_experts)
            if "rotate" in disable_set:
                pi = torch.roll(pi, shifts=1, dims=-1)
            if "hard_top" in disable_set:
                pi = F.one_hot(pi.argmax(dim=-1), num_classes=self.basis_experts).to(dtype=torch.float32)
            return pi

    def residual(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        disable: Union[str, Iterable[str]] = (),
    ) -> torch.Tensor:
        """Compute output residual B(A h * (1 + sum_e pi_e c_e)) without [B, T, E, r]."""
        disable_set = _to_disable_set(disable)
        if "vector" in disable_set:
            return torch.zeros_like(h)

        u = self.basis_a(h)  # [B, T, r]
        if self.basis_mode == "plain":
            return self.basis_b(u)

        pi = self.gate(x, h, disable=disable_set)  # [B, T, E] float32
        assert pi is not None
        # Center C across experts so uniform pi cancels modulation and degenerates to plain B(A h).
        c = self.basis_c - self.basis_c.mean(dim=0, keepdim=True)  # [E, r]
        mod = torch.matmul(pi.to(dtype=c.dtype), c).to(dtype=u.dtype)  # [B, T, r]
        return self.basis_b(u * (1.0 + mod))

    def predict(
        self,
        x: torch.Tensor,
        disable: Union[str, Iterable[str]] = (),
    ):
        disable_set = _to_disable_set(disable)
        h = self.encode(x)
        inc = self.residual(h, x, disable=disable_set)
        base = self.lm_head(h + inc).float().log_softmax(-1)
        if not self.parts or "memory" in disable_set:
            return base, None, None
        return (base, *self.address(h, x, base, disable_set))
