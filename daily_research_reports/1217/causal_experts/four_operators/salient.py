"""Salience-weighted causal memory with shared write vectors and expert vocabulary readouts."""
from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Union

import torch
from torch import nn
import torch.nn.functional as F

try:
    from .expert import Predictor
except ImportError:
    try:
        from expert import Predictor
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from expert import Predictor

_VALID_MODES = ("flat", "fixed", "learn", "post")
_VALID_SUBS = ("dense", "gridpast1", "gridpast")
_RMS_EPS = 1e-5
_READOUT_SCALE = 4.0


def _parse_salient_arm(arm: str) -> tuple[str, int, int, str]:
    if not isinstance(arm, str):
        raise TypeError(f"arm must be a str, got {type(arm).__name__}")
    parts = arm.split("_")
    if len(parts) != 5 or parts[0] != "salient":
        raise ValueError(
            f"arm must match 'salient_{{MODE}}_{{E}}_{{K}}_{{SUB}}', got {arm!r}"
        )
    mode, e_str, k_str, sub = parts[1], parts[2], parts[3], parts[4]
    if mode not in _VALID_MODES:
        raise ValueError(f"MODE must be one of {_VALID_MODES}, got {mode!r}")
    if not e_str.isdigit() or e_str.startswith("0"):
        raise ValueError(f"E must be a positive integer, got {e_str!r}")
    if not k_str.isdigit() or k_str.startswith("0"):
        raise ValueError(f"K must be a positive integer, got {k_str!r}")
    if sub not in _VALID_SUBS:
        raise ValueError(f"SUB must be one of {_VALID_SUBS}, got {sub!r}")
    return mode, int(e_str), int(k_str), sub


def _to_disable_set(disable: Union[str, Iterable[str]]) -> set[str]:
    if isinstance(disable, str):
        return {disable}
    return set(disable)


class Salient(Predictor):
    """Shared salience-weighted causal write state with E independent vocabulary readouts.

    Writes each revealed token into a causal running sum ``S_t = sum_{i<=t} w_i * v_i``
    in FP32, RMS-normalizes ``S_t`` into ``u_t`` [B, T, K], predicts a skip-plus-expert
    gate ``r = softmax(Linear(h))`` [B, T, E+1], and revises common logits ``z`` via
    ``delta = 4 * flatten(r[..., 1:, None] * u[..., None, :]) @ B.flatten(0, 1)``.
    Address routing and feedback strictly read the unrevised common log-probabilities.
    """

    def __init__(self, arm: str, **kw) -> None:
        mode, experts, dim_k, sub = _parse_salient_arm(arm)
        super().__init__(sub, **kw)
        self.arm = arm

        self.salient_mode = mode
        self.salient_experts = experts
        self.salient_dim = dim_k
        self.salient_sub = sub

        self.salient_u = nn.Parameter(torch.empty(self.vocab, dim_k))
        with torch.no_grad():
            nn.init.normal_(self.salient_u, mean=0.0, std=0.04)

        if mode in ("learn", "post"):
            self.salient_a = nn.Parameter(torch.zeros(self.vocab, 1))
        else:
            self.register_parameter("salient_a", None)

        self.salient_w = nn.Linear(self.dim, experts + 1, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.salient_w.weight, mean=0.0, std=0.02)
            self.salient_w.bias.zero_()
            self.salient_w.bias[0] = math.log(experts)

        self.salient_b = nn.Parameter(torch.empty(experts, dim_k, self.vocab))
        with torch.no_grad():
            nn.init.normal_(self.salient_b, mean=0.0, std=0.04)

    def _public_posterior(
        self,
        common: tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Compute detached public-branch posterior gamma_i [B, T] (gamma_0 = 1)."""
        bsz, seq_len = x.shape
        device = x.device
        ones_first = torch.ones((bsz, 1), dtype=torch.float32, device=device)
        if seq_len <= 1:
            return ones_first

        lp, gate, addr = common
        if gate is None or addr is None:
            return torch.ones((bsz, seq_len), dtype=torch.float32, device=device)

        with torch.no_grad():
            prev_parts = (
                lp[:, :-1, :].detach(),
                gate[:, :-1, :].detach(),
                addr[:, :, :-1, :-1].detach(),
            )
            _, post, _ = Predictor.target(prev_parts, x[:, :-1], x[:, 1:], details=True)
            gamma_tail = post[..., 0].float()
            return torch.cat([ones_first, gamma_tail], dim=1)

    def revise(
        self,
        z: torch.Tensor,
        u: torch.Tensor,
        r: torch.Tensor,
    ) -> torch.Tensor:
        """Return revised vocabulary logits z + delta for [B, V] or [B, T, V] inputs."""
        if z.ndim not in (2, 3):
            raise ValueError(f"z must have shape [B, V] or [B, T, V], got {tuple(z.shape)}")
        if z.shape[-1] != self.vocab:
            raise ValueError(f"z last dim must be vocab ({self.vocab}), got {z.shape[-1]}")
        lead = z.shape[:-1]
        if u.shape != (*lead, self.salient_dim):
            raise ValueError(
                f"u must have shape {(*lead, self.salient_dim)}, got {tuple(u.shape)}"
            )
        if r.shape != (*lead, self.salient_experts + 1):
            raise ValueError(
                f"r must have shape {(*lead, self.salient_experts + 1)}, got {tuple(r.shape)}"
            )

        # Fuse E expert weights into [..., E * K] before projecting once to V (no [..., E, V]).
        coeff = (r[..., 1:, None].float() * u[..., None, :].float()).flatten(-2)
        b_flat = self.salient_b.flatten(0, 1)  # [E * K, V] view
        delta = _READOUT_SCALE * torch.matmul(coeff.to(dtype=b_flat.dtype), b_flat).float()
        return z.float() + delta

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
        """Compute FP32 write weights [B, T] and optional detached (gamma, excess, p_prev)."""
        bsz, seq_len = x.shape
        lp = common[0]
        mode = self.salient_mode
        need_stats = return_traces or (mode != "flat" and "plainwrite" not in disable_set)
        need_p_prev = (seq_len > 1) and (need_stats or mode == "post")

        prev_lp: Optional[torch.Tensor] = None
        p_prev: Optional[torch.Tensor] = None
        if need_p_prev:
            prev_lp = lp[:, :-1, :].detach()
            p_prev = prev_lp.exp()

        gamma: Optional[torch.Tensor] = None
        excess: Optional[torch.Tensor] = None
        if need_stats:
            gamma = self._public_posterior(common, x)
            if seq_len == 1:
                excess = torch.zeros((bsz, 1), dtype=torch.float32, device=x.device)
            else:
                assert prev_lp is not None and p_prev is not None
                with torch.no_grad():
                    observed = prev_lp.gather(-1, x[:, 1:, None]).squeeze(-1)
                    excess_tail = (p_prev * prev_lp).sum(dim=-1) - observed
                    excess = torch.cat(
                        [
                            torch.zeros((bsz, 1), dtype=torch.float32, device=x.device),
                            excess_tail,
                        ],
                        dim=1,
                    )

        if mode == "flat" or "plainwrite" in disable_set:
            weight = torch.ones((bsz, seq_len), dtype=torch.float32, device=x.device)
        else:
            assert gamma is not None and excess is not None
            weight = gamma * torch.sigmoid(2.0 * (excess - 1.5))
            if mode in ("learn", "post"):
                assert self.salient_a is not None
                a_x = F.embedding(x, self.salient_a).squeeze(-1).float()
                weight = weight * torch.exp(torch.clamp(8.0 * a_x, -6.0, 6.0))

        return weight, gamma, excess, p_prev

    def _read_route(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        common: tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
        disable_set: set[str],
    ) -> torch.Tensor:
        """Return FP32 skip-plus-expert readout gate r [B, T, E+1]."""
        return self.salient_w(h).float().softmax(dim=-1)

    def _run(
        self,
        x: torch.Tensor,
        disable: Union[str, Iterable[str]],
        return_traces: bool,
    ):
        disable_set = _to_disable_set(disable)
        h = self.encode(x)
        z = self.lm_head(h).float()
        lp = z.log_softmax(dim=-1)

        if self.parts and "memory" not in disable_set:
            common = (lp, *self.address(h, x, lp, disable_set))
        else:
            common = (lp, None, None)

        bsz, seq_len = x.shape
        if "salient" in disable_set or bsz == 0 or seq_len == 0:
            if return_traces:
                return common, common, dict(r=None, u=None, weight=None, gamma=None, excess=None)
            return common

        weight, gamma, excess, p_prev = self._write_weights(
            x, h, common, disable_set, return_traces
        )

        u_x = F.embedding(x, self.salient_u).float()  # [B, T, K] FP32
        if self.salient_mode == "post" and seq_len > 1:
            assert p_prev is not None
            expected = torch.matmul(
                p_prev.to(dtype=self.salient_u.dtype), self.salient_u
            ).float()
            vec = torch.cat([u_x[:, :1, :], u_x[:, 1:, :] - expected], dim=1)
        else:
            vec = u_x

        # Causal FP32 accumulation and RMS normalization across K.
        S = torch.cumsum(weight.unsqueeze(-1) * vec, dim=1)
        u = S * torch.rsqrt(S.pow(2).mean(dim=-1, keepdim=True) + _RMS_EPS)

        r = self._read_route(h, x, common, disable_set)  # [B, T, E+1] FP32
        if "flatgate" in disable_set:
            r_skip = r[..., :1]
            r_exp = r[..., 1:].mean(dim=-1, keepdim=True).expand_as(r[..., 1:])
            r = torch.cat([r_skip, r_exp], dim=-1)
        if "rollgate" in disable_set:
            r_skip = r[..., :1]
            r_exp = torch.roll(r[..., 1:], shifts=1, dims=-1)
            r = torch.cat([r_skip, r_exp], dim=-1)
        if "exchange" in disable_set:
            u = torch.roll(u, shifts=1, dims=0)

        z_prime = self.revise(z, u, r)
        lp_prime = z_prime.log_softmax(dim=-1)
        revised = (lp_prime, common[1], common[2])

        if return_traces:
            info: dict[str, Any] = dict(
                r=r,
                u=u,
                weight=weight,
                gamma=gamma,
                excess=excess,
            )
            return common, revised, info
        return revised

    def predict(self, x: torch.Tensor, disable: Union[str, Iterable[str]] = ()):
        return self._run(x, disable, return_traces=False)

    def traces(self, x: torch.Tensor, disable: Union[str, Iterable[str]] = ()):
        """Return (common_parts, revised_parts, {'r', 'u', 'weight', 'gamma', 'excess'})."""
        return self._run(x, disable, return_traces=True)
