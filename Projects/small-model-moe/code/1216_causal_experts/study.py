from __future__ import annotations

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

_VALID_KINDS = ("post", "center", "count", "static", "surprise", "signal", "select")
_VALID_SUBS = ("dense", "gridpast1", "gridpast")
_RMS_EPS = 1e-5


def _parse_study_arm(arm: str) -> tuple[str, int, int, str]:
    if not isinstance(arm, str):
        raise TypeError(f"arm must be a str, got {type(arm).__name__}")
    parts = arm.split("_")
    if len(parts) != 5 or parts[0] != "study":
        raise ValueError(
            f"arm must match 'study_{{KIND}}_{{E}}_{{K}}_{{SUB}}', got {arm!r}"
        )
    kind, e_str, k_str, sub = parts[1], parts[2], parts[3], parts[4]
    if kind not in _VALID_KINDS:
        raise ValueError(f"KIND must be one of {_VALID_KINDS}, got {kind!r}")
    if not e_str.isdigit() or e_str.startswith("0"):
        raise ValueError(f"E must be a positive integer, got {e_str!r}")
    if not k_str.isdigit() or k_str.startswith("0"):
        raise ValueError(f"K must be a positive integer, got {k_str!r}")
    experts = int(e_str)
    dim_k = int(k_str)
    if dim_k % experts != 0:
        raise ValueError(f"K ({dim_k}) must be divisible by E ({experts})")
    if sub not in _VALID_SUBS:
        raise ValueError(f"SUB must be one of {_VALID_SUBS}, got {sub!r}")
    return kind, experts, dim_k, sub


def _to_disable_set(disable: Union[str, Iterable[str]]) -> set[str]:
    if isinstance(disable, str):
        return {disable}
    return set(disable)


class Study(Predictor):
    """In-document vocabulary-prediction error accumulator with low-rank expert readout.

    Accumulates causal error/observation vectors ``D_i`` into ``S_t = cumsum(D)[t]``
    (or uses a static linear projection ``S_t = Linear(h_t)``), RMS-normalizes ``S_t``
    across ``K``, modulates its ``E`` equal chunks by ``r = 2 * sigmoid(W h)``, and
    adds ``delta = gated @ U.T`` to the unedited vocabulary logits ``z``.
    """

    def __init__(self, arm: str, **kw) -> None:
        kind, experts, dim_k, sub = _parse_study_arm(arm)
        super().__init__(sub, **kw)
        self.arm = arm

        self.study_kind = kind
        self.study_experts = experts
        self.study_dim = dim_k
        self.study_group_dim = dim_k // experts
        self.study_sub = sub

        self.study_u = nn.Parameter(torch.empty(self.vocab, dim_k))
        with torch.no_grad():
            nn.init.normal_(self.study_u, mean=0.0, std=0.04)

        self.study_w = nn.Linear(self.dim, experts, bias=True)
        with torch.no_grad():
            self.study_w.weight.zero_()
            self.study_w.bias.zero_()

        if self.study_kind == "select":
            self.write_threshold = nn.Parameter(torch.linspace(.3, 2.7, experts) if experts > 1 else torch.tensor([1.5]))
            self.write_slope = nn.Parameter(torch.full((experts,), 2.0))

        if self.study_kind == "static":
            self.study_static = nn.Linear(self.dim, dim_k, bias=False)

    def _public_posterior(
        self,
        common: tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Compute detached public-branch posterior gamma_i [B, T] for i=0..T-1 (gamma_0=1)."""
        bsz, seq_len = x.shape
        device = x.device
        ones_first = torch.ones((bsz, 1), dtype=torch.float32, device=device)
        if seq_len <= 1:
            return ones_first

        lp, gate, addr = common
        if gate is None or addr is None:
            return torch.ones((bsz, seq_len), dtype=torch.float32, device=device)

        with torch.no_grad():
            # Slice previous-step predictions (0..T-2) and drop last invisible source col (T-1).
            prev_parts = (
                lp[:, :-1, :].detach(),
                gate[:, :-1, :].detach(),
                addr[:, :, :-1, :-1].detach(),
            )
            _, post, _ = Predictor.target(prev_parts, x[:, :-1], x[:, 1:], details=True)
            gamma_tail = post[..., 0].float()  # [B, T-1]
            return torch.cat([ones_first, gamma_tail], dim=1)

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
        if "study" in disable_set or bsz == 0 or seq_len == 0:
            if return_traces:
                return common, common, dict(r=None, u=None, D=None, gamma=None)
            return common

        kind = self.study_kind
        D: Optional[torch.Tensor] = None
        gamma: Optional[torch.Tensor] = None

        strength = None
        if kind == "static":
            S = self.study_static(h).float()  # [B, T, K]
        else:
            u_x = F.embedding(x, self.study_u).float()  # [B, T, K] FP32, full grad to U
            if kind == "count":
                D = u_x
            else:
                if kind in ("post", "surprise", "signal", "select"):
                    gamma = self._public_posterior(common, x)  # [B, T] detached FP32
                else:  # "center"
                    gamma = torch.ones((bsz, seq_len), dtype=torch.float32, device=x.device)

                if seq_len == 1:
                    D = u_x
                else:
                    p_prev = lp[:, :-1, :].detach().exp()  # [B, T-1, V] detached
                    err = u_x[:, 1:, :]
                    if kind != "signal":
                        expected = torch.matmul(p_prev.to(dtype=self.study_u.dtype), self.study_u).float()
                        err = err - expected
                    if kind in ("surprise", "signal", "select"):
                        # Excess information over the entropy forecast before we saw x_i.
                        # Its mean under the public distribution would be zero.
                        with torch.no_grad():
                            prev = lp[:, :-1, :].detach()
                            observed = prev.gather(-1, x[:, 1:, None])
                            excess = (p_prev * prev).sum(-1, keepdim=True) - observed
                        if kind == "select":
                            strength = (self.write_slope * (excess - self.write_threshold)).sigmoid()
                        else:
                            strength = (2. * (excess - 1.5)).sigmoid().expand(-1, -1, self.study_experts)
                        if "unweighted" in disable_set:
                            strength = torch.ones_like(strength)
                        err = (err.unflatten(-1,(self.study_experts,self.study_group_dim)) * strength.unsqueeze(-1)).flatten(-2)
                    err = gamma[:, 1:].unsqueeze(-1) * err
                    D = torch.cat([u_x[:, :1, :], err], dim=1)
            S = torch.cumsum(D, dim=1)  # [B, T, K] FP32

        # RMS normalize S across total K.
        u = S * torch.rsqrt(S.pow(2).mean(dim=-1, keepdim=True) + _RMS_EPS)  # [B, T, K] FP32
        r = 2.0 * torch.sigmoid(self.study_w(h).float())  # [B, T, E] FP32

        if "flatgate" in disable_set:
            r = r.mean(dim=-1, keepdim=True).expand_as(r)
        if "rollgate" in disable_set:
            r = torch.roll(r, shifts=1, dims=-1)
        if "exchange" in disable_set:
            u = torch.roll(u, shifts=1, dims=0)

        gated = (
            u.reshape(bsz, seq_len, self.study_experts, self.study_group_dim) * r.unsqueeze(-1)
        ).reshape(bsz, seq_len, self.study_dim)
        if hasattr(self, "predictive"):
            # First entry of D contains no previous objective. The encoder masks it.
            correction, aux = self.predictive(h, D, disable_set)
            gated = r * (u + correction)
        delta = torch.matmul(gated.to(dtype=self.study_u.dtype), self.study_u.T).float()  # [B, T, V]
        scores = z + delta
        if hasattr(self, "discount"):
            scores, discount = self.discount(scores, x, h, self.study_u, D, gamma, strength, r, disable_set)
        lp_prime = scores.log_softmax(dim=-1)
        revised = (lp_prime, common[1], common[2])
        if hasattr(self,"allocation"):
            revised, allocation = self.allocation(x,h,common,revised,disable_set)

        if return_traces:
            info: dict[str, Any] = dict(r=r, u=u, D=D, gamma=gamma, strength=strength)
            if hasattr(self, "predictive"):
                info.update(queries=aux["read"], values=aux["state"], predictive=aux)
            if hasattr(self,"discount"):
                info["discount"] = discount
            if hasattr(self,"allocation"):
                info["allocation"] = allocation
            return common, revised, info
        return revised

    def predict(self, x: torch.Tensor, disable: Union[str, Iterable[str]] = ()):
        return self._run(x, disable, return_traces=False)

    def traces(self, x: torch.Tensor, disable: Union[str, Iterable[str]] = ()):
        """Return (common_parts, revised_parts, {'r', 'u', 'D', 'gamma'}) for diagnostics."""
        return self._run(x, disable, return_traces=True)
