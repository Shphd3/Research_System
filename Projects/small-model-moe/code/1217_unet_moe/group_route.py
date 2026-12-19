"""Grouped MoE routing with shared coarse prior and per-group local detail corrections."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

if __package__:
    from .multiscale import MultiScale
else:
    from multiscale import MultiScale

__all__ = ["GroupRoute"]

_PRIOR_MODES = frozenset({"coarse", "state", "read", "independent", "shared"})
_DETAIL_MODES = frozenset({"state", "read", "coarse", "product"})


class GroupRoute(MultiScale):
    """MultiScale variant routing G independent sub-expert groups at fixed parameters and MACs."""

    def __init__(
        self,
        *args,
        pieces: int = 4,
        prior: str = "coarse",
        detail: str = "state",
        gain_local: float = 1.0,
        **kwargs,
    ):
        if isinstance(pieces, bool) or not isinstance(pieces, int) or pieces < 1:
            raise ValueError(f"pieces must be a positive int, got {pieces!r}")
        if not isinstance(prior, str) or prior not in _PRIOR_MODES:
            raise ValueError(
                f"prior must be one of {sorted(_PRIOR_MODES)}, got {prior!r}"
            )
        if not isinstance(detail, str) or detail not in _DETAIL_MODES:
            raise ValueError(
                f"detail must be one of {sorted(_DETAIL_MODES)}, got {detail!r}"
            )
        if isinstance(gain_local, bool) or not isinstance(gain_local, (int, float)):
            raise TypeError(
                f"gain_local must be a real number (not bool), got {type(gain_local).__name__}"
            )
        gain_f = float(gain_local)
        if not math.isfinite(gain_f) or gain_f < 0.0:
            raise ValueError(f"gain_local must be finite and >= 0, got {gain_local!r}")

        super().__init__(*args, **kwargs)

        if self.esrc not in ("rr", "xx"):
            raise ValueError(
                f"GroupRoute requires esrc in ('rr', 'xx'), got {self.esrc!r}"
            )
        if self.parts[2] != 2:
            raise ValueError(
                f"GroupRoute requires parts[2] == 2, got parts={self.parts!r}"
            )
        if self.feature != "plain":
            raise ValueError(
                f"GroupRoute requires feature='plain', got {self.feature!r}"
            )
        if self.route != "flat":
            raise ValueError(f"GroupRoute requires route='flat', got {self.route!r}")
        if self.rule != "soft":
            raise ValueError(f"GroupRoute requires rule='soft', got {self.rule!r}")
        if self.hidden % pieces != 0:
            raise ValueError(
                f"hidden ({self.hidden}) must be divisible by pieces ({pieces})"
            )
        if self.dim % (2 * pieces) != 0:
            raise ValueError(
                f"dim ({self.dim}) must be divisible by 2*pieces ({2 * pieces})"
            )

        self.pieces = pieces
        self.prior = prior
        self.detail = detail
        self.gain_local = gain_f

    def _group_scores(
        self,
        X: torch.Tensor,
        C_route: torch.Tensor,
        R: torch.Tensor,
        router_dtype: torch.dtype,
    ) -> torch.Tensor:
        B, T, D = X.shape
        N = B * T
        G = self.pieces
        E = self.experts

        x_f = X.to(dtype=router_dtype)
        W = self.router_out.weight.to(dtype=router_dtype)  # [E, D]

        if self.prior == "shared":
            return F.linear(x_f, W).unsqueeze(2).expand(B, T, G, E)

        r_f = R.to(dtype=router_dtype)
        c_f = C_route.to(dtype=router_dtype)
        a_f = c_f * torch.rsqrt(c_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

        if self.detail == "state":
            d_vec = x_f
        elif self.detail == "read":
            d_vec = r_f
        elif self.detail == "coarse":
            d_vec = a_f
        else:  # self.detail == "product"
            d_vec = x_f * torch.tanh(a_f)

        if self.prior == "independent":
            d_g = D // G
            d_seg = d_vec.reshape(N, G, d_g).transpose(0, 1)  # [G, N, d_g]
            w_seg = W.reshape(E, G, d_g).permute(1, 2, 0)  # [G, d_g, E]
            logits = torch.bmm(d_seg, w_seg).transpose(0, 1)  # [N, G, E]
            return (logits * math.sqrt(float(G))).reshape(B, T, G, E)

        if self.prior == "coarse":
            p_vec = a_f
        elif self.prior == "state":
            p_vec = x_f
        else:  # self.prior == "read"
            p_vec = r_f

        half = D // 2
        d_sub = half // G
        prior_logits = F.linear(p_vec.reshape(N, D)[:, :half], W[:, :half])  # [N, E]
        d_right = d_vec.reshape(N, D)[:, half:].reshape(N, G, d_sub).transpose(0, 1)  # [G, N, d_sub]
        w_right = W[:, half:].reshape(E, G, d_sub).permute(1, 2, 0)  # [G, d_sub, E]
        local_logits = torch.bmm(d_right, w_right).transpose(0, 1)  # [N, G, E]

        scale_local = math.sqrt(float(G)) * self.gain_local
        scale_total = math.sqrt(2.0 / (1.0 + self.gain_local * self.gain_local))
        scores = (prior_logits.unsqueeze(1) + local_logits * scale_local) * scale_total
        return scores.reshape(B, T, G, E)

    def _run_multiscale_moe(
        self,
        X: torch.Tensor,
        C_route: torch.Tensor,
        expert_left: Optional[torch.Tensor],
        expert_right: Optional[torch.Tensor],
        weights_ov: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert expert_left is not None
        B, T, D = X.shape
        N = B * T
        G = self.pieces
        E = self.experts
        H = self.hidden
        k = self.topk

        router_dtype = (
            torch.float64 if self.router_out.weight.dtype == torch.float64 else torch.float32
        )

        with torch.autocast(device_type=X.device.type, enabled=False):
            scores = self._group_scores(X, C_route, expert_left, router_dtype)
            probs = F.softmax(scores, dim=-1)
            p_group = probs.mean(dim=(0, 1))  # [G, E]

            if self.balance == "bal":
                select_logits = scores + self.balance_bias.to(dtype=router_dtype)
            else:
                select_logits = scores

            top_idx = torch.topk(
                select_logits, k=k, dim=-1, largest=True, sorted=False
            ).indices  # [B, T, G, k]
            z = torch.gather(scores, dim=-1, index=top_idx)
            top_weights = F.softmax(z, dim=-1)
            weights = torch.zeros_like(scores).scatter(
                dim=-1, index=top_idx, src=top_weights
            )  # [B, T, G, E]

            with torch.no_grad():
                selected = torch.zeros_like(scores)
                selected.scatter_(-1, top_idx, 1.0)
                load_group = selected.sum(dim=(0, 1)) / float(N * k)  # [G, E]
                loads = load_group.mean(dim=0)  # [E]

            aux = (float(E) * (load_group.detach() * p_group).sum(dim=-1)).mean()

        if weights_ov is not None:
            weights = weights_ov.to(dtype=weights.dtype).unsqueeze(2).expand(B, T, G, E)

        # Single W1 bmm -> GELU -> per-group mix -> single W2 bmm -> sum over E
        x_exp = expert_left.reshape(N, D).unsqueeze(0).expand(E, N, D)
        h_exp = F.gelu(torch.bmm(x_exp, self.expert_w1))  # [E, N, H]
        w_eng = (
            weights.reshape(N, G, E)
            .permute(2, 0, 1)
            .to(dtype=h_exp.dtype)
            .unsqueeze(-1)
        )  # [E, N, G, 1]
        h_weighted = (h_exp.reshape(E, N, G, H // G) * w_eng).reshape(E, N, H)
        delta = torch.bmm(h_weighted, self.expert_w2).sum(dim=0).reshape(B, T, D)
        return delta, weights, scores, aux, loads
