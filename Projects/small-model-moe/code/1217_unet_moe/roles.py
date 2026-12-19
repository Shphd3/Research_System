from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from .cross import Cross
    from .pyramid import _check_choice, _disable_autocast, _rms_norm_no_param
except ImportError:
    from cross import Cross
    from pyramid import _check_choice, _disable_autocast, _rms_norm_no_param

__all__ = ["Roles"]

_CORRECTION_MODES = frozenset({"state", "same", "product"})
_PARTITION_MODES = frozenset({"both", "free"})
_MIX_MODES = frozenset({"pair", "sigmoid"})


class Roles(Cross):
    """Cross variant splitting experts into two role halves routed by P and S."""

    def __init__(
        self,
        *args,
        correction: str = "state",
        partition: str = "both",
        mix: str = "pair",
        **kwargs,
    ):
        correction_v = _check_choice(correction, "correction", _CORRECTION_MODES)
        partition_v = _check_choice(partition, "partition", _PARTITION_MODES)
        mix_v = _check_choice(mix, "mix", _MIX_MODES)

        super().__init__(*args, **kwargs)

        if self.site != "after":
            raise ValueError(f"Roles requires site='after', got site={self.site!r}")
        if self.feature != "plain":
            raise ValueError(
                f"Roles requires feature='plain', got feature={self.feature!r}"
            )
        if self.use not in ("read", "state"):
            raise ValueError(
                f"Roles requires use in ('read', 'state'), got use={self.use!r}"
            )
        if self.topk != 2:
            raise ValueError(f"Roles requires topk=2, got topk={self.topk}")
        if self.experts < 4 or self.experts % 2 != 0:
            raise ValueError(
                f"Roles requires experts to be an even integer >= 4, got experts={self.experts}"
            )
        if self.rule != "soft":
            raise ValueError(f"Roles requires rule='soft', got rule={self.rule!r}")

        self.correction = correction_v
        self.partition = partition_v
        self.mix = mix_v

    def _correction_input(
        self, X: torch.Tensor, C: torch.Tensor, P: torch.Tensor
    ) -> torch.Tensor:
        if self.correction == "state":
            return X
        if self.correction == "same":
            return P
        # self.correction == "product"
        return X * torch.tanh(_rms_norm_no_param(C))

    def _compute_inside_router(
        self, X: torch.Tensor, C: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = X.shape
        device = X.device
        E = self.experts
        half = E // 2

        P = self._route_input(X, C)
        S = self._correction_input(X, C, P)
        router_dtype = (
            torch.float64
            if (P.dtype == torch.float64 and S.dtype == torch.float64)
            else torch.float32
        )

        with _disable_autocast(device):
            p_in = P.to(dtype=router_dtype)
            s_in = S.to(dtype=router_dtype)
            w_first, w_second = self.router_out.weight.to(dtype=router_dtype).chunk(
                2, dim=0
            )
            scores_first = F.linear(p_in, w_first)  # [B, T, E/2]
            scores_second = F.linear(s_in, w_second)  # [B, T, E/2]
            scores = torch.cat((scores_first, scores_second), dim=-1)  # [B, T, E]

            if self.balance == "bal":
                select_logits = scores + self.balance_bias.to(dtype=router_dtype)
            else:
                select_logits = scores

            if self.partition == "both":
                idx1 = torch.topk(
                    select_logits[..., :half], k=1, dim=-1, largest=True, sorted=False
                ).indices
                idx2 = (
                    torch.topk(
                        select_logits[..., half:],
                        k=1,
                        dim=-1,
                        largest=True,
                        sorted=False,
                    ).indices
                    + half
                )
                top_idx = torch.cat((idx1, idx2), dim=-1)  # [B, T, 2]
                probs = 0.5 * torch.cat(
                    (
                        F.softmax(scores_first, dim=-1),
                        F.softmax(scores_second, dim=-1),
                    ),
                    dim=-1,
                )
            else:  # self.partition == "free"
                top_idx = torch.topk(
                    select_logits, k=2, dim=-1, largest=True, sorted=False
                ).indices
                probs = F.softmax(scores, dim=-1)

            p = probs.mean(dim=(0, 1))

            # Weights use raw (unbalanced) scores of the two selected experts
            z = torch.gather(scores, dim=-1, index=top_idx)  # [B, T, 2]
            if self.mix == "pair":
                top_weights = F.softmax(z, dim=-1)
            else:  # self.mix == "sigmoid"
                top_weights = torch.sigmoid(z)

            weights = torch.zeros_like(scores).scatter(
                dim=-1, index=top_idx, src=top_weights
            )

            with torch.no_grad():
                selected = torch.zeros_like(scores)
                selected.scatter_(-1, top_idx, 1.0)
                loads = selected.sum(dim=(0, 1)) / float(B * T * self.topk)

            aux = float(E) * (loads.detach() * p).sum()
            return weights, scores, aux, loads

    def forward(
        self,
        x: torch.Tensor,
        last: bool = False,
        trace: bool = False,
        override: Optional[Dict[str, torch.Tensor]] = None,
        parts: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if not isinstance(trace, bool):
            raise TypeError(f"trace must be a bool, got {type(trace).__name__}")
        if not isinstance(parts, bool):
            raise TypeError(f"parts must be a bool, got {type(parts).__name__}")
        if parts and not trace:
            raise ValueError("parts=True is only allowed when trace=True")

        out = super().forward(x, last=last, trace=trace, override=override)

        if trace:
            X = (
                out["expert_input"]
                if self.use == "state"
                else self.dec_moe_norm(out["attention"])
            )
            C = out["coarse"]
            C_route = (
                C
                if (override is None or "route_coarse" not in override)
                else override["route_coarse"].to(dtype=C.dtype)
            )
            out["correction_input"] = self._correction_input(
                X, C_route, out["route_input"]
            )

            if parts:
                expert_in = out["expert_input"]
                weights = out["weights"]
                B, T, _ = expert_in.shape
                half = self.experts // 2
                n_tokens = B * T
                x_exp = expert_in.reshape(n_tokens, self.dim).unsqueeze(0).expand(
                    self.experts, n_tokens, self.dim
                )
                h_exp = F.gelu(torch.bmm(x_exp, self.expert_w1))
                y_exp = torch.bmm(h_exp, self.expert_w2).transpose(0, 1).reshape(
                    B, T, self.experts, self.dim
                )
                weighted = y_exp * weights.to(dtype=y_exp.dtype).unsqueeze(-1)
                out["first_delta"] = weighted[:, :, :half, :].sum(dim=-2)
                out["second_delta"] = weighted[:, :, half:, :].sum(dim=-2)

        return out
