from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from .cross import Cross
    from .pyramid import _check_choice, _rms_norm_no_param
except ImportError:
    from cross import Cross
    from pyramid import _check_choice, _rms_norm_no_param

__all__ = ["SplitGate"]

_CONDITION_MODES = frozenset({"coarse", "state", "content", "nested", "product"})
_GATE_MODES = frozenset({"silu", "tanh", "shift", "top"})


class SplitGate(Cross):
    """Cross variant splitting each expert FFN into a plain GeLU part and a context-gated part at fixed MACs/params."""

    def __init__(
        self,
        *args,
        condition: str = "coarse",
        gate: str = "silu",
        plain_width: Optional[int] = None,
        **kwargs,
    ):
        condition_v = _check_choice(condition, "condition", _CONDITION_MODES)
        gate_v = _check_choice(gate, "gate", _GATE_MODES)
        if plain_width is not None:
            if isinstance(plain_width, bool) or not isinstance(plain_width, int):
                raise TypeError(
                    f"plain_width must be an int (not bool) or None, "
                    f"got {type(plain_width).__name__}"
                )

        super().__init__(*args, **kwargs)

        if self.site != "after":
            raise ValueError(
                f"SplitGate requires site='after', got site={self.site!r}"
            )
        if self.use not in ("read", "state"):
            raise ValueError(
                f"SplitGate requires use in ('read', 'state'), got use={self.use!r}"
            )

        H = self.hidden
        a = H // 2 if plain_width is None else plain_width
        if a < 0 or a >= H:
            raise ValueError(
                f"plain_width must satisfy 0 <= plain_width < hidden ({H}), got {a}"
            )
        rem = H - a
        if rem % 3 != 0:
            raise ValueError(
                f"hidden - plain_width ({H} - {a} = {rem}) must be divisible by 3"
            )
        b = (2 * rem) // 3
        if gate_v == "top" and b % 4 != 0:
            raise ValueError(
                f"gate='top' requires gated width b=2*(hidden-plain_width)//3 ({b}) "
                f"to be divisible by 4"
            )

        self.condition = condition_v
        self.gate = gate_v
        self.plain_width = a
        self.gated_width = b

    def _gate_condition(
        self, X: torch.Tensor, C_route: torch.Tensor, expert_in: torch.Tensor
    ) -> torch.Tensor:
        if self.condition == "coarse":
            return _rms_norm_no_param(C_route)
        if self.condition == "state":
            return X
        if self.condition == "content":
            return expert_in
        if self.condition == "nested":
            return (X + _rms_norm_no_param(C_route)) * (1.0 / math.sqrt(2.0))
        # self.condition == "product"
        return X * torch.tanh(_rms_norm_no_param(C_route))

    def _apply_gate(self, g: torch.Tensor) -> torch.Tensor:
        if self.gate == "silu":
            return F.silu(g)
        if self.gate == "tanh":
            return torch.tanh(g)
        if self.gate == "shift":
            return 1.0 + torch.tanh(g)
        # self.gate == "top": rank by raw g, keep silu(g) for top b//4, zero the rest
        k_top = self.gated_width // 4
        with torch.no_grad():
            idx = torch.topk(
                g, k=k_top, dim=-1, largest=True, sorted=False
            ).indices
            mask = torch.zeros(g.shape, dtype=torch.bool, device=g.device)
            mask.scatter_(-1, idx, True)
        return torch.where(mask, F.silu(g), g.new_zeros(()))

    def _compute_split_deltas(
        self,
        expert_in: torch.Tensor,
        cond: torch.Tensor,
        weights: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = expert_in.shape
        E = self.experts
        a = self.plain_width
        b = self.gated_width
        n_tokens = B * T

        Wi = self.expert_w1  # [E, D, H]
        Wo = self.expert_w2  # [E, H, D]
        r_exp = expert_in.reshape(n_tokens, D).unsqueeze(0).expand(E, n_tokens, D)
        p_exp = cond.reshape(n_tokens, D).unsqueeze(0).expand(E, n_tokens, D)

        # Gated correction branch B:
        # V = R @ Wi[:, :, a:a+b]; Wg = cat(Wi[:, :, a+b:], Wo[:, a+b:, :].T) -> [E, D, b]
        V = torch.bmm(r_exp, Wi[:, :, a : a + b])
        Wg = torch.cat(
            (Wi[:, :, a + b :], Wo[:, a + b :, :].transpose(1, 2)), dim=-1
        )
        G = torch.bmm(p_exp, Wg)
        B_exp = torch.bmm(V * self._apply_gate(G), Wo[:, a : a + b, :])
        B_bt = B_exp.transpose(0, 1).reshape(B, T, E, D)
        w_cast = weights.to(dtype=B_bt.dtype).unsqueeze(-1)
        gated_delta = (B_bt * w_cast).sum(dim=-2)

        if a == 0:
            plain_delta = torch.zeros_like(gated_delta)
        else:
            H_plain = F.gelu(torch.bmm(r_exp, Wi[:, :, :a]))
            A_exp = torch.bmm(H_plain, Wo[:, :a, :])
            A_bt = A_exp.transpose(0, 1).reshape(B, T, E, D)
            plain_delta = (A_bt * w_cast).sum(dim=-2)

        return plain_delta, gated_delta

    def _run_cross_moe(
        self,
        X: torch.Tensor,
        C_route: torch.Tensor,
        expert_in: torch.Tensor,
        weights_ov: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        weights, scores, aux, loads = self._compute_inside_router(X, C_route)
        if weights_ov is not None:
            weights = weights_ov.to(dtype=weights.dtype)

        cond = self._gate_condition(X, C_route, expert_in)
        plain_delta, gated_delta = self._compute_split_deltas(expert_in, cond, weights)
        delta = gated_delta if self.plain_width == 0 else (plain_delta + gated_delta)
        return delta, weights, scores, aux, loads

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

        if parts:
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
            cond = self._gate_condition(X, C_route, out["expert_input"])
            plain_delta, gated_delta = self._compute_split_deltas(
                out["expert_input"], cond, out["weights"]
            )
            out["plain_delta"] = plain_delta
            out["gated_delta"] = gated_delta
            out["gate_input"] = cond

        return out
