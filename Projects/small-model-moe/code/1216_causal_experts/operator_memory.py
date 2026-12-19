"""Conditional linear-operator experts operating inside a shared low-dimensional token basis."""
from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Union

import torch
from torch import nn
import torch.nn.functional as F

try:
    from .queries import Queries, _LAG_WINDOW
    from .salient import _RMS_EPS, _to_disable_set
except ImportError:
    try:
        from queries import Queries, _LAG_WINDOW
        from salient import _RMS_EPS, _to_disable_set
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from queries import Queries, _LAG_WINDOW
        from salient import _RMS_EPS, _to_disable_set

_VALID_WRITES = ("flat", "sig", "post", "gated")
_VALID_QUERIES = ("base", "diff", "local", "both")
_VALID_INITS = ("unit", "free", "fixed")
_VALID_SUBS = ("dense", "gridpast1", "gridpast")
_OPERATOR_SCALE = 2.0


def _parse_operator_arm(arm: str) -> tuple[str, str, str, int, int, str]:
    if not isinstance(arm, str):
        raise TypeError(f"arm must be a str, got {type(arm).__name__}")
    parts = arm.split("_")
    if len(parts) != 7 or parts[0] != "operator":
        raise ValueError(
            "arm must match 'operator_{WRITE}_{QUERY}_{INIT}_{E}_{K}_{SUB}', "
            f"got {arm!r}"
        )
    write_mode, query_mode, init_mode, e_str, k_str, sub = (
        parts[1],
        parts[2],
        parts[3],
        parts[4],
        parts[5],
        parts[6],
    )
    if write_mode not in _VALID_WRITES:
        raise ValueError(f"WRITE must be one of {_VALID_WRITES}, got {write_mode!r}")
    if query_mode not in _VALID_QUERIES:
        raise ValueError(f"QUERY must be one of {_VALID_QUERIES}, got {query_mode!r}")
    if init_mode not in _VALID_INITS:
        raise ValueError(f"INIT must be one of {_VALID_INITS}, got {init_mode!r}")
    if not e_str.isdigit() or e_str.startswith("0"):
        raise ValueError(f"E must be a positive integer, got {e_str!r}")
    if not k_str.isdigit() or k_str.startswith("0"):
        raise ValueError(f"K must be a positive integer, got {k_str!r}")
    if sub not in _VALID_SUBS:
        raise ValueError(f"SUB must be one of {_VALID_SUBS}, got {sub!r}")
    return write_mode, query_mode, init_mode, int(e_str), int(k_str), sub


class OperatorMemory(Queries):
    """Shared-coordinate conditional operator memory with a single K->V readout projection.

    Replaces the ``[E, K, V]`` per-expert vocabulary tables of ``Queries`` with
    ``E`` small ``K x K`` operators ``operator_a`` inside the shared ``U = salient_u``
    ``[V, K]`` token coordinate space:
        ``revise(z, u, r) = z + 2 * (sum_e r[..., 1 + e] * (u @ A_e)) @ U.T``.
    """

    def __init__(self, arm: str, **kw) -> None:
        write_mode, query_mode, init_mode, experts, dim_k, sub = _parse_operator_arm(arm)
        parent_write = "sig" if write_mode in ("sig", "gated") else "flat"
        parent_query = "diff" if query_mode == "both" else query_mode
        super().__init__(
            f"queries_{parent_write}_{parent_query}_{experts}_{dim_k}_{sub}",
            **kw,
        )
        # Remove unused [E, K, V] readout parameter inherited from Salient/Queries.
        del self.salient_b

        self.arm = arm
        self.operator_write = write_mode
        self.operator_query = query_mode
        self.operator_init = init_mode

        if query_mode == "both":
            self.operator_both = nn.Linear(self.dim, experts, bias=True)
            with torch.no_grad():
                self.operator_both.weight.zero_()
                self.operator_both.bias.zero_()
        else:
            self.operator_both = None

        eye = torch.eye(dim_k, dtype=torch.float32).unsqueeze(0).expand(experts, dim_k, dim_k)
        if init_mode == "unit":
            a_init = eye.clone() + torch.randn(experts, dim_k, dim_k) * (
                0.05 / math.sqrt(dim_k)
            )
            self.operator_a = nn.Parameter(a_init)
        elif init_mode == "free":
            a_init = torch.randn(experts, dim_k, dim_k) * (1.0 / math.sqrt(dim_k))
            self.operator_a = nn.Parameter(a_init)
        else:  # "fixed"
            self.register_buffer("operator_a", eye.clone())

    def _read_route(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        common: tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
        disable_set: set[str],
    ) -> torch.Tensor:
        if self.operator_query != "both":
            return super()._read_route(h, x, common, disable_set)

        assert self.query_q is not None and self.query_k is not None
        assert self.operator_both is not None

        logits = self.salient_w(h).float()
        c = torch.sigmoid(-logits[..., :1] + math.log(self.salient_experts))

        q_x = F.embedding(x, self.query_q).float()  # [B, T, E]
        if x.shape[1] > 1:
            p_prev = common[0][:, :-1, :].detach().exp()
            expected_q = torch.matmul(
                p_prev.to(dtype=self.query_q.dtype), self.query_q
            ).float()
            u_tok = torch.cat([q_x[:, :1, :], q_x[:, 1:, :] - expected_q], dim=1)
        else:
            u_tok = q_x

        u_pad = F.pad(u_tok, (0, 0, _LAG_WINDOW - 1, 0))
        k_rev = self.query_k.float().flip(0)
        z_q = (u_pad.unfold(1, _LAG_WINDOW, 1) * k_rev).sum(dim=-1)
        q = (8.0 * z_q + self.operator_both(h).float()).softmax(dim=-1)
        return torch.cat([1.0 - c, c * q], dim=-1)

    def revise(
        self,
        z: torch.Tensor,
        u: torch.Tensor,
        r: torch.Tensor,
    ) -> torch.Tensor:
        """Return revised logits z + 2 * (sum_e r[..., 1+e] * (u @ A_e)) @ U.T for 2D/3D inputs."""
        if z.ndim not in (2, 3):
            raise ValueError(f"z must have shape [B, V] or [B, T, V], got {tuple(z.shape)}")
        if z.shape[-1] != self.vocab:
            raise ValueError(f"z last dim must be vocab ({self.vocab}), got {z.shape[-1]}")
        lead = z.shape[:-1]
        dim_k = self.salient_dim
        experts = self.salient_experts
        if u.shape != (*lead, dim_k):
            raise ValueError(f"u must have shape {(*lead, dim_k)}, got {tuple(u.shape)}")
        if r.shape != (*lead, experts + 1):
            raise ValueError(
                f"r must have shape {(*lead, experts + 1)}, got {tuple(r.shape)}"
            )

        # Apply all E KxK operators in one [..., K] @ [K, E*K] matmul without [..., E, K, K] or [..., E, V].
        a_mat = self.operator_a.permute(1, 0, 2).reshape(dim_k, experts * dim_k)
        proj = torch.matmul(u.float().to(dtype=a_mat.dtype), a_mat).float()
        mixed = (proj.reshape(*lead, experts, dim_k) * r[..., 1:, None].float()).sum(dim=-2)
        delta = _OPERATOR_SCALE * torch.matmul(
            mixed.to(dtype=self.salient_u.dtype), self.salient_u.T
        ).float()
        return z.float() + delta

    def build_state(self, D: torch.Tensor, u: torch.Tensor, disable_set: set[str]) -> torch.Tensor:
        # Keep precisely the original state when no predictive dictionary is used.
        return u

    def route_writes(self, D: torch.Tensor, u: torch.Tensor, h: torch.Tensor, x: torch.Tensor,
                     disable_set: set[str]) -> torch.Tensor:
        """Override only the shared-to-expert read state. The baseline is independent of h and x."""
        return self.build_state(D, u, disable_set)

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

        wmode = self.operator_write
        plain = "plainwrite" in disable_set
        use_error = (wmode in ("post", "gated")) and not plain and ("noerror" not in disable_set)
        use_gamma = (wmode in ("post", "gated")) and not plain
        use_sig = (wmode in ("sig", "gated")) and not plain and ("nosig" not in disable_set)

        need_gamma = return_traces or use_gamma or hasattr(self, "shared_grouped")
        need_excess = return_traces or use_sig or hasattr(self, "innovation")
        need_p_prev = (seq_len > 1) and (need_excess or use_error)

        prev_lp: Optional[torch.Tensor] = None
        p_prev: Optional[torch.Tensor] = None
        if need_p_prev:
            prev_lp = lp[:, :-1, :].detach()
            p_prev = prev_lp.exp()

        gamma: Optional[torch.Tensor] = None
        if need_gamma:
            gamma = self._public_posterior(common, x)

        excess: Optional[torch.Tensor] = None
        if need_excess:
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

        if plain or wmode == "flat":
            weight = torch.ones((bsz, seq_len), dtype=torch.float32, device=x.device)
        elif wmode == "sig":
            if use_sig:
                assert self.query_write_a is not None and self.query_write_b is not None
                assert excess is not None
                weight = 2.0 * torch.sigmoid(
                    4.0 * (self.query_write_a.float() * excess + self.query_write_b.float())
                )
            else:
                weight = torch.ones((bsz, seq_len), dtype=torch.float32, device=x.device)
        elif wmode == "post":
            assert gamma is not None
            weight = gamma
        else:  # "gated"
            assert gamma is not None
            if use_sig and seq_len > 1:
                assert self.query_write_a is not None and self.query_write_b is not None
                assert excess is not None
                sig_tail = 2.0 * torch.sigmoid(
                    4.0
                    * (
                        self.query_write_a.float() * excess[:, 1:]
                        + self.query_write_b.float()
                    )
                )
                weight = torch.cat([gamma[:, :1], gamma[:, 1:] * sig_tail], dim=1)
            else:
                weight = gamma

        u_x = F.embedding(x, self.salient_u).float()  # [B, T, K] FP32
        if use_error and seq_len > 1:
            assert p_prev is not None
            expected = torch.matmul(
                p_prev.to(dtype=self.salient_u.dtype), self.salient_u
            ).float()
            vec = torch.cat([u_x[:, :1, :], u_x[:, 1:, :] - expected], dim=1)
        else:
            vec = u_x

        unscaled_error = vec
        if hasattr(self, 'innovation'):
            weight, vec = self.innovation(weight, vec, u_x, gamma, excess, disable_set)
        D = weight.unsqueeze(-1) * vec
        S = torch.cumsum(D, dim=1)
        u = S * torch.rsqrt(S.pow(2).mean(dim=-1, keepdim=True) + _RMS_EPS)

        if hasattr(self,"shared_grouped"):
            u, combined_info = self.shared_grouped(h,self.tok_emb(x),unscaled_error,gamma,excess,u,disable_set)
        else:
            u = self.route_writes(D, u, h, x, disable_set)
        if hasattr(self, "inspected_read"):
            r = self.inspected_read(h, x, common, u, disable_set)
        else:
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
        if hasattr(self,"allocation"):
            revised, allocation = self.allocation(x,h,common,revised,disable_set)

        if return_traces:
            info: dict[str, Any] = dict(
                r=r,
                u=u,
                weight=weight,
                gamma=gamma,
                excess=excess,
            )
            if hasattr(self,"allocation"):
                info["allocation"] = allocation
            if hasattr(self,"shared_grouped"):
                info["combined"] = combined_info
            return common, revised, info
        return revised
