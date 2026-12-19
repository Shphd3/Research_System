"""Per-expert learned write-gate registers operating in a shared low-dimensional token basis."""
from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Union

import torch
from torch import nn
import torch.nn.functional as F

try:
    from .operator_memory import OperatorMemory, _OPERATOR_SCALE
    from .salient import _RMS_EPS, _to_disable_set
except ImportError:
    try:
        from operator_memory import OperatorMemory, _OPERATOR_SCALE
        from salient import _RMS_EPS, _to_disable_set
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from operator_memory import OperatorMemory, _OPERATOR_SCALE
        from salient import _RMS_EPS, _to_disable_set

_VALID_WRITES = ("sig", "gated")
_VALID_QUERIES = ("diff", "both", "local")
_VALID_INITS = ("zero", "spread", "positive")
_VALID_SUBS = ("gridpast1", "dense", "gridpast")


def _parse_register_arm(arm: str) -> tuple[str, str, str, int, int, str]:
    if not isinstance(arm, str):
        raise TypeError(f"arm must be a str, got {type(arm).__name__}")
    parts = arm.split("_")
    if len(parts) != 7 or parts[0] != "registers":
        raise ValueError(
            "arm must match 'registers_{WRITE}_{QUERY}_{INIT}_{E}_{K}_{SUB}', "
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


class RegisterMemory(OperatorMemory):
    """Per-expert causal write registers with shared basis U and batched operator readout.

    Extends ``OperatorMemory`` (with ``INIT='unit'``) by replacing the shared scalar
    write-gate parameters ``query_write_a, query_write_b`` with per-expert vectors of
    length ``E``. Each expert ``e`` maintains its own causal running sum
    ``S_{t,e} = sum_{i<=t} w_{i,e} * v_i`` and independent RMSNorm ``u_{t,e}``,
    read out via ``z' = z + 2 * (sum_e r[..., e + 1] * (u_e @ A_e)) @ U.T``.
    """

    def __init__(self, arm: str, **kw) -> None:
        write_mode, query_mode, init_mode, experts, dim_k, sub = _parse_register_arm(arm)
        super().__init__(
            f"operator_{write_mode}_{query_mode}_unit_{experts}_{dim_k}_{sub}",
            **kw,
        )
        self.arm = arm
        self.register_init = init_mode

        if init_mode == "zero":
            a_init = torch.zeros(experts, dtype=torch.float32)
        elif init_mode == "spread":
            a_init = (
                torch.linspace(-0.2, 0.2, experts, dtype=torch.float32)
                if experts > 1
                else torch.zeros(1, dtype=torch.float32)
            )
        else:  # "positive"
            a_init = torch.full((experts,), 0.2, dtype=torch.float32)

        self.query_write_a = nn.Parameter(a_init)
        self.query_write_b = nn.Parameter(torch.zeros(experts, dtype=torch.float32))

    def revise(
        self,
        z: torch.Tensor,
        u: torch.Tensor,
        r: torch.Tensor,
    ) -> torch.Tensor:
        """Return revised logits z + 2 * (sum_e r[..., 1+e] * (u_e @ A_e)) @ U.T.

        Supports ``z`` of shape ``[B, V]`` or ``[B, T, V]``, ``u`` of shape
        ``[..., E, K]``, and ``r`` of shape ``[..., E + 1]``.
        """
        if z.ndim not in (2, 3):
            raise ValueError(f"z must have shape [B, V] or [B, T, V], got {tuple(z.shape)}")
        if z.shape[-1] != self.vocab:
            raise ValueError(f"z last dim must be vocab ({self.vocab}), got {z.shape[-1]}")
        lead = z.shape[:-1]
        experts = self.salient_experts
        dim_k = self.salient_dim
        if u.shape != (*lead, experts, dim_k):
            raise ValueError(
                f"u must have shape {(*lead, experts, dim_k)}, got {tuple(u.shape)}"
            )
        if r.shape != (*lead, experts + 1):
            raise ValueError(
                f"r must have shape {(*lead, experts + 1)}, got {tuple(r.shape)}"
            )

        n_lead = math.prod(lead)
        if n_lead == 0:
            return z.float().clone()

        # Batched [E, N, K] @ [E, K, K] -> [E, N, K] without [..., E, V] or [..., E, K, K].
        a_mat = self.operator_a  # [E, K, K]
        u_flat = u.float().reshape(n_lead, experts, dim_k).transpose(0, 1)
        proj = torch.bmm(u_flat.to(dtype=a_mat.dtype), a_mat).float()
        proj = proj.transpose(0, 1).reshape(*lead, experts, dim_k)

        mixed = (proj * r[..., 1:, None].float()).sum(dim=-2)  # [..., K] FP32
        delta = _OPERATOR_SCALE * torch.matmul(
            mixed.to(dtype=self.salient_u.dtype), self.salient_u.T
        ).float()
        return z.float() + delta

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
                return common, common, dict(
                    r=None,
                    u=None,
                    weight=None,
                    write_by_expert=None,
                    gamma=None,
                    excess=None,
                )
            return common

        wmode = self.operator_write
        experts = self.salient_experts
        plain = "plainwrite" in disable_set
        use_error = (wmode == "gated") and not plain and ("noerror" not in disable_set)
        use_gamma = (wmode == "gated") and not plain
        use_sig = not plain and ("nosig" not in disable_set)

        need_gamma = return_traces or use_gamma
        need_excess = return_traces or use_sig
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

        if plain:
            w_exp = torch.ones((bsz, seq_len, experts), dtype=torch.float32, device=x.device)
        elif wmode == "sig":
            if use_sig:
                assert excess is not None
                a = self.query_write_a.float()
                b = self.query_write_b.float()
                w_exp = 2.0 * torch.sigmoid(4.0 * (excess.unsqueeze(-1) * a + b))
            else:
                w_exp = torch.ones(
                    (bsz, seq_len, experts), dtype=torch.float32, device=x.device
                )
        else:  # "gated"
            assert gamma is not None
            gamma_exp = gamma.unsqueeze(-1).expand(bsz, seq_len, experts)
            if use_sig and seq_len > 1:
                assert excess is not None
                a = self.query_write_a.float()
                b = self.query_write_b.float()
                sig_tail = 2.0 * torch.sigmoid(
                    4.0 * (excess[:, 1:].unsqueeze(-1) * a + b)
                )
                w_exp = torch.cat([gamma_exp[:, :1, :], gamma_exp[:, 1:, :] * sig_tail], dim=1)
            else:
                w_exp = gamma_exp

        if "sharewrite" in disable_set:
            w_exp = w_exp.mean(dim=-1, keepdim=True).expand_as(w_exp)
        if "swapwrite" in disable_set:
            w_exp = torch.roll(w_exp, shifts=1, dims=-1)

        u_x = F.embedding(x, self.salient_u).float()  # [B, T, K] FP32
        if use_error and seq_len > 1:
            assert p_prev is not None
            expected = torch.matmul(
                p_prev.to(dtype=self.salient_u.dtype), self.salient_u
            ).float()
            vec = torch.cat([u_x[:, :1, :], u_x[:, 1:, :] - expected], dim=1)
        else:
            vec = u_x

        # Per-expert FP32 causal accumulation S_{t,e} = sum_{i<=t} w_{i,e} * v_i and RMSNorm over K.
        S = torch.cumsum(w_exp.unsqueeze(-1) * vec.unsqueeze(-2), dim=1)  # [B, T, E, K]
        u = S * torch.rsqrt(S.pow(2).mean(dim=-1, keepdim=True) + _RMS_EPS)  # [B, T, E, K]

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
                weight=w_exp.mean(dim=-1),
                write_by_expert=w_exp,
                gamma=gamma,
                excess=excess,
            )
            return common, revised, info
        return revised
