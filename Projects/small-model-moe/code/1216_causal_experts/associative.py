"""Context-routed associative prediction-error memory built on top of Study."""
from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Union

import torch
from torch import nn
import torch.nn.functional as F

try:
    from .study import Study, _RMS_EPS, _to_disable_set
except ImportError:
    try:
        from study import Study, _RMS_EPS, _to_disable_set
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from study import Study, _RMS_EPS, _to_disable_set

_VALID_WRITES = ("select", "post", "count")
_VALID_KEYS = ("prev", "both", "event")
_VALID_POOLS = ("center", "raw", "tied")
_VALID_SUBS = ("gridpast1", "gridpast", "dense")
_ASSOC_LOCAL_DISABLE = frozenset(
    {
        "study",
        "branch",
        "equalread",
        "rollread",
        "rollwrite",
        "equalwrite",
        "fixedhistory",
        "sharehistory",
        "exchange",
        "unweighted",
    }
)


def _rms_last(v: torch.Tensor) -> torch.Tensor:
    v_f = v.float()
    return v_f * torch.rsqrt(v_f.pow(2).mean(dim=-1, keepdim=True) + _RMS_EPS)


def _parse_assoc_arm(
    arm: str, min_experts: int = 2
) -> tuple[str, str, str, int, int, str]:
    if not isinstance(arm, str):
        raise TypeError(f"arm must be a str, got {type(arm).__name__}")
    parts = arm.split("_")
    if len(parts) != 7 or parts[0] != "assoc":
        raise ValueError(
            "arm must match 'assoc_{write}_{key}_{pool}_{E}_{K}_{sub}', "
            f"got {arm!r}"
        )
    write_mode, key_mode, pool_mode, e_str, k_str, sub = (
        parts[1],
        parts[2],
        parts[3],
        parts[4],
        parts[5],
        parts[6],
    )
    if write_mode not in _VALID_WRITES:
        raise ValueError(f"write must be one of {_VALID_WRITES}, got {write_mode!r}")
    if key_mode not in _VALID_KEYS:
        raise ValueError(f"key must be one of {_VALID_KEYS}, got {key_mode!r}")
    if pool_mode not in _VALID_POOLS:
        raise ValueError(f"pool must be one of {_VALID_POOLS}, got {pool_mode!r}")
    if not e_str.isdigit() or e_str.startswith("0") or int(e_str) < min_experts:
        raise ValueError(f"E must be an integer >= {min_experts}, got {e_str!r}")
    if not k_str.isdigit() or k_str.startswith("0"):
        raise ValueError(f"K must be a positive integer, got {k_str!r}")
    if sub not in _VALID_SUBS:
        raise ValueError(f"sub must be one of {_VALID_SUBS}, got {sub!r}")
    return write_mode, key_mode, pool_mode, int(e_str), int(k_str), sub


class Associative(Study):
    """Associative prediction-error memory routing historical errors by pre-reveal context.

    Inherits ``Study(f'study_{write}_1_{K}_{sub}')`` for identical backbone, shared ``U``,
    scalar read gate ``r = 2 * sigmoid(study_w(h))``, and causal error stream ``D``.
    Adds an ``E``-slot associative branch with write keys ``k = E * softmax(Knet(key_in))``,
    read queries ``q = softmax(Qnet(h))``, pooled state ``T`` normalized jointly across
    ``(E, K)``, per-slot operators ``V_e = B_e RMS(T)_e`` (column-vector convention),
    and latent readout ``v = r * (u + beta * sum_e q_e V_e)`` projected once via ``U.T``.
    """

    def __init__(self, arm: str, *, _min_experts: int = 2, **kw) -> None:
        write_mode, key_mode, pool_mode, experts, dim_k, sub = _parse_assoc_arm(
            arm, min_experts=_min_experts
        )
        super().__init__(f"study_{write_mode}_1_{dim_k}_{sub}", **kw)
        self.arm = arm
        self.assoc_write = write_mode
        self.assoc_key = key_mode
        self.assoc_pool = pool_mode
        self.assoc_experts = experts
        self.assoc_dim = dim_k
        self.assoc_sub = sub

        self.assoc_knet = nn.Linear(self.dim, experts, bias=True)
        self.assoc_qnet = nn.Linear(self.dim, experts, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.assoc_knet.weight, mean=0.0, std=0.02)
            self.assoc_knet.bias.zero_()
            nn.init.normal_(self.assoc_qnet.weight, mean=0.0, std=0.02)
            self.assoc_qnet.bias.zero_()

        eye = torch.eye(dim_k, dtype=torch.float32).unsqueeze(0).expand(experts, dim_k, dim_k)
        b_init = 0.25 * eye + torch.randn(experts, dim_k, dim_k, dtype=torch.float32) * 0.02
        self.assoc_b = nn.Parameter(b_init)
        self.assoc_beta = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

    def revise(
        self,
        u: torch.Tensor,
        r: torch.Tensor,
        queries: torch.Tensor,
        values: torch.Tensor,
    ) -> torch.Tensor:
        """Compute final latent ``v = r * (u + beta * sum_e q_e V_e)`` with flexible leading dims."""
        if not isinstance(u, torch.Tensor) or not u.is_floating_point():
            raise TypeError("u must be a floating-point tensor")
        if u.ndim < 1 or u.shape[-1] != self.assoc_dim:
            raise ValueError(f"u must have shape [..., {self.assoc_dim}], got {tuple(u.shape)}")
        lead = u.shape[:-1]
        if r.shape != (*lead, 1):
            raise ValueError(f"r must have shape {(*lead, 1)}, got {tuple(r.shape)}")
        if queries.shape != (*lead, self.assoc_experts):
            raise ValueError(
                f"queries must have shape {(*lead, self.assoc_experts)}, got {tuple(queries.shape)}"
            )
        if values.shape != (*lead, self.assoc_experts, self.assoc_dim):
            raise ValueError(
                f"values must have shape {(*lead, self.assoc_experts, self.assoc_dim)}, "
                f"got {tuple(values.shape)}"
            )

        u_f = u.float()
        r_f = r.float()
        q_f = queries.float()
        v_f = values.float()
        mixed = (q_f.unsqueeze(-1) * v_f).sum(dim=-2)  # [..., K] FP32
        return r_f * (u_f + self.assoc_beta.float() * mixed)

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
            addr_disable = disable_set - _ASSOC_LOCAL_DISABLE
            common = (lp, *self.address(h, x, lp, addr_disable))
        else:
            common = (lp, None, None)

        bsz, seq_len = x.shape
        if "study" in disable_set or bsz == 0 or seq_len == 0:
            if return_traces:
                empty_info: dict[str, Any] = dict(
                    u=None,
                    r=None,
                    D=None,
                    gamma=None,
                    strength=None,
                    keys=None,
                    queries=None,
                    values=None,
                    delta=None,
                )
                if hasattr(self, "recall_fit"):
                    empty_info["attention"] = None
                return common, common, empty_info
            return common

        # 1. Exact Study(write, E=1, K, sub) causal error stream D, S, u, and scalar gate r.
        wmode = self.assoc_write
        u_x = F.embedding(x, self.study_u).float()  # [B, T, K] FP32
        gamma: Optional[torch.Tensor] = None
        strength: Optional[torch.Tensor] = None

        if wmode == "count":
            D = u_x
        else:
            gamma = self._public_posterior(common, x)
            if seq_len == 1:
                D = u_x
            else:
                p_prev = lp[:, :-1, :].detach().exp()
                expected = torch.matmul(
                    p_prev.to(dtype=self.study_u.dtype), self.study_u
                ).float()
                err = u_x[:, 1:, :] - expected
                if hasattr(self, "evidence_writes"):
                    unscaled = torch.cat([u_x[:, :1, :], err], dim=1)
                if wmode == "select":
                    with torch.no_grad():
                        prev = lp[:, :-1, :].detach()
                        observed = prev.gather(-1, x[:, 1:, None])
                        excess = (p_prev * prev).sum(-1, keepdim=True) - observed
                    strength = (
                        self.write_slope * (excess - self.write_threshold)
                    ).sigmoid()  # [B, T-1, 1]
                    if "unweighted" in disable_set:
                        strength = torch.ones_like(strength)
                    err = err * strength
                err = gamma[:, 1:].unsqueeze(-1) * err
                D = torch.cat([u_x[:, :1, :], err], dim=1)

        S = torch.cumsum(D, dim=1)  # [B, T, K] FP32
        u = _rms_last(S)  # [B, T, K] FP32
        r = 2.0 * torch.sigmoid(self.study_w(h).float())  # [B, T, 1] FP32

        # 2. Write keys k [B, T, E] and read queries q [B, T, E].
        key_mode = self.assoc_key
        if key_mode in ("prev", "both"):
            zero_h = torch.zeros((bsz, 1, self.dim), dtype=h.dtype, device=h.device)
            h_prev = torch.cat([zero_h, h[:, :-1, :]], dim=1) if seq_len > 1 else zero_h
        else:
            h_prev = None

        if key_mode == "prev":
            assert h_prev is not None
            key_in = h_prev
        elif key_mode == "event":
            key_in = _rms_last(self.tok_emb(x))
        else:  # "both"
            assert h_prev is not None
            key_in = (h_prev.float() + _rms_last(self.tok_emb(x))) / math.sqrt(2.0)

        k_logits = self.assoc_knet(key_in.to(dtype=self.assoc_knet.weight.dtype)).float()
        if hasattr(self, "context_features"):
            k, q = self.context_features(k_logits, self.assoc_qnet(h).float())
        else:
            k = float(self.assoc_experts) * k_logits.softmax(dim=-1)  # [B, T, E] FP32
            if hasattr(self, "split_heads"):
                q, global_q, selected = self.split_heads(h, disable_set)
            else:
                query_scores = self.assoc_qnet(h).float()
                q = query_scores.softmax(dim=-1)  # [B, T, E] FP32
                if hasattr(self, "evidence_writes"):
                    k, evidence = self.evidence_writes(
                        u_x, u_x if seq_len == 1 else unscaled, D, k, query_scores, disable_set
                    )

        if "equalwrite" in disable_set:
            k = torch.ones_like(k)
        if "rollwrite" in disable_set:
            k = torch.roll(k, shifts=1, dims=-1)
        if "equalread" in disable_set:
            q = torch.full_like(q, 1.0 / float(self.assoc_experts))
        if "rollread" in disable_set:
            q = torch.roll(q, shifts=1, dims=-1)

        # 3. Causal prefix pooling into T [B, T, E, K], joint RMS over (E, K), and B_e @ RMS(T)_e.
        pool = self.assoc_pool
        attention: Optional[torch.Tensor] = None
        if hasattr(self, "recall_fit"):
            T_mat, q, attention = self.recall_fit(h, key_in, k_logits, q, D, disable_set)
        elif hasattr(self, "context_fit"):
            T_mat, q = self.context_fit(k, q, D, disable_set)
        elif pool == "tied":
            T_mat = k.unsqueeze(-1) * S.unsqueeze(-2)  # [B, T, E, K]
        else:
            A_mat = torch.cumsum(k.unsqueeze(-1) * D.unsqueeze(-2), dim=1)  # [B, T, E, K]
            if pool == "raw":
                T_mat = A_mat
            else:  # "center"
                k_sum = torch.cumsum(k, dim=1)  # [B, T, E]
                denom = torch.arange(
                    1, seq_len + 1, dtype=torch.float32, device=x.device
                ).view(1, seq_len, 1)
                T_mat = A_mat - (k_sum / denom).unsqueeze(-1) * S.unsqueeze(-2)

        t_norm = T_mat * torch.rsqrt(
            T_mat.pow(2).mean(dim=(-2, -1), keepdim=True) + _RMS_EPS
        )  # [B, T, E, K] FP32

        if hasattr(self, "inspected_query"):
            q = self.inspected_query(h, t_norm, query_scores, disable_set)

        # Column-vector convention: V_{b,t,e} = B_e @ RMS(T)_{b,t,e} via batched bmm.
        experts = self.assoc_experts
        dim_k = self.assoc_dim
        n_lead = bsz * seq_len
        t_flat = t_norm.reshape(n_lead, experts, dim_k).transpose(0, 1)  # [E, N, K]
        b_t = self.assoc_b.transpose(-2, -1)  # [E, K_in, K_out]
        v_flat = torch.bmm(t_flat.to(dtype=b_t.dtype), b_t).float()  # [E, N, K]
        V = v_flat.transpose(0, 1).reshape(bsz, seq_len, experts, dim_k)  # [B, T, E, K] FP32

        if hasattr(self, "reroute_writes"):
            V, k, benefit = self.reroute_writes(common, x, D, u, r, q, V, k_logits, disable_set)

        if "exchange" in disable_set:
            u = torch.roll(u, shifts=1, dims=0)
            V = torch.roll(V, shifts=1, dims=0)

        # 4. Latent combination and single K -> V projection.
        if "branch" in disable_set:
            v = r * u  # Exact pure parent Study(write, E=1, K, sub) path.
        else:
            v = self.revise(u, r, q, V)

        vocab_delta = torch.matmul(v.to(dtype=self.study_u.dtype), self.study_u.T).float()
        scores = z + vocab_delta
        if hasattr(self, "discount"):
            scores, discount = self.discount(scores, x, h, self.study_u, D, gamma, strength, r, disable_set)
        lp_prime = scores.log_softmax(dim=-1)
        revised = (lp_prime, common[1], common[2])
        if hasattr(self,"allocation"):
            revised, allocation = self.allocation(x,h,common,revised,disable_set)

        if return_traces:
            info: dict[str, Any] = dict(
                u=u,
                r=r,
                D=D,
                gamma=gamma,
                strength=strength,
                keys=k,
                queries=q,
                values=V,
                delta=v,
            )
            if hasattr(self, "evidence_writes"):
                info["evidence"] = evidence
            if hasattr(self, "split_heads"):
                info.update(global_q=global_q, selected=selected)
            if hasattr(self, "reroute_writes"):
                info["credit"] = benefit
            if attention is not None:
                info["attention"] = attention
            if hasattr(self,"discount"):
                info["discount"] = discount
            if hasattr(self,"allocation"):
                info["allocation"] = allocation
            return common, revised, info
        return revised
