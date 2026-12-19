"""Query-dependent causal prefix error selection on top of Associative."""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

try:
    from .associative import Associative, _VALID_KEYS, _VALID_SUBS, _VALID_WRITES
except ImportError:
    try:
        from associative import Associative, _VALID_KEYS, _VALID_SUBS, _VALID_WRITES
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from associative import Associative, _VALID_KEYS, _VALID_SUBS, _VALID_WRITES

_VALID_HISTS: tuple[str, ...] = ("query", "fixed", "shared", "mirror")
_VALID_RECALL_POOLS: tuple[str, ...] = ("center", "raw")
_VALID_READS: tuple[str, ...] = ("soft", "flat", "linear", "sphere")
_VALID_EXPERTS: tuple[str, ...] = ("1", "2", "4", "8", "16")
_VALID_HEAD_DIMS: tuple[str, ...] = ("4", "8", "16", "32", "64")
_SPHERE_EPS: float = 1e-4
_READ_CONTRAST_SCALE: float = 1.5


def parse_recall_arm(
    arm: str,
) -> tuple[str, str, str, str, str, int, int, int, str]:
    """Parse ``recall_{write}_{key}_{hist}_{pool}_{read}_{E}_{K}_{D}_{sub}``."""
    if not isinstance(arm, str):
        raise TypeError(f"arm must be a str, got {type(arm).__name__}")
    parts = arm.split("_")
    if len(parts) != 10 or parts[0] != "recall":
        raise ValueError(
            "arm must match "
            "'recall_{write}_{key}_{hist}_{pool}_{read}_{E}_{K}_{D}_{sub}', "
            f"got {arm!r}"
        )
    _, write_mode, key_mode, hist_mode, pool_mode, read_mode, e_str, k_str, d_str, sub = parts
    if write_mode not in _VALID_WRITES:
        raise ValueError(f"write must be one of {_VALID_WRITES}, got {write_mode!r}")
    if key_mode not in _VALID_KEYS:
        raise ValueError(f"key must be one of {_VALID_KEYS}, got {key_mode!r}")
    if hist_mode not in _VALID_HISTS:
        raise ValueError(f"hist must be one of {_VALID_HISTS}, got {hist_mode!r}")
    if pool_mode not in _VALID_RECALL_POOLS:
        raise ValueError(f"pool must be one of {_VALID_RECALL_POOLS}, got {pool_mode!r}")
    if read_mode not in _VALID_READS:
        raise ValueError(f"read must be one of {_VALID_READS}, got {read_mode!r}")
    if e_str not in _VALID_EXPERTS:
        raise ValueError(f"E must be one of {_VALID_EXPERTS}, got {e_str!r}")
    if not k_str.isdigit() or k_str.startswith("0"):
        raise ValueError(f"K must be a positive integer, got {k_str!r}")
    if d_str not in _VALID_HEAD_DIMS:
        raise ValueError(f"D must be one of {_VALID_HEAD_DIMS}, got {d_str!r}")
    if sub not in _VALID_SUBS:
        raise ValueError(f"sub must be one of {_VALID_SUBS}, got {sub!r}")
    return (
        write_mode,
        key_mode,
        hist_mode,
        pool_mode,
        read_mode,
        int(e_str),
        int(k_str),
        int(d_str),
        sub,
    )


class Recall(Associative):
    """Associative memory with query-conditioned causal attention over prefix errors ``D``.

    Reuses ``Associative`` initialization for backbone, ``study_u``, ``study_w``,
    ``assoc_knet``, ``assoc_qnet``, ``assoc_b``, and ``assoc_beta``, and adds two
    ``dim -> E * D`` projections (``recall_qproj``, ``recall_kproj``) to score historical
    errors causally per expert without materializing ``[B, E, T, T, K]``.
    """

    def __init__(self, arm: str, **kw) -> None:
        (
            write_mode,
            key_mode,
            hist_mode,
            pool_mode,
            read_mode,
            experts,
            dim_k,
            head_dim,
            sub,
        ) = parse_recall_arm(arm)
        super().__init__(
            f"assoc_{write_mode}_{key_mode}_{pool_mode}_{experts}_{dim_k}_{sub}",
            _min_experts=1,
            **kw,
        )
        self.arm = arm
        self.recall_hist = hist_mode
        self.recall_read = read_mode
        self.recall_head_dim = head_dim

        self.recall_qproj = nn.Linear(self.dim, experts * head_dim, bias=True)
        self.recall_kproj = nn.Linear(self.dim, experts * head_dim, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.recall_qproj.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.recall_qproj.bias, mean=0.0, std=0.25)
            nn.init.normal_(self.recall_kproj.weight, mean=0.0, std=0.02)
            self.recall_kproj.bias.zero_()

    def recall_fit(
        self,
        h: torch.Tensor,
        key_in: torch.Tensor,
        k_logits: torch.Tensor,
        q: torch.Tensor,
        D: torch.Tensor,
        disable_set: set[str],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute FP32 ``(T_mat [B, T, E, K], q [B, T, E], attention [B, E, T, T])``."""
        bsz, seq_len, _ = h.shape
        experts = self.assoc_experts
        head_dim = self.recall_head_dim
        dim_k = self.assoc_dim
        device = h.device

        with torch.amp.autocast(device_type=device.type, enabled=False):
            h_f = h.float()
            key_f = key_in.float()
            d_f = D.float()

            use_fixed = (self.recall_hist == "fixed") or ("fixedhistory" in disable_set)
            h_q_in = torch.zeros_like(h_f) if use_fixed else h_f
            q_proj = F.linear(
                h_q_in,
                self.recall_qproj.weight.float(),
                self.recall_qproj.bias.float(),
            ).view(bsz, seq_len, experts, head_dim).transpose(1, 2)  # [B, E, T, D]
            k_proj = F.linear(
                key_f,
                self.recall_kproj.weight.float(),
                self.recall_kproj.bias.float(),
            ).view(bsz, seq_len, experts, head_dim).transpose(1, 2)  # [B, E, T, D]

            # s[b, e, t, i] = k_logits[b, i, e] + dot(Q[b, t, e], K[b, i, e]) / sqrt(D).
            dots = torch.matmul(q_proj, k_proj.transpose(-2, -1)) * (
                1.0 / math.sqrt(head_dim)
            )
            scores = dots + k_logits.float().transpose(1, 2).unsqueeze(-2)  # [B, E, T, T]

            if self.recall_hist == "shared" or "sharehistory" in disable_set:
                scores = scores.mean(dim=1, keepdim=True).expand_as(scores)
            if self.recall_hist == "mirror":
                scores = scores.flip(dims=(1,))
            if "equalwrite" in disable_set:
                scores = scores * 0.0
            if "rollwrite" in disable_set:
                scores = torch.roll(scores, shifts=1, dims=1)

            future_mask = torch.triu(
                torch.ones((seq_len, seq_len), dtype=torch.bool, device=device),
                diagonal=1,
            )
            attention = scores.masked_fill(
                future_mask.view(1, 1, seq_len, seq_len), float("-inf")
            ).softmax(dim=-1)  # [B, E, T, T] FP32

            # Scale by (t + 1) and apply center directly on attention weights so t=0 is exact 0
            # (and equalwrite + center is strictly 0 at all t without (t+1)/(t+1) rounding noise)
            # while accumulating across K in a single FP32 bmm without [B, E, T, T, K].
            counts = torch.arange(1, seq_len + 1, dtype=torch.float32, device=device).view(
                1, 1, seq_len, 1
            )
            if self.assoc_pool == "center":
                if "equalwrite" in disable_set:
                    eff_weights = attention * 0.0
                else:
                    causal_ones = (~future_mask).to(dtype=torch.float32).view(
                        1, 1, seq_len, seq_len
                    )
                    eff_weights = counts * attention - causal_ones
            else:  # "raw"
                eff_weights = counts * attention

            t_flat = torch.bmm(
                eff_weights.reshape(bsz, experts * seq_len, seq_len), d_f
            )  # [B, E * T, K] FP32
            T_mat = t_flat.view(bsz, experts, seq_len, dim_k).transpose(1, 2)  # [B, T, E, K]

            # Readout weights q: super already applied equalread/rollread for "soft".
            read_mode = self.recall_read
            if read_mode == "soft":
                q_out = q.float()
            elif read_mode == "flat":
                q_out = q.float() * 0.0 + (1.0 / float(experts))
            else:  # "linear" or "sphere"
                q_logits = F.linear(
                    h_f,
                    self.assoc_qnet.weight.float(),
                    self.assoc_qnet.bias.float(),
                )
                z = q_logits - q_logits.mean(dim=-1, keepdim=True)
                if read_mode == "sphere":
                    z = z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + _SPHERE_EPS)
                q_out = (1.0 + _READ_CONTRAST_SCALE * z) / float(experts)
                if "equalread" in disable_set:
                    q_out = q_out * 0.0 + (1.0 / float(experts))
                if "rollread" in disable_set:
                    q_out = torch.roll(q_out, shifts=1, dims=-1)

            return T_mat, q_out, attention
