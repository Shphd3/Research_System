"""Group-wise Top-2 / parallel / pair / global / pooled / coarse SwiGLU MoE mixin on top of FairLayers."""
from __future__ import annotations

import math
from typing import Any, Callable, Optional

import torch
from torch import nn
import torch.nn.functional as F

try:
    from .fair_layers import FairLayers, _BAL_STEP, _NUM_EXPERTS, _TOP_K, _VALID_FEATURES
    from .model import SwiGLU
except ImportError:
    try:
        from fair_layers import FairLayers, _BAL_STEP, _NUM_EXPERTS, _TOP_K, _VALID_FEATURES
        from model import SwiGLU
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from fair_layers import FairLayers, _BAL_STEP, _NUM_EXPERTS, _TOP_K, _VALID_FEATURES
        from model import SwiGLU

_VALID_GROUPED_STYLES = ("top", "parallel", "pair", "global", "pooled", "coarse")
_VALID_GROUPED_BALANCES = ("raw", "bal", "aux")
_VALID_WEIGHTS = ("soft", "sig")


class GroupedLayers(FairLayers):
    """Encoder MoE mixin partitioning each active 4-expert FFN into G independent groups.

    Each of the ``G`` groups chooses 2 of 4 half-width/G experts (width ``H / (2G)``)
    independently from the same routing key, keeping total active FFN width equal to ``H``
    (same FLOPs/parameter budget as ``FairLayers``) with only a linear router projection
    ``key_dim -> 4G``. Placed first in multiple inheritance (e.g. ``class M(GroupedLayers, Predictor)``).
    """

    def install_grouped(
        self,
        groups: int = 8,
        style: str = "top",
        feature: str = "plain",
        balance: str = "bal",
        weight: str = "soft",
    ) -> GroupedLayers:
        if getattr(self, "_fair_installed", False):
            raise RuntimeError("install_grouped()/install_fair() has already been called on this module")
        if isinstance(groups, bool) or not isinstance(groups, int) or groups < 1:
            raise ValueError(f"groups must be a positive int, got {groups!r}")
        if style not in _VALID_GROUPED_STYLES:
            raise ValueError(f"style must be one of {_VALID_GROUPED_STYLES}, got {style!r}")
        if feature not in _VALID_FEATURES:
            raise ValueError(f"feature must be one of {_VALID_FEATURES}, got {feature!r}")
        if balance not in _VALID_GROUPED_BALANCES:
            raise ValueError(f"balance must be one of {_VALID_GROUPED_BALANCES}, got {balance!r}")
        if style == "parallel" and balance != "raw":
            raise ValueError(
                f"balance={balance!r} is not supported with style='parallel' (only 'raw')"
            )
        if weight not in _VALID_WEIGHTS:
            raise ValueError(f"weight must be one of {_VALID_WEIGHTS}, got {weight!r}")

        self.fair_groups = groups
        self.fair_style = style
        self.fair_feature = feature
        self.fair_balance = balance
        self.fair_weight = weight
        self.fair_aux: Optional[torch.Tensor] = None
        self.fair_watch: bool = False
        self.fair_trace: list[dict[str, Any]] = []
        self.fair_override: Optional[
            Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
        ] = None

        self.intra_layers: tuple[int, ...] = tuple(i for i in range(self.layers) if i % 2 == 1)
        self._intra_layer_to_idx: dict[int, int] = {
            layer_idx: moe_idx for moe_idx, layer_idx in enumerate(self.intra_layers)
        }

        for layer_idx in self.intra_layers:
            hidden_dim = self.blocks[layer_idx].ffn.hidden_dim
            if hidden_dim % (2 * groups) != 0:
                raise ValueError(
                    f"FFN half-width ({hidden_dim // 2}) must be divisible by groups ({groups})"
                )

        device = self.tok_emb.weight.device
        dtype = self.tok_emb.weight.dtype
        num_moe = len(self.intra_layers)

        # Preserve exact FairLayers / Internal RNG draw order for backbone, extra FFNs, and G=1 routers:
        # 1) plain 4-way routers, 2) extra SwiGLU experts, 3) grouped/feature routers.
        plain_routers = nn.ModuleList(
            [nn.Linear(self.dim, _NUM_EXPERTS, bias=False) for _ in range(num_moe)]
        )
        with torch.no_grad():
            for router in plain_routers:
                nn.init.normal_(router.weight, mean=0.0, std=0.02)

        extra_ffns = nn.ModuleList([SwiGLU(self.dim) for _ in range(num_moe)])

        if groups == 1 and feature == "plain":
            routers = plain_routers
        else:
            routers = nn.ModuleList()
            out_dim = _NUM_EXPERTS * groups
            for layer_idx in self.intra_layers:
                if feature == "plain":
                    in_dim = self.dim
                else:
                    prev_h = self.blocks[layer_idx - 1].ffn.hidden_dim
                    in_dim = self.dim + prev_h if feature == "both" else prev_h
                routers.append(nn.Linear(in_dim, out_dim, bias=False))
            with torch.no_grad():
                for router in routers:
                    nn.init.normal_(router.weight, mean=0.0, std=0.02)

        self.intra_routers = routers.to(device=device, dtype=dtype)
        self.intra_extra_ffns = extra_ffns.to(device=device, dtype=dtype)

        self.register_buffer(
            "intra_counts",
            torch.zeros((num_moe, groups, _NUM_EXPERTS), dtype=torch.long, device=device),
        )
        if balance == "bal":
            self.register_buffer(
                "intra_bias",
                torch.zeros((num_moe, groups, _NUM_EXPERTS), dtype=torch.float32, device=device),
            )
        self._fair_installed = True
        return self

    def _route_detailed(
        self,
        key: torch.Tensor,
        moe_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute FP32 gate [B, T, G, 4], boolean mask [B, T, G, 4], and logits [B, T, G, 4]."""
        if isinstance(moe_idx, bool) or not isinstance(moe_idx, int):
            raise TypeError(f"moe_idx must be an int, got {type(moe_idx).__name__}")
        if not (0 <= moe_idx < len(self.intra_layers)):
            raise IndexError(
                f"moe_idx {moe_idx} out of range [0, {len(self.intra_layers) - 1}]"
            )

        bsz, seq_len = key.shape[:2]
        groups = self.fair_groups

        with torch.autocast(device_type=key.device.type, enabled=False):
            router = self.intra_routers[moe_idx]
            logits = F.linear(key.float(), router.weight.float()).reshape(
                bsz, seq_len, groups, _NUM_EXPERTS
            )

            style = self.fair_style
            if style == "global":
                flat_logits = logits.reshape(bsz, seq_len, groups * _NUM_EXPERTS)
                if self.fair_balance == "bal":
                    flat_scores = (logits + self.intra_bias[moe_idx].float()).reshape(
                        bsz, seq_len, groups * _NUM_EXPERTS
                    )
                else:
                    flat_scores = flat_logits
                top_idx = torch.topk(flat_scores, k=_TOP_K * groups, dim=-1).indices
                selected = (
                    torch.zeros_like(flat_logits, dtype=torch.bool)
                    .scatter(-1, top_idx, True)
                    .reshape(bsz, seq_len, groups, _NUM_EXPERTS)
                )
                top_raw = flat_logits.gather(-1, top_idx)
                if self.fair_weight == "soft":
                    top_weights = torch.softmax(top_raw, dim=-1) * float(groups)
                else:  # "sig"
                    top_weights = torch.sigmoid(top_raw)
                gate = (
                    torch.zeros_like(flat_logits)
                    .scatter(-1, top_idx, top_weights)
                    .reshape(bsz, seq_len, groups, _NUM_EXPERTS)
                )
                return gate, selected, logits

            if style == "pooled":
                pooled_logits = (2.0 / math.sqrt(groups)) * F.silu(logits).sum(dim=-2)  # [B, T, 4]
                if self.fair_balance == "bal":
                    sel_scores_4 = pooled_logits + self.intra_bias[moe_idx].float().mean(dim=0)
                else:
                    sel_scores_4 = pooled_logits
                top2_idx = torch.topk(sel_scores_4, k=_TOP_K, dim=-1).indices  # [B, T, 2]
                selected_4 = torch.zeros_like(pooled_logits, dtype=torch.bool).scatter(
                    -1, top2_idx, True
                )
                top2_raw = pooled_logits.gather(-1, top2_idx)
                if self.fair_weight == "soft":
                    top2_weights = torch.softmax(top2_raw, dim=-1)
                else:  # "sig"
                    top2_weights = torch.sigmoid(top2_raw)
                gate_4 = torch.zeros_like(pooled_logits).scatter(-1, top2_idx, top2_weights)
                gate = gate_4.unsqueeze(-2).expand(bsz, seq_len, groups, _NUM_EXPERTS).contiguous()
                selected = (
                    selected_4.unsqueeze(-2)
                    .expand(bsz, seq_len, groups, _NUM_EXPERTS)
                    .contiguous()
                )
                out_logits = (
                    pooled_logits.unsqueeze(-2)
                    .expand(bsz, seq_len, groups, _NUM_EXPERTS)
                    .contiguous()
                )
                return gate, selected, out_logits

            if self.fair_balance == "bal":
                sel_scores = logits + self.intra_bias[moe_idx].float()
            else:
                sel_scores = logits

            if style == "coarse":
                parent_logits = logits.sum(dim=-2) / math.sqrt(groups)  # [B, T, 4]
                if self.fair_balance == "bal":
                    parent_scores = parent_logits + self.intra_bias[moe_idx].float().mean(dim=0)
                else:
                    parent_scores = parent_logits
                parent_idx = parent_scores.argmax(dim=-1, keepdim=True)  # [B, T, 1]
                parent_idx_g = parent_idx.unsqueeze(-2).expand(bsz, seq_len, groups, 1)
                is_parent = torch.zeros_like(logits, dtype=torch.bool).scatter(
                    -1, parent_idx_g, True
                )
                child_scores = sel_scores.masked_fill(is_parent, float("-inf"))
                child_idx = child_scores.argmax(dim=-1, keepdim=True)  # [B, T, G, 1]
                top2_idx = torch.cat([parent_idx_g, child_idx], dim=-1)  # [B, T, G, 2]
                selected = torch.zeros_like(logits, dtype=torch.bool).scatter(-1, top2_idx, True)
                parent_raw = (
                    parent_logits.gather(-1, parent_idx)
                    .unsqueeze(-2)
                    .expand(bsz, seq_len, groups, 1)
                )
                child_raw = logits.gather(-1, child_idx)
                top2_raw = torch.cat([parent_raw, child_raw], dim=-1)
                if self.fair_weight == "soft":
                    top2_weights = torch.softmax(top2_raw, dim=-1)
                else:  # "sig"
                    top2_weights = torch.sigmoid(top2_raw)
                gate = torch.zeros_like(logits).scatter(-1, top2_idx, top2_weights)
                return gate, selected, logits

            if style == "top":
                top2_idx = torch.topk(sel_scores, k=_TOP_K, dim=-1).indices  # [B, T, G, 2]
            elif style == "parallel":
                best_rest = sel_scores[..., 1:].argmax(dim=-1, keepdim=True) + 1
                top2_idx = torch.cat([torch.zeros_like(best_rest), best_rest], dim=-1)
            else:  # "pair": pick one from (0, 2) and one from (1, 3) per group
                pick_even = sel_scores[..., 0::2].argmax(dim=-1, keepdim=True) * 2
                pick_odd = sel_scores[..., 1::2].argmax(dim=-1, keepdim=True) * 2 + 1
                top2_idx = torch.cat([pick_even, pick_odd], dim=-1)

            selected = torch.zeros_like(logits, dtype=torch.bool).scatter(-1, top2_idx, True)
            top2_raw = logits.gather(-1, top2_idx)  # unbiased raw logits [B, T, G, 2]
            if self.fair_weight == "soft":
                top2_weights = torch.softmax(top2_raw, dim=-1)
            else:  # "sig"
                top2_weights = torch.sigmoid(top2_raw)
            gate = torch.zeros_like(logits).scatter(-1, top2_idx, top2_weights)
            return gate, selected, logits

    def route(
        self,
        key: torch.Tensor,
        moe_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return FP32 grouped expert gate [B, T, G, 4] and boolean mask [B, T, G, 4]."""
        gate, selected, _ = self._route_detailed(key, moe_idx)
        return gate, selected

    def _grouped_moe_ffn(
        self,
        ffn: SwiGLU,
        x_in: torch.Tensor,
        key: torch.Tensor,
        moe_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x_in.shape
        gate, selected, logits = self._route_detailed(key, moe_idx)

        if self.fair_override is not None:
            if self.training:
                raise RuntimeError("fair_override is only allowed in eval mode")
            if not callable(self.fair_override):
                raise TypeError("fair_override must be callable or None")
            overridden = self.fair_override(moe_idx, key, logits, gate)
            if not isinstance(overridden, torch.Tensor) or overridden.shape != gate.shape:
                raise ValueError(
                    f"fair_override must return a Tensor of shape {tuple(gate.shape)}"
                )
            gate = overridden.to(device=logits.device, dtype=torch.float32)

        groups = self.fair_groups
        extra_ffn = self.intra_extra_ffns[moe_idx]
        hidden_dim = ffn.hidden_dim
        unit_dim = hidden_dim // (2 * groups)

        # Single FFN pass for experts (0, 1) and single pass for experts (2, 3),
        # viewing hidden dims as [B, T, 2, G, H // (2G)] without looping over G.
        hid01 = F.silu(ffn.w_gate(x_in)) * ffn.w_up(x_in)
        w01 = gate[..., :2].transpose(-2, -1).to(dtype=hid01.dtype).unsqueeze(-1)
        weighted01 = hid01.reshape(bsz, seq_len, 2, groups, unit_dim) * w01
        out01 = ffn.w_down(weighted01.reshape(bsz, seq_len, hidden_dim))

        hid23 = F.silu(extra_ffn.w_gate(x_in)) * extra_ffn.w_up(x_in)
        w23 = gate[..., 2:].transpose(-2, -1).to(dtype=hid23.dtype).unsqueeze(-1)
        weighted23 = hid23.reshape(bsz, seq_len, 2, groups, unit_dim) * w23
        out23 = extra_ffn.w_down(weighted23.reshape(bsz, seq_len, hidden_dim))

        return out01 + out23, gate, selected, logits

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if not getattr(self, "_fair_installed", False):
            return super().encode(x)

        self.fair_aux = None
        self.fair_trace = []

        self._validate_tokens(x, "x")
        bsz, seq_len = x.shape
        h = self.tok_emb(x)
        if bsz == 0 or seq_len == 0:
            return self.norm(h)

        cos = self.rope_cos[:, :, :seq_len, :]
        sin = self.rope_sin[:, :, :seq_len, :]
        batch_counts: list[tuple[int, torch.Tensor]] = []
        aux_terms: list[torch.Tensor] = []
        prev_a: Optional[torch.Tensor] = None
        need_prev_a = self.fair_feature != "plain"

        for layer_idx, block in enumerate(self.blocks):
            moe_idx = self._intra_layer_to_idx.get(layer_idx)
            if moe_idx is None:
                if need_prev_a:
                    h = h + block.attn(block.norm1(h), cos, sin)
                    ffn_in = block.norm2(h)
                    prev_a = F.silu(block.ffn.w_gate(ffn_in)) * block.ffn.w_up(ffn_in)
                    h = h + block.ffn.w_down(prev_a)
                else:
                    h = block(h, cos, sin)
            else:
                h = h + block.attn(block.norm1(h), cos, sin)
                ffn_in = block.norm2(h)
                key = self._build_route_key(ffn_in, prev_a)
                ffn_out, gate, selected, logits = self._grouped_moe_ffn(
                    block.ffn, ffn_in, key, moe_idx
                )
                h = h + ffn_out

                if self.fair_watch:
                    if self.training:
                        if ffn_out.requires_grad:
                            ffn_out.retain_grad()
                        self.fair_trace.append(
                            dict(
                                key=key,
                                x=ffn_in,
                                out=ffn_out,
                                gate=gate,
                                mask=selected,
                                logits=logits,
                            )
                        )
                    else:
                        self.fair_trace.append(
                            dict(
                                key=key.detach(),
                                x=ffn_in.detach(),
                                out=ffn_out.detach(),
                                gate=gate.detach(),
                                mask=selected.detach(),
                                logits=logits.detach(),
                            )
                        )

                if self.fair_balance == "aux":
                    if self.fair_style == "global":
                        groups = self.fair_groups
                        f_vec = selected.detach().float().sum(dim=(0, 1)).reshape(-1) / (
                            2.0 * groups * bsz * seq_len
                        )
                        flat_logits = logits.reshape(bsz, seq_len, groups * _NUM_EXPERTS)
                        if self.training:
                            p_vec = torch.softmax(flat_logits, dim=-1).mean(dim=(0, 1))
                            aux_terms.append(
                                float(_NUM_EXPERTS * groups) * (f_vec * p_vec).sum()
                            )
                        else:
                            with torch.no_grad():
                                p_vec = torch.softmax(flat_logits, dim=-1).mean(dim=(0, 1))
                                aux_terms.append(
                                    float(_NUM_EXPERTS * groups) * (f_vec * p_vec).sum()
                                )
                    elif self.fair_style == "pooled":
                        f_vec = selected[:, :, 0, :].detach().float().sum(dim=(0, 1)) / (
                            2.0 * bsz * seq_len
                        )
                        pooled_logits = logits[:, :, 0, :]
                        if self.training:
                            p_vec = torch.softmax(pooled_logits, dim=-1).mean(dim=(0, 1))
                            aux_terms.append(float(_NUM_EXPERTS) * (f_vec * p_vec).sum())
                        else:
                            with torch.no_grad():
                                p_vec = torch.softmax(pooled_logits, dim=-1).mean(dim=(0, 1))
                                aux_terms.append(float(_NUM_EXPERTS) * (f_vec * p_vec).sum())
                    else:
                        f_mat = selected.detach().float().sum(dim=(0, 1)) / (2.0 * bsz * seq_len)
                        if self.training:
                            p_mat = torch.softmax(logits, dim=-1).mean(dim=(0, 1))
                            aux_terms.append(
                                (float(_NUM_EXPERTS) * (f_mat * p_mat).sum(dim=-1)).mean()
                            )
                        else:
                            with torch.no_grad():
                                p_mat = torch.softmax(logits, dim=-1).mean(dim=(0, 1))
                                aux_terms.append(
                                    (float(_NUM_EXPERTS) * (f_mat * p_mat).sum(dim=-1)).mean()
                                )

                if self.training:
                    batch_counts.append(
                        (moe_idx, selected.detach().sum(dim=(0, 1)).to(torch.long))
                    )

        out = self.norm(h)

        if aux_terms:
            self.fair_aux = torch.stack(aux_terms).mean()

        if self.training and batch_counts:
            with torch.no_grad():
                for moe_idx, c_mat in batch_counts:
                    self.intra_counts[moe_idx].add_(c_mat)
                    if self.fair_balance == "bal":
                        c_f = c_mat.float()
                        if self.fair_style == "global":
                            step = _BAL_STEP * torch.sign(c_f.mean() - c_f)
                            updated = self.intra_bias[moe_idx] + step
                            updated = updated - updated.mean()
                        elif self.fair_style == "pooled":
                            c4 = c_f[0]
                            step = _BAL_STEP * torch.sign(c4.mean() - c4)
                            updated_4 = self.intra_bias[moe_idx].float().mean(dim=0) + step
                            updated_4 = updated_4 - updated_4.mean()
                            updated = updated_4.unsqueeze(0).expand_as(self.intra_bias[moe_idx])
                        else:
                            step = _BAL_STEP * torch.sign(c_f.mean(dim=-1, keepdim=True) - c_f)
                            updated = self.intra_bias[moe_idx] + step
                            updated = updated - updated.mean(dim=-1, keepdim=True)
                        self.intra_bias[moe_idx].copy_(updated)

        return out
