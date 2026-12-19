"""Cost-aligned 4-expert Top-2 / parallel / chain encoder MoE mixin with rich routing features."""
from __future__ import annotations

from typing import Any, Callable, Optional

import torch
from torch import nn
import torch.nn.functional as F

try:
    from .model import SwiGLU
except ImportError:
    try:
        from model import SwiGLU
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from model import SwiGLU

_NUM_EXPERTS = 4
_TOP_K = 2
_BAL_STEP = 0.001
_RMS_EPS = 1e-5
_SPARSE_K = 32
_CHAIN_SCALE = 0.25

_VALID_STYLES = ("top", "parallel", "chain")
_VALID_FEATURES = ("plain", "wide", "sparse", "both")
_VALID_BALANCES = ("raw", "bal", "aux")


def _rms_norm(v: torch.Tensor) -> torch.Tensor:
    """Parameter-free FP32 RMS normalization: v * rsqrt(mean(v^2) + 1e-5)."""
    v_f = v.float()
    return v_f * torch.rsqrt(v_f.pow(2).mean(dim=-1, keepdim=True) + _RMS_EPS)


class FairLayers:
    """Encoder-only MoE mixin placed first in multiple inheritance (e.g. ``class M(FairLayers, Predictor)``).

    Provides ``install_fair(style, feature, balance)`` without defining ``__init__`` so
    subclass construction delegates cleanly to ``Predictor``/``Study``/etc. Uses the exact
    ``intra_active`` 4-expert SwiGLU layout (width ``H/2`` per expert on 1-based even
    layers) and identical RNG initialization order for the backbone, extra FFN experts,
    and plain routers.
    """

    def install_fair(
        self,
        style: str = "top",
        feature: str = "plain",
        balance: str = "raw",
    ) -> FairLayers:
        if getattr(self, "_fair_installed", False):
            raise RuntimeError("install_fair() has already been called on this module")
        if style not in _VALID_STYLES:
            raise ValueError(f"style must be one of {_VALID_STYLES}, got {style!r}")
        if feature not in _VALID_FEATURES:
            raise ValueError(f"feature must be one of {_VALID_FEATURES}, got {feature!r}")
        if balance not in _VALID_BALANCES:
            raise ValueError(f"balance must be one of {_VALID_BALANCES}, got {balance!r}")
        if balance != "raw" and style != "top":
            raise ValueError(
                f"balance={balance!r} is only supported with style='top', got style={style!r}"
            )

        self.fair_style = style
        self.fair_feature = feature
        self.fair_balance = balance
        self.fair_aux: Optional[torch.Tensor] = None
        self.fair_watch: bool = False
        self.fair_trace: list[dict[str, Any]] = []
        self.fair_override: Optional[
            Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
        ] = None

        # 1-based even layers (2, 4, ...) -> 0-based odd indices (1, 3, ...).
        self.intra_layers: tuple[int, ...] = tuple(i for i in range(self.layers) if i % 2 == 1)
        self._intra_layer_to_idx: dict[int, int] = {
            layer_idx: moe_idx for moe_idx, layer_idx in enumerate(self.intra_layers)
        }

        for layer_idx in self.intra_layers:
            hidden_dim = self.blocks[layer_idx].ffn.hidden_dim
            if hidden_dim % _NUM_EXPERTS != 0:
                raise ValueError(
                    f"FFN hidden_dim ({hidden_dim}) must be divisible by {_NUM_EXPERTS}"
                )

        device = self.tok_emb.weight.device
        dtype = self.tok_emb.weight.dtype
        num_moe = len(self.intra_layers)

        # Preserve exact Internal("intra_active_*") RNG draw order AND registration order:
        # RNG order: 1) plain routers (dim -> 4), 2) extra SwiGLU experts, 3) feature routers.
        # Registration order: intra_routers first, then intra_extra_ffns.
        plain_routers = nn.ModuleList(
            [nn.Linear(self.dim, _NUM_EXPERTS, bias=False) for _ in range(num_moe)]
        )
        with torch.no_grad():
            for router in plain_routers:
                nn.init.normal_(router.weight, mean=0.0, std=0.02)

        extra_ffns = nn.ModuleList([SwiGLU(self.dim) for _ in range(num_moe)])

        if feature == "plain":
            routers = plain_routers
        else:
            routers = nn.ModuleList()
            for layer_idx in self.intra_layers:
                prev_h = self.blocks[layer_idx - 1].ffn.hidden_dim
                in_dim = self.dim + prev_h if feature == "both" else prev_h
                routers.append(nn.Linear(in_dim, _NUM_EXPERTS, bias=False))
            with torch.no_grad():
                for router in routers:
                    nn.init.normal_(router.weight, mean=0.0, std=0.02)

        self.intra_routers = routers.to(device=device, dtype=dtype)
        self.intra_extra_ffns = extra_ffns.to(device=device, dtype=dtype)

        # Persistent buffers matching Internal naming plus dynamic-split live mask.
        self.register_buffer(
            "intra_counts",
            torch.zeros((num_moe, _NUM_EXPERTS), dtype=torch.long, device=device),
        )
        if balance == "bal":
            self.register_buffer(
                "intra_bias",
                torch.zeros((num_moe, _NUM_EXPERTS), dtype=torch.float32, device=device),
            )
        self.register_buffer(
            "fair_live",
            torch.ones((num_moe, _NUM_EXPERTS), dtype=torch.bool, device=device),
        )
        self._fair_installed = True
        return self

    def _build_route_key(
        self,
        x_in: torch.Tensor,
        prev_a: Optional[torch.Tensor],
    ) -> torch.Tensor:
        feature = self.fair_feature
        if feature == "plain":
            return x_in
        assert prev_a is not None
        if feature == "wide":
            return _rms_norm(prev_a)
        a_f = prev_a.float()
        k_top = min(_SPARSE_K, a_f.shape[-1])
        if k_top < a_f.shape[-1]:
            top_idx = torch.topk(a_f.abs(), k=k_top, dim=-1).indices
            sparse_a = torch.zeros_like(a_f).scatter(-1, top_idx, a_f.gather(-1, top_idx))
        else:
            sparse_a = a_f
        sparse_rms = _rms_norm(sparse_a)
        if feature == "sparse":
            return sparse_rms
        # "both": concat(x, RMS(sparse_a))
        return torch.cat([x_in.float(), sparse_rms], dim=-1)

    def _route_detailed(
        self,
        key: torch.Tensor,
        moe_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute FP32 gate [B, T, 4], boolean mask [B, T, 4], and raw logits [B, T, 4]."""
        if isinstance(moe_idx, bool) or not isinstance(moe_idx, int):
            raise TypeError(f"moe_idx must be an int, got {type(moe_idx).__name__}")
        if not (0 <= moe_idx < len(self.intra_layers)):
            raise IndexError(
                f"moe_idx {moe_idx} out of range [0, {len(self.intra_layers) - 1}]"
            )

        live = self.fair_live[moe_idx]
        if live.device.type == "cpu":
            if self.fair_style == "top":
                if int(live.sum().item()) < _TOP_K:
                    raise ValueError(
                        f"fair_live[{moe_idx}] needs at least {_TOP_K} active experts for style='top'"
                    )
            else:
                if not bool(live[0].item()) or not bool(live[1:].any().item()):
                    raise ValueError(
                        f"fair_live[{moe_idx}] must keep expert 0 and at least one of 1..3 active "
                        f"for style={self.fair_style!r}"
                    )

        with torch.autocast(device_type=key.device.type, enabled=False):
            router = self.intra_routers[moe_idx]
            logits = F.linear(key.float(), router.weight.float())  # [B, T, 4] FP32

            if self.fair_style == "top":
                if self.fair_balance == "bal":
                    sel_scores = logits + self.intra_bias[moe_idx].float()
                else:
                    sel_scores = logits
                sel_scores = sel_scores.masked_fill(~live, float("-inf"))
                top2_idx = torch.topk(sel_scores, k=_TOP_K, dim=-1).indices  # [B, T, 2]
            else:
                # parallel / chain: always select expert 0 plus highest live expert in 1..3.
                rest_scores = logits[..., 1:].masked_fill(~live[1:], float("-inf"))
                best_rest = rest_scores.argmax(dim=-1, keepdim=True) + 1
                zero_idx = torch.zeros_like(best_rest)
                top2_idx = torch.cat([zero_idx, best_rest], dim=-1)

            selected = torch.zeros_like(logits, dtype=torch.bool).scatter(-1, top2_idx, True)
            top2_raw = logits.gather(-1, top2_idx)  # unbiased raw logits
            top2_weights = torch.softmax(top2_raw, dim=-1)
            gate = torch.zeros_like(logits).scatter(-1, top2_idx, top2_weights)
            return gate, selected, logits

    def route(
        self,
        key: torch.Tensor,
        moe_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return FP32 expert gate weights [B, T, 4] and boolean selection mask [B, T, 4]."""
        gate, selected, _ = self._route_detailed(key, moe_idx)
        return gate, selected

    def _fair_moe_ffn(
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

        extra_ffn = self.intra_extra_ffns[moe_idx]
        hidden_dim = ffn.hidden_dim
        half = hidden_dim // 2

        if self.fair_style == "chain":
            # Compute expert 0 once via sliced F.linear; experts 1..3 read x + 0.25 * RMS(p0).
            h0 = F.silu(F.linear(x_in, ffn.w_gate.weight[:half])) * F.linear(
                x_in, ffn.w_up.weight[:half]
            )
            p0 = F.linear(h0, ffn.w_down.weight[:, :half])  # [B, T, D] unweighted expert 0 out
            x_rest = (x_in.float() + _CHAIN_SCALE * _rms_norm(p0)).to(dtype=x_in.dtype)

            h1 = F.silu(F.linear(x_rest, ffn.w_gate.weight[half:])) * F.linear(
                x_rest, ffn.w_up.weight[half:]
            )
            out1 = F.linear(h1 * gate[..., 1:2].to(dtype=h1.dtype), ffn.w_down.weight[:, half:])

            hid23 = F.silu(extra_ffn.w_gate(x_rest)) * extra_ffn.w_up(x_rest)
            w23 = gate[..., 2:].to(dtype=hid23.dtype).unsqueeze(-1)
            weighted23 = hid23.reshape(bsz, seq_len, 2, half) * w23
            out23 = extra_ffn.w_down(weighted23.reshape(bsz, seq_len, hidden_dim))

            out = gate[..., 0:1].to(dtype=p0.dtype) * p0 + out1 + out23
        else:
            # top / parallel: exact same dense simulation as Internal("intra_active_*").
            hid01 = F.silu(ffn.w_gate(x_in)) * ffn.w_up(x_in)
            w01 = gate[..., :2].to(dtype=hid01.dtype).unsqueeze(-1)
            weighted01 = hid01.reshape(bsz, seq_len, 2, half) * w01
            out01 = ffn.w_down(weighted01.reshape(bsz, seq_len, hidden_dim))

            hid23 = F.silu(extra_ffn.w_gate(x_in)) * extra_ffn.w_up(x_in)
            w23 = gate[..., 2:].to(dtype=hid23.dtype).unsqueeze(-1)
            weighted23 = hid23.reshape(bsz, seq_len, 2, half) * w23
            out23 = extra_ffn.w_down(weighted23.reshape(bsz, seq_len, hidden_dim))

            out = out01 + out23

        return out, gate, selected, logits

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if not getattr(self, "_fair_installed", False):
            return super().encode(x)

        # Always reset per-forward transient outputs so eval never retains prior graphs.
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
                ffn_out, gate, selected, logits = self._fair_moe_ffn(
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
                    f_vec = selected.detach().float().sum(dim=(0, 1)) / (2.0 * bsz * seq_len)
                    if self.training:
                        p_vec = torch.softmax(logits, dim=-1).mean(dim=(0, 1))
                        aux_terms.append(float(_NUM_EXPERTS) * (f_vec * p_vec).sum())
                    else:
                        with torch.no_grad():
                            p_vec = torch.softmax(logits, dim=-1).mean(dim=(0, 1))
                            aux_terms.append(float(_NUM_EXPERTS) * (f_vec * p_vec).sum())

                if self.training:
                    batch_counts.append(
                        (moe_idx, selected.detach().sum(dim=(0, 1)).to(torch.long))
                    )

        out = self.norm(h)

        if aux_terms:
            self.fair_aux = torch.stack(aux_terms).mean()

        # Update persistent counts and balance bias ONLY after forward, affecting future batches.
        if self.training and batch_counts:
            with torch.no_grad():
                for moe_idx, c_vec in batch_counts:
                    self.intra_counts[moe_idx].add_(c_vec)
                    if self.fair_balance == "bal":
                        c_f = c_vec.float()
                        step = _BAL_STEP * torch.sign(c_f.mean() - c_f)
                        updated = self.intra_bias[moe_idx] + step
                        updated = updated - updated.mean()
                        self.intra_bias[moe_idx].copy_(updated)

        return out
