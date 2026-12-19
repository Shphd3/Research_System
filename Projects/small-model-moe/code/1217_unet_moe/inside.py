from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from .pyramid import Pyramid, _check_choice, _disable_autocast
except ImportError:
    from pyramid import Pyramid, _check_choice, _disable_autocast

__all__ = ["Inside"]

_SITE_MODES = frozenset({"after", "skip", "qk", "vo", "both", "q", "k"})
_RULE_MODES = frozenset({"soft", "sphere", "linear", "uniform"})
_CARRIER_MODES = frozenset({"merged", "fine", "lexical"})
_OVERRIDE_KEYS = frozenset({"coarse", "weights"})
_SPHERE_EPS_SQ = 0.25 * 0.25


class Inside(Pyramid):
    """Pyramid variant placing MoE conditioning inside decoder attention channels."""

    def __init__(
        self,
        *args,
        site: str = "after",
        rule: str = "soft",
        carrier: str = "merged",
        **kwargs,
    ):
        site_v = _check_choice(site, "site", _SITE_MODES)
        rule_v = _check_choice(rule, "rule", _RULE_MODES)
        carrier_v = _check_choice(carrier, "carrier", _CARRIER_MODES)

        super().__init__(*args, **kwargs)
        if self.qk != "base" or self.vo != "base":
            raise ValueError(
                f"Inside requires qk='base' and vo='base', got qk={self.qk!r}, vo={self.vo!r}"
            )

        self.site = site_v
        self.rule = rule_v
        self.carrier = carrier_v

    def _compute_inside_router(
        self, X: torch.Tensor, C: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = X.shape
        device = X.device
        r_in_raw = self._route_input(X, C)
        router_dtype = (
            torch.float64 if r_in_raw.dtype == torch.float64 else torch.float32
        )

        with _disable_autocast(device):
            r_in = r_in_raw.to(dtype=router_dtype)
            if self.feature == "plain":
                scores = F.linear(r_in, self.router_out.weight.to(dtype=router_dtype))
            else:
                w_in = self.router_in.weight.to(dtype=router_dtype)
                if self.feature == "fixed":
                    w_in = w_in.detach()
                feat = F.relu(F.linear(r_in, w_in))
                if self.feature in ("sparse", "fixed"):
                    k_feat = min(32, feat.shape[-1])
                    with torch.no_grad():
                        idx_f = torch.topk(
                            feat, k=k_feat, dim=-1, largest=True, sorted=False
                        ).indices
                        mask_f = torch.zeros(
                            feat.shape, dtype=torch.bool, device=device
                        )
                        mask_f.scatter_(-1, idx_f, True)
                    feat = torch.where(mask_f, feat, feat.new_zeros(()))
                scores = F.linear(
                    feat, self.router_out.weight.to(dtype=router_dtype)
                )

            probs = F.softmax(scores, dim=-1)
            p = probs.mean(dim=(0, 1))

            if self.balance == "bal":
                select_logits = scores + self.balance_bias.to(dtype=router_dtype)
            else:
                select_logits = scores

            k = self.topk
            top_idx = torch.topk(
                select_logits, k=k, dim=-1, largest=True, sorted=False
            ).indices

            # Mixing weights inside selected set use raw (unbalanced) logits
            z = torch.gather(scores, dim=-1, index=top_idx)  # [B, T, k]
            if self.rule == "soft":
                top_weights = F.softmax(z, dim=-1)
            elif self.rule == "uniform":
                top_weights = torch.full_like(z, 1.0 / float(k))
            elif k == 1:
                top_weights = torch.ones_like(z)
            else:
                t = z - z.mean(dim=-1, keepdim=True)
                scale_k = math.sqrt(float(k - 1)) / float(k)
                if self.rule == "linear":
                    top_weights = (1.0 / float(k)) + scale_k * t
                else:  # self.rule == "sphere"
                    u = t * torch.rsqrt(
                        t.pow(2).mean(dim=-1, keepdim=True) + _SPHERE_EPS_SQ
                    )
                    top_weights = (1.0 / float(k)) + scale_k * u

            weights = torch.zeros_like(scores).scatter(
                dim=-1, index=top_idx, src=top_weights
            )

            with torch.no_grad():
                selected = torch.zeros_like(scores)
                selected.scatter_(-1, top_idx, 1.0)
                loads = selected.sum(dim=(0, 1)) / float(B * T * k)

            aux = float(self.experts) * (loads.detach() * p).sum()
            return weights, scores, aux, loads

    def _run_moe(
        self,
        X: torch.Tensor,
        C: torch.Tensor,
        weights_ov: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = X.shape
        weights, scores, aux, loads = self._compute_inside_router(X, C)
        if weights_ov is not None:
            weights = weights_ov.to(dtype=weights.dtype)

        n_tokens = B * T
        x_exp = X.reshape(n_tokens, self.dim).unsqueeze(0).expand(
            self.experts, n_tokens, self.dim
        )
        h_exp = F.gelu(torch.bmm(x_exp, self.expert_w1))
        y_exp = torch.bmm(h_exp, self.expert_w2).transpose(0, 1).reshape(
            B, T, self.experts, self.dim
        )
        delta = (y_exp * weights.to(dtype=y_exp.dtype).unsqueeze(-1)).sum(dim=-2)
        return delta, weights, scores, aux, loads

    def _run_decoder_attn(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = q_in.shape
        H = self.heads
        d_h = self.head_dim

        q = self.dec_attn.q_proj(q_in)
        k = self.dec_attn.k_proj(k_in)
        v = self.dec_attn.v_proj(v_in)

        qh = q.reshape(B, T, H, d_h).transpose(1, 2)
        kh = k.reshape(B, T, H, d_h).transpose(1, 2)
        vh = v.reshape(B, T, H, d_h).transpose(1, 2)

        read = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
        read = read.transpose(1, 2).reshape(B, T, D)
        attn_delta = self.dec_attn.o_proj(read)
        return q, k, v, read, attn_delta

    def forward(
        self,
        x: torch.Tensor,
        last: bool = False,
        trace: bool = False,
        override: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
        if x.dtype not in (torch.int64, torch.int32):
            raise TypeError(
                f"x must be an int64/int32 token tensor, got dtype {x.dtype}"
            )
        if x.ndim != 2:
            raise ValueError(f"x must be 2D [B, T], got shape {tuple(x.shape)}")
        if not isinstance(last, bool):
            raise TypeError(f"last must be a bool, got {type(last).__name__}")
        if not isinstance(trace, bool):
            raise TypeError(f"trace must be a bool, got {type(trace).__name__}")

        B, T = x.shape
        if B < 1 or T < 1 or T > self.span:
            raise ValueError(
                f"Expected B >= 1 and 1 <= T <= {self.span}, got shape {tuple(x.shape)}"
            )
        device = self.tok_emb.weight.device
        if x.device != device:
            raise ValueError(
                f"x device ({x.device}) must match model device ({device})"
            )

        coarse_ov: Optional[torch.Tensor] = None
        weights_ov: Optional[torch.Tensor] = None
        if override is not None:
            if not isinstance(override, dict):
                raise TypeError(
                    f"override must be a dict or None, got {type(override).__name__}"
                )
            unknown = set(override.keys()) - _OVERRIDE_KEYS
            if unknown:
                raise ValueError(
                    f"Unknown override keys {sorted(unknown)}; expected subset of {sorted(_OVERRIDE_KEYS)}"
                )
            if "coarse" in override:
                c_in = override["coarse"]
                if not isinstance(c_in, torch.Tensor) or not c_in.is_floating_point():
                    raise TypeError("override['coarse'] must be a floating-point Tensor")
                if c_in.device != device:
                    raise ValueError(
                        f"override['coarse'] device ({c_in.device}) must match model device ({device})"
                    )
                if c_in.shape != (B, T, self.dim):
                    raise ValueError(
                        f"override['coarse'] shape {tuple(c_in.shape)} must match {(B, T, self.dim)}"
                    )
                coarse_ov = c_in
            if "weights" in override:
                w_in = override["weights"]
                if not isinstance(w_in, torch.Tensor) or not w_in.is_floating_point():
                    raise TypeError("override['weights'] must be a floating-point Tensor")
                if w_in.device != device:
                    raise ValueError(
                        f"override['weights'] device ({w_in.device}) must match model device ({device})"
                    )
                if w_in.shape != (B, T, self.experts):
                    raise ValueError(
                        f"override['weights'] shape {tuple(w_in.shape)} must match {(B, T, self.experts)}"
                    )
                weights_ov = w_in

        # 1. Token + absolute learned positional embedding
        h0 = self.tok_emb(x) + self.pos_emb[:T].unsqueeze(0)

        # 2. Fine + Coarse scales (reusing Pyramid trunk)
        if self.trunk == "unet":
            win_mask = self._window_mask[:T, :T]
            F_seq = self.fine_block(h0, attn_mask=win_mask)
            G = self._pool_blocks(F_seq)
            for block in self.coarse_blocks:
                G = block(G, attn_mask=None)
            G_ext = torch.cat((G.new_zeros((B, 1, self.dim)), G), dim=1)
            C = G_ext[:, self._up_idx[:T], :]
            if coarse_ov is not None:
                C = coarse_ov.to(dtype=F_seq.dtype)
            M = (F_seq + C) * (1.0 / math.sqrt(2.0))
        else:  # self.trunk == "stack"
            F_seq = self.fine_block(h0, attn_mask=None)
            G = F_seq
            for block in self.coarse_blocks:
                G = block(G, attn_mask=None)
            C = G if coarse_ov is None else coarse_ov.to(dtype=G.dtype)
            M = C

        # Base carrier R for V channel
        if self.carrier == "merged":
            R = M
        elif self.carrier == "fine":
            R = F_seq
        else:  # self.carrier == "lexical"
            R = h0

        # 3 & 4. Decoder attention and MoE placement by site
        if self.site == "after":
            norm_M = self.dec_attn_norm(M)
            norm_R = norm_M if self.carrier == "merged" else self.dec_attn_norm(R)
            q, k, v, read, attn_delta = self._run_decoder_attn(norm_M, norm_M, norm_R)
            h_attn = M + attn_delta
            X = self.dec_moe_norm(h_attn)
            delta, weights, scores, aux, loads = self._run_moe(X, C, weights_ov)
            h_out = h_attn + delta
        else:
            X = self.dec_moe_norm(M)
            delta, weights, scores, aux, loads = self._run_moe(X, C, weights_ov)

            norm_M: Optional[torch.Tensor] = None
            norm_MD: Optional[torch.Tensor] = None
            if self.site in ("skip", "vo", "q", "k"):
                norm_M = self.dec_attn_norm(M)
            if self.site in ("qk", "both", "q", "k"):
                norm_MD = self.dec_attn_norm(M + delta)

            q_in = norm_MD if self.site in ("qk", "both", "q") else norm_M
            k_in = norm_MD if self.site in ("qk", "both", "k") else norm_M

            if self.site in ("vo", "both"):
                if self.carrier == "merged" and norm_MD is not None:
                    v_in = norm_MD
                else:
                    v_in = self.dec_attn_norm(R + delta)
            else:
                if self.carrier == "merged" and norm_M is not None:
                    v_in = norm_M
                else:
                    v_in = self.dec_attn_norm(R)

            q, k, v, read, attn_delta = self._run_decoder_attn(q_in, k_in, v_in)
            h_attn = M + attn_delta
            h_out = M + delta + attn_delta

        # 5. Final RMSNorm & untied LM head
        if last:
            logits = self.lm_head(self.final_norm(h_out[:, -1, :]))
        else:
            logits = self.lm_head(self.final_norm(h_out))

        out: Dict[str, torch.Tensor] = {
            "logits": logits,
            "aux": aux,
            "loads": loads,
        }
        if trace:
            out["fine"] = F_seq
            out["coarse"] = C
            out["merged"] = M
            out["attention"] = h_attn
            out["weights"] = weights
            out["delta"] = delta
            out["scores"] = scores
            out["q"] = q
            out["k"] = k
            out["v"] = v
            out["read"] = read
        return out
