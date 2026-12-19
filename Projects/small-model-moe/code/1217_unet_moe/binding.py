from __future__ import annotations

import math
import numbers
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .inside import Inside, _OVERRIDE_KEYS
    from .pyramid import _check_choice, _check_pos_int, _rms_norm_no_param
except ImportError:
    from inside import Inside, _OVERRIDE_KEYS
    from pyramid import _check_choice, _check_pos_int, _rms_norm_no_param

__all__ = ["CausalAddress", "Bound"]

_ADDRESS_MODES = frozenset({"token", "fine", "none"})
_MATCH_INIT_MODES = frozenset({"copy", "free"})


def _check_finite_real(value: object, name: str, allow_zero: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(
            f"{name} must be a real number (not bool), got {type(value).__name__}"
        )
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if allow_zero:
        if val < 0.0:
            raise ValueError(f"{name} must be >= 0, got {value!r}")
        return 0.0 if val == 0.0 else val
    if val <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return val


class CausalAddress(nn.Module):
    """Per-channel causal local softmax-weighted lag convolution producing (U, W)."""

    def __init__(self, dim: int, lag: int):
        super().__init__()
        self.dim = _check_pos_int(dim, "dim")
        self.lag = _check_pos_int(lag, "lag")
        self.kernels = nn.Parameter(torch.empty(2, self.dim, self.lag))
        nn.init.normal_(self.kernels, mean=0.0, std=0.03)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(h, torch.Tensor):
            raise TypeError(f"h must be a torch.Tensor, got {type(h).__name__}")
        if not h.is_floating_point():
            raise TypeError(
                f"h must be a floating-point tensor, got dtype {h.dtype}"
            )
        if h.ndim != 3:
            raise ValueError(f"h must be 3D [B, T, D], got shape {tuple(h.shape)}")
        if h.device != self.kernels.device:
            raise ValueError(
                f"h device ({h.device}) must match kernels device ({self.kernels.device})"
            )

        B, T, D = h.shape
        if B < 1 or T < 1:
            raise ValueError(
                f"h batch and time dims must be >= 1, got shape {tuple(h.shape)}"
            )
        if D != self.dim:
            raise ValueError(f"h last dim ({D}) must match dim ({self.dim})")

        work_dtype = (
            torch.float64
            if (h.dtype == torch.float64 and self.kernels.dtype == torch.float64)
            else torch.float32
        )
        # Softmax over lag dim, then flip so r=lag-1 aligns with i=0 (current step t)
        a = F.softmax(self.kernels.to(dtype=work_dtype), dim=-1)
        a_scaled = a.flip(dims=(-1,)) * math.sqrt(float(self.lag))
        # Arrange [2, D, lag] -> [D, 2, lag] -> [2*D, 1, lag] for groups=D conv1d
        weight = a_scaled.transpose(0, 1).reshape(2 * D, 1, self.lag).to(dtype=h.dtype)

        x = h.transpose(1, 2)  # [B, D, T]
        if self.lag > 1:
            x = F.pad(x, (self.lag - 1, 0))
        out = F.conv1d(x, weight, groups=D)  # [B, 2*D, T]
        out = out.reshape(B, D, 2, T)
        u = out[:, :, 0, :].transpose(1, 2)  # [B, T, D]
        w = out[:, :, 1, :].transpose(1, 2)  # [B, T, D]
        return u, w


class Bound(Inside):
    """Inside variant adding learned causal local context addressing for decoder Q/K."""

    def __init__(
        self,
        *args,
        lag: int = 12,
        address: str = "token",
        gain: float = 1.0,
        match_init: str = "copy",
        sharp: float = 1.0,
        **kwargs,
    ):
        lag_v = _check_pos_int(lag, "lag")
        address_v = _check_choice(address, "address", _ADDRESS_MODES)
        gain_v = _check_finite_real(gain, "gain", allow_zero=True)
        match_init_v = _check_choice(match_init, "match_init", _MATCH_INIT_MODES)
        sharp_v = _check_finite_real(sharp, "sharp", allow_zero=False)

        super().__init__(*args, **kwargs)
        if self.trunk != "unet" and not getattr(type(self),"allow_stack",False):
            raise ValueError(
                f"Bound requires trunk='unet', got trunk={self.trunk!r}"
            )

        self.lag = lag_v
        self.address = address_v
        self.gain = gain_v
        self.match_init = match_init_v
        self.sharp = sharp_v

        if self.match_init == "copy":
            with torch.no_grad():
                self.dec_attn.k_proj.weight.copy_(self.dec_attn.q_proj.weight)

        if self.address != "none":
            self.address_net = CausalAddress(self.dim, self.lag)

    def groups(self) -> Dict[str, List[nn.Parameter]]:
        g = super().groups()
        if self.address != "none":
            g["qk"].append(self.address_net.kernels)
        return g

    def _run_bound_decoder_attn(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        uq: Optional[torch.Tensor],
        uk: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if uq is not None and uk is not None:
            inv_norm = 1.0 / math.sqrt(1.0 + self.gain * self.gain)
            q_in = (q_in + self.gain * uq.to(dtype=q_in.dtype)) * inv_norm
            k_in = (k_in + self.gain * uk.to(dtype=k_in.dtype)) * inv_norm

        B, T, D = q_in.shape
        H = self.heads
        d_h = self.head_dim

        q = self.dec_attn.q_proj(q_in)
        if self.sharp != 1.0:
            q = q * self.sharp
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

        # 1. Token embedding (without position for address='token') & positional embedding
        tok = self.tok_emb(x)
        h0 = tok + self.pos_emb[:T].unsqueeze(0)

        # 2. Fine + Coarse U-Net trunk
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

        # Causal local address vectors (U, W)
        uq: Optional[torch.Tensor] = None
        uk: Optional[torch.Tensor] = None
        if self.address == "token":
            uq, uk = self.address_net(_rms_norm_no_param(tok))
        elif self.address == "fine":
            uq, uk = self.address_net(_rms_norm_no_param(F_seq))

        # Base carrier R for V channel
        if self.carrier == "merged":
            R = M
        elif self.carrier == "fine":
            R = F_seq
        else:  # self.carrier == "lexical"
            R = h0

        # 3 & 4. Decoder attention with addressing + sharp, and MoE by site
        if self.site == "after":
            norm_M = self.dec_attn_norm(M)
            norm_R = norm_M if self.carrier == "merged" else self.dec_attn_norm(R)
            q, k, v, read, attn_delta = self._run_bound_decoder_attn(
                norm_M, norm_M, norm_R, uq, uk
            )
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

            q, k, v, read, attn_delta = self._run_bound_decoder_attn(
                q_in, k_in, v_in, uq, uk
            )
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
            if self.address != "none":
                out["uq"] = uq
                out["uk"] = uk
        return out
