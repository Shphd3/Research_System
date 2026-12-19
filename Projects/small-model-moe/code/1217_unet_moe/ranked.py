from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .binding import Bound
    from .pyramid import _check_pos_int
except ImportError:
    from binding import Bound
    from pyramid import _check_pos_int

__all__ = ["Ranked"]


class Ranked(Bound):
    """Bound variant reallocating decoder attention width between QK match (A) and VO value (2D-A)."""

    def __init__(
        self,
        *args,
        read_heads: Optional[int] = None,
        match_width: Optional[int] = None,
        **kwargs,
    ):
        if read_heads is not None:
            read_heads = _check_pos_int(read_heads, "read_heads")
        if match_width is not None:
            match_width = _check_pos_int(match_width, "match_width")

        super().__init__(*args, **kwargs)

        D = self.dim
        H_r = self.heads if read_heads is None else read_heads
        A = D if match_width is None else match_width
        B_w = 2 * D - A

        if A < 1 or B_w < 1:
            raise ValueError(
                f"match_width A ({A}) and value_width 2*dim-A ({B_w}) must both be positive "
                f"(expected 1 <= match_width <= {2 * D - 1})"
            )
        if A % H_r != 0:
            raise ValueError(
                f"match_width ({A}) must be divisible by read_heads ({H_r})"
            )
        if B_w % H_r != 0:
            raise ValueError(
                f"value_width 2*dim-match_width ({B_w}) must be divisible by read_heads ({H_r})"
            )

        self.read_heads = H_r
        self.match_width = A
        self.value_width = B_w
        self.match_head_dim = A // H_r
        self.value_head_dim = B_w // H_r

        if A != D:
            self.dec_attn.q_proj = nn.Linear(D, A, bias=False)
            self.dec_attn.k_proj = nn.Linear(D, A, bias=False)
            self.dec_attn.v_proj = nn.Linear(D, B_w, bias=False)
            self.dec_attn.o_proj = nn.Linear(B_w, D, bias=False)
            if self.match_init == "copy":
                with torch.no_grad():
                    self.dec_attn.k_proj.weight.copy_(self.dec_attn.q_proj.weight)

    def _run_bound_decoder_attn(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        uq: Optional[torch.Tensor],
        uk: Optional[torch.Tensor],
        mask: Optional[torch.Tensor] = None,
        value_revision: Optional[Tuple[torch.Tensor, int]] = None,
        age_inputs: Optional[Tuple[torch.Tensor,torch.Tensor]] = None,
        first_value: Optional[torch.Tensor] = None,
        channel_gain: Optional[torch.Tensor] = None,
        query_condition: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if uq is not None and uk is not None:
            inv_norm = 1.0 / math.sqrt(1.0 + self.gain * self.gain)
            q_in = (q_in + self.gain * uq.to(dtype=q_in.dtype)) * inv_norm
            k_in = (k_in + self.gain * uk.to(dtype=k_in.dtype)) * inv_norm

        B, T, _ = q_in.shape
        H_r = self.read_heads
        d_qk = self.match_head_dim
        d_vo = self.value_head_dim

        q = (self.dec_attn.q_proj(q_in) if query_condition is None else
             self.dec_attn.q_proj(q_in, query_condition))
        if channel_gain is not None:
            q = self.role_gain.query(q, channel_gain)
        if self.sharp != 1.0:
            q = q * self.sharp
        k = self.dec_attn.k_proj(k_in)
        v = self.dec_attn.v_proj(v_in)
        if first_value is not None:
            v=(v+first_value.to(v.dtype))*0.5

        qh = q.reshape(B, T, H_r, d_qk).transpose(1, 2)
        kh = k.reshape(B, T, H_r, d_qk).transpose(1, 2)
        vh = v.reshape(B, T, H_r, d_vo).transpose(1, 2)

        late_arrival=None
        if age_inputs is not None:
            assert mask is None and value_revision is None
            kh,vh,late_arrival,_=self.age_mix(kh,vh,*age_inputs)
            k=kh.transpose(1,2).reshape(B,T,self.match_width)
            v=vh.transpose(1,2).reshape(B,T,self.value_width)
        if late_arrival is not None:
            from revised_value import delayed
            read=delayed(qh,kh,vh,late_arrival,lag=1)
        elif value_revision is None:
            read = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask, is_causal=mask is None)
        else:
            from revised_value import delayed
            assert mask is None
            late, age = value_revision
            extra = self.dec_attn.v_proj(late).reshape(B,T,H_r,d_vo).transpose(1,2)
            read = delayed(qh, kh, vh, extra, lag=age)
        read = read.transpose(1, 2).reshape(B, T, self.value_width)
        if channel_gain is not None:
            read = self.role_gain.value(read, channel_gain)
        attn_delta = self.dec_attn.o_proj(read)
        return q, k, v, read, attn_delta
