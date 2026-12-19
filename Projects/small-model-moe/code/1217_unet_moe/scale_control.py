"""Three-layer per-layer Top-2 MoE resolution and skip control."""
from __future__ import annotations

import math
from typing import Any, Dict

import torch
import torch.nn.functional as F

from per_layer import PerLayer

__all__ = ["ScaleControl"]


class ScaleControl(PerLayer):
    """Exact 3-layer PerLayer control swapping only middle-layer resolution and skip merge."""

    def __init__(self, *args: Any, resolution: int = 4, **kwargs: Any) -> None:
        if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution not in (1, 4):
            raise ValueError(f"resolution must be integer 1 or 4, got {resolution!r}")
        super().__init__(*args, **kwargs)
        if self.depth != 3:
            raise ValueError(f"ScaleControl requires depth == 3, got {self.depth}")
        if self.first_window is not None:
            raise ValueError("Resolution controls use global fine attention")
        if self.rotary or self.match != "gg" or self.coupling is not None or self.relation is not None or self.scales is not None:
            raise ValueError("ScaleControl requires absolute position and shared Q/K")
        self.resolution = resolution

    def forward(
        self,
        x: torch.Tensor,
        last: bool = False,
        trace: bool = False,
    ) -> Dict[str, Any]:
        B, T = x.shape
        h0 = self.tok_emb(x) + self.pos_emb[:T].unsqueeze(0)

        use_bal = self.balance == "bal"
        bias0 = self.balance_bias[0] if use_bal else None
        bias1 = self.balance_bias[1] if use_bal else None
        bias2 = self.balance_bias[2] if use_bal else None

        fine, aux0, loads0, w0, s0, v0 = self.layers[0](
            h0, self.topk, bias0, v_source=None
        )

        r = self.resolution
        if r == 1:
            pooled = fine
        else:
            rem = T % r
            fine_pad = F.pad(fine, (0, 0, 0, r - rem)) if rem != 0 else fine
            pooled = fine_pad.reshape(B, -1, r, self.dim).mean(dim=2).to(dtype=fine.dtype)

        g, aux1, loads1, w1, s1, v1 = self.layers[1](
            pooled, self.topk, bias1, v_source=None
        )

        if r == 1:
            coarse = g
        else:
            zero_token = torch.zeros_like(g[:, :1, :])
            table = torch.cat((zero_token, g), dim=1)
            idx = (torch.arange(T, device=g.device) + 1) // r
            coarse = table[:, idx, :]

        merged = (fine + coarse) / math.sqrt(2.0)

        v_src2 = h0 if self.lexical else None
        h2, aux2, loads2, w2, s2, v2 = self.layers[2](
            merged, self.topk, bias2, v_source=v_src2
        )

        logits = self.lm_head(self.final_norm(h2[:, -1, :] if last else h2))
        out: Dict[str, Any] = {
            "logits": logits,
            "aux": torch.stack((aux0, aux1, aux2)).mean(),
            "loads": torch.stack((loads0, loads1, loads2), dim=0),
        }
        if trace:
            out["fine"] = fine
            out["coarse"] = coarse
            out["merged"] = merged
            out["pooled"] = pooled
            out["layer_weights"] = [w0, w1, w2]
            out["layer_scores"] = [s0, s1, s2]
            out["layer_values"] = [v0, v1, v2]
        return out
