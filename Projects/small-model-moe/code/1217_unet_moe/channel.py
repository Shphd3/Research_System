"""Fixed-budget conditioned channel transformation for U-Net decoder MoE experts."""
from __future__ import annotations

import math
from typing import Tuple, Union

import torch
import torch.nn.functional as F

__all__ = ["transform"]

_MODES = frozenset({"silu", "gelu", "mod", "bilinear", "pos", "complement"})


def transform(
    content: torch.Tensor,
    condition: torch.Tensor,
    w1: torch.Tensor,
    wg: torch.Tensor,
    w2: torch.Tensor,
    gates: torch.Tensor,
    *,
    mode: str = "silu",
    k: int = 0,
    gain: float = 1.0,
    trace: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Apply conditioned per-expert channel transform and mix expert outputs by gates."""
    if content.ndim != 3:
        raise ValueError(f"content must be 3D [B, T, D], got {tuple(content.shape)}")
    B, T, D = content.shape
    if B < 1 or T < 1 or D < 1:
        raise ValueError(f"content dimensions must be positive, got {tuple(content.shape)}")
    if condition.shape != (B, T, D):
        raise ValueError(f"condition shape {tuple(condition.shape)} must match {(B, T, D)}")

    if w1.ndim != 3:
        raise ValueError(f"w1 must be 3D [E, D, H], got {tuple(w1.shape)}")
    E, Dw, H = w1.shape
    if E < 1 or H < 1 or Dw != D:
        raise ValueError(f"w1 shape {tuple(w1.shape)} incompatible with D={D}")
    if wg.shape != (E, D, H):
        raise ValueError(f"wg shape {tuple(wg.shape)} must match {(E, D, H)}")
    if w2.shape != (E, H, D):
        raise ValueError(f"w2 shape {tuple(w2.shape)} must match {(E, H, D)}")
    if gates.shape != (B, T, E):
        raise ValueError(f"gates shape {tuple(gates.shape)} must match {(B, T, E)}")

    if mode not in _MODES:
        raise ValueError(f"mode must be one of {sorted(_MODES)}, got {mode!r}")
    if isinstance(k, bool) or not isinstance(k, int) or k < 0 or k > H:
        raise ValueError(f"k must be an int in [0, {H}], got {k!r}")
    if isinstance(gain, bool) or not isinstance(gain, (int, float)):
        raise TypeError(f"gain must be a real number, got {type(gain).__name__}")
    gain_f = float(gain)
    if not math.isfinite(gain_f) or gain_f < 0.0:
        raise ValueError(f"gain must be finite and >= 0, got {gain!r}")
    if not isinstance(trace, bool):
        raise TypeError(f"trace must be a bool, got {type(trace).__name__}")

    N = B * T
    c_exp = content.reshape(N, D).unsqueeze(0).expand(E, N, D)
    cond_exp = condition.reshape(N, D).unsqueeze(0).expand(E, N, D)

    a = torch.bmm(c_exp, w1)       # [E, N, H]
    b = torch.bmm(cond_exp, wg)    # [E, N, H]

    if mode == "silu":
        h = a * F.silu(b)
    elif mode == "gelu":
        h = a * F.gelu(b)
    elif mode == "mod":
        h = F.gelu(a) * (1.0 + gain_f * torch.tanh(b))
    elif mode == "bilinear":
        h = a * b
    elif mode == "pos":
        h = F.relu(a) * b
    else:  # mode == "complement"
        h = F.gelu(a) * (1.0 + gain_f * (2.0 * torch.sigmoid(b) - 1.0))

    if 0 < k < H:
        with torch.no_grad():
            score = h.abs()
            if score.dtype == torch.bfloat16:
                score = score.float()
            idx = torch.topk(score, k=k, dim=-1, largest=True, sorted=False).indices
            mask = torch.zeros(h.shape, dtype=torch.bool, device=h.device)
            mask.scatter_(-1, idx, True)
        h = torch.where(mask, h, h.new_zeros(()))

    expert_out = torch.bmm(h, w2).transpose(0, 1).reshape(B, T, E, D)
    output = (expert_out * gates.to(dtype=expert_out.dtype).unsqueeze(-1)).sum(dim=-2)

    if trace:
        return output, h.transpose(0, 1).reshape(B, T, E, H), expert_out
    return output
