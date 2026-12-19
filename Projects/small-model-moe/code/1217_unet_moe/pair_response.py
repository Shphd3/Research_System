"""Counterfactual next-token NLL evaluation for all 6 last-layer Top-2 expert pairs."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

__all__ = ["PAIRS", "choose_pair", "responses"]

PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@torch.no_grad()
def choose_pair(scores: torch.Tensor) -> torch.Tensor:
    """Map [N, 4] router logits to unordered Top-2 pair column indices in 0..5."""
    if not isinstance(scores, torch.Tensor):
        raise ValueError(f"scores must be torch.Tensor, got {type(scores).__name__}")
    if scores.ndim != 2 or scores.shape[1] != 4:
        raise ValueError(f"scores must have shape [N, 4], got {tuple(scores.shape)}")
    if scores.shape[0] < 1:
        raise ValueError(f"scores must be non-empty, got {tuple(scores.shape)}")
    if not scores.is_floating_point():
        raise ValueError(f"scores must be floating-point, got {scores.dtype}")

    top_idx = torch.topk(scores, k=2, dim=-1, largest=True, sorted=False).indices
    lo = torch.minimum(top_idx[:, 0], top_idx[:, 1])
    hi = torch.maximum(top_idx[:, 0], top_idx[:, 1])
    return (lo * (7 - lo)) // 2 + (hi - lo - 1)


@torch.no_grad()
def responses(
    model: torch.nn.Module,
    h: torch.Tensor,
    x: torch.Tensor,
    scores: torch.Tensor,
    target: torch.Tensor,
    chunk: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute last-layer MoE NLL [N, 6] for all 6 expert pairs and native Top-2 pair indices."""
    if not _is_int(chunk) or chunk < 1:
        raise ValueError(f"chunk must be a positive int, got {chunk!r}")
    if model.balance != "aux":
        raise ValueError(f"responses requires model.balance == 'aux', got {model.balance!r}")
    if hasattr(model, "balance_bias"):
        raise ValueError("responses requires a model without balance_bias")

    layer = model.layers[-1]
    if layer.experts != 4:
        raise ValueError(f"responses requires last layer experts == 4, got {layer.experts}")
    if layer.router.bias is not None:
        raise ValueError("responses requires bias-free router")

    if not (
        isinstance(h, torch.Tensor)
        and isinstance(x, torch.Tensor)
        and isinstance(scores, torch.Tensor)
        and isinstance(target, torch.Tensor)
    ):
        raise ValueError("h, x, scores, target must be torch.Tensor")
    if h.ndim != 2 or x.ndim != 2 or scores.ndim != 2 or target.ndim != 1:
        raise ValueError(
            f"expected h[N,D], x[N,D], scores[N,4], target[N], got "
            f"{tuple(h.shape)}, {tuple(x.shape)}, {tuple(scores.shape)}, {tuple(target.shape)}"
        )
    N, D = h.shape
    if N < 1 or D != layer.dim:
        raise ValueError(f"h must have shape [N>=1, {layer.dim}], got {tuple(h.shape)}")
    if x.shape != (N, D):
        raise ValueError(f"x must have shape {(N, D)}, got {tuple(x.shape)}")
    if scores.shape != (N, 4):
        raise ValueError(f"scores must have shape {(N, 4)}, got {tuple(scores.shape)}")
    if target.shape != (N,):
        raise ValueError(f"target must have shape {(N,)}, got {tuple(target.shape)}")
    if not (h.is_floating_point() and x.is_floating_point() and scores.is_floating_point()):
        raise ValueError("h, x, scores must be floating-point tensors")
    if target.dtype != torch.long:
        raise ValueError(f"target must have dtype torch.long, got {target.dtype}")

    device = layer.expert_w1.device
    if h.device != device or x.device != device or scores.device != device or target.device != device:
        raise ValueError(
            f"h, x, scores, target must be on model device {device}, got "
            f"{h.device}, {x.device}, {scores.device}, {target.device}"
        )

    selected = choose_pair(scores)
    pair_idx = torch.tensor(PAIRS, dtype=torch.long, device=device)
    losses = torch.empty((N, 6), dtype=torch.float32, device=device)

    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        M = end - start
        h_c = h[start:end]
        x_c = x[start:end]
        scores_c = scores[start:end]
        target_c = target[start:end]

        with torch.amp.autocast(device_type=device.type, enabled=False):
            pair_logits = scores_c.to(dtype=torch.float32)[:, pair_idx]
            pair_w = F.softmax(pair_logits, dim=-1)
            weights = torch.zeros((M, 6, 4), dtype=torch.float32, device=device)
            weights.scatter_(dim=-1, index=pair_idx.unsqueeze(0).expand(M, 6, 2), src=pair_w)

        x_exp = x_c.unsqueeze(0).expand(4, M, D)
        h_exp = F.gelu(torch.bmm(x_exp, layer.expert_w1))
        y_exp = torch.bmm(h_exp, layer.expert_w2).transpose(0, 1)
        moe_out = (y_exp.unsqueeze(1) * weights.to(dtype=y_exp.dtype).unsqueeze(-1)).sum(dim=-2)
        h_out = h_c.unsqueeze(1) + moe_out
        logits = model.lm_head(model.final_norm(h_out))

        with torch.amp.autocast(device_type=device.type, enabled=False):
            logits_f32 = logits.to(dtype=torch.float32)
            tgt_exp = target_c.unsqueeze(1).expand(M, 6)
            loss_c = F.cross_entropy(
                logits_f32.reshape(M * 6, -1),
                tgt_exp.reshape(M * 6),
                reduction="none",
            ).reshape(M, 6)

        losses[start:end] = loss_c

    return losses, selected
