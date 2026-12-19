"""Matching-pursuit-style residual grouped router for 4-choose-2 MoE FFN routing."""
from __future__ import annotations

import re
from typing import Optional, Union

import torch

_STYLE_RE = re.compile(r"^mp(sub|add|roll|direct|frozen)(25|50|100|150)(raw|rescore)\Z")
_NORM_EPS: float = 1e-8


def parse_style(s: str) -> tuple[str, float, str]:
    """Parse ``mp{sub|add|roll|direct|frozen}{25|50|100|150}{raw|rescore}``."""
    if not isinstance(s, str):
        raise TypeError(f"style must be a str, got {type(s).__name__}")
    match = _STYLE_RE.match(s)
    if match is None:
        raise ValueError(
            "style must match 'mp(sub|add|roll|direct|frozen)(25|50|100|150)(raw|rescore)', "
            f"got {s!r}"
        )
    mode, scale_str, gate_mode = match.groups()
    return mode, int(scale_str) / 100.0, gate_mode


def pursue(
    x: torch.Tensor,
    W: torch.Tensor,
    bias: Optional[torch.Tensor],
    style: str,
    *,
    detail: bool = False,
) -> Union[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]],
]:
    """Perform two-stage matching-pursuit grouped 4-choose-2 routing in FP32.

    Stage 1 selects one first-choice expert ``i`` per group via ``argmax(L + bias)`` and
    forms the damped simultaneous projection ``P = a * (flatten(z) @ W)`` without
    materializing ``[B, T, E, D]``. Stage 2 updates ``x2`` according to ``mode``, recomputes
    ``L2 = x2 @ W.T``, selects a distinct second expert ``j != i`` per group, and computes
    2-way softmax gates using ``(L_i, L_j)`` (``raw``) or ``(L_i, L2_j)`` (``rescore``).

    Runs internally in FP32 with autocast disabled, avoids ``.item()``, CPU syncs, and
    token/expert Python loops. Always returns ``(gate, selected, logits)`` where ``logits``
    is the original unbiased ``L``; when ``detail=True``, appends a diagnostics dict with
    ``first``, ``second``, ``projection``, ``second_logits``, and ``residue``.
    """
    mode, scale, gate_mode = parse_style(style)
    if not isinstance(detail, bool):
        raise TypeError(f"detail must be a bool, got {type(detail).__name__}")

    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a Tensor, got {type(x).__name__}")
    if not isinstance(W, torch.Tensor):
        raise TypeError(f"W must be a Tensor, got {type(W).__name__}")
    if not x.is_floating_point() or x.ndim != 3 or x.shape[2] < 1:
        raise ValueError(
            f"x must be a 3D floating-point tensor [B, T, D>=1], got shape={tuple(x.shape)}, dtype={x.dtype}"
        )
    bsz, seq_len, dim = x.shape

    if not W.is_floating_point() or W.ndim != 2:
        raise ValueError(
            f"W must be a 2D floating-point tensor [4G, D], got shape={tuple(W.shape)}, dtype={W.dtype}"
        )
    if W.shape[1] != dim:
        raise ValueError(f"W second dim must match D ({dim}), got {W.shape[1]}")
    if W.shape[0] < 4 or W.shape[0] % 4 != 0:
        raise ValueError(f"W first dim must be a positive multiple of 4, got {W.shape[0]}")
    if W.device != x.device:
        raise ValueError("W must be on the same device as x")

    groups = W.shape[0] // 4
    if bias is not None:
        if not isinstance(bias, torch.Tensor):
            raise TypeError(f"bias must be a Tensor or None, got {type(bias).__name__}")
        if not bias.is_floating_point() or bias.shape != (groups, 4):
            raise ValueError(
                f"bias must be a floating-point tensor of shape {(groups, 4)}, "
                f"got shape={tuple(bias.shape)}, dtype={bias.dtype}"
            )
        if bias.device != x.device:
            raise ValueError("bias must be on the same device as x")

    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        x_f = x.float()  # [B, T, D]
        w_f = W.float()  # [4G, D]
        b_view = None if bias is None else bias.detach().float().view(1, 1, groups, 4)

        # Stage 1: unbiased logits L, biased ranking for first choice, damped projection P.
        logits = torch.matmul(x_f, w_f.transpose(0, 1)).reshape(bsz, seq_len, groups, 4)
        l_rank = logits if b_view is None else (logits + b_view)
        first = l_rank.argmax(dim=-1, keepdim=True)  # [B, T, G, 1]

        row_norm_sq = w_f.square().sum(dim=-1).clamp_min(_NORM_EPS).reshape(1, 1, groups, 4)
        l_scaled = logits / row_norm_sq
        z = torch.zeros_like(logits).scatter(-1, first, l_scaled.gather(-1, first))

        proj_raw = torch.matmul(z.reshape(bsz, seq_len, 4 * groups), w_f)  # [B, T, D]
        xp = (x_f * proj_raw).sum(dim=-1, keepdim=True)
        pp = proj_raw.square().sum(dim=-1, keepdim=True).clamp_min(_NORM_EPS)
        step_a = (xp / pp).clamp(0.0, 1.0).detach()
        projection = proj_raw * step_a  # [B, T, D] (unrolled)

        # Stage 2: residual x2, rescore logits L2, second choice != first, 2-way softmax gate.
        if mode == "sub":
            residue = x_f - scale * projection
        elif mode == "add":
            residue = x_f + scale * projection
        elif mode == "roll":
            residue = x_f - scale * torch.roll(projection, shifts=1, dims=-1)
        elif mode == "direct":
            residue = x_f - 0.0 * projection
        else:  # "frozen"
            residue = x_f - scale * projection.detach()

        second_logits = torch.matmul(residue, w_f.transpose(0, 1)).reshape(
            bsz, seq_len, groups, 4
        )
        l2_rank = second_logits if b_view is None else (second_logits + b_view)
        second = l2_rank.scatter(-1, first, float("-inf")).argmax(dim=-1, keepdim=True)

        selected = (
            torch.zeros((bsz, seq_len, groups, 4), dtype=torch.bool, device=x.device)
            .scatter(-1, first, True)
            .scatter(-1, second, True)
        )

        l_first = logits.gather(-1, first)
        l_second = (
            logits.gather(-1, second)
            if gate_mode == "raw"
            else second_logits.gather(-1, second)
        )
        pair_w = torch.softmax(torch.cat((l_first, l_second), dim=-1), dim=-1)
        gate = (
            torch.zeros_like(logits)
            .scatter(-1, first, pair_w[..., :1])
            .scatter(-1, second, pair_w[..., 1:2])
        )

        if detail:
            info = {
                "first": first,
                "second": second,
                "projection": projection,
                "second_logits": second_logits,
                "residue": residue,
            }
            return gate, selected, logits, info
        return gate, selected, logits
