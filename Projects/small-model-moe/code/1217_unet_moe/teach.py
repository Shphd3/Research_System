from __future__ import annotations

import contextlib
import math
import numbers
from typing import Dict

import torch
import torch.nn.functional as F

try:
    from .cross import Cross
    from .pyramid import _check_choice, _check_pos_int, _disable_autocast
except ImportError:
    from cross import Cross
    from pyramid import _check_choice, _check_pos_int, _disable_autocast

__all__ = ["teach_loss"]

_TEACH_MODES = frozenset({"teach", "permute", "latent", "marginal", "robust", "shuffled", "prior"})
_REQUIRED_OUT_KEYS = ("scores", "attention", "expert_input")
_IGNORE_INDEX = -100


def _check_pos_finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(
            f"{name} must be a positive finite real number (not bool), "
            f"got {type(value).__name__}"
        )
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"{name} must be a positive finite real number, got {value!r}"
        )
    return val


def teach_loss(
    model: Cross,
    out: Dict[str, torch.Tensor],
    y: torch.Tensor,
    mode: str = "teach",
    temperature: float = 1.0,
    period: int = 1,
    noise: float = 0.01,
) -> torch.Tensor:
    """Compute counterfactual per-expert routing supervision loss for Cross(site='after', rule='soft').

    Args:
        model: Cross instance with site='after' and rule='soft'.
        out: Output dict from model(x, last=(y.ndim == 1), trace=True).
        y: Target token indices of shape [B] or [B, T], dtype int64; -100 ignored.
        mode: latent and robust train mixtures, shuffled breaks pairing, prior freezes experts.
        noise: Positive compatibility floor for the robust posterior.
        temperature: Positive finite real scalar; must be 1.0 for 'latent' and 'marginal'.
        period: Positive int; must be 1 for 1D y, and must divide T for 2D y.

    Returns:
        Scalar loss tensor (float64 if model/out are float64, else float32).
    """
    if not isinstance(model, Cross):
        raise TypeError(f"model must be a Cross instance, got {type(model).__name__}")
    if model.site != "after":
        raise ValueError(
            f"teach_loss requires model.site='after', got {model.site!r}"
        )
    if model.rule != "soft":
        raise ValueError(
            f"teach_loss requires model.rule='soft', got {model.rule!r}"
        )

    if mode in ('clean','broken','choice','scramble','remap','prior_only'):
        from functional import support_loss
        return support_loss(model,out,y,mode,noise,temperature,period)
    mode_v = _check_choice(mode, "mode", _TEACH_MODES)
    temp_f = _check_pos_finite_real(temperature, "temperature")
    if mode_v in ("robust","shuffled","prior"):
        assert 0 < noise <= 1.0 and temp_f == 1.0
    if mode_v in ("latent", "marginal") and temp_f != 1.0:
        raise ValueError(
            f"mode={mode_v!r} only supports temperature=1.0, got {temperature!r}"
        )
    period_i = _check_pos_int(period, "period")

    if not isinstance(out, dict):
        raise TypeError(f"out must be a dict, got {type(out).__name__}")
    for key in _REQUIRED_OUT_KEYS:
        if key not in out:
            raise ValueError(
                f"out missing required trace key {key!r}; run model(..., trace=True)"
            )

    scores = out["scores"]
    attention = out["attention"]
    expert_input = out["expert_input"]

    for name, tensor in (
        ("out['scores']", scores),
        ("out['attention']", attention),
        ("out['expert_input']", expert_input),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
        if not tensor.is_floating_point():
            raise TypeError(f"{name} must be floating-point, got dtype {tensor.dtype}")

    if not isinstance(y, torch.Tensor):
        raise TypeError(f"y must be a torch.Tensor, got {type(y).__name__}")
    if y.dtype != torch.int64:
        raise TypeError(f"y must have dtype torch.int64, got {y.dtype}")

    device = model.lm_head.weight.device
    for name, tensor in (
        ("out['scores']", scores),
        ("out['attention']", attention),
        ("out['expert_input']", expert_input),
        ("y", y),
    ):
        if tensor.device != device:
            raise ValueError(
                f"{name} device ({tensor.device}) must match model device ({device})"
            )

    if scores.ndim != 3:
        raise ValueError(
            f"out['scores'] must be 3D [B, T, E], got shape {tuple(scores.shape)}"
        )
    B, T, E = scores.shape
    D = model.dim
    if B < 1 or T < 1 or T > model.span:
        raise ValueError(
            f"Invalid out['scores'] shape {tuple(scores.shape)} for span={model.span}"
        )
    if E != model.experts:
        raise ValueError(
            f"out['scores'] last dim ({E}) must match model.experts ({model.experts})"
        )
    if attention.shape != (B, T, D):
        raise ValueError(
            f"out['attention'] shape {tuple(attention.shape)} must match {(B, T, D)}"
        )
    if expert_input.shape != (B, T, D):
        raise ValueError(
            f"out['expert_input'] shape {tuple(expert_input.shape)} must match {(B, T, D)}"
        )

    if y.ndim == 1:
        if y.shape != (B,):
            raise ValueError(f"1D y shape {tuple(y.shape)} must match {(B,)}")
        if period_i != 1:
            raise ValueError(f"period must be 1 when y is 1D [B], got {period_i}")
        M = B
        scores_sel = scores[:, -1, :]  # [M, E]
        attn_sel = attention[:, -1, :]  # [M, D]
        exp_in_sel = expert_input[:, -1, :]  # [M, D]
        y_sel = y  # [M]
    elif y.ndim == 2:
        if y.shape != (B, T):
            raise ValueError(f"2D y shape {tuple(y.shape)} must match {(B, T)}")
        if T % period_i != 0:
            raise ValueError(
                f"T ({T}) must be divisible by period ({period_i})"
            )
        S = T // period_i
        M = B * S
        row_idx = torch.arange(B, device=device, dtype=torch.int64)
        step_idx = torch.arange(S, device=device, dtype=torch.int64)
        col_idx = (row_idx % period_i).unsqueeze(1) + step_idx.unsqueeze(0) * period_i  # [B, S]

        scores_sel = torch.gather(
            scores, dim=1, index=col_idx.unsqueeze(-1).expand(B, S, E)
        ).reshape(M, E)
        attn_sel = torch.gather(
            attention, dim=1, index=col_idx.unsqueeze(-1).expand(B, S, D)
        ).reshape(M, D)
        exp_in_sel = torch.gather(
            expert_input, dim=1, index=col_idx.unsqueeze(-1).expand(B, S, D)
        ).reshape(M, D)
        y_sel = torch.gather(y, dim=1, index=col_idx).reshape(M)
    else:
        raise ValueError(f"y must be 1D [B] or 2D [B, T], got shape {tuple(y.shape)}")

    work_dtype = (
        torch.float64
        if (
            scores_sel.dtype == torch.float64
            and model.lm_head.weight.dtype == torch.float64
        )
        else torch.float32
    )

    valid = y_sel != _IGNORE_INDEX  # [M] bool
    safe_y = torch.where(valid, y_sel, torch.zeros_like(y_sel))  # [M] int64

    # Recompute per-expert counterfactual predictions only at the M selected positions.
    # Model matmuls inherit caller's autocast; probabilities/logs/sums run with autocast disabled.
    grad_ctx = (
        torch.no_grad()
        if mode_v in ("teach", "permute", "prior")
        else contextlib.nullcontext()
    )
    with grad_ctx:
        x_exp = exp_in_sel.unsqueeze(0).expand(E, M, D)  # [E, M, D]
        h_exp = F.gelu(torch.bmm(x_exp, model.expert_w1))  # [E, M, hidden]
        delta_e = torch.bmm(h_exp, model.expert_w2)  # [E, M, D]
        h_e = attn_sel.unsqueeze(0) + delta_e  # [E, M, D]
        logits_e = model.lm_head(model.final_norm(h_e)).transpose(0, 1)  # [M, E, V]

        with _disable_autocast(device):
            log_probs_e = F.log_softmax(logits_e.to(dtype=work_dtype), dim=-1)
            y_idx = safe_y.reshape(M, 1, 1).expand(M, E, 1)
            a = torch.gather(log_probs_e, dim=-1, index=y_idx).squeeze(-1)  # [M, E]

    with _disable_autocast(device):
        mask_f = valid.to(dtype=work_dtype)  # [M]
        denom = mask_f.sum().clamp_min(1.0)

        if mode_v == "marginal":
            per_pos = -torch.logsumexp(a, dim=-1) + math.log(float(E))
            return (per_pos * mask_f).sum() / denom

        scores_f = scores_sel.to(dtype=work_dtype)  # [M, E]
        log_q = F.log_softmax(scores_f, dim=-1)  # [M, E]

        if mode_v in ("robust","shuffled","prior"):
            # A uniform compatibility floor suppresses the responsibility of
            # examples no existing transformation can predict. y is training-only.
            if mode_v == "shuffled":
                assert y.ndim==1
                log_q = log_q.roll(1, dims=0)
            association = torch.logsumexp(log_q + a, dim=-1)
            per_pos = math.log1p(noise) - torch.logaddexp(
                association, association.new_full((), math.log(noise)))
            return (per_pos * mask_f).sum() / denom
        if mode_v == "latent":
            per_pos = -torch.logsumexp(log_q + a, dim=-1)
            return (per_pos * mask_f).sum() / denom

        r = F.softmax(a.detach() / temp_f, dim=-1)  # [M, E]
        if mode_v == "permute":
            fallback = F.softmax(scores_f.detach(), dim=-1)
            r = torch.where(valid.unsqueeze(-1), r, fallback).roll(shifts=1, dims=0)

        per_pos = -(r * log_q).sum(dim=-1)
        return (per_pos * mask_f).sum() / denom
