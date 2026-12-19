"""Low-dimensional candidate output preview scoring and sparse readout routing."""
from __future__ import annotations

import math
from typing import Iterable, Union

import torch
from torch import nn
import torch.nn.functional as F

_VALID_MODES: tuple[str, ...] = ("link", "stop", "roll", "input", "blind", "cross", "norm")
_VALID_RULES: tuple[str, ...] = ("soft", "signed")
_VALID_DISABLES: frozenset[str] = frozenset({"preview", "misroute", "all"})
_PROJ_SEED: int = 11537
_RMS_EPS: float = 1e-4
_SPHERE_FLOOR_SQ: float = 0.0625


def _check_int_range(name: str, value: int, lo: int, hi: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < lo or (hi is not None and value > hi):
        bound = f"[{lo}, {hi}]" if hi is not None else f">= {lo}"
        raise ValueError(f"{name} must be {bound}, got {value}")
    return value


def _rms_unit(v: torch.Tensor) -> torch.Tensor:
    return v * torch.rsqrt(v.square().mean(dim=-1, keepdim=True) + _RMS_EPS)


def _parse_disable(disable: Union[str, Iterable[str]]) -> set[str]:
    if isinstance(disable, str):
        items = {disable}
    else:
        items = set()
        for item in disable:
            if not isinstance(item, str):
                raise TypeError(f"disable entries must be str, got {type(item).__name__}")
            items.add(item)
    unknown = sorted(items - _VALID_DISABLES)
    if unknown:
        raise ValueError(
            f"Unknown disable flag(s) {unknown}; expected subset of {sorted(_VALID_DISABLES)}"
        )
    return items


class OutputPreview(nn.Module):
    """Score candidate row-operator rewrites in a fixed orthonormal ``d``-dim subspace.

    Computes ``B @ P`` (`[E, K, d]`) before multiplying by ``state`` so neither
    ``[N, E, K, K]`` nor ``[N, E, K]`` is materialized. Supports 7 scoring modes
    (``link``, ``stop``, ``roll``, ``input``, ``blind``, ``cross``, ``norm``) and 2
    sparse readout rules (``soft``, ``signed``) with deterministic lower-index-first
    tie-breaking and FP32 (or FP64 when all inputs are FP64) internal arithmetic.
    """

    def __init__(
        self,
        hidden: int,
        width: int,
        experts: int,
        sample: int,
        keep: int,
        mode: str,
        rule: str,
        scale: float,
    ) -> None:
        super().__init__()
        self.hidden = _check_int_range("hidden", hidden, 1)
        self.width = _check_int_range("width", width, 1)
        self.experts = _check_int_range("experts", experts, 2)
        self.sample = _check_int_range("sample", sample, 1, self.width)
        self.keep = _check_int_range("keep", keep, 1, self.experts)
        if not isinstance(mode, str) or mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
        if not isinstance(rule, str) or rule not in _VALID_RULES:
            raise ValueError(f"rule must be one of {_VALID_RULES}, got {rule!r}")
        if (
            isinstance(scale, bool)
            or not isinstance(scale, (int, float))
            or not math.isfinite(scale)
            or scale < 0.0
        ):
            raise ValueError(f"scale must be a finite real number >= 0, got {scale!r}")

        self.mode = mode
        self.rule = rule
        self.scale = float(scale)

        # Sole trainable parameter: default initialization, identical RNG order across modes.
        self.intent = nn.Linear(self.hidden, self.sample, bias=False)

        # Persistent orthonormal projection buffer [K, d] generated via isolated CPU RNG.
        gen = torch.Generator(device="cpu").manual_seed(_PROJ_SEED)
        raw = torch.randn((self.width, self.sample), generator=gen, dtype=torch.float32)
        q_proj, _ = torch.linalg.qr(raw, mode="reduced")
        self.register_buffer("proj", q_proj.contiguous())

    def forward(
        self,
        h: torch.Tensor,
        state: torch.Tensor,
        matrices: torch.Tensor,
        logits: torch.Tensor,
        *,
        disable: Union[str, Iterable[str]] = (),
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(q [..., E], rank_scores [..., E], preview [..., E, d])``."""
        for name, tensor in (
            ("h", h),
            ("state", state),
            ("matrices", matrices),
            ("logits", logits),
        ):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a Tensor, got {type(tensor).__name__}")
            if not tensor.is_floating_point():
                raise ValueError(f"{name} must be floating-point, got dtype {tensor.dtype}")

        if h.ndim < 1 or h.shape[-1] != self.hidden:
            raise ValueError(f"h must have shape [..., {self.hidden}], got {tuple(h.shape)}")
        lead = h.shape[:-1]

        if state.ndim != len(lead) + 2 or state.shape[:-2] != lead or state.shape[-1] != self.width:
            raise ValueError(
                f"state must have shape {(*lead, 1, self.width)} or "
                f"{(*lead, self.experts, self.width)}, got {tuple(state.shape)}"
            )
        state_slots = state.shape[-2]
        if state_slots not in (1, self.experts):
            raise ValueError(
                f"state slot dim must be 1 or E ({self.experts}), got {state_slots}"
            )
        if self.rule == "signed" and state_slots != 1:
            raise ValueError(
                f"rule='signed' requires shared state with slot dim 1, got {state_slots}"
            )

        if matrices.shape != (self.experts, self.width, self.width):
            raise ValueError(
                f"matrices must have shape {(self.experts, self.width, self.width)}, "
                f"got {tuple(matrices.shape)}"
            )
        if logits.shape != (*lead, self.experts):
            raise ValueError(
                f"logits must have shape {(*lead, self.experts)}, got {tuple(logits.shape)}"
            )
        if state.device != h.device or matrices.device != h.device or logits.device != h.device:
            raise ValueError("h, state, matrices, and logits must be on the same device")

        disable_set = _parse_disable(disable)

        all_double = (
            h.dtype == torch.float64
            and state.dtype == torch.float64
            and matrices.dtype == torch.float64
            and logits.dtype == torch.float64
        )
        work_dtype = torch.float64 if all_double else torch.float32
        n_lead = math.prod(lead) if lead else 1
        experts = self.experts
        width = self.width
        sample = self.sample

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            h_w = h.to(dtype=work_dtype)
            s_w = state.to(dtype=work_dtype)
            b_w = matrices.to(dtype=work_dtype)
            l_w = logits.to(dtype=work_dtype)
            p_w = self.proj.to(dtype=work_dtype)  # [K, d]
            intent_w = self.intent.weight.to(dtype=work_dtype)  # [d, hidden]

            # 1. Compute unnormalized preview [..., E, d] via B @ P first (no N*E*K*K or N*E*K).
            if self.mode == "input":
                x_proj = torch.matmul(s_w, p_w)  # [..., 1 or E, d]
                preview = x_proj.expand(*lead, experts, sample)
            else:
                if self.mode == "stop":
                    b_use = b_w.detach()
                elif self.mode == "roll":
                    b_use = torch.roll(b_w, shifts=1, dims=0)
                else:  # "link", "blind", "cross", "norm"
                    b_use = b_w

                bp = torch.matmul(b_use, p_w)  # [E, K, d]
                if state_slots == 1:
                    s_flat = s_w.reshape(n_lead, width)  # [N, K]
                    bp_mat = bp.transpose(0, 1).reshape(width, experts * sample)  # [K, E*d]
                    preview = torch.matmul(s_flat, bp_mat).reshape(*lead, experts, sample)
                else:
                    s_ebk = s_w.reshape(n_lead, experts, width).transpose(0, 1)  # [E, N, K]
                    preview = (
                        torch.bmm(s_ebk, bp)
                        .transpose(0, 1)
                        .reshape(*lead, experts, sample)
                    )

            # 2. Compute intent and per-expert preview score g [..., E].
            intent_raw = F.linear(h_w, intent_w)  # [..., d]
            if self.mode == "norm":
                zero_intent = (intent_raw * 0.0).sum(dim=-1, keepdim=True)
                g = 0.5 * torch.log(preview.square().mean(dim=-1) + _RMS_EPS) + zero_intent
            else:
                r_prev = _rms_unit(preview)  # [..., E, d]
                r_int = _rms_unit(intent_raw)  # [..., d]
                if self.mode == "cross":
                    r_int = torch.roll(r_int, shifts=1, dims=-1)
                g = (r_prev * r_int.unsqueeze(-2)).sum(dim=-1) * (1.0 / math.sqrt(sample))

            if "misroute" in disable_set:
                g = torch.roll(g, shifts=1, dims=-1)

            g_centered = g - g.mean(dim=-1, keepdim=True)
            eff_scale = (
                0.0 if (self.mode == "blind" or "preview" in disable_set) else self.scale
            )
            rank_scores = l_w + eff_scale * g_centered

            # 3. Sparse readout rule with deterministic lower-index-first tie-breaking.
            keep_eff = experts if "all" in disable_set else self.keep
            if self.rule == "soft":
                if keep_eff == experts:
                    q = rank_scores.softmax(dim=-1)
                else:
                    top_vals, top_idx = torch.sort(
                        rank_scores, dim=-1, descending=True, stable=True
                    )
                    kept_w = top_vals[..., :keep_eff].softmax(dim=-1)
                    q = torch.zeros_like(rank_scores).scatter(-1, top_idx[..., :keep_eff], kept_w)
            else:  # "signed"
                e_float = float(experts)
                t = rank_scores - rank_scores.mean(dim=-1, keepdim=True)
                denom = torch.sqrt(t.square().mean(dim=-1, keepdim=True) + _SPHERE_FLOOR_SQ)
                delta = (math.sqrt(experts - 1) / e_float) * (t / denom)
                if keep_eff == experts:
                    b = delta
                else:
                    _, top_idx = torch.sort(delta.abs(), dim=-1, descending=True, stable=True)
                    kept_idx = top_idx[..., :keep_eff]
                    b = torch.zeros_like(delta).scatter(-1, kept_idx, delta.gather(-1, kept_idx))
                q = (1.0 / e_float) + b - b.mean(dim=-1, keepdim=True)

            return q, rank_scores, preview
