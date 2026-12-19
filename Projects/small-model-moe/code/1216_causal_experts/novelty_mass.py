"""Differentiable novelty-mass isolation gate for causal vocab/pointer mixtures."""
from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Tuple, Union

import torch
from torch import nn
import torch.nn.functional as F

_VALID_MODES: tuple[str, ...] = ("off", "hold", "stop", "bias", "hidden", "stats", "learn")
_NUM_STATS: int = 8

Parts = Tuple[torch.Tensor, Optional[torch.Tensor], Any]


def _masked_logsumexp(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Numerically stable masked logsumexp along dim=-1 with NaN-free backward.

    Returns exact ``-inf`` where ``mask`` is all-False (or all masked values are ``-inf``),
    while keeping all gradients finite (exact 0 for empty/unmasked entries).
    """
    masked_for_max = x.masked_fill(~mask, -float("inf"))
    m = masked_for_max.max(dim=-1, keepdim=True).values
    finite_m = torch.isfinite(m)
    m_safe = torch.where(finite_m, m, torch.zeros_like(m)).detach()
    valid = mask & finite_m
    shifted = torch.where(valid, x - m_safe, torch.zeros_like(x))
    exp_terms = torch.exp(shifted) * valid.to(dtype=x.dtype)
    s = exp_terms.sum(dim=-1, keepdim=True)
    s_safe = torch.where(finite_m, s, torch.ones_like(s))
    out_finite = m_safe + torch.log(s_safe)
    return torch.where(finite_m, out_finite, torch.full_like(out_finite, -float("inf")))


def _partition(x: torch.Tensor, fresh: torch.Tensor):
    """Keep the eager reference on CPU and for small or noncontiguous tensors."""
    if (x.is_cuda and x.dtype == torch.float32 and x.is_contiguous() and
            fresh.is_contiguous() and x.shape[-1] in (256,1024,4096,8192,16384) and x.numel()):
        from mass_reduction import PairReduction
        return PairReduction.apply(x,fresh)
    return _masked_logsumexp(x,fresh),_masked_logsumexp(x,~fresh)


def _safe_log(p: torch.Tensor) -> torch.Tensor:
    """Elementwise ``log(p)`` returning ``-inf`` for ``p <= 0`` without NaN gradients."""
    pos = p > 0
    p_safe = torch.where(pos, p, torch.ones_like(p))
    return torch.where(pos, torch.log(p_safe), torch.full_like(p, -float("inf")))


def _safe_logaddexp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Numerically stable ``log(exp(a) + exp(b))`` safe when either or both are ``-inf``."""
    m = torch.maximum(a, b)
    finite_m = torch.isfinite(m)
    m_safe = torch.where(finite_m, m, torch.zeros_like(m)).detach()
    a_fin = torch.isfinite(a) & finite_m
    b_fin = torch.isfinite(b) & finite_m
    ea = torch.exp(torch.where(a_fin, a - m_safe, torch.zeros_like(a))) * a_fin.to(dtype=a.dtype)
    eb = torch.exp(torch.where(b_fin, b - m_safe, torch.zeros_like(b))) * b_fin.to(dtype=b.dtype)
    s = ea + eb
    s_safe = torch.where(finite_m, s, torch.ones_like(s))
    return torch.where(finite_m, m_safe + torch.log(s_safe), torch.full_like(a, -float("inf")))


def _has_disable(disable: Union[str, Iterable[str]], flag: str) -> bool:
    if isinstance(disable, str):
        return disable == flag
    found = False
    for item in disable:
        if not isinstance(item, str):
            raise TypeError(f"disable entries must be str, got {type(item).__name__}")
        if item == flag:
            found = True
    return found


def _validate_parts(
    name: str,
    parts: Any,
    batch: int,
    seq_len: int,
    device: torch.device,
) -> Parts:
    if not isinstance(parts, (tuple, list)) or len(parts) != 3:
        raise ValueError(f"{name} must be a 3-tuple (lp, gate, a), got {type(parts).__name__}")
    lp, gate, a = parts
    if not isinstance(lp, torch.Tensor):
        raise TypeError(f"{name}[0] (lp) must be a Tensor, got {type(lp).__name__}")
    if not lp.is_floating_point():
        raise ValueError(f"{name}[0] (lp) must be floating-point, got dtype {lp.dtype}")
    if lp.ndim != 3 or lp.shape[0] != batch or lp.shape[1] != seq_len or lp.shape[2] < 1:
        raise ValueError(
            f"{name}[0] (lp) must have shape ({batch}, {seq_len}, V>=1), got {tuple(lp.shape)}"
        )
    if lp.device != device:
        raise ValueError(f"{name}[0] (lp) must be on device {device}, got {lp.device}")
    if gate is not None:
        if not isinstance(gate, torch.Tensor):
            raise TypeError(f"{name}[1] (gate) must be a Tensor or None, got {type(gate).__name__}")
        if not gate.is_floating_point():
            raise ValueError(f"{name}[1] (gate) must be floating-point, got dtype {gate.dtype}")
        if (
            gate.ndim != 3
            or gate.shape[0] != batch
            or gate.shape[1] != seq_len
            or gate.shape[2] < 1
        ):
            raise ValueError(
                f"{name}[1] (gate) must have shape ({batch}, {seq_len}, 1+P), "
                f"got {tuple(gate.shape)}"
            )
        if gate.device != device:
            raise ValueError(f"{name}[1] (gate) must be on device {device}, got {gate.device}")
    return lp, gate, a


def _novelty_log_masses(
    lf: torch.Tensor,
    ls: torch.Tensor,
    gate: Optional[torch.Tensor],
    work_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(log_p_new, log_p_old, log_gate0)`` all of shape ``[B, T, 1]``."""
    if gate is None:
        log_gate0 = torch.zeros_like(lf)
        return lf, ls, log_gate0

    gate_w = gate.to(dtype=work_dtype)
    gate0 = gate_w[..., :1]
    log_gate0 = _safe_log(gate0)
    log_p_new = log_gate0 + lf
    log_vocab_old = log_gate0 + ls
    if gate_w.shape[-1] > 1:
        copy_sum = gate_w[..., 1:].sum(dim=-1, keepdim=True)
        log_copy = _safe_log(copy_sum)
        log_p_old = _safe_logaddexp(log_copy, log_vocab_old)
    else:
        log_p_old = log_vocab_old
    return log_p_new, log_p_old, log_gate0


def split_mass(
    lp: torch.Tensor,
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split vocab log-probabilities into unseen (fresh) and seen causal prefix masses.

    Args:
        lp: Normalized ``log_softmax`` tensor of shape ``[B, T, V]``.
        x: Token index ``LongTensor`` of shape ``[B, T]`` on the same device as ``lp``.

    Returns:
        ``(fresh_bool [B, T, V], lf [B, T, 1], ls [B, T, 1])`` where ``fresh_bool[b, t, v]``
        is ``True`` iff token ``v`` has not appeared in ``x[b, :t + 1]``, ``lf`` is the log
        total vocab mass on fresh tokens (``-inf`` when none remain, with NaN-free backward),
        and ``ls`` is the log total vocab mass on seen tokens.
    """
    if not isinstance(lp, torch.Tensor):
        raise TypeError(f"lp must be a Tensor, got {type(lp).__name__}")
    if not lp.is_floating_point():
        raise ValueError(f"lp must be floating-point, got dtype {lp.dtype}")
    if lp.ndim != 3 or lp.shape[2] < 1:
        raise ValueError(f"lp must have shape [B, T, V>=1], got {tuple(lp.shape)}")
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a Tensor, got {type(x).__name__}")
    if x.dtype != torch.long:
        raise ValueError(f"x must have dtype torch.long, got {x.dtype}")
    if x.ndim != 2 or x.shape != lp.shape[:2]:
        raise ValueError(f"x must have shape {tuple(lp.shape[:2])}, got {tuple(x.shape)}")
    if x.device != lp.device:
        raise ValueError(f"x must be on device {lp.device}, got {x.device}")

    batch, seq_len, vocab = lp.shape
    work_dtype = torch.float64 if lp.dtype == torch.float64 else torch.float32

    first_pos = torch.full((batch, vocab), seq_len, device=x.device, dtype=torch.long)
    if batch > 0 and seq_len > 0:
        pos = torch.arange(seq_len, device=x.device, dtype=torch.long).unsqueeze(0).expand(batch, seq_len)
        first_pos.scatter_reduce_(1, x, pos, reduce="amin", include_self=True)
    t_grid = torch.arange(seq_len, device=x.device, dtype=torch.long).view(1, seq_len, 1)
    fresh_bool = first_pos.unsqueeze(1) > t_grid

    with torch.amp.autocast(device_type=lp.device.type, enabled=False):
        lp_w = lp.to(dtype=work_dtype)
        lf, ls = _partition(lp_w, fresh_bool)

    return fresh_bool, lf, ls


class MassGate(nn.Module):
    """Differentiable novelty-mass gate preserving intra-fresh and intra-seen rankings.

    Multiplies all unseen (fresh) vocab probabilities by ``exp(d)`` while keeping seen
    vocab and copy-pointer probabilities unscaled, then renormalizes the full mixture.
    """

    def __init__(self, hidden: int, mode: str, strength: float = 1.0) -> None:
        super().__init__()
        if isinstance(hidden, bool) or not isinstance(hidden, int) or hidden < 1:
            raise ValueError(f"hidden must be an int >= 1, got {hidden!r}")
        if not isinstance(mode, str) or mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
        if (
            isinstance(strength, bool)
            or not isinstance(strength, (int, float))
            or not math.isfinite(strength)
            or strength < 0.0
        ):
            raise ValueError(f"strength must be a finite real number >= 0, got {strength!r}")

        self.hidden = hidden
        self.mode = mode
        self.strength = float(strength)

        # Parameterless modes ('off', 'hold', 'stop') create no parameters and never touch RNG.
        if self.mode == "bias":
            self.bias = nn.Parameter(torch.zeros(()))
        elif self.mode == "hidden":
            self.proj = nn.Linear(self.hidden, 1, bias=True)
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
        elif self.mode in ("stats", "learn"):
            self.stats_proj = nn.Linear(_NUM_STATS, 1, bias=True)
            nn.init.zeros_(self.stats_proj.weight)
            nn.init.zeros_(self.stats_proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        common: Parts,
        revised: Parts,
        disable: Union[str, Iterable[str]] = (),
    ) -> tuple[Parts, dict[str, torch.Tensor]]:
        """Re-weight total fresh-token mixture probability and return ``(parts, info)``."""
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be a Tensor, got {type(x).__name__}")
        if x.dtype != torch.long:
            raise ValueError(f"x must have dtype torch.long, got {x.dtype}")
        if x.ndim != 2:
            raise ValueError(f"x must have shape [B, T], got {tuple(x.shape)}")
        batch, seq_len = x.shape
        device = x.device

        if not isinstance(h, torch.Tensor):
            raise TypeError(f"h must be a Tensor, got {type(h).__name__}")
        if not h.is_floating_point():
            raise ValueError(f"h must be floating-point, got dtype {h.dtype}")
        if h.shape != (batch, seq_len, self.hidden):
            raise ValueError(
                f"h must have shape {(batch, seq_len, self.hidden)}, got {tuple(h.shape)}"
            )
        if h.device != device:
            raise ValueError(f"h must be on device {device}, got {h.device}")

        c_lp, c_gate, _ = _validate_parts("common", common, batch, seq_len, device)
        r_lp, r_gate, r_a = _validate_parts("revised", revised, batch, seq_len, device)
        if c_lp.shape[2] != r_lp.shape[2]:
            raise ValueError(
                f"common.lp and revised.lp vocab sizes must match, "
                f"got {c_lp.shape[2]} and {r_lp.shape[2]}"
            )
        if (c_gate is None) != (r_gate is None):
            raise ValueError("common.gate and revised.gate must both be None or both be Tensors")
        if c_gate is not None and r_gate is not None and c_gate.shape != r_gate.shape:
            raise ValueError(
                f"common.gate and revised.gate shapes must match, "
                f"got {tuple(c_gate.shape)} and {tuple(r_gate.shape)}"
            )

        disabled = self.mode == "off" or _has_disable(disable, "allocation")

        fp_inputs = [c_lp, r_lp, h]
        if c_gate is not None:
            fp_inputs.append(c_gate)
        if r_gate is not None:
            fp_inputs.append(r_gate)
        work_dtype = (
            torch.float64
            if all(t.dtype == torch.float64 for t in fp_inputs)
            else torch.float32
        )

        fresh_bool, lf0, ls0 = split_mass(c_lp, x)
        has_fresh = fresh_bool.any(dim=-1, keepdim=True)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            r_lp_w = r_lp.to(dtype=work_dtype)
            lf0_w = lf0.to(dtype=work_dtype)
            ls0_w = ls0.to(dtype=work_dtype)
            if r_lp is c_lp:
                lf1_w, ls1_w = lf0_w, ls0_w
            else:
                lf1_w, ls1_w = _partition(r_lp_w, fresh_bool)

            log_p_new_0, log_p_old_0, _ = _novelty_log_masses(lf0_w, ls0_w, c_gate, work_dtype)
            log_p_new_1, log_p_old_1, log_gate0 = _novelty_log_masses(
                lf1_w, ls1_w, r_gate, work_dtype
            )

            zeros = torch.zeros((batch, seq_len, 1), device=device, dtype=work_dtype)
            valid_0 = has_fresh & torch.isfinite(log_p_new_0) & torch.isfinite(log_p_old_0)
            valid_1 = has_fresh & torch.isfinite(log_p_new_1) & torch.isfinite(log_p_old_1)

            l0 = torch.where(valid_0, log_p_new_0, zeros) - torch.where(valid_0, log_p_old_0, zeros)
            l1 = torch.where(valid_1, log_p_new_1, zeros) - torch.where(valid_1, log_p_old_1, zeros)

            if disabled:
                info = {
                    "d": zeros,
                    "logit_base": l0,
                    "logit_full": l1,
                    "logit_after": l1,
                }
                out_rev: Parts = revised if isinstance(revised, tuple) else (r_lp, r_gate, r_a)
                return out_rev, info

            if self.mode == "hold":
                d_raw = self.strength * (l0 - l1)
            elif self.mode == "stop":
                d_raw = self.strength * (l0 - l1).detach()
            elif self.mode == "bias":
                d_raw = self.strength * self.bias.to(dtype=work_dtype).view(1, 1, 1).expand(
                    batch, seq_len, 1
                )
            elif self.mode == "hidden":
                h_w = h.to(dtype=work_dtype)
                d_raw = self.strength * F.linear(
                    h_w,
                    self.proj.weight.to(dtype=work_dtype),
                    self.proj.bias.to(dtype=work_dtype),
                )
            else:  # "stats" or "learn"
                lf0_safe = torch.where(has_fresh & torch.isfinite(lf0_w), lf0_w, zeros)
                lf1_safe = torch.where(has_fresh & torch.isfinite(lf1_w), lf1_w, zeros)
                lg0_safe = torch.where(torch.isfinite(log_gate0), log_gate0, zeros)
                log1p_t = (
                    torch.log1p(torch.arange(seq_len, device=device, dtype=work_dtype))
                    .view(1, seq_len, 1)
                    .expand(batch, seq_len, 1)
                )
                distinct = (~fresh_bool).sum(dim=-1, keepdim=True).to(dtype=work_dtype)
                log1p_distinct = torch.log1p(distinct)
                stats = torch.cat(
                    [
                        l0,
                        l1,
                        l0 - l1,
                        lf0_safe,
                        lf1_safe,
                        lg0_safe,
                        log1p_t,
                        log1p_distinct,
                    ],
                    dim=-1,
                ).detach()
                lin_out = F.linear(
                    stats,
                    self.stats_proj.weight.to(dtype=work_dtype),
                    self.stats_proj.bias.to(dtype=work_dtype),
                )
                if self.mode == "stats":
                    d_raw = self.strength * lin_out
                else:  # "learn"
                    d_raw = self.strength * torch.sigmoid(lin_out) * (l0 - l1)

            d = torch.where(has_fresh, d_raw, zeros)

            is_new = fresh_bool.to(dtype=work_dtype)
            log_z_vocab = _safe_logaddexp(lf1_w + d, ls1_w)
            out_lp = r_lp_w + d * is_new - log_z_vocab

            if r_gate is None:
                out_gate: Optional[torch.Tensor] = None
            else:
                r_gate_w = r_gate.to(dtype=work_dtype)
                log_g = _safe_log(r_gate_w)
                if r_gate_w.shape[-1] > 1:
                    log_w = torch.cat([log_g[..., :1] + log_z_vocab, log_g[..., 1:]], dim=-1)
                else:
                    log_w = log_g + log_z_vocab
                valid_w = torch.isfinite(log_w)
                log_z_mix = _masked_logsumexp(log_w, valid_w)
                out_gate = torch.exp(
                    torch.where(valid_w, log_w - log_z_mix, torch.zeros_like(log_w))
                ) * valid_w.to(dtype=work_dtype)

            info = {
                "d": d,
                "logit_base": l0,
                "logit_full": l1,
                "logit_after": l1 + d,
            }
            return (out_lp, out_gate, r_a), info
