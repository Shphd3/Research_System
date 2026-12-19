"""Learnable causal self-token discount separating diagonal memory boost from cross-token association."""
from __future__ import annotations

import math
from typing import Iterable, Optional, Union

import torch
from torch import nn
import torch.nn.functional as F

_PARAM_FREE_MODES: tuple[str, ...] = ("off", "fixed")
_LEARNABLE_MODES: tuple[str, ...] = (
    "scalar",
    "reader",
    "writer",
    "both",
    "shifted",
    "plain",
    "detach",
)
_VALID_MODES: tuple[str, ...] = _PARAM_FREE_MODES + _LEARNABLE_MODES
_RMS_EPS: float = 1e-5


def _parse_disable(disable: Union[str, Iterable[str]]) -> set[str]:
    if isinstance(disable, str):
        items = {disable}
    else:
        items = set()
        for item in disable:
            if not isinstance(item, str):
                raise TypeError(f"disable entries must be str, got {type(item).__name__}")
            items.add(item)
    if "nodiscount" in items and "constant" in items:
        raise ValueError("Conflicting disable flags: 'nodiscount' and 'constant' cannot both be set")
    return items


class DiagonalRoute(nn.Module):
    """Subtract a learnable causal self-token discount from memory-revised vocab logits.

    Computes ``scores = z - d`` without mutating ``z`` and without allocating ``[B, T, T, V]``,
    ``[B, T, T, H]``, or ``[B, T, V]`` token masks (at most ``[B, T, T]`` intermediate tensors):

    - ``w_0 = 1``, ``w_t = gamma_t.detach() * strength_{t-1}`` for ``t >= 1``.
    - ``a_j = ||U[x_j]||_2^2 * w_j`` (or its causal prefix average ``mean_{s<=j} a_s`` for ``plain``).
    - ``g_t = r_t * rsqrt(mean_K(cumsum(D)_t^2) + 1e-5)``.
    - ``d[b, t, v] = g_t * sum_{j <= t} 1[x_{b, j} == v] * a_j * c_{t, j}``.

    Precision:
        Runs internally with autocast disabled in FP64 when all floating-point inputs are
        ``torch.float64``, and in FP32 otherwise (including mixed dtypes and BF16 autocast).
        Output ``scores`` and all ``details`` tensors share this working dtype.

    Returned ``details`` shapes:
        - ``"a"``: ``[B, T]`` — per-write self-score ``a_j``.
        - ``"g"``: ``[B, T]`` — per-step read gain ``g_t``.
        - ``"coeff"``: ``[B, T, T]`` — discount coefficient ``c_{t, j}`` on lower triangle ``j <= t``,
          exact ``0`` on strict upper triangle ``j > t``.
        - ``"debit"``: ``[B, T, T]`` — ``g_t * a_j * c_{t, j}`` on lower triangle ``j <= t``,
          exact ``0`` on strict upper triangle ``j > t``.
    """

    def __init__(self, hidden: int, mode: str, initial: float) -> None:
        super().__init__()
        if isinstance(hidden, bool) or not isinstance(hidden, int) or hidden < 1:
            raise ValueError(f"hidden must be an int >= 1, got {hidden!r}")
        if not isinstance(mode, str) or mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
        if (
            isinstance(initial, bool)
            or not isinstance(initial, (int, float))
            or not math.isfinite(initial)
        ):
            raise ValueError(f"initial must be a finite real number, got {initial!r}")

        init_f = float(initial)
        if mode in _LEARNABLE_MODES:
            if not (0.0 < init_f < 1.0):
                raise ValueError(
                    f"Learnable mode {mode!r} requires 0 < initial < 1, got {initial!r}"
                )
        else:
            if not (0.0 <= init_f <= 1.0):
                raise ValueError(
                    f"Mode {mode!r} requires 0 <= initial <= 1, got {initial!r}"
                )

        self.hidden = hidden
        self.mode = mode
        self.initial = init_f

        # Parameter-free modes ('off', 'fixed') create no trainable parameters.
        if self.mode in _LEARNABLE_MODES:
            logit_init = math.log(init_f / (1.0 - init_f))
            self.base = nn.Parameter(torch.tensor(logit_init, dtype=torch.float32))
            self.A = nn.Linear(self.hidden, 1, bias=False)
            self.L = nn.Linear(self.hidden, 1, bias=False)
            nn.init.zeros_(self.A.weight)
            nn.init.zeros_(self.L.weight)

    def forward(
        self,
        z: torch.Tensor,
        x: torch.Tensor,
        h: torch.Tensor,
        U: torch.Tensor,
        D: torch.Tensor,
        gamma: torch.Tensor,
        strength: Optional[torch.Tensor],
        r: torch.Tensor,
        disable: Union[str, Iterable[str]] = (),
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return ``(scores [B, T, V], details)`` without mutating any input tensor."""
        for name, tensor in (
            ("z", z),
            ("h", h),
            ("U", U),
            ("D", D),
            ("gamma", gamma),
            ("r", r),
        ):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a Tensor, got {type(tensor).__name__}")
            if not tensor.is_floating_point():
                raise ValueError(f"{name} must be floating-point, got dtype {tensor.dtype}")

        if z.ndim != 3 or z.shape[1] < 1 or z.shape[2] < 1:
            raise ValueError(f"z must have shape [B, T>=1, V>=1], got {tuple(z.shape)}")
        batch, seq_len, vocab = z.shape
        device = z.device

        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be a Tensor, got {type(x).__name__}")
        if x.dtype != torch.long:
            raise ValueError(f"x must have dtype torch.long, got {x.dtype}")
        if x.shape != (batch, seq_len):
            raise ValueError(f"x must have shape {(batch, seq_len)}, got {tuple(x.shape)}")
        if x.device != device:
            raise ValueError(f"x must be on device {device}, got {x.device}")

        if h.shape != (batch, seq_len, self.hidden):
            raise ValueError(
                f"h must have shape {(batch, seq_len, self.hidden)}, got {tuple(h.shape)}"
            )
        if U.ndim != 2 or U.shape[0] != vocab or U.shape[1] < 1:
            raise ValueError(f"U must have shape ({vocab}, K>=1), got {tuple(U.shape)}")
        width = U.shape[1]
        if D.shape != (batch, seq_len, width):
            raise ValueError(f"D must have shape {(batch, seq_len, width)}, got {tuple(D.shape)}")
        if gamma.shape != (batch, seq_len):
            raise ValueError(f"gamma must have shape {(batch, seq_len)}, got {tuple(gamma.shape)}")
        if r.shape != (batch, seq_len, 1):
            raise ValueError(f"r must have shape {(batch, seq_len, 1)}, got {tuple(r.shape)}")

        for name, tensor in (("h", h), ("U", U), ("D", D), ("gamma", gamma), ("r", r)):
            if tensor.device != device:
                raise ValueError(f"{name} must be on device {device}, got {tensor.device}")

        if strength is None:
            if seq_len != 1:
                raise ValueError(
                    f"strength may only be None when T == 1, got T={seq_len}"
                )
        else:
            if not isinstance(strength, torch.Tensor):
                raise TypeError(
                    f"strength must be a Tensor or None, got {type(strength).__name__}"
                )
            if not strength.is_floating_point():
                raise ValueError(
                    f"strength must be floating-point, got dtype {strength.dtype}"
                )
            if strength.shape != (batch, seq_len - 1, 1):
                raise ValueError(
                    f"strength must have shape {(batch, seq_len - 1, 1)}, "
                    f"got {tuple(strength.shape)}"
                )
            if strength.device != device:
                raise ValueError(
                    f"strength must be on device {device}, got {strength.device}"
                )

        disable_set = _parse_disable(disable)

        fp_inputs = [z, h, U, D, gamma, r]
        if strength is not None:
            fp_inputs.append(strength)
        work_dtype = (
            torch.float64
            if all(t.dtype == torch.float64 for t in fp_inputs)
            else torch.float32
        )

        with torch.amp.autocast(device_type=device.type, enabled=False):
            z_w = z.to(dtype=work_dtype)
            h_w = h.to(dtype=work_dtype)
            u_w = U.to(dtype=work_dtype)
            d_w = D.to(dtype=work_dtype)
            gamma_d = gamma.detach().to(dtype=work_dtype)
            r_w = r.to(dtype=work_dtype)

            # 1. Write weights w [B, T] (w[:, 0] == 1, w[:, 1:] == gamma_d[:, 1:] * strength) and a [B, T].
            ones_t0 = torch.ones((batch, 1), device=device, dtype=work_dtype)
            if seq_len == 1:
                if strength is not None:
                    w = ones_t0 + 0.0 * strength.to(dtype=work_dtype).sum(dim=(1, 2)).unsqueeze(-1)
                else:
                    w = ones_t0
            else:
                assert strength is not None
                w_tail = gamma_d[:, 1:] * strength.to(dtype=work_dtype).squeeze(-1)
                w = torch.cat([ones_t0, w_tail], dim=1)

            u_x = F.embedding(x, u_w)  # [B, T, K]
            a_raw = u_x.square().sum(dim=-1) * w  # [B, T]
            if self.mode == "plain":
                lengths = torch.arange(1, seq_len + 1, device=device, dtype=work_dtype).unsqueeze(0)
                a = torch.cumsum(a_raw, dim=1) / lengths
            else:
                a = a_raw

            # 2. Read gain g [B, T] matching the common memory branch.
            s_sum = torch.cumsum(d_w, dim=1)  # [B, T, K]
            g = r_w.squeeze(-1) * torch.rsqrt(s_sum.square().mean(dim=-1) + _RMS_EPS)  # [B, T]

            if self.mode == "off":
                zeros_btt = torch.zeros((batch, seq_len, seq_len), device=device, dtype=work_dtype)
                details = {
                    "a": a,
                    "g": g,
                    "coeff": zeros_btt,
                    "debit": zeros_btt,
                }
                return z_w.clone(), details

            # 3. Discount coefficient c [B, T, T] (lower triangular j <= t).
            tril_mask = torch.tril(
                torch.ones((seq_len, seq_len), device=device, dtype=torch.bool)
            ).unsqueeze(0)

            if self.mode == "fixed":
                c_raw = torch.full(
                    (batch, seq_len, seq_len), self.initial, device=device, dtype=work_dtype
                )
            else:
                if self.mode == "shifted":
                    h_writer = torch.cat([torch.zeros_like(h_w[:, :1, :]), h_w[:, :-1, :]], dim=1)
                else:
                    h_writer = h_w

                a_proj = F.linear(h_w, self.A.weight.to(dtype=work_dtype)).squeeze(-1)  # [B, T]
                l_proj = F.linear(h_writer, self.L.weight.to(dtype=work_dtype)).squeeze(-1)  # [B, T]
                base_w = self.base.to(dtype=work_dtype)

                use_a = 1.0 if self.mode in ("reader", "both", "shifted", "plain", "detach") else 0.0
                use_l = 1.0 if self.mode in ("writer", "both", "shifted", "plain", "detach") else 0.0
                eta = base_w + (use_a * a_proj).unsqueeze(2) + (use_l * l_proj).unsqueeze(1)
                c_raw = torch.sigmoid(eta)

            if "nodiscount" in disable_set:
                c_eff = 0.0 * c_raw
            elif "constant" in disable_set:
                c_eff = torch.full_like(c_raw, self.initial) + 0.0 * c_raw
            else:
                c_eff = c_raw

            zeros_btt = torch.zeros_like(c_eff)
            coeff = torch.where(tril_mask, c_eff, zeros_btt)

            # 4. Lower-triangular debit [B, T, T] and out-of-place scatter_add onto z [B, T, V].
            a_eff = a.detach() if self.mode == "detach" else a
            g_eff = g.detach() if self.mode == "detach" else g
            debit = torch.where(
                tril_mask,
                g_eff.unsqueeze(2) * a_eff.unsqueeze(1) * coeff,
                zeros_btt,
            )

            index = x.unsqueeze(1).expand(batch, seq_len, seq_len)
            scores = z_w.scatter_add(2, index, -debit)

            details = {
                "a": a,
                "g": g,
                "coeff": coeff,
                "debit": debit,
            }
            return scores, details
