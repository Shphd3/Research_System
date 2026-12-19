"""Combined shared event summary and grouped causal prefix error state for MoE routing."""
from __future__ import annotations

import math
from typing import Iterable, Union

import torch
from torch import nn
import torch.nn.functional as F

_VALID_POOLS: tuple[str, ...] = ("center", "raw", "tied", "none")
_VALID_GATES: tuple[str, ...] = ("dynamic", "global", "fixed")
_MIX_DISABLES: frozenset[str] = frozenset({"eventonly", "contextonly", "fixedmix"})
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
    mix_conflicts = sorted(items & _MIX_DISABLES)
    if len(mix_conflicts) > 1:
        raise ValueError(f"Conflicting mix disable flags: {mix_conflicts}")
    return items


def _rms_norm(x: torch.Tensor, dims: Union[int, tuple[int, ...]] = -1) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=dims, keepdim=True) + _RMS_EPS)


class SharedAndGrouped(nn.Module):
    """Build causal ``[B, T, 1 + E, K]`` state combining shared error, event summary, and grouped errors.

    Forward returns ``(state, info)`` with no cached state across calls:
      - ``state``: ``[B, T, 1 + E, K]`` — slot ``0`` is ``(1 - a) * u`` and slots ``1..E`` are
        ``a * event + (1 - a) * beta * U_e``.
      - ``info``:
        - ``"a"``: ``[B, T, 1]`` — event summary mixing fraction, axes ``(batch, time, 1)``.
        - ``"D"``: ``[B, T, K]`` — weighted error writes (``D[:, 0] == err[:, 0]``), axes ``(batch, time, width)``.
        - ``"keys"``: ``[B, T, E]`` — write routing weights ``k``, axes ``(batch, time, experts)``.
        - ``"u"``: ``[B, T, K]`` — RMS-normalized shared prefix summary, axes ``(batch, time, width)``.
        - ``"grouped"``: ``[B, T, E, K]`` — jointly ``(E, K)`` RMS-normalized grouped summary ``U``,
          axes ``(batch, time, experts, width)``.
    """

    def __init__(
        self,
        hidden: int,
        experts: int,
        width: int,
        pool: str,
        gate: str,
        initial: float,
    ) -> None:
        super().__init__()
        if isinstance(hidden, bool) or not isinstance(hidden, int) or hidden < 1:
            raise ValueError(f"hidden must be an int >= 1, got {hidden!r}")
        if isinstance(experts, bool) or not isinstance(experts, int) or experts < 1:
            raise ValueError(f"experts must be an int >= 1, got {experts!r}")
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise ValueError(f"width must be an int >= 1, got {width!r}")
        if not isinstance(pool, str) or pool not in _VALID_POOLS:
            raise ValueError(f"pool must be one of {_VALID_POOLS}, got {pool!r}")
        if not isinstance(gate, str) or gate not in _VALID_GATES:
            raise ValueError(f"gate must be one of {_VALID_GATES}, got {gate!r}")
        if (
            isinstance(initial, bool)
            or not isinstance(initial, (int, float))
            or not math.isfinite(initial)
            or not (0.0 < float(initial) < 1.0)
        ):
            raise ValueError(f"initial must satisfy 0 < initial < 1, got {initial!r}")

        self.hidden = hidden
        self.experts = experts
        self.width = width
        self.pool = pool
        self.gate = gate
        self.initial = float(initial)

        self.slope = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        self.threshold = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))

        self.keys = nn.Linear(self.hidden, self.experts, bias=True)
        nn.init.normal_(self.keys.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.keys.bias)

        self.beta = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

        logit_init = math.log(self.initial / (1.0 - self.initial))
        if self.gate == "dynamic":
            self.mix_gate = nn.Linear(self.hidden, 1, bias=True)
            nn.init.zeros_(self.mix_gate.weight)
            nn.init.constant_(self.mix_gate.bias, logit_init)
        elif self.gate == "global":
            self.mix_logit = nn.Parameter(torch.full((1,), logit_init, dtype=torch.float32))

    def forward(
        self,
        h: torch.Tensor,
        tok: torch.Tensor,
        err: torch.Tensor,
        gamma: torch.Tensor,
        excess: torch.Tensor,
        event: torch.Tensor,
        disable: Union[str, Iterable[str]] = (),
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute causal combined state ``[B, T, 1 + E, K]`` and diagnostics ``info``."""
        for name, tensor in (
            ("h", h),
            ("tok", tok),
            ("err", err),
            ("gamma", gamma),
            ("excess", excess),
            ("event", event),
        ):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a Tensor, got {type(tensor).__name__}")
            if not tensor.is_floating_point():
                raise ValueError(f"{name} must be floating-point, got dtype {tensor.dtype}")

        if h.ndim != 3 or h.shape[1] < 1 or h.shape[2] != self.hidden:
            raise ValueError(
                f"h must have shape [B, T>=1, {self.hidden}], got {tuple(h.shape)}"
            )
        batch, seq_len, _ = h.shape
        device = h.device

        if tok.shape != (batch, seq_len, self.hidden):
            raise ValueError(
                f"tok must have shape {(batch, seq_len, self.hidden)}, got {tuple(tok.shape)}"
            )
        if err.shape != (batch, seq_len, self.width):
            raise ValueError(
                f"err must have shape {(batch, seq_len, self.width)}, got {tuple(err.shape)}"
            )
        if gamma.shape != (batch, seq_len):
            raise ValueError(
                f"gamma must have shape {(batch, seq_len)}, got {tuple(gamma.shape)}"
            )
        if excess.shape != (batch, seq_len):
            raise ValueError(
                f"excess must have shape {(batch, seq_len)}, got {tuple(excess.shape)}"
            )
        if event.shape != (batch, seq_len, self.width):
            raise ValueError(
                f"event must have shape {(batch, seq_len, self.width)}, got {tuple(event.shape)}"
            )
        for name, tensor in (
            ("tok", tok),
            ("err", err),
            ("gamma", gamma),
            ("excess", excess),
            ("event", event),
        ):
            if tensor.device != device:
                raise ValueError(f"{name} must be on device {device}, got {tensor.device}")

        disable_set = _parse_disable(disable)

        all_double = (
            h.dtype == torch.float64
            and tok.dtype == torch.float64
            and err.dtype == torch.float64
            and gamma.dtype == torch.float64
            and excess.dtype == torch.float64
            and event.dtype == torch.float64
        )
        work_dtype = torch.float64 if all_double else torch.float32

        with torch.amp.autocast(device_type=device.type, enabled=False):
            h_w = h.to(dtype=work_dtype)
            tok_w = tok.to(dtype=work_dtype)
            err_w = err.to(dtype=work_dtype)
            gamma_d = gamma.detach().to(dtype=work_dtype)
            excess_d = excess.detach().to(dtype=work_dtype)
            event_w = event.to(dtype=work_dtype)

            # 1. Weighted causal error writes D [B, T, K], with D[:, 0] == err[:, 0].
            slope_w = self.slope.to(dtype=work_dtype)
            thresh_w = self.threshold.to(dtype=work_dtype)
            sig = torch.sigmoid(slope_w * (excess_d - thresh_w))
            if "unweighted" in disable_set:
                sig = torch.ones_like(sig) + 0.0 * sig
            w_all = (gamma_d * sig).unsqueeze(-1)  # [B, T, 1]
            is_t0 = (torch.arange(seq_len, device=device) == 0).view(1, seq_len, 1)
            w_eff = torch.where(is_t0, torch.ones_like(w_all) + 0.0 * w_all, w_all)
            d_mat = w_eff * err_w  # [B, T, K]

            s_sum = torch.cumsum(d_mat, dim=1)  # [B, T, K]
            u_shared = _rms_norm(s_sum, dims=-1)  # [B, T, K]

            # 2. Causal write keys k [B, T, E] from shifted h and RMS-normalized tok.
            h_shift = torch.cat([torch.zeros_like(h_w[:, :1, :]), h_w[:, :-1, :]], dim=1)
            b_feat = (h_shift + _rms_norm(tok_w, dims=-1)) * (1.0 / math.sqrt(2.0))
            key_logits = F.linear(
                b_feat,
                self.keys.weight.to(dtype=work_dtype),
                self.keys.bias.to(dtype=work_dtype),
            )
            k_raw = float(self.experts) * key_logits.softmax(dim=-1)  # [B, T, E]
            if "equalwrite" in disable_set:
                k = torch.ones_like(k_raw) + 0.0 * k_raw
            else:
                k = k_raw
            if "rollwrite" in disable_set:
                k = torch.roll(k, shifts=1, dims=-1)

            # 3. Grouped prefix error summary T [B, T, E, K] -> joint (E, K) RMS-norm U.
            if self.pool == "center":
                a_acc = torch.cumsum(k.unsqueeze(-1) * d_mat.unsqueeze(-2), dim=1)
                length = torch.arange(1, seq_len + 1, device=device, dtype=work_dtype).view(
                    1, seq_len, 1
                )
                k_mean = torch.cumsum(k, dim=1) / length
                t_mat = a_acc - k_mean.unsqueeze(-1) * s_sum.unsqueeze(-2)
                if "equalwrite" in disable_set:
                    t_mat = 0.0 * t_mat
            elif self.pool == "raw":
                t_mat = torch.cumsum(k.unsqueeze(-1) * d_mat.unsqueeze(-2), dim=1)
            elif self.pool == "tied":
                t_mat = k.unsqueeze(-1) * s_sum.unsqueeze(-2)
            else:  # "none"
                t_mat = 0.0 * (k.unsqueeze(-1) * s_sum.unsqueeze(-2))

            u_grouped = _rms_norm(t_mat, dims=(-2, -1))  # [B, T, E, K]
            if "extras" in disable_set:
                u_grouped = 0.0 * u_grouped

            # 4. Event summary fraction a [B, T, 1] and combined state [B, T, 1 + E, K].
            if self.gate == "dynamic":
                a_raw = torch.sigmoid(
                    F.linear(
                        h_w,
                        self.mix_gate.weight.to(dtype=work_dtype),
                        self.mix_gate.bias.to(dtype=work_dtype),
                    )
                )
            elif self.gate == "global":
                a_raw = (
                    torch.sigmoid(self.mix_logit.to(dtype=work_dtype))
                    .view(1, 1, 1)
                    .expand(batch, seq_len, 1)
                )
            else:  # "fixed"
                a_raw = torch.full((batch, seq_len, 1), self.initial, device=device, dtype=work_dtype)

            if "eventonly" in disable_set:
                a_mix = torch.ones_like(a_raw) + 0.0 * a_raw
            elif "contextonly" in disable_set:
                a_mix = torch.zeros_like(a_raw) + 0.0 * a_raw
            elif "fixedmix" in disable_set:
                a_mix = torch.full_like(a_raw, self.initial) + 0.0 * a_raw
            else:
                a_mix = a_raw

            one_minus_a = 1.0 - a_mix  # [B, T, 1]
            beta_w = self.beta.to(dtype=work_dtype)
            row0 = (one_minus_a * u_shared).unsqueeze(-2)  # [B, T, 1, K]
            rows_e = (
                a_mix.unsqueeze(-1) * event_w.unsqueeze(-2)
                + (one_minus_a.unsqueeze(-1) * beta_w) * u_grouped
            )  # [B, T, E, K]
            state = torch.cat([row0, rows_e], dim=-2)  # [B, T, 1 + E, K]

            info = {
                "a": a_mix,
                "D": d_mat,
                "keys": k,
                "u": u_shared,
                "grouped": u_grouped,
            }
            return state, info


def combine_latent(
    state: torch.Tensor,
    r: torch.Tensor,
    matrices: torch.Tensor,
) -> torch.Tensor:
    """Apply shared skip-gated state plus expert row transforms without materializing [N, E, K, K].

    Computes ``sum(r[..., 1:]) * state[..., 0, :] + sum_e r[..., e + 1] * (state[..., e + 1, :] @ matrices[e])``.

    Args:
        state: Combined state tensor of shape ``[..., 1 + E, K]``.
        r: Routing weights of shape ``[..., 1 + E]`` (index 0 is skip, indices ``1..E`` may be negative).
        matrices: Row-convention expert transforms of shape ``[E, K, K]``.

    Returns:
        Combined latent tensor of shape ``[..., K]`` in FP32 (or FP64 when all inputs are FP64).
    """
    for name, tensor in (("state", state), ("r", r), ("matrices", matrices)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a Tensor, got {type(tensor).__name__}")
        if not tensor.is_floating_point():
            raise ValueError(f"{name} must be floating-point, got dtype {tensor.dtype}")

    if matrices.ndim != 3 or matrices.shape[0] < 1 or matrices.shape[1] < 1 or matrices.shape[1] != matrices.shape[2]:
        raise ValueError(
            f"matrices must have shape [E>=1, K>=1, K], got {tuple(matrices.shape)}"
        )
    experts, width, _ = matrices.shape
    if state.ndim < 2 or state.shape[-2] != 1 + experts or state.shape[-1] != width:
        raise ValueError(
            f"state must have shape [..., {1 + experts}, {width}], got {tuple(state.shape)}"
        )
    lead = state.shape[:-2]
    if r.shape != (*lead, 1 + experts):
        raise ValueError(
            f"r must have shape {(*lead, 1 + experts)}, got {tuple(r.shape)}"
        )
    device = state.device
    if r.device != device or matrices.device != device:
        raise ValueError("state, r, and matrices must be on the same device")

    all_double = (
        state.dtype == torch.float64
        and r.dtype == torch.float64
        and matrices.dtype == torch.float64
    )
    work_dtype = torch.float64 if all_double else torch.float32
    n_lead = math.prod(lead) if lead else 1

    with torch.amp.autocast(device_type=device.type, enabled=False):
        state_w = state.to(dtype=work_dtype)
        r_w = r.to(dtype=work_dtype)
        m_w = matrices.to(dtype=work_dtype)

        r_active = r_w[..., 1:]  # [..., E]
        shared = r_active.sum(dim=-1, keepdim=True) * state_w[..., 0, :]  # [..., K]

        s_enk = state_w[..., 1:, :].reshape(n_lead, experts, width).transpose(0, 1)  # [E, N, K]
        transformed = torch.bmm(s_enk, m_w)  # [E, N, K]
        r_en1 = r_active.reshape(n_lead, experts).transpose(0, 1).unsqueeze(-1)  # [E, N, 1]
        expert_sum = (r_en1 * transformed).sum(dim=0).reshape(*lead, width)

        return shared + expert_sum
