"""Binary-tree (Haar) fork decomposition of the four conditional operators on top of Innovation."""
from __future__ import annotations

import torch

try:
    from .innovation import Innovation, parse_innovation
except ImportError:
    try:
        from innovation import Innovation, parse_innovation
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from innovation import Innovation, parse_innovation

_VALID_FORK_MODES = ("equiv", "immediate", "auto", "clock", "root", "frozen")
_VALID_SUBS = ("dense", "gridpast1", "gridpast")
_FORK_EXPERTS = 4


def parse_fork_arm(arm: str) -> tuple[str, str, str, int, str]:
    """Parse ``fork_{MODE}_{GATE}_{CONTENT}_{K}_{SUB}`` into ``(mode, gate, content, k, sub)``."""
    if not isinstance(arm, str):
        raise TypeError(f"arm must be a str, got {type(arm).__name__}")
    parts = arm.split("_")
    if len(parts) != 6 or parts[0] != "fork":
        raise ValueError(
            "arm must match 'fork_{MODE}_{GATE}_{CONTENT}_{K}_{SUB}', "
            f"got {arm!r}"
        )
    _, mode, gate, content, k_str, sub = parts
    if mode not in _VALID_FORK_MODES:
        raise ValueError(f"MODE must be one of {_VALID_FORK_MODES}, got {mode!r}")
    if not k_str.isdigit() or k_str.startswith("0"):
        raise ValueError(f"K must be a positive integer, got {k_str!r}")
    if sub not in _VALID_SUBS:
        raise ValueError(f"SUB must be one of {_VALID_SUBS}, got {sub!r}")
    # Delegate GATE/CONTENT validation to Innovation's parser.
    parse_innovation(f"innov_{gate}_{content}_0_{_FORK_EXPERTS}_{k_str}_{sub}")
    return mode, gate, content, int(k_str), sub


def fork_gradient(operator_grad: torch.Tensor) -> torch.Tensor:
    """Project branch gradients ``G_1..G_3`` orthogonal to common gradient ``G_0`` in FP32.

    Computes ``G_j - ((G_j . G_0) / (G_0 . G_0)) * G_0`` for ``j = 1, 2, 3``.
    When ``G_0`` is identically zero, returns ``G_1..G_3`` unchanged in FP32.
    """
    if not isinstance(operator_grad, torch.Tensor) or not operator_grad.is_floating_point():
        raise TypeError("operator_grad must be a floating-point torch.Tensor")
    if operator_grad.ndim != 3 or operator_grad.shape[0] != _FORK_EXPERTS:
        raise ValueError(
            f"operator_grad must have shape [4, K, K], got {tuple(operator_grad.shape)}"
        )
    if operator_grad.shape[1] != operator_grad.shape[2]:
        raise ValueError(
            f"operator_grad last two dims must be square, got {tuple(operator_grad.shape)}"
        )

    with torch.autocast(device_type=operator_grad.device.type, enabled=False):
        g = operator_grad.float()
        g0 = g[0]
        g_b = g[1:]
        denom = (g0 * g0).sum()
        nonzero = denom.ne(0.0)
        safe_denom = torch.where(nonzero, denom, torch.ones_like(denom))
        dot = (g_b * g0.unsqueeze(0)).sum(dim=(-2, -1))
        coef = torch.where(nonzero, dot / safe_denom, torch.zeros_like(dot))
        return g_b - coef[:, None, None] * g0.unsqueeze(0)


class ForkOperator(Innovation):
    """Reparameterization of Innovation's four KxK operators into a binary tree ``[C, B1, B2, B3]``.

    Rewrites ``operator_a`` in-place from leaf operators ``[A1, A2, A3, A4]`` to:
    - ``C  = (A1 + A2 + A3 + A4) / 4``
    - ``B1 = (A1 + A2 - A3 - A4) / 4``
    - ``B2 = (A1 - A2) / 2``
    - ``B3 = (A3 - A4) / 2``

    Only ``mode='equiv'`` retains the transformed initial ``B1..B3`` (matching the parent
    ``Innovation`` model numerically); all other modes zero ``B1..B3`` while keeping ``C``
    identical. Registers persistent ``fork_live`` (``bool[3]``) without masking forward
    computations so inactive branches retain exact gradients for external growth rules.
    """

    def __init__(self, arm: str, **kw) -> None:
        mode, gate, content, dim_k, sub = parse_fork_arm(arm)
        super().__init__(f"innov_{gate}_{content}_0_{_FORK_EXPERTS}_{dim_k}_{sub}", **kw)
        self.arm = arm
        self.fork_mode = mode

        with torch.no_grad():
            a1, a2, a3, a4 = self.operator_a.unbind(dim=0)
            c_mat = 0.25 * (a1 + a2 + a3 + a4)
            if mode == "equiv":
                b1 = 0.25 * (a1 + a2 - a3 - a4)
                b2 = 0.5 * (a1 - a2)
                b3 = 0.5 * (a3 - a4)
                self.operator_a.copy_(torch.stack([c_mat, b1, b2, b3], dim=0))
            else:
                zeros = torch.zeros_like(c_mat)
                self.operator_a.copy_(torch.stack([c_mat, zeros, zeros, zeros], dim=0))

        live_init = mode in ("equiv", "immediate", "frozen")
        self.register_buffer(
            "fork_live",
            torch.full((3,), live_init, dtype=torch.bool, device=self.operator_a.device),
        )

    def fork_coeffs(self, r: torch.Tensor) -> torch.Tensor:
        """Map route weights ``r = [skip, r1, r2, r3, r4]`` to FP32 ``[sum(r_i), r1+r2-r3-r4, r1-r2, r3-r4]``."""
        if not isinstance(r, torch.Tensor) or not r.is_floating_point():
            raise TypeError("r must be a floating-point torch.Tensor")
        if r.ndim < 1 or r.shape[-1] != _FORK_EXPERTS + 1:
            raise ValueError(
                f"r must have last dim {_FORK_EXPERTS + 1}, got shape {tuple(r.shape)}"
            )

        with torch.autocast(device_type=r.device.type, enabled=False):
            r_exp = r[..., 1:].float()
            r1, r2, r3, r4 = r_exp.unbind(dim=-1)
            s = r1 + r2 + r3 + r4
            d = torch.stack([r1 + r2 - r3 - r4, r1 - r2, r3 - r4], dim=-1)
            if self.fork_mode == "frozen":
                s_unsq = s.unsqueeze(-1)
                nonzero = s_unsq.ne(0.0)
                safe_s = torch.where(nonzero, s_unsq, torch.ones_like(s_unsq))
                ratio = torch.where(nonzero, d / safe_s, torch.zeros_like(d)).detach()
                d = s_unsq * ratio
            return torch.cat([s.unsqueeze(-1), d], dim=-1)

    def reconstruct_leaves(self) -> torch.Tensor:
        """Recover the four leaf operators ``[A1, A2, A3, A4]`` ``[4, K, K]`` from ``[C, B1, B2, B3]``."""
        c_mat, b1, b2, b3 = self.operator_a.unbind(dim=0)
        return torch.stack(
            [
                c_mat + b1 + b2,
                c_mat + b1 - b2,
                c_mat - b1 + b3,
                c_mat - b1 - b3,
            ],
            dim=0,
        )

    def revise(
        self,
        z: torch.Tensor,
        u: torch.Tensor,
        r: torch.Tensor,
    ) -> torch.Tensor:
        """Run parent ``Innovation.revise`` using fork-basis weights while keeping ``r[..., :1]``."""
        if r.ndim not in (2, 3) or r.shape[-1] != _FORK_EXPERTS + 1:
            raise ValueError(
                f"r must have shape [B, 5] or [B, T, 5], got {tuple(r.shape)}"
            )
        coeffs = self.fork_coeffs(r)
        transformed_r = torch.cat([r[..., :1].float(), coeffs], dim=-1)
        return super().revise(z, u, transformed_r)
