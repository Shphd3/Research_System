"""Learned LM-only write gates built on Salient without hard surprise thresholds."""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

try:
    from .salient import Salient
except ImportError:
    try:
        from salient import Salient
    except ImportError:
        import sys
        from pathlib import Path

        _MODULE_DIR = str(Path(__file__).resolve().parent)
        if _MODULE_DIR not in sys.path:
            sys.path.insert(0, _MODULE_DIR)
        from salient import Salient

_VALID_MODES = ("scalar", "token", "context", "score", "dual")
_VALID_SUBS = ("dense", "gridpast1", "gridpast")


def _parse_adaptive_arm(arm: str) -> tuple[str, int, int, str]:
    if not isinstance(arm, str):
        raise TypeError(f"arm must be a str, got {type(arm).__name__}")
    parts = arm.split("_")
    if len(parts) != 5 or parts[0] != "adaptive":
        raise ValueError(
            f"arm must match 'adaptive_{{MODE}}_{{E}}_{{K}}_{{SUB}}', got {arm!r}"
        )
    mode, e_str, k_str, sub = parts[1], parts[2], parts[3], parts[4]
    if mode not in _VALID_MODES:
        raise ValueError(f"MODE must be one of {_VALID_MODES}, got {mode!r}")
    if not e_str.isdigit() or e_str.startswith("0"):
        raise ValueError(f"E must be a positive integer, got {e_str!r}")
    if not k_str.isdigit() or k_str.startswith("0"):
        raise ValueError(f"K must be a positive integer, got {k_str!r}")
    if sub not in _VALID_SUBS:
        raise ValueError(f"SUB must be one of {_VALID_SUBS}, got {sub!r}")
    return mode, int(e_str), int(k_str), sub


class Adaptive(Salient):
    """Salient variant with purely learned LM-loss write weights starting at 1.

    Inherits ``salient_flat_E_K_SUB`` initialization, accumulation, readout, and
    interventions, replacing only ``_write_weights`` with ``w = exp(clamp(g, -6, 6))``:
    - ``scalar``: ``g = 4 * dot([I_t, H_t, 1 - gamma_t], a)`` (detached stats, 0 at t=0)
    - ``token``: ``g = 8 * b[x_t]``
    - ``context``: ``g = W(h_t)`` (bias-free, flows gradient into backbone)
    - ``score``: ``scalar + token``
    - ``dual``: ``scalar + token + context``
    """

    def __init__(self, arm: str, **kw) -> None:
        mode, experts, dim_k, sub = _parse_adaptive_arm(arm)
        super().__init__(f"salient_flat_{experts}_{dim_k}_{sub}", **kw)
        self.arm = arm
        self.adaptive_mode = mode

        self.use_scalar = mode in ("scalar", "score", "dual")
        self.use_token = mode in ("token", "score", "dual")
        self.use_context = mode in ("context", "dual")

        if self.use_scalar:
            self.adaptive_a = nn.Parameter(torch.zeros(3))
        else:
            self.register_parameter("adaptive_a", None)

        if self.use_token:
            self.adaptive_b = nn.Parameter(torch.zeros(self.vocab, 1))
        else:
            self.register_parameter("adaptive_b", None)

        if self.use_context:
            self.adaptive_w = nn.Linear(self.dim, 1, bias=False)
            with torch.no_grad():
                self.adaptive_w.weight.zero_()
        else:
            self.adaptive_w = None

    def _write_weights(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        common: tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
        disable_set: set[str],
        return_traces: bool,
    ) -> tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        bsz, seq_len = x.shape
        device = x.device
        use_info = (
            self.use_scalar
            and "plainwrite" not in disable_set
            and "noinfo" not in disable_set
        )
        need_stats = return_traces or use_info

        gamma: Optional[torch.Tensor] = None
        excess: Optional[torch.Tensor] = None
        f_feat: Optional[torch.Tensor] = None

        if need_stats:
            gamma = self._public_posterior(common, x)
            if seq_len == 1:
                excess = torch.zeros((bsz, 1), dtype=torch.float32, device=device)
                if use_info:
                    f_feat = torch.zeros((bsz, 1, 3), dtype=torch.float32, device=device)
            else:
                with torch.no_grad():
                    prev_lp = common[0][:, :-1, :].detach()
                    p_prev = prev_lp.exp()
                    info_tail = -prev_lp.gather(-1, x[:, 1:, None]).squeeze(-1)
                    ent_tail = -(p_prev * prev_lp).sum(dim=-1)
                    zeros_first = torch.zeros((bsz, 1), dtype=torch.float32, device=device)
                    excess = torch.cat([zeros_first, info_tail - ent_tail], dim=1)
                    if use_info:
                        info_full = torch.cat([zeros_first, info_tail], dim=1)
                        ent_full = torch.cat([zeros_first, ent_tail], dim=1)
                        f_feat = torch.stack([info_full, ent_full, 1.0 - gamma], dim=-1)

        if "plainwrite" in disable_set:
            weight = torch.ones((bsz, seq_len), dtype=torch.float32, device=device)
        else:
            g: Optional[torch.Tensor] = None
            if use_info:
                assert self.adaptive_a is not None and f_feat is not None
                g_info = 4.0 * (f_feat * self.adaptive_a.float()).sum(dim=-1)
                g = g_info
            if self.use_token and "nolex" not in disable_set:
                assert self.adaptive_b is not None
                g_lex = 8.0 * F.embedding(x, self.adaptive_b).squeeze(-1).float()
                g = g_lex if g is None else g + g_lex
            if self.use_context and "nostate" not in disable_set:
                assert self.adaptive_w is not None
                g_state = self.adaptive_w(h).squeeze(-1).float()
                g = g_state if g is None else g + g_state

            if g is None:
                weight = torch.ones((bsz, seq_len), dtype=torch.float32, device=device)
            else:
                weight = torch.exp(torch.clamp(g, -6.0, 6.0))

        return weight, gamma, excess, None
