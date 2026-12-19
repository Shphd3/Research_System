"""Token-loss-learned reusable readout-coefficient dictionary for ContrastRoute.

The dictionary operates strictly per-position on the current readout vector ``q``
and its own codebook parameters/buffers. It does not depend on alias IDs, task
group counts, supervision labels, cross-sample clustering, or future tokens.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional, Union

import torch
from torch import nn

_VALID_MODES: tuple[str, ...] = ("learn", "fixed", "untied", "shuffled", "linear")
_VALID_SIZES: tuple[int, ...] = (8, 16, 32, 64, 128)
_VALID_KEEPS: tuple[int, ...] = (0, 2, 4, 8, 16)
_VALID_BETA_STRS: tuple[str, ...] = ("0", "25", "50", "75", "100")
_VALID_BETAS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
_VALID_SHARPNESS: tuple[int, ...] = (2, 4, 8, 16)
_D_MS_EPS: float = 0.0625
_K_MS_EPS: float = 1e-6

_CONTRAST_IMPORT_ERROR: Optional[ImportError] = None
ContrastRoute = None
parse_contrast_arm = None


def _load_contrast_deps() -> None:
    """Import real ContrastRoute and parse_contrast_arm if available."""
    global ContrastRoute, parse_contrast_arm, _CONTRAST_IMPORT_ERROR
    import sys
    from pathlib import Path

    module_dir = str(Path(__file__).resolve().parent)
    try:
        import contrast_route as _cr
    except ImportError:
        if module_dir not in sys.path:
            sys.path.insert(0, module_dir)
        try:
            import contrast_route as _cr
        except ImportError as exc:
            _CONTRAST_IMPORT_ERROR = exc
            return
    parse_contrast_arm = _cr.parse_contrast_arm
    ContrastRoute = getattr(_cr, "ContrastRoute", None)
    if ContrastRoute is None:
        _CONTRAST_IMPORT_ERROR = getattr(_cr, "_INNOVATION_IMPORT_ERROR", None)


_load_contrast_deps()


def _to_disable_set(disable: Union[str, Iterable[str]]) -> set[str]:
    if isinstance(disable, str):
        return {disable}
    return set(disable)


def parse_book_arm(arm: str) -> tuple[str, int, int, float, int, str]:
    """Parse ``book_{mode}_{size}_{keep}_{beta}_{sharpness}_{parent}``."""
    if not isinstance(arm, str):
        raise TypeError(f"arm must be a str, got {type(arm).__name__}")
    parts = arm.split("_", 6)
    if len(parts) != 7 or parts[0] != "book":
        raise ValueError(
            "arm must match 'book_{mode}_{size}_{keep}_{beta}_{sharpness}_{parent}', "
            f"got {arm!r}"
        )
    _, mode, size_str, keep_str, beta_str, sharp_str, parent = parts
    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
    if not size_str.isdigit() or size_str.startswith("0") or int(size_str) not in _VALID_SIZES:
        raise ValueError(f"size must be one of {_VALID_SIZES}, got {size_str!r}")
    size = int(size_str)
    if keep_str not in tuple(str(v) for v in _VALID_KEEPS):
        raise ValueError(f"keep must be one of {_VALID_KEEPS}, got {keep_str!r}")
    keep = int(keep_str)
    if keep > size:
        raise ValueError(f"keep ({keep}) must not exceed size ({size})")
    if mode == "linear" and keep != 0:
        raise ValueError(f"linear mode requires keep == 0, got {keep}")
    if beta_str not in _VALID_BETA_STRS:
        raise ValueError(f"beta must be one of {_VALID_BETA_STRS}, got {beta_str!r}")
    beta = int(beta_str) / 100.0
    if sharp_str not in tuple(str(v) for v in _VALID_SHARPNESS):
        raise ValueError(f"sharpness must be one of {_VALID_SHARPNESS}, got {sharp_str!r}")
    sharpness = int(sharp_str)
    if not parent.startswith("contrast_"):
        raise ValueError(f"parent must be a contrast_... arm, got {parent!r}")
    if parse_contrast_arm is None:
        raise ImportError(
            "contrast_route.parse_contrast_arm is unavailable in this environment"
        ) from _CONTRAST_IMPORT_ERROR
    parse_contrast_arm(parent)
    return mode, size, keep, beta, sharpness, parent


class RouteDictionary(nn.Module):
    """Per-position reusable codebook transforming signed sum-to-1 readout weights ``q``.

    Operates purely on each token's readout vector ``q`` and its learned/fixed codebook
    without relying on alias identifiers, task group counts, labels, cross-sample
    clustering, or future tokens. Always runs in FP32 with autocast disabled and preserves
    sum-to-1 signed weights without a final softmax.
    """

    def __init__(
        self,
        experts: int,
        size: int,
        keep: int,
        beta: float,
        sharpness: float,
        mode: str,
    ) -> None:
        super().__init__()
        if isinstance(experts, bool) or not isinstance(experts, int) or experts < 2:
            raise ValueError(f"experts must be an int >= 2, got {experts!r}")
        if isinstance(size, bool) or not isinstance(size, int) or size not in _VALID_SIZES:
            raise ValueError(f"size must be one of {_VALID_SIZES}, got {size!r}")
        if isinstance(keep, bool) or not isinstance(keep, int) or keep not in _VALID_KEEPS:
            raise ValueError(f"keep must be one of {_VALID_KEEPS}, got {keep!r}")
        if keep > size:
            raise ValueError(f"keep ({keep}) must not exceed size ({size})")
        if not isinstance(mode, str) or mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
        if mode == "linear" and keep != 0:
            raise ValueError(f"linear mode requires keep == 0, got {keep}")
        if isinstance(beta, bool) or not isinstance(beta, (int, float)) or float(beta) not in _VALID_BETAS:
            raise ValueError(f"beta must be one of {_VALID_BETAS}, got {beta!r}")
        if (
            isinstance(sharpness, bool)
            or not isinstance(sharpness, (int, float))
            or float(sharpness) not in tuple(float(v) for v in _VALID_SHARPNESS)
        ):
            raise ValueError(f"sharpness must be one of {_VALID_SHARPNESS}, got {sharpness!r}")

        self.experts = experts
        self.size = size
        self.keep = keep
        self.beta = float(beta)
        self.sharpness = float(sharpness)
        self.mode = mode

        # Gaussian init centered per row and scaled to unit row RMS (identical RNG across modes).
        raw = torch.randn(size, experts, dtype=torch.float32)
        raw = raw - raw.mean(dim=-1, keepdim=True)
        rms = torch.sqrt(raw.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-12))
        init_c = raw / rms

        if mode == "fixed":
            self.register_buffer("codebook", init_c)
            self.register_parameter("value_table", None)
        elif mode == "untied":
            self.codebook = nn.Parameter(init_c)
            self.value_table = nn.Parameter(init_c.clone())
        else:  # "learn", "shuffled", "linear"
            self.codebook = nn.Parameter(init_c)
            self.register_parameter("value_table", None)

    def forward(
        self,
        q: torch.Tensor,
        disable: Union[str, Iterable[str]] = (),
        return_details: bool = False,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, dict[str, torch.Tensor]]]:
        """Transform FP32/mixed readout weights ``q [..., E]`` via the codebook."""
        if not isinstance(q, torch.Tensor):
            raise TypeError(f"q must be a Tensor, got {type(q).__name__}")
        if not q.is_floating_point():
            raise ValueError(f"q must be a floating-point Tensor, got dtype {q.dtype}")
        if q.ndim < 1 or q.shape[-1] != self.experts:
            raise ValueError(
                f"q must have shape [..., {self.experts}], got {tuple(q.shape)}"
            )
        if not isinstance(return_details, bool):
            raise TypeError(f"return_details must be a bool, got {type(return_details).__name__}")

        disable_set = _to_disable_set(disable)

        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            q_f = q.float()
            bypass = self.beta == 0.0 or ("no_book" in disable_set)
            if bypass and not return_details:
                return q_f

            e_float = float(self.experts)
            sqrt_em1 = math.sqrt(self.experts - 1)
            d = (q_f - q_f.mean(dim=-1, keepdim=True)) * (e_float / sqrt_em1)

            c_f = self.codebook.float()
            keys = c_f - c_f.mean(dim=-1, keepdim=True)  # [size, E]
            if self.mode == "untied":
                assert self.value_table is not None
                v_f = self.value_table.float()
                values = v_f - v_f.mean(dim=-1, keepdim=True)  # [size, E]
            else:
                values = keys

            if self.mode == "shuffled":
                values = torch.roll(values, shifts=1, dims=0)
            if "roll_book" in disable_set:
                values = torch.roll(values, shifts=1, dims=0)

            if "flat_book" in disable_set:
                weights = torch.full(
                    (*q_f.shape[:-1], self.size),
                    1.0 / float(self.size),
                    dtype=torch.float32,
                    device=q_f.device,
                )
            elif self.mode == "linear":
                weights = torch.matmul(d, keys.transpose(0, 1)) / float(self.size)
            else:
                # Cosine-like normalized inner product without materializing [..., size, E].
                dot_mean = torch.matmul(d, keys.transpose(0, 1)) / e_float
                d_ms = d.square().mean(dim=-1, keepdim=True) + _D_MS_EPS
                k_ms = keys.square().mean(dim=-1) + _K_MS_EPS
                scores = dot_mean / torch.sqrt(d_ms * k_ms)
                scaled = self.sharpness * scores
                if self.keep > 0 and self.keep < self.size:
                    top_vals, top_idx = torch.topk(scaled, k=self.keep, dim=-1)
                    weights = torch.zeros_like(scaled).scatter(
                        -1, top_idx, top_vals.softmax(dim=-1)
                    )
                else:
                    weights = scaled.softmax(dim=-1)

            if bypass:
                q_out = q_f
            else:
                value = torch.matmul(weights, values)
                value = value - value.mean(dim=-1, keepdim=True)
                q_out = q_f + (self.beta * sqrt_em1 / e_float) * (value - d)

            if return_details:
                return q_out, {"weights": weights, "keys": keys, "values": values}
            return q_out


if ContrastRoute is not None:

    class DictionaryRoute(ContrastRoute):
        """``ContrastRoute`` subclass applying ``RouteDictionary`` to conditional readout ``q``.

        Inherits all parent weights and initialization identically before attaching
        ``self.route_book``. Preserves skip weight ``r[..., :1]``, total expert mass
        ``c = sum(r[..., 1:])``, and existing ``traces`` / ``flatgate`` / ``rollgate``
        post-processing without attaching persistent trace state.
        """

        def __init__(self, arm: str, **kw) -> None:
            mode, size, keep, beta, sharpness, parent = parse_book_arm(arm)
            super().__init__(parent, **kw)
            self.arm = arm
            self.parent_arm = parent
            self.book_mode = mode
            self.route_book = RouteDictionary(
                experts=self.salient_experts,
                size=size,
                keep=keep,
                beta=beta,
                sharpness=sharpness,
                mode=mode,
            )

        def _read_route(
            self,
            h: torch.Tensor,
            x: torch.Tensor,
            common: tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
            disable_set: set[str],
        ) -> torch.Tensor:
            r = super()._read_route(h, x, common, disable_set)
            if self.route_book.beta == 0.0 or "no_book" in disable_set:
                return r

            with torch.amp.autocast(device_type=r.device.type, enabled=False):
                r_f = r.float()
                skip = r_f[..., :1]
                tail = r_f[..., 1:]
                c = tail.sum(dim=-1, keepdim=True)
                positive = c > 0.0
                safe_c = torch.where(positive, c, torch.ones_like(c))
                q = torch.where(
                    positive,
                    tail / safe_c,
                    torch.full_like(tail, 1.0 / float(self.salient_experts)),
                )
                q_prime = self.route_book(q, disable=disable_set)
                new_tail = torch.where(positive, c * q_prime, tail)
                return torch.cat([skip, new_tail], dim=-1)
