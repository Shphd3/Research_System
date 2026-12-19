import math
import torch
from torch import nn
from torch.nn import functional as F

SIGNALS = (
    "static",
    "coarse",
    "fine",
    "joint",
    "self",
    "stale",
    "merged",
    "local",
)
KINDS = ("shift", "late", "key", "value", "plain")
INITS = ("identity", "uniform")
_RMS_EPS = 1e-6


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _rms_norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + _RMS_EPS)


def _shift_3d(x: torch.Tensor) -> torch.Tensor:
    zeros = torch.zeros_like(x[:, :1, :])
    if x.shape[1] == 1:
        return zeros
    return torch.cat((zeros, x[:, :-1, :]), dim=1)


def _shift_4d(x: torch.Tensor) -> torch.Tensor:
    zeros = torch.zeros_like(x[:, :, :1, :])
    if x.shape[2] == 1:
        return zeros
    return torch.cat((zeros, x[:, :, :-1, :]), dim=2)


class AgeMix(nn.Module):
    """Context-conditioned causal mixing of adjacent keys and values."""

    def __init__(
        self,
        dim: int,
        heads: int,
        *,
        signal: str = "coarse",
        kind: str = "shift",
        init: str = "identity",
        seed: int = 7711,
        gain: float = 1.0,
    ) -> None:
        super().__init__()
        if not _is_int(dim) or dim < 1:
            raise ValueError(f"dim must be a positive int, got {dim!r}")
        if not _is_int(heads) or heads < 1:
            raise ValueError(f"heads must be a positive int, got {heads!r}")
        if signal not in SIGNALS:
            raise ValueError(f"signal must be one of {SIGNALS}, got {signal!r}")
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        if init not in INITS:
            raise ValueError(f"init must be one of {INITS}, got {init!r}")
        if not _is_int(seed) or seed < 0:
            raise ValueError(f"seed must be a non-negative int, got {seed!r}")
        if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(float(gain)):
            raise ValueError(f"gain must be a finite real number, got {gain!r}")

        self.dim = dim
        self.heads = heads
        self.signal = signal
        self.kind = kind
        self.init = init
        self.seed = seed
        self.gain = float(gain)

        if init == "identity":
            base = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32).repeat(heads, 1)
        else:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(seed)
            uw = torch.rand((heads, 2), generator=gen, dtype=torch.float32)
            u = uw[:, 0]
            w = uw[:, 1]
            base = torch.stack((u, 1.0 - u, w, 1.0 - w), dim=-1)
        self.base = nn.Parameter(base)

        if signal != "static":
            self.weight = nn.Parameter(torch.zeros(4 * heads, dim, dtype=torch.float32))

    def _signal_features(self, f: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        if self.signal == "coarse":
            return _rms_norm(c)
        if self.signal == "fine":
            return _rms_norm(f)
        if self.signal == "joint":
            return _rms_norm(f) * _rms_norm(c)
        if self.signal == "self":
            fn = _rms_norm(f)
            return fn * fn
        if self.signal == "stale":
            return _rms_norm(f) * _shift_3d(_rms_norm(c))
        if self.signal == "merged":
            return _rms_norm(f + c)
        if self.signal == "local":
            fn = _rms_norm(f)
            return fn * _shift_3d(fn)
        raise ValueError(f"unsupported signal {self.signal!r}")

    def forward(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        f: torch.Tensor,
        c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        if k.ndim != 4 or v.ndim != 4:
            raise ValueError(f"k and v must be 4D [B, H, T, D], got {tuple(k.shape)} and {tuple(v.shape)}")
        if f.ndim != 3 or c.ndim != 3:
            raise ValueError(f"f and c must be 3D [B, T, dim], got {tuple(f.shape)} and {tuple(c.shape)}")
        if not (k.is_floating_point() and v.is_floating_point() and f.is_floating_point() and c.is_floating_point()):
            raise ValueError("k, v, f, c must be floating-point tensors")
        if k.device != v.device or k.device != f.device or k.device != c.device:
            raise ValueError("k, v, f, c must be on the same device")
        if k.dtype != v.dtype:
            raise ValueError(f"k and v must have the same dtype, got {k.dtype} and {v.dtype}")

        B, H, T, _ = k.shape
        if H != self.heads:
            raise ValueError(f"expected heads={self.heads}, got {H}")
        if v.shape[:3] != (B, H, T):
            raise ValueError(f"k and v leading shapes must match, got {tuple(k.shape[:3])} and {tuple(v.shape[:3])}")
        if T < 1:
            raise ValueError(f"sequence length T must be >= 1, got {T}")
        if f.shape != (B, T, self.dim) or c.shape != (B, T, self.dim):
            raise ValueError(
                f"f and c must have shape {(B, T, self.dim)}, got {tuple(f.shape)} and {tuple(c.shape)}"
            )

        work_dtype = (
            torch.float64
            if (
                k.dtype == torch.float64
                or f.dtype == torch.float64
                or c.dtype == torch.float64
                or self.base.dtype == torch.float64
            )
            else torch.float32
        )

        with torch.amp.autocast(device_type=k.device.type, enabled=False):
            base_w = self.base.to(dtype=work_dtype)
            if self.signal == "static":
                coeff = base_w.view(1, H, 1, 4).expand(B, H, T, 4).contiguous()
            else:
                s = self._signal_features(f.to(dtype=work_dtype), c.to(dtype=work_dtype))
                weight_w = self.weight.to(dtype=work_dtype)
                delta = F.linear(s, weight_w).reshape(B, T, H, 4).transpose(1, 2)
                coeff = base_w.view(1, H, 1, 4) + self.gain * delta

            if self.kind == "plain":
                zero_c = (coeff.sum(dim=-1, keepdim=True) * 0.0).to(dtype=k.dtype)
                key = k + zero_c
                value = v + zero_c
                return key, value, None, coeff

            a = coeff[..., 0:1].to(dtype=k.dtype)
            b = coeff[..., 1:2].to(dtype=k.dtype)
            d = coeff[..., 2:3].to(dtype=v.dtype)
            e = coeff[..., 3:4].to(dtype=v.dtype)

            if self.kind == "shift":
                key = a * k + b * _shift_4d(k)
                value = d * v + e * _shift_4d(v)
                return key, value, None, coeff

            if self.kind == "late":
                key = a * k + b * _shift_4d(k)
                value = v
                if T == 1:
                    mature = v
                else:
                    mature_head = d[:, :, 1:, :] * v[:, :, :-1, :] + e[:, :, 1:, :] * v[:, :, 1:, :]
                    mature = torch.cat((mature_head, v[:, :, -1:, :]), dim=2)
                return key, value, mature, coeff

            if self.kind == "key":
                key = a * k + b * _shift_4d(k)
                return key, v, None, coeff

            if self.kind == "value":
                value = d * v + e * _shift_4d(v)
                return k, value, None, coeff

        raise ValueError(f"unsupported kind {self.kind!r}")
