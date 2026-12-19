import math

import torch

_FLOAT_DTYPES = (torch.float32, torch.float64)


def _check_float_tensor(x: torch.Tensor, name: str) -> None:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if x.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"{name} must have dtype float32 or float64, got {x.dtype}")


def _check_damping(damping: float) -> None:
    if isinstance(damping, bool) or not isinstance(damping, (int, float)):
        raise TypeError(f"damping must be a real number, got {type(damping).__name__}")
    if not math.isfinite(damping) or damping <= 0.0:
        raise ValueError(f"damping must be finite and > 0, got {damping}")


def _check_steps(steps: int) -> None:
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise TypeError(f"steps must be an int, got {type(steps).__name__}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")


def _check_rate(rate: float) -> None:
    if isinstance(rate, bool) or not isinstance(rate, (int, float)):
        raise TypeError(f"rate must be a real number, got {type(rate).__name__}")
    if not math.isfinite(rate) or rate <= 0.0 or rate > 1.0:
        raise ValueError(f"rate must be finite and in (0, 1], got {rate}")


def inverse_metric(
    cov: torch.Tensor,
    damping: float = 0.001,
    steps: int = 14,
) -> torch.Tensor:
    _check_float_tensor(cov, "cov")
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or cov.shape[0] == 0:
        raise ValueError(
            f"cov must be a non-empty square matrix [d, d], got {tuple(cov.shape)}"
        )
    _check_damping(damping)
    _check_steps(steps)

    d = cov.shape[0]
    lam = float(damping)
    eye = torch.eye(d, dtype=cov.dtype, device=cov.device)
    a = 0.5 * (cov + cov.T) + lam * eye
    p = eye / (1.01 + lam)
    two_eye = 2.0 * eye
    for _ in range(steps):
        p = p @ (two_eye - a @ p)
        p = 0.5 * (p + p.T)
    return p


def dual_key(
    x: torch.Tensor,
    cov: torch.Tensor,
    rate: float = 0.125,
    damping: float = 0.001,
    steps: int = 14,
) -> tuple[torch.Tensor, torch.Tensor]:
    _check_float_tensor(x, "x")
    _check_float_tensor(cov, "cov")
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError(
            f"x must be a non-empty 2D matrix [B, d], got {tuple(x.shape)}"
        )
    batch, d = x.shape
    if cov.ndim != 2 or cov.shape != (d, d):
        raise ValueError(f"cov must have shape ({d}, {d}), got {tuple(cov.shape)}")
    if cov.dtype != x.dtype:
        raise ValueError(
            f"x and cov dtypes must match, got {x.dtype} and {cov.dtype}"
        )
    if cov.device != x.device:
        raise ValueError(
            f"x and cov devices must match, got {x.device} and {cov.device}"
        )
    _check_rate(rate)
    _check_damping(damping)
    _check_steps(steps)

    r = float(rate)
    with torch.no_grad():
        x_det = x.detach()
        cov_det = cov.detach()
        batch_cov = (x_det.T @ x_det) / float(batch)
        new_cov = (1.0 - r) * cov_det + r * batch_cov
        new_cov = 0.5 * (new_cov + new_cov.T)

        metric_inv = inverse_metric(new_cov, damping=damping, steps=steps)
        rx = x_det @ metric_inv
        quad = (x_det * rx).sum(dim=-1, keepdim=True)
        valid = quad > 0
        safe_quad = torch.where(valid, quad, quad.new_ones(()))
        u = torch.where(valid, rx / safe_quad, rx.new_zeros(()))
    return u, new_cov
