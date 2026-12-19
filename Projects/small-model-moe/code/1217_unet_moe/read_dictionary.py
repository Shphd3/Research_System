"""Unsupervised Top-k ReLU sparse autoencoder for decomposing decoder attention read vectors."""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["ReadDictionary", "fit", "stats"]


def _check_pos_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


class ReadDictionary(nn.Module):
    """Top-k ReLU sparse autoencoder with unit-norm decoder columns and centered input."""

    def __init__(self, dim: int, width: int, k: int):
        super().__init__()
        dim_v = _check_pos_int(dim, "dim")
        width_v = _check_pos_int(width, "width")
        k_v = _check_pos_int(k, "k")
        if k_v > width_v:
            raise ValueError(f"k ({k_v}) must be <= width ({width_v})")

        self.dim = dim_v
        self.width = width_v
        self.k = k_v

        self.register_buffer("center", torch.zeros(dim_v))
        self.encoder = nn.Linear(dim_v, width_v, bias=False)
        self.decoder = nn.Linear(width_v, dim_v, bias=False)

        with torch.no_grad():
            self.project_()
            self.encoder.weight.copy_(self.decoder.weight.T)

    @torch.no_grad()
    def project_(self) -> None:
        W = self.decoder.weight  # [dim, width]
        with torch.autocast(device_type=W.device.type, enabled=False):
            wf = W.float() if W.dtype in (torch.bfloat16, torch.float16) else W
            norms = wf.norm(dim=0, keepdim=True).clamp_min(1e-12)
            W.copy_((wf / norms).to(dtype=W.dtype))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = F.relu(self.encoder(x - self.center.to(dtype=x.dtype)))
        if pre.dtype == torch.bfloat16:
            with torch.autocast(device_type=pre.device.type, enabled=False):
                pre_f = pre.float()
                vals, idx = torch.topk(
                    pre_f, k=self.k, dim=-1, largest=True, sorted=False
                )
                return torch.zeros_like(pre_f).scatter(-1, idx, vals).to(dtype=pre.dtype)
        vals, idx = torch.topk(pre, k=self.k, dim=-1, largest=True, sorted=False)
        return torch.zeros_like(pre).scatter(-1, idx, vals)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.center + self.decoder(z), z


@torch.no_grad()
def stats(m: ReadDictionary, x: torch.Tensor) -> Dict[str, Any]:
    """Compute reconstruction NMSE and sparsity statistics on [N, D] matrix x."""
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != m.dim:
        raise ValueError(f"x must have shape [N, {m.dim}] with N >= 1, got {tuple(x.shape)}")
    recon, z = m(x)
    x64 = x.double()
    r64 = recon.double()
    err = (r64 - x64).pow(2).sum()
    denom = (x64 - x64.mean(dim=0, keepdim=True)).pow(2).sum().clamp_min(1e-12)
    nmse = float((err / denom).item())
    if not math.isfinite(nmse):
        raise ValueError(f"Non-finite nmse: {nmse}")

    pos = z > 0
    active = float(pos.sum(dim=-1, dtype=torch.float64).mean().item())
    used = int(pos.any(dim=0).sum().item())
    return {
        "n": int(x.shape[0]),
        "nmse": nmse,
        "active": active,
        "used": used,
    }


def fit(
    x: torch.Tensor,
    width: int,
    k: int,
    seed: int,
    steps: int = 256,
    batch: int = 256,
    lr: float = 0.003,
) -> Tuple[ReadDictionary, Dict[str, Any]]:
    """Train ReadDictionary on [N, D] FP32 matrix x with isolated RNG and unit-norm decoder projection."""
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
        raise ValueError(f"x must be non-empty 2D [N, D], got shape {tuple(x.shape)}")
    if x.dtype != torch.float32:
        raise TypeError(f"x must have dtype float32, got {x.dtype}")
    if x.requires_grad:
        raise ValueError("x must not require gradients")
    if not torch.isfinite(x).all():
        raise ValueError("x contains non-finite values")

    width_v = _check_pos_int(width, "width")
    k_v = _check_pos_int(k, "k")
    if k_v > width_v:
        raise ValueError(f"k ({k_v}) must be <= width ({width_v})")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError(f"steps must be a non-negative int, got {steps!r}")
    batch_v = _check_pos_int(batch, "batch")
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(float(lr)) or float(lr) <= 0.0:
        raise ValueError(f"lr must be a finite positive number, got {lr!r}")

    N, D = x.shape
    device = x.device

    # Initialize on CPU with forked RNG so global CPU/CUDA RNG is untouched and CPU/CUDA share exact init
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        m = ReadDictionary(D, width_v, k_v)

    m = m.to(device=device)
    with torch.no_grad():
        m.center.copy_(x.mean(dim=0))

    init_stats = stats(m, x)
    init_nmse = init_stats["nmse"]

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    opt = torch.optim.Adam(m.parameters(), lr=float(lr), betas=(0.9, 0.99))

    for _ in range(steps):
        idx = torch.randint(0, N, (batch_v,), generator=gen, device="cpu")
        if device.type != "cpu":
            idx = idx.to(device=device)
        xb = x[idx]
        opt.zero_grad(set_to_none=True)
        recon, _ = m(xb)
        loss = F.mse_loss(recon, xb)
        loss.backward()
        opt.step()
        m.project_()

    if not (torch.isfinite(m.encoder.weight).all() and torch.isfinite(m.decoder.weight).all()):
        raise ValueError("Non-finite weights after ReadDictionary fit")

    final_stats = stats(m, x)
    final_nmse = final_stats["nmse"]
    if not (math.isfinite(init_nmse) and math.isfinite(final_nmse)):
        raise ValueError("Non-finite NMSE in ReadDictionary fit")

    info: Dict[str, Any] = {
        "init_nmse": init_nmse,
        "final_nmse": final_nmse,
        "n": final_stats["n"],
        "active": final_stats["active"],
        "used": final_stats["used"],
        "steps": steps,
        "batch": batch_v,
        "lr": float(lr),
        "width": width_v,
        "k": k_v,
        "seed": seed,
    }
    return m, info
