"""Joint and per-expert subspace protection for MoE second-layer weights."""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F

__all__ = ["response", "basis", "project_"]

_BASIS_MODES = frozenset({"joint", "block", "even", "random", "shuffle"})
_PROJECT_DTYPES = (torch.float32, torch.float64)


def _check_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _top_right_singular_basis(
    z_mat: torch.Tensor, rank: int, gen: torch.Generator
) -> torch.Tensor:
    """Top `rank` right singular vectors of [N, M] CPU float64 matrix without saving M x M."""
    _, M = z_mat.shape
    if rank == 0:
        return torch.empty((M, 0), dtype=torch.float64, device="cpu")
    _, _, vh = torch.linalg.svd(z_mat, full_matrices=False)
    r_avail = min(rank, vh.shape[0])
    u_base = vh[:r_avail].T.contiguous()
    if r_avail < rank:
        extra = torch.randn(
            (M, rank - r_avail), generator=gen, dtype=torch.float64, device="cpu"
        )
        q, _ = torch.linalg.qr(torch.cat((u_base, extra), dim=1), mode="reduced")
        return q.contiguous()
    return u_base


def response(
    inputs: torch.Tensor,
    weights: torch.Tensor,
    wi: torch.Tensor,
) -> torch.Tensor:
    """Compute effective input [N, E, H] to MoE output matrix wo: weights * GELU(inputs @ wi)."""
    for name, t in (("inputs", inputs), ("weights", weights), ("wi", wi)):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
        if not t.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor, got dtype {t.dtype}")

    if inputs.device != weights.device or inputs.device != wi.device:
        raise ValueError(
            f"inputs ({inputs.device}), weights ({weights.device}), and wi ({wi.device}) "
            f"must be on the same device"
        )
    if inputs.ndim != 2:
        raise ValueError(f"inputs must be 2D [N, D], got shape {tuple(inputs.shape)}")
    if weights.ndim != 2:
        raise ValueError(f"weights must be 2D [N, E], got shape {tuple(weights.shape)}")
    if wi.ndim != 3:
        raise ValueError(f"wi must be 3D [E, D, H], got shape {tuple(wi.shape)}")

    N, D = inputs.shape
    N_w, E = weights.shape
    E_w, D_w, H = wi.shape
    if N < 1 or D < 1 or E < 1 or H < 1:
        raise ValueError(
            f"All dimensions must be >= 1, got inputs={tuple(inputs.shape)}, "
            f"weights={tuple(weights.shape)}, wi={tuple(wi.shape)}"
        )
    if N_w != N:
        raise ValueError(f"weights batch size ({N_w}) must match inputs ({N})")
    if E_w != E:
        raise ValueError(f"wi experts ({E_w}) must match weights ({E})")
    if D_w != D:
        raise ValueError(f"wi input dim ({D_w}) must match inputs ({D})")

    x_exp = inputs.reshape(N, D).unsqueeze(0).expand(E, N, D)
    h_exp = F.gelu(torch.bmm(x_exp, wi))
    h_neh = h_exp.transpose(0, 1)
    return h_neh * weights.to(dtype=h_neh.dtype).unsqueeze(-1)


@torch.no_grad()
def basis(
    z: torch.Tensor,
    rank: int,
    mode: str = "joint",
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute orthonormal [EH, rank] protection basis and uncentered second moments on CPU float64."""
    if not isinstance(z, torch.Tensor):
        raise TypeError(f"z must be a torch.Tensor, got {type(z).__name__}")
    if not z.is_floating_point():
        raise TypeError(f"z must be a floating-point tensor, got dtype {z.dtype}")
    if z.ndim != 3:
        raise ValueError(f"z must be 3D [N, E, H], got shape {tuple(z.shape)}")

    N, E, H = z.shape
    if N < 1 or E < 1 or H < 1:
        raise ValueError(f"z dimensions must all be >= 1, got shape {tuple(z.shape)}")
    EH = E * H

    rank_v = _check_int(rank, "rank", min_value=0)
    if rank_v > EH:
        raise ValueError(f"rank ({rank_v}) must be <= E*H ({EH})")

    if not isinstance(mode, str):
        raise TypeError(f"mode must be a str, got {type(mode).__name__}")
    if mode not in _BASIS_MODES:
        raise ValueError(
            f"Unknown mode {mode!r}; expected one of {sorted(_BASIS_MODES)}"
        )
    if mode == "even" and rank_v % E != 0:
        raise ValueError(
            f"mode='even' requires rank ({rank_v}) to be divisible by E ({E})"
        )

    seed_v = _check_int(seed, "seed", min_value=0)

    z64 = z.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(z64).all():
        raise ValueError("z contains non-finite values")

    if rank_v == 0:
        return (
            torch.empty((EH, 0), dtype=torch.float64, device="cpu"),
            torch.empty((0,), dtype=torch.float64, device="cpu"),
        )

    z_orig = z64.reshape(N, EH)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed_v)

    if mode == "joint":
        U = _top_right_singular_basis(z_orig, rank_v, gen)
    elif mode == "block":
        evals_list = []
        evecs_list = []
        for e in range(E):
            ze = z64[:, e, :]  # [N, H]
            ce = (ze.T @ ze) / float(N)
            evals_e, evecs_e = torch.linalg.eigh(ce)
            evals_list.append(evals_e.flip(0))
            evecs_list.append(evecs_e.flip(1))
        all_evals = torch.cat(evals_list, dim=0)  # [EH]
        order = torch.argsort(all_evals, descending=True, stable=True)[:rank_v]
        U = torch.zeros((EH, rank_v), dtype=torch.float64, device="cpu")
        for col_idx, flat_idx in enumerate(order.tolist()):
            e_idx = flat_idx // H
            j_idx = flat_idx % H
            U[e_idx * H : (e_idx + 1) * H, col_idx] = evecs_list[e_idx][:, j_idx]
    elif mode == "even":
        k_per = rank_v // E
        selected_evals = []
        selected_meta = []
        evecs_list = []
        for e in range(E):
            ze = z64[:, e, :]  # [N, H]
            ce = (ze.T @ ze) / float(N)
            evals_e, evecs_e = torch.linalg.eigh(ce)
            evals_desc = evals_e.flip(0)[:k_per]
            evecs_desc = evecs_e.flip(1)[:, :k_per]
            evecs_list.append(evecs_desc)
            selected_evals.append(evals_desc)
            for j in range(k_per):
                selected_meta.append((e, j))
        cat_evals = torch.cat(selected_evals, dim=0)
        order = torch.argsort(cat_evals, descending=True, stable=True)
        U = torch.zeros((EH, rank_v), dtype=torch.float64, device="cpu")
        for col_idx, sel_idx in enumerate(order.tolist()):
            e_idx, j_idx = selected_meta[sel_idx]
            U[e_idx * H : (e_idx + 1) * H, col_idx] = evecs_list[e_idx][:, j_idx]
    elif mode == "random":
        g = torch.randn((EH, rank_v), generator=gen, dtype=torch.float64, device="cpu")
        U, _ = torch.linalg.qr(g, mode="reduced")
        U = U.contiguous()
    else:  # mode == "shuffle"
        perm = torch.rand((N, E), generator=gen, dtype=torch.float64, device="cpu").argsort(dim=1)
        z_shuf = torch.gather(z64, dim=1, index=perm.unsqueeze(-1).expand(N, E, H))
        U = _top_right_singular_basis(z_shuf.reshape(N, EH), rank_v, gen)

    s = (z_orig @ U).pow(2).mean(dim=0)
    return U, s


def project_(
    weight: torch.Tensor,
    origin: torch.Tensor,
    U: torch.Tensor,
    strength: float = 1.0,
) -> torch.Tensor:
    """In-place orthogonal projection of weight update (weight - origin) away from span(U)."""
    for name, t in (("weight", weight), ("origin", origin), ("U", U)):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")

    if weight.dtype not in _PROJECT_DTYPES:
        raise TypeError(
            f"weight must have dtype float32 or float64, got {weight.dtype}"
        )
    if origin.dtype != weight.dtype or U.dtype != weight.dtype:
        raise TypeError(
            f"weight ({weight.dtype}), origin ({origin.dtype}), and U ({U.dtype}) "
            f"must share the same dtype"
        )
    if origin.device != weight.device or U.device != weight.device:
        raise ValueError(
            f"weight ({weight.device}), origin ({origin.device}), and U ({U.device}) "
            f"must be on the same device"
        )
    if weight.ndim != 3:
        raise ValueError(f"weight must be 3D [E, H, D], got shape {tuple(weight.shape)}")
    if origin.shape != weight.shape:
        raise ValueError(
            f"origin shape {tuple(origin.shape)} must match weight shape {tuple(weight.shape)}"
        )
    if U.ndim != 2:
        raise ValueError(f"U must be 2D [E*H, rank], got shape {tuple(U.shape)}")

    E, H, D = weight.shape
    if E < 1 or H < 1 or D < 1:
        raise ValueError(
            f"weight dimensions must all be >= 1, got shape {tuple(weight.shape)}"
        )
    EH = E * H
    if U.shape[0] != EH:
        raise ValueError(f"U.shape[0] ({U.shape[0]}) must equal E*H ({EH})")
    rank = U.shape[1]
    if rank > EH:
        raise ValueError(f"U rank ({rank}) must be <= E*H ({EH})")

    if isinstance(strength, bool) or not isinstance(strength, (int, float)):
        raise TypeError(
            f"strength must be a real float/int (not bool), got {type(strength).__name__}"
        )
    strength_f = float(strength)
    if not math.isfinite(strength_f) or strength_f < 0.0 or strength_f > 1.0:
        raise ValueError(f"strength must be finite in [0, 1], got {strength}")

    if rank == 0 or strength_f == 0.0:
        return weight

    with torch.no_grad(), torch.autocast(device_type=weight.device.type, enabled=False):
        G = weight.reshape(EH, D) - origin.reshape(EH, D)
        proj = U @ (U.T @ G)
        weight.sub_(proj.reshape(E, H, D), alpha=strength_f)
    return weight
