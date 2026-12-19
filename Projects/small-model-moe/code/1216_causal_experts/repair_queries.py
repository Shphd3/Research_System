"""Unsupervised sparse-coordinate routing-logit repair and centered router SVD basis."""
from __future__ import annotations

from typing import Sequence

import torch

_VALID_STRATEGIES: tuple[str, ...] = ("effect", "magnitude", "random")


def _validate_2d_float(name: str, tensor: torch.Tensor) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a Tensor, got {type(tensor).__name__}")
    if not tensor.is_floating_point():
        raise ValueError(f"{name} must be floating-point, got dtype {tensor.dtype}")
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {tuple(tensor.shape)}")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} must contain only finite values (no NaN or Inf)")


def centered_svd(router: torch.Tensor) -> torch.Tensor:
    """Compute the top ``E - 1`` right singular vectors of the column-centered router.

    Args:
        router: Floating-point tensor of shape ``[E, D]`` with ``2 <= E <= D``.

    Returns:
        Orthonormal row basis tensor of shape ``[E - 1, D]`` in ``torch.float32`` on
        ``router.device``. Supports rank-deficient (including constant) routers.
    """
    _validate_2d_float("router", router)
    experts, dim = router.shape
    if experts < 2 or experts > dim:
        raise ValueError(f"router must satisfy 2 <= E <= D, got E={experts}, D={dim}")

    with torch.amp.autocast(device_type=router.device.type, enabled=False):
        r64 = router.to(dtype=torch.float64)
        r_centered = r64 - r64.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(r_centered, full_matrices=False)
        return vh[: experts - 1, :].to(dtype=torch.float32).contiguous()


def repair_path(
    source: torch.Tensor,
    donor: torch.Tensor,
    codes: torch.Tensor,
    donor_codes: torch.Tensor,
    decoder: torch.Tensor,
    router: torch.Tensor,
    counts: Sequence[int],
    strategy: str,
    *,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select sparse dictionary coordinates and accumulate centered routing-logit deltas.

    ``source`` and ``donor`` are validated for shape/dtype/device/finiteness only and are
    never used to pick coordinates. Coordinate selection depends solely on
    ``a = codes - donor_codes`` and ``R = decoder @ (router - router.mean(0)).T``.

    Args:
        source: Frozen source hidden states ``[N, D]`` (validation only).
        donor: Frozen donor hidden states ``[N, D]`` (validation only).
        codes: Source dictionary codes ``[N, M]``.
        donor_codes: Donor dictionary codes ``[N, M]``.
        decoder: Dictionary decoder rows ``[M, D]``.
        router: Trained linear read router ``[E, D]`` with ``E >= 2``.
        counts: Non-empty strictly increasing list/tuple of ints ``>= 0`` with ``counts[-1] <= M``.
        strategy: One of ``"effect"``, ``"magnitude"``, or ``"random"``.
        seed: Local generator seed for ``strategy="random"`` (never disturbs global RNG).

    Returns:
        ``(delta [len(counts), N, E] float32, indices [N, L] long)`` on ``source.device``,
        where ``L = counts[-1]``.
    """
    for name, tensor in (
        ("source", source),
        ("donor", donor),
        ("codes", codes),
        ("donor_codes", donor_codes),
        ("decoder", decoder),
        ("router", router),
    ):
        _validate_2d_float(name, tensor)

    device = source.device
    for name, tensor in (
        ("donor", donor),
        ("codes", codes),
        ("donor_codes", donor_codes),
        ("decoder", decoder),
        ("router", router),
    ):
        if tensor.device != device:
            raise ValueError(f"{name} must be on device {device}, got {tensor.device}")

    n_items, dim = source.shape
    if dim < 1:
        raise ValueError(f"D must be >= 1, got {dim}")
    if donor.shape != (n_items, dim):
        raise ValueError(f"donor must have shape {(n_items, dim)}, got {tuple(donor.shape)}")

    if codes.shape[0] != n_items or codes.shape[1] < 1:
        raise ValueError(f"codes must have shape ({n_items}, M>=1), got {tuple(codes.shape)}")
    width = codes.shape[1]
    if donor_codes.shape != (n_items, width):
        raise ValueError(
            f"donor_codes must have shape {(n_items, width)}, got {tuple(donor_codes.shape)}"
        )
    if decoder.shape != (width, dim):
        raise ValueError(f"decoder must have shape {(width, dim)}, got {tuple(decoder.shape)}")

    experts, router_dim = router.shape
    if experts < 2 or router_dim != dim:
        raise ValueError(
            f"router must have shape (E>=2, {dim}), got {tuple(router.shape)}"
        )

    if not isinstance(counts, (list, tuple)) or len(counts) == 0:
        raise ValueError("counts must be a non-empty list or tuple of ints")
    parsed_counts: list[int] = []
    for c in counts:
        if isinstance(c, bool) or not isinstance(c, int):
            raise ValueError(f"counts entries must be int (not bool), got {c!r}")
        if c < 0 or c > width:
            raise ValueError(f"counts entries must lie in [0, {width}], got {c}")
        if parsed_counts and c <= parsed_counts[-1]:
            raise ValueError(f"counts must be strictly increasing, got {counts!r}")
        parsed_counts.append(c)

    if not isinstance(strategy, str) or strategy not in _VALID_STRATEGIES:
        raise ValueError(f"strategy must be one of {_VALID_STRATEGIES}, got {strategy!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int (not bool), got {seed!r}")

    max_k = parsed_counts[-1]
    num_counts = len(parsed_counts)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        if max_k == 0 or n_items == 0:
            indices = torch.empty((n_items, max_k), device=device, dtype=torch.long)
            delta = torch.zeros((num_counts, n_items, experts), device=device, dtype=torch.float32)
            return delta, indices

        a = codes.to(dtype=torch.float32) - donor_codes.to(dtype=torch.float32)  # [N, M]
        decoder_f = decoder.to(dtype=torch.float32)  # [M, D]
        router_f = router.to(dtype=torch.float32)  # [E, D]
        router_c = router_f - router_f.mean(dim=0, keepdim=True)  # [E, D]
        contrib = torch.matmul(decoder_f, router_c.transpose(0, 1))  # [M, E]

        if strategy == "effect":
            r_norm = torch.linalg.vector_norm(contrib, ord=2, dim=-1)  # [M]
            score = a.abs() * r_norm.unsqueeze(0)  # [N, M]
            _, order = torch.sort(score, dim=-1, descending=True, stable=True)
            indices = order[:, :max_k].contiguous()
        elif strategy == "magnitude":
            score = a.abs()  # [N, M]
            _, order = torch.sort(score, dim=-1, descending=True, stable=True)
            indices = order[:, :max_k].contiguous()
        else:  # "random"
            gen = torch.Generator(device="cpu").manual_seed(seed)
            rand_keys = torch.rand((n_items, width), generator=gen, dtype=torch.float64).to(
                device=device
            )
            keys = torch.where(a != 0.0, rand_keys, torch.full_like(rand_keys, 2.0))
            _, order = torch.sort(keys, dim=-1, descending=False, stable=True)
            indices = order[:, :max_k].contiguous()

        # Accumulate only over the L selected coordinates (never [N, M, E] or [N, M, D]).
        a_sel = a.gather(1, indices)  # [N, L]
        r_sel = contrib.index_select(0, indices.reshape(-1)).reshape(n_items, max_k, experts)
        step_delta = a_sel.unsqueeze(-1) * r_sel  # [N, L, E]

        zeros_step = torch.zeros((n_items, 1, experts), device=device, dtype=torch.float32)
        prefix = torch.cat([zeros_step, torch.cumsum(step_delta, dim=1)], dim=1)  # [N, L + 1, E]
        count_idx = torch.tensor(parsed_counts, device=device, dtype=torch.long)
        delta = prefix.index_select(1, count_idx).transpose(0, 1).contiguous()  # [C, N, E]
        return delta, indices
