from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn


def _validate_positive_int(name: str, value: int, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _validate_finite_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value}")
    return result


class NestedMoE(nn.Module):
    """Residual hierarchical MoE prototype with prefix-only cosine routing.

    Design summary:
    1. Public output preservation: ``forward`` always preserves ``shared`` and,
       only for rows that match a registered prototype, adds the low-rank
       residual ``(features @ basis) @ delta[expert_id].T``.
    2. Static parameter table & continuity: ``delta`` is pre-allocated as an
       all-zero ``nn.Parameter`` of shape ``[max_experts, out_dim, rank]``.
       Registering a new expert writes only to prototype/state buffers without
       changing the parameter list, so predictions remain continuous at the
       moment of expansion while unselected rows receive zero gradient.
    3. Earliest-match prefix routing: ``route(keys)`` normalizes keys to unit
       vectors and selects the earliest registered prototype meeting the cosine
       threshold (preventing newer experts from stealing historical routes).
       Zero vectors never match and always route to ``-1``.
    4. Cross-batch hard-miss clustering: ``observe(keys, nll)`` (training mode
       only, called after forward/backward) queues unrouted, non-zero unit keys
       with ``nll >= threshold`` alongside their ``observe`` batch index, keeps
       the most recent ``history_size`` rows, and registers at most one new
       prototype when some candidate has neighbors from at least
       ``min_support`` distinct batches (highest support wins, earliest breaks
       ties). All mutable state lives in registered buffers for exact
       ``state_dict`` round-trips.
    """

    def __init__(
        self,
        basis: torch.Tensor,
        out_dim: int,
        key_dim: int,
        max_experts: int,
        min_support: int,
        threshold: float,
        similarity: float,
        history_size: int,
    ) -> None:
        super().__init__()

        if not isinstance(basis, torch.Tensor):
            raise TypeError(f"basis must be a torch.Tensor, got {type(basis).__name__}")
        if not basis.is_floating_point():
            raise TypeError(f"basis must be a floating-point tensor, got {basis.dtype}")
        if basis.ndim != 2 or basis.shape[0] <= 0 or basis.shape[1] <= 0:
            raise ValueError(
                f"basis must be a non-empty 2D tensor [din, rank], got shape {tuple(basis.shape)}"
            )
        if not bool(torch.isfinite(basis).all().item()):
            raise ValueError("basis must contain only finite values")

        self.in_dim = int(basis.shape[0])
        self.rank = int(basis.shape[1])
        self.out_dim = _validate_positive_int("out_dim", out_dim, minimum=1)
        self.key_dim = _validate_positive_int("key_dim", key_dim, minimum=1)
        self.max_experts = _validate_positive_int("max_experts", max_experts, minimum=1)
        self.min_support = _validate_positive_int("min_support", min_support, minimum=2)

        self.threshold = _validate_finite_float("threshold", threshold)
        if self.threshold < 0.0:
            raise ValueError(f"threshold must be >= 0, got {self.threshold}")

        self.similarity = _validate_finite_float("similarity", similarity)
        if not (0.0 < self.similarity < 1.0):
            raise ValueError(f"similarity must satisfy 0 < similarity < 1, got {self.similarity}")

        self.history_size = _validate_positive_int(
            "history_size", history_size, minimum=self.min_support
        )

        basis_buf = basis.detach().clone()
        dtype = basis_buf.dtype
        device = basis_buf.device

        # Fixed low-rank feature projection [din, rank].
        self.register_buffer("basis", basis_buf)
        # Pre-allocated all-zero expert residual weights [max_experts, out_dim, rank].
        self.delta = nn.Parameter(
            torch.zeros((self.max_experts, self.out_dim, self.rank), dtype=dtype, device=device)
        )
        # Unit-vector prototypes in registration order [max_experts, key_dim].
        self.register_buffer(
            "prototypes",
            torch.zeros((self.max_experts, self.key_dim), dtype=dtype, device=device),
        )
        # Persistent scalar/queue buffers so state_dict restores full module state.
        self.register_buffer("_num_experts", torch.zeros((), dtype=torch.long, device=device))
        self.register_buffer(
            "_history_keys",
            torch.zeros((self.history_size, self.key_dim), dtype=dtype, device=device),
        )
        self.register_buffer(
            "_history_batches",
            torch.zeros((self.history_size,), dtype=torch.long, device=device),
        )
        self.register_buffer("_history_len", torch.zeros((), dtype=torch.long, device=device))
        self.register_buffer("_observe_step", torch.zeros((), dtype=torch.long, device=device))

    @property
    def num_experts(self) -> int:
        return int(self._num_experts.item())

    @property
    def history_len(self) -> int:
        return int(self._history_len.item())

    @property
    def observe_step(self) -> int:
        return int(self._observe_step.item())

    def _validate_2d_tensor(
        self,
        tensor: torch.Tensor,
        name: str,
        expected_last_dim: int,
    ) -> None:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
        if not tensor.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor, got {tensor.dtype}")
        if tensor.ndim != 2 or tensor.shape[1] != expected_last_dim:
            raise ValueError(
                f"{name} must have shape [B, {expected_last_dim}], got {tuple(tensor.shape)}"
            )
        if tensor.device != self.basis.device:
            raise ValueError(
                f"{name} device {tensor.device} does not match module device {self.basis.device}"
            )
        if tensor.dtype != self.basis.dtype:
            raise ValueError(
                f"{name} dtype {tensor.dtype} does not match module dtype {self.basis.dtype}"
            )
        if tensor.numel() > 0 and not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"{name} must contain only finite values")

    def _validate_nll(self, nll: torch.Tensor, batch_size: int) -> None:
        if not isinstance(nll, torch.Tensor):
            raise TypeError(f"nll must be a torch.Tensor, got {type(nll).__name__}")
        if not nll.is_floating_point():
            raise TypeError(f"nll must be a floating-point tensor, got {nll.dtype}")
        if nll.ndim != 1 or nll.shape[0] != batch_size:
            raise ValueError(f"nll must have shape [{batch_size}], got {tuple(nll.shape)}")
        if nll.device != self.basis.device:
            raise ValueError(
                f"nll device {nll.device} does not match module device {self.basis.device}"
            )
        if nll.numel() > 0:
            if not bool(torch.isfinite(nll).all().item()):
                raise ValueError("nll must contain only finite values")
            if bool((nll < 0).any().item()):
                raise ValueError("nll must be non-negative")

    @staticmethod
    def _normalize_keys(keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return unit-length keys and a mask marking valid non-zero keys.

        Each row is scaled by its max absolute value before taking the L2 norm
        so extreme positive scales near ``finfo.max`` or ``finfo.tiny`` never
        overflow or underflow during squaring.
        """
        if keys.shape[0] == 0:
            return (
                torch.zeros_like(keys),
                torch.zeros((0,), dtype=torch.bool, device=keys.device),
            )

        max_abs = keys.abs().amax(dim=-1)
        nonzero = max_abs > 0
        safe_scale = torch.where(nonzero, max_abs, torch.ones_like(max_abs))
        scaled = torch.where(
            nonzero.unsqueeze(-1),
            keys / safe_scale.unsqueeze(-1),
            torch.zeros_like(keys),
        )
        norms = torch.linalg.vector_norm(scaled, dim=-1)
        valid = nonzero & (norms > 0) & torch.isfinite(norms)
        safe_norms = torch.where(valid, norms, torch.ones_like(norms))
        unit = torch.where(
            valid.unsqueeze(-1),
            scaled / safe_norms.unsqueeze(-1),
            torch.zeros_like(keys),
        )
        unit_finite = torch.isfinite(unit).all(dim=-1)
        valid = valid & unit_finite
        unit = torch.where(valid.unsqueeze(-1), unit, torch.zeros_like(keys))
        return unit, valid

    def _route_unit(self, unit_keys: torch.Tensor, nonzero: torch.Tensor) -> torch.Tensor:
        batch_size = unit_keys.shape[0]
        n_exp = int(self._num_experts.item())
        if batch_size == 0 or n_exp == 0:
            return torch.full((batch_size,), -1, dtype=torch.long, device=unit_keys.device)

        active_protos = self.prototypes[:n_exp]
        sims = unit_keys @ active_protos.T
        matches = (sims >= self.similarity) & nonzero.unsqueeze(-1)
        has_match = matches.any(dim=-1)

        # Deterministic earliest-index selection without relying on argmax tie rules.
        indices = torch.arange(n_exp, device=unit_keys.device, dtype=torch.long).unsqueeze(0)
        sentinel = torch.tensor(n_exp, device=unit_keys.device, dtype=torch.long)
        first_match = torch.where(matches, indices, sentinel).min(dim=-1).values
        miss = torch.tensor(-1, device=unit_keys.device, dtype=torch.long)
        return torch.where(has_match, first_match, miss)

    def _store_history(self, keys: torch.Tensor, batches: torch.Tensor) -> None:
        count = int(keys.shape[0])
        self._history_keys.zero_()
        self._history_batches.zero_()
        if count > 0:
            self._history_keys[:count].copy_(keys)
            self._history_batches[:count].copy_(batches)
        self._history_len.fill_(count)

    def route(self, keys: torch.Tensor) -> torch.Tensor:
        """Read-only prefix routing. Returns expert IDs (long) or -1 on miss."""
        self._validate_2d_tensor(keys, "keys", self.key_dim)
        with torch.no_grad():
            unit_keys, nonzero = self._normalize_keys(keys)
            return self._route_unit(unit_keys, nonzero)

    def forward(
        self,
        shared: torch.Tensor,
        features: torch.Tensor,
        keys: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Add low-rank expert residuals for matched rows while keeping shared output."""
        self._validate_2d_tensor(shared, "shared", self.out_dim)
        self._validate_2d_tensor(features, "features", self.in_dim)
        self._validate_2d_tensor(keys, "keys", self.key_dim)

        batch_size = shared.shape[0]
        if features.shape[0] != batch_size or keys.shape[0] != batch_size:
            raise ValueError(
                "shared, features, and keys must have the same batch size, got "
                f"{shared.shape[0]}, {features.shape[0]}, {keys.shape[0]}"
            )

        ids = self.route(keys)
        hit_mask = ids >= 0
        if not bool(hit_mask.any().item()):
            return shared.clone(), ids

        # Compute residual only for matched rows so unselected delta rows get zero grad.
        hit_indices = torch.nonzero(hit_mask, as_tuple=False).squeeze(-1)
        hit_expert_ids = ids.index_select(0, hit_indices)
        hit_features = features.index_select(0, hit_indices)
        projected = hit_features @ self.basis
        selected_delta = self.delta.index_select(0, hit_expert_ids)
        # Equivalent to (hit_features @ basis) @ delta[i].T per matched row.
        residual = torch.bmm(selected_delta, projected.unsqueeze(-1)).squeeze(-1)

        output = shared.index_add(0, hit_indices, residual)
        return output, ids

    def observe(self, keys: torch.Tensor, nll: torch.Tensor) -> Optional[int]:
        """Collect unrouted hard misses after backward and register at most one expert."""
        if not self.training:
            raise RuntimeError("observe() is only allowed in training mode")

        self._validate_2d_tensor(keys, "keys", self.key_dim)
        self._validate_nll(nll, keys.shape[0])

        with torch.no_grad():
            n_exp = int(self._num_experts.item())
            if n_exp >= self.max_experts or keys.shape[0] == 0:
                return None

            unit_keys, nonzero = self._normalize_keys(keys)
            ids = self._route_unit(unit_keys, nonzero)
            keep_mask = (ids < 0) & nonzero & (nll >= self.threshold)
            # Do not advance state or spawn experts on batches with no new hard misses.
            if not bool(keep_mask.any().item()):
                return None

            new_keys = unit_keys[keep_mask]
            self._observe_step.add_(1)
            current_batch = int(self._observe_step.item())
            new_batches = torch.full(
                (new_keys.shape[0],),
                current_batch,
                dtype=torch.long,
                device=keys.device,
            )

            h_len = int(self._history_len.item())
            if h_len > 0:
                all_keys = torch.cat([self._history_keys[:h_len], new_keys], dim=0)
                all_batches = torch.cat([self._history_batches[:h_len], new_batches], dim=0)
            else:
                all_keys = new_keys
                all_batches = new_batches

            if all_keys.shape[0] > self.history_size:
                all_keys = all_keys[-self.history_size:]
                all_batches = all_batches[-self.history_size:]

            unique_batches, inverse_batch_ids = torch.unique(all_batches, return_inverse=True)
            num_unique_batches = int(unique_batches.shape[0])
            if num_unique_batches < self.min_support:
                self._store_history(all_keys, all_batches)
                return None

            cand_count = int(all_keys.shape[0])
            pair_sims = all_keys @ all_keys.T
            nbr_mask = pair_sims >= self.similarity
            nbr_mask.fill_diagonal_(True)

            # Deduplicate neighbors within the same observe batch in O(H^2) via scatter_add_.
            batch_counts = torch.zeros(
                (cand_count, num_unique_batches),
                dtype=torch.long,
                device=keys.device,
            )
            batch_idx = inverse_batch_ids.unsqueeze(0).expand(cand_count, cand_count)
            batch_counts.scatter_add_(1, batch_idx, nbr_mask.to(torch.long))
            support_counts = (batch_counts > 0).sum(dim=-1)

            max_support = int(support_counts.max().item())
            if max_support < self.min_support:
                self._store_history(all_keys, all_batches)
                return None

            # Pick the center with max distinct-batch support; earliest index breaks ties.
            best_idx = int(
                torch.nonzero(support_counts == max_support, as_tuple=False)[0, 0].item()
            )
            new_proto = all_keys[best_idx]

            self.prototypes[n_exp].copy_(new_proto)
            self._num_experts.fill_(n_exp + 1)

            # Prune candidates now covered by any registered expert (including the new one).
            covered = (all_keys @ self.prototypes[: n_exp + 1].T >= self.similarity).any(dim=-1)
            covered[best_idx] = True
            remaining = ~covered
            self._store_history(all_keys[remaining], all_batches[remaining])
            return n_exp
