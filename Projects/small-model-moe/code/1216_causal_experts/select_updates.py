"""Exact parameter-family selection, freezing, and bitwise change auditing for phase-2 training."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

import torch
from torch import nn

ROUTE_LOCAL: frozenset[str] = frozenset({"query_q", "query_k"})
ROUTE_CONTEXT: frozenset[str] = frozenset({"operator_both.weight", "operator_both.bias"})
MATRICES: frozenset[str] = frozenset({"operator_a"})
STRENGTH: frozenset[str] = frozenset({"salient_w.weight", "salient_w.bias"})
STORE: frozenset[str] = frozenset({"salient_u", "query_write_a", "query_write_b"})

FAMILIES: dict[str, frozenset[str]] = {
    "route_local": ROUTE_LOCAL,
    "route_context": ROUTE_CONTEXT,
    "matrices": MATRICES,
    "strength": STRENGTH,
    "store": STORE,
}

_B: frozenset[str] = MATRICES
_Q: frozenset[str] = ROUTE_LOCAL | ROUTE_CONTEXT
_C: frozenset[str] = STRENGTH
_W: frozenset[str] = STORE
_HEAD_ALL: frozenset[str] = _B | _Q | _C | _W

PHASES: tuple[str, ...] = (
    "pair",
    "matrices",
    "route",
    "vocabulary",
    "gain",
    "state",
    "localmap",
    "ctxmap",
    "localonly",
    "contextonly",
    "headpart",
    "qgain",
    "mgain",
    "allbutq",
    "allbutb",
    "trunk",
)

_POSITIVE_PHASES: dict[str, frozenset[str]] = {
    "pair": _B | _Q,
    "matrices": _B,
    "route": _Q,
    "vocabulary": _W,
    "gain": _C,
    "state": _W | _C,
    "localmap": _B | ROUTE_LOCAL,
    "ctxmap": _B | ROUTE_CONTEXT,
    "localonly": ROUTE_LOCAL,
    "contextonly": ROUTE_CONTEXT,
    "headpart": _HEAD_ALL,
    "qgain": _Q | _C,
    "mgain": _B | _C,
}

_COMPLEMENT_PHASES: dict[str, frozenset[str]] = {
    "allbutq": _Q,
    "allbutb": _B,
    "trunk": _HEAD_ALL,
}

assert set(PHASES) == set(_POSITIVE_PHASES) | set(_COMPLEMENT_PHASES)
assert set(_POSITIVE_PHASES).isdisjoint(_COMPLEMENT_PHASES)


def selection(model: nn.Module, phase: str) -> frozenset[str]:
    """Return the exact frozenset of trainable parameter names for ``phase``.

    Validates against ``model.named_parameters()`` that every required family member
    exists and no ``extension`` parameters are present. Never matches by shape or substring.
    """
    if not isinstance(phase, str):
        raise TypeError(f"phase must be a str, got {type(phase).__name__}")
    if phase not in _POSITIVE_PHASES and phase not in _COMPLEMENT_PHASES:
        raise ValueError(f"Unknown selective-update phase {phase!r}; expected one of {PHASES}")
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be an nn.Module, got {type(model).__name__}")

    all_names = frozenset(name for name, _ in model.named_parameters())
    if getattr(model, "extension", None) is not None or any(
        name.startswith("extension.") for name in all_names
    ):
        raise ValueError(f"Phase {phase!r} forbids any extension module or parameters")

    missing = sorted(_HEAD_ALL - all_names)
    if missing:
        raise ValueError(f"Model is missing required parameter family members: {missing}")

    all_raw = list(model.named_parameters(remove_duplicate=False))
    head_ids = {id(p) for n, p in all_raw if n in _HEAD_ALL}
    for n, p in all_raw:
        if n not in _HEAD_ALL and id(p) in head_ids:
            raise ValueError(
                f"Non-family parameter {n!r} is tied to a selective family parameter"
            )

    trunk_names = all_names - _HEAD_ALL
    if not trunk_names:
        raise ValueError("Model has no trunk parameters outside the memory/routing families")

    if phase in _POSITIVE_PHASES:
        return _POSITIVE_PHASES[phase]
    return all_names - _COMPLEMENT_PHASES[phase]


def activate(model: nn.Module, phase: str) -> frozenset[str]:
    """Set ``requires_grad`` strictly according to ``selection(model, phase)``."""
    trainable = selection(model, phase)
    for name, param in model.named_parameters():
        param.requires_grad_(name in trainable)
    return trainable


def audit_changes(
    model: nn.Module,
    before_state: Mapping[str, torch.Tensor],
    phase: str,
) -> dict[str, Any]:
    """Audit parameter/buffer changes against ``before_state`` for selective phase ``phase``.

    Verifies:
    - ``requires_grad`` flags match ``selection(model, phase)``.
    - ``before_state`` and ``model.state_dict()`` have identical keys, shapes, and dtypes.
    - Every frozen parameter and every buffer is bit-for-bit identical (``torch.equal``).
    - Every trainable parameter is finite (may remain unchanged); when its initial norm is
      zero, ``rel_change`` is ``None`` (JSON ``null``).
    """
    trainable = selection(model, phase)
    if not isinstance(before_state, Mapping):
        raise TypeError(f"before_state must be a Mapping, got {type(before_state).__name__}")

    param_map = dict(model.named_parameters())
    for name, param in param_map.items():
        expected_grad = name in trainable
        if param.requires_grad != expected_grad:
            raise ValueError(
                f"Parameter {name!r} has requires_grad={param.requires_grad}, "
                f"expected {expected_grad} for phase={phase!r}"
            )

    id_to_canonical: dict[int, str] = {id(param): name for name, param in param_map.items()}
    alias_to_canonical: dict[str, str] = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        alias_to_canonical[name] = id_to_canonical[id(param)]

    after_state = model.state_dict()
    before_keys = set(before_state.keys())
    after_keys = set(after_state.keys())
    if before_keys != after_keys:
        missing = sorted(after_keys - before_keys)
        extra = sorted(before_keys - after_keys)
        raise ValueError(
            f"State key mismatch: missing_in_before={missing}, extra_in_before={extra}"
        )

    buffer_names = frozenset(
        name for name, _ in model.named_buffers(remove_duplicate=False)
    )
    unique_buffer_count = sum(1 for _ in model.named_buffers())

    # 1. Verify every key's tensor type, shape, and dtype before comparing values/aliases.
    for key, after_t in after_state.items():
        before_t = before_state[key]
        if not isinstance(before_t, torch.Tensor):
            raise TypeError(
                f"before_state[{key!r}] must be a Tensor, got {type(before_t).__name__}"
            )
        if before_t.shape != after_t.shape or before_t.dtype != after_t.dtype:
            raise ValueError(
                f"State mismatch on {key!r}: before=({tuple(before_t.shape)}, {before_t.dtype}) "
                f"vs after=({tuple(after_t.shape)}, {after_t.dtype})"
            )

    # 2. Verify tied alias consistency (before & after) and bitwise invariance of frozen/buffer state.
    for key, after_t in after_state.items():
        before_cmp = before_state[key].detach().to(device=after_t.device)
        after_cmp = after_t.detach()
        canon = alias_to_canonical.get(key)
        if canon is not None:
            if key != canon:
                before_canon = before_state[canon].detach().to(device=after_t.device)
                after_canon = after_state[canon].detach()
                if (
                    before_cmp.shape != before_canon.shape
                    or before_cmp.dtype != before_canon.dtype
                    or not torch.equal(before_cmp, before_canon)
                ):
                    raise ValueError(
                        f"Tied parameter alias mismatch in before_state: {key!r} vs {canon!r}"
                    )
                if (
                    after_cmp.shape != after_canon.shape
                    or after_cmp.dtype != after_canon.dtype
                    or not torch.equal(after_cmp, after_canon)
                ):
                    raise ValueError(
                        f"Tied parameter alias mismatch in after_state: {key!r} vs {canon!r}"
                    )
            if canon in trainable:
                if not torch.isfinite(after_cmp).all():
                    raise ValueError(f"Trainable parameter became non-finite: {key!r}")
            else:
                if not torch.equal(after_cmp, before_cmp):
                    raise ValueError(f"Frozen state mutated (frozen parameter): {key!r}")
        else:
            if not torch.equal(after_cmp, before_cmp):
                kind = "buffer" if key in buffer_names else "frozen state"
                raise ValueError(f"Frozen state mutated ({kind}): {key!r}")

    # 3. Compute per-parameter changes and deduplicated trainable/frozen counts (once per object).
    per_param: dict[str, dict[str, Any]] = {}
    trainable_numel = 0
    frozen_numel = 0
    for name, param in param_map.items():
        is_trainable = name in trainable
        numel = int(param.numel())
        if is_trainable:
            trainable_numel += numel
        else:
            frozen_numel += numel

        before_d = before_state[name].detach().to(device=param.device, dtype=torch.float64)
        after_d = param.detach().to(dtype=torch.float64)
        before_norm = float(before_d.norm().item())
        abs_change = float((after_d - before_d).norm().item()) if is_trainable else 0.0
        rel_change: Optional[float]
        if before_norm == 0.0:
            rel_change = None
        else:
            rel_change = abs_change / before_norm

        per_param[name] = {
            "trainable": is_trainable,
            "numel": numel,
            "abs_change": abs_change,
            "rel_change": rel_change,
        }

    return {
        "phase": phase,
        "trainable_names": sorted(trainable),
        "trainable_numel": trainable_numel,
        "frozen_numel": frozen_numel,
        "buffer_count": unique_buffer_count,
        "parameters": per_param,
    }
