"""Progressive fixed-amplitude rank-one linear layers and geometric AdamW."""

from __future__ import annotations

import dataclasses
import math
import time
from collections import defaultdict
from typing import Any, Iterator

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


TARGET_SUFFIXES = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)


def module_family(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def _expected_projection_count(model, suffixes, layer_ids):
    """Shared-KV consumers deliberately have no private K or V projection."""
    cfg = getattr(model, "cfg", None)
    pool = getattr(cfg, "shared_kv_pool", {}) or {}
    a0 = getattr(cfg, "a0_moe", {}) or {}
    count = len(layer_ids) * len(suffixes)
    if a0.get("enabled"):
        count -= len(layer_ids) * sum(name.endswith(tuple(suffixes)) for name in TARGET_SUFFIXES[4:])
    if pool.get("enabled", False):
        producer = int(pool.get("producer_last_layer", len(model.layers) // 2 - 1))
        kv = sum(name.endswith(tuple(suffixes)) for name in ("self_attn.k_proj", "self_attn.v_proj"))
        count -= sum(index > producer for index in layer_ids) * kv
    return count


@torch.no_grad()
def normalize_target_spectral_norms(model: nn.Module, target: float = 1.0) -> list[dict[str, Any]]:
    """Scale every selected dense matrix independently to the requested spectral norm."""
    if target <= 0:
        raise ValueError("spectral normalization target must be positive")
    records: list[dict[str, Any]] = []
    frozen = 0
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or not name.endswith(TARGET_SUFFIXES):
            continue
        if not module.weight.requires_grad:
            frozen += 1
            continue
        before = torch.linalg.svdvals(module.weight.detach().float())[0]
        if not torch.isfinite(before) or before <= 0:
            raise RuntimeError(f"invalid initial spectral norm for {name}: {float(before)}")
        module.weight.mul_(float(target) / before.to(module.weight.dtype))
        after = torch.linalg.svdvals(module.weight.detach().float())[0]
        records.append({"module": name, "sigma_before": float(before),
                        "sigma_after": float(after), "scale": float(target / before)})
    expected = _expected_projection_count(model, TARGET_SUFFIXES, range(len(model.layers))) - frozen
    if len(records) != expected:
        raise RuntimeError(f"normalized {len(records)} matrices, expected {expected}")
    return records


def complement(a: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    if u.shape[1] == 0:
        return a
    b = a - u @ (u.transpose(0, 1) @ a)
    return b - (b @ v) @ v.transpose(0, 1)


def column_tangent(q: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Project each column update onto its unit-sphere tangent space."""
    if q.shape[1] == 0:
        return d
    return d - q * (q * d).sum(dim=0, keepdim=True)


def normalize_columns(q: torch.Tensor) -> torch.Tensor:
    """Normalize columns independently without changing their mutual angles."""
    if q.shape[1] == 0:
        return q
    norms = q.norm(dim=0, keepdim=True)
    if not torch.isfinite(norms).all() or bool((norms <= 1e-12).any()):
        raise RuntimeError("invalid rank-one expert column norm")
    return q / norms


def span_basis(q: torch.Tensor) -> torch.Tensor:
    """Return an orthonormal basis for span(q), failing on numerical rank loss."""
    if q.shape[1] == 0:
        return q
    basis, upper = torch.linalg.qr(q.float(), mode="reduced")
    diagonal = upper.diagonal().abs()
    scale = diagonal.max().clamp_min(1.0)
    if (not torch.isfinite(diagonal).all()) or bool((diagonal <= scale * 1e-6).any()):
        raise RuntimeError("rank-one expert span became numerically rank deficient")
    return basis.to(q.dtype)


def span_complement(a: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Project a matrix outside the column spans of possibly nonorthogonal U/V."""
    if u.shape[1] == 0:
        return a
    # P_U = U(U^T U)^{-1}U^T. Cholesky avoids forming the inverse and is
    # substantially cheaper than a full QR for every module and optimizer step.
    gu = u.transpose(0, 1) @ u
    lu, info_u = torch.linalg.cholesky_ex(gu.float())
    gv = v.transpose(0, 1) @ v
    lv, info_v = torch.linalg.cholesky_ex(gv.float())
    if bool((info_u != 0).any()) or bool((info_v != 0).any()):
        raise RuntimeError("rank-one expert span lost positive-definite Gram matrix")
    du, dv = lu.diagonal().abs(), lv.diagonal().abs()
    if bool((du <= du.max().clamp_min(1.0) * 1e-6).any()) or bool(
            (dv <= dv.max().clamp_min(1.0) * 1e-6).any()):
        raise RuntimeError("rank-one expert span became numerically rank deficient")
    left_coefficients = torch.cholesky_solve((u.transpose(0, 1) @ a).float(), lu)
    b = a - u @ left_coefficients.to(a.dtype)
    right_coefficients = torch.cholesky_solve((b @ v).transpose(0, 1).float(), lv)
    return b - right_coefficients.transpose(0, 1).to(a.dtype) @ v.transpose(0, 1)


def tangent(q: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    if q.shape[1] == 0:
        return d
    c = q.transpose(0, 1) @ d
    return d - q @ ((c + c.transpose(0, 1)) * 0.5)


def retract(q: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if q.shape[1] == 0:
        return q, False
    result = q
    eye = torch.eye(q.shape[1], device=q.device, dtype=q.dtype)
    for _ in range(2):
        result = result @ (1.5 * eye - 0.5 * (result.transpose(0, 1) @ result))
    error = (result.transpose(0, 1) @ result - eye).abs().max()
    repaired = bool((not torch.isfinite(error)) or error > 5e-5)
    if repaired:
        result = torch.linalg.qr(q.float(), mode="reduced").Q.to(q.dtype)
    return result, repaired


class RankOneLinear(nn.Module):
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None,
                 expert_scale_mode: str = "fixed_tau"):
        super().__init__()
        if expert_scale_mode not in {"fixed_tau", "fixed_at_extraction", "learnable"}:
            raise ValueError(f"unknown expert scale mode: {expert_scale_mode}")
        out_features, in_features = weight.shape
        self.in_features = in_features
        self.out_features = out_features
        self.residual = nn.Parameter(weight.detach().float().clone())
        self.u = nn.Parameter(torch.empty(out_features, 0, device=weight.device, dtype=torch.float32))
        self.v = nn.Parameter(torch.empty(in_features, 0, device=weight.device, dtype=torch.float32))
        self.register_buffer("tau", torch.tensor(float("nan"), device=weight.device, dtype=torch.float32))
        if expert_scale_mode == "learnable":
            self.expert_scales = nn.Parameter(torch.empty(0, device=weight.device, dtype=torch.float32))
        elif expert_scale_mode == "fixed_at_extraction":
            self.register_buffer("expert_scales", torch.empty(0, device=weight.device, dtype=torch.float32))
        else:
            self.register_buffer("expert_scales", torch.empty(0, device=weight.device, dtype=torch.float32),
                                 persistent=False)
        self.expert_scale_mode = expert_scale_mode
        self.bias = None if bias is None else nn.Parameter(bias.detach().float().clone())
        self.qr_repairs = 0
        self.forward_mode = "factorized"
        self.expert_mutual_orthogonality = True

    @property
    def rank(self) -> int:
        return self.u.shape[1]

    @property
    def max_rank(self) -> int:
        return min(self.in_features, self.out_features)

    def projected_residual(self) -> torch.Tensor:
        if self.expert_mutual_orthogonality:
            return complement(self.residual, self.u, self.v)
        # GeometryAdamW stores the residual already projected against span(U/V).
        # Returning it directly avoids a QR decomposition in every forward pass.
        return self.residual

    def scales(self) -> torch.Tensor:
        if self.expert_scale_mode == "fixed_tau":
            return self.tau.expand(self.rank)
        return self.expert_scales

    def effective_weight(self) -> torch.Tensor:
        r = self.projected_residual()
        if self.rank == 0:
            return r
        return (self.u * self.scales()[None, :]) @ self.v.transpose(0, 1) + r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.rank == 0:
            return F.linear(x, self.residual, self.bias)
        if not self.expert_mutual_orthogonality:
            y = F.linear(x, self.residual)
            y = y + ((x @ self.v) * self.scales()) @ self.u.transpose(0, 1)
            return y if self.bias is None else y + self.bias
        if self.forward_mode == "materialized":
            return F.linear(x, self.effective_weight(), self.bias)
        # Algebraically identical to F.linear(x, effective_weight()). Keeping every
        # U/V/R dependency in the graph avoids materializing a projected full matrix.
        xv = x @ self.v
        rt_u = self.residual.transpose(0, 1) @ self.u
        rv = self.residual @ self.v
        core = self.u.transpose(0, 1) @ rv
        y = F.linear(x, self.residual)
        if self.forward_mode == "combined_factorized":
            u_coefficients = -(x @ rt_u) + xv @ core.transpose(0, 1) + xv * self.scales()
            y = y - xv @ rv.transpose(0, 1) + u_coefficients @ self.u.transpose(0, 1)
            return y if self.bias is None else y + self.bias
        if self.forward_mode != "factorized":
            raise ValueError(f"unknown rank-one forward mode: {self.forward_mode}")
        y = y - (x @ rt_u) @ self.u.transpose(0, 1)
        y = y - xv @ rv.transpose(0, 1)
        y = y + (xv @ core.transpose(0, 1)) @ self.u.transpose(0, 1)
        y = y + (xv * self.scales()) @ self.u.transpose(0, 1)
        return y if self.bias is None else y + self.bias

    def forward_split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return common and residual activations. Only the residual owns the bias."""
        if self.rank == 0:
            residual = F.linear(x, self.residual, self.bias)
            return residual * 0.0, residual  # zero gradient even for a common-only probe
        xv = x @ self.v
        common = (xv * self.scales()) @ self.u.T
        if not self.expert_mutual_orthogonality:
            # GeometryAdamW already maintains R outside the two column spans.
            residual = F.linear(x, self.residual)
        else:
            if self.forward_mode not in {"materialized", "factorized", "combined_factorized"}:
                raise ValueError(f"unknown rank-one forward mode: {self.forward_mode}")
            # x (I - VV') R' (I - UU'), without building either projector or
            # a dense effective weight. Distribute products as in forward().
            rt_u = self.residual.T @ self.u
            rv = self.residual @ self.v
            core = self.u.T @ rv
            residual = F.linear(x, self.residual) - (x @ rt_u) @ self.u.T
            residual = residual - xv @ rv.T + (xv @ core.T) @ self.u.T
        if self.bias is not None:
            residual = residual + self.bias
        return common, residual

    @torch.no_grad()
    def append(self, left: torch.Tensor, right: torch.Tensor,
               scale: float | torch.Tensor | None = None) -> tuple[nn.Parameter, nn.Parameter]:
        old_u, old_v = self.u, self.v
        if self.expert_mutual_orthogonality:
            left = left.float() - self.u @ (self.u.transpose(0, 1) @ left.float())
            left = left - self.u @ (self.u.transpose(0, 1) @ left)
            right = right.float() - self.v @ (self.v.transpose(0, 1) @ right.float())
            right = right - self.v @ (self.v.transpose(0, 1) @ right)
        else:
            left = left.float()
            right = right.float()
            if self.rank:
                qu, qv = span_basis(self.u), span_basis(self.v)
                left = left - qu @ (qu.transpose(0, 1) @ left)
                right = right - qv @ (qv.transpose(0, 1) @ right)
        left = left / left.norm().clamp_min(1e-12)
        right = right / right.norm().clamp_min(1e-12)
        dynamic_scale = None
        if self.expert_scale_mode != "fixed_tau":
            # Remove and add back the exact same rank-one term.  This makes the
            # parameterization change algebraically continuous instead of relying
            # on a second numerically lossy two-sided projection of a large matrix.
            dynamic_scale = torch.dot(left, self.residual.float() @ right)
            if not torch.isfinite(dynamic_scale) or bool(dynamic_scale <= 0):
                raise ValueError(f"invalid extracted expert scale: {dynamic_scale}")
        self.u = nn.Parameter(torch.cat((self.u, left[:, None]), dim=1))
        self.v = nn.Parameter(torch.cat((self.v, right[:, None]), dim=1))
        if self.expert_scale_mode != "fixed_tau":
            if scale is None:
                raise ValueError(f"{self.expert_scale_mode} requires the extracted singular value")
            value = dynamic_scale.reshape(1)
            if not torch.isfinite(value).all() or bool((value <= 0).any()):
                raise ValueError(f"invalid extracted expert scale: {value}")
            combined = torch.cat((self.expert_scales.detach(), value))
            if self.expert_scale_mode == "learnable":
                self.expert_scales = nn.Parameter(combined)
            else:
                self.expert_scales = combined
        if dynamic_scale is not None:
            self.residual.sub_(dynamic_scale * left[:, None] @ right[None, :])
        else:
            projector = complement if self.expert_mutual_orthogonality else span_complement
            self.residual.copy_(projector(self.residual, self.u, self.v))
        if self.rank == self.max_rank:
            self.residual.zero_()
        return old_u, old_v

    @torch.no_grad()
    def diagnostics(self) -> dict[str, float | int]:
        r = self.projected_residual()
        if self.rank:
            gu, gv = self.u.T @ self.u, self.v.T @ self.v
            iu = torch.eye(self.rank, device=r.device)
            u_error = float((gu - iu).abs().max())
            v_error = float((gv - iu).abs().max())
            denom = float(r.square().sum())
            leak_num = float((self.u.T @ r).square().sum() + (r @ self.v).square().sum())
            leakage = 0.0 if denom == 0.0 else leak_num / denom
            u_coherence = float((gu - torch.diag_embed(gu.diagonal())).abs().max())
            v_coherence = float((gv - torch.diag_embed(gv.diagonal())).abs().max())
        else:
            u_error = v_error = leakage = u_coherence = v_coherence = 0.0
        scales = self.scales()
        return {"q": self.rank, "max_rank": self.max_rank, "tau": float(self.tau),
                "expert_scale_mode": self.expert_scale_mode,
                "expert_scale_min": float(scales.min()) if scales.numel() else None,
                "expert_scale_max": float(scales.max()) if scales.numel() else None,
                "u_orthogonality_max": u_error, "v_orthogonality_max": v_error,
                "u_max_abs_cosine": u_coherence, "v_max_abs_cosine": v_coherence,
                "residual_leakage_ratio": leakage, "qr_repairs": self.qr_repairs,
                "expert_mutual_orthogonality": self.expert_mutual_orthogonality}


def rankone_modules(model: nn.Module) -> Iterator[tuple[str, RankOneLinear]]:
    for name, module in model.named_modules():
        if isinstance(module, RankOneLinear):
            yield name, module


def convert_rankone(model: nn.Module, target_suffixes: tuple[str, ...] = TARGET_SUFFIXES,
                    expert_scale_mode: str = "fixed_tau",
                    target_layers: list[int] | None = None,
                    extra_names: tuple[str, ...] = ()) -> list[str]:
    layers = set(range(len(model.layers))) if target_layers is None else set(target_layers)
    a0_moe = (getattr(getattr(model, "cfg", None), "a0_moe", {}) or {}).get("enabled", False)
    if any(type(i) is not int or not 0 <= i < len(model.layers) for i in layers):
        raise ValueError(f"rankone.target_layers out of range: {layers}")
    def in_scope(name):
        parts = name.split(".", 2)
        return (len(parts) == 3 and parts[0] == "layers" and parts[1].isdigit()
                and int(parts[1]) in layers and not (a0_moe and parts[2].startswith("mlp."))
                and name.endswith(target_suffixes))

    extras = {name for name in extra_names if not in_scope(name)}
    selected = []
    frozen = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear) or not (in_scope(name) or name in extras):
            continue
        if not module.weight.requires_grad:
            frozen += 1
            continue
        selected.append((name, module))
    expected = _expected_projection_count(model, target_suffixes, layers) + len(extras) - frozen
    if len(selected) != expected:
        raise RuntimeError(f"selected {len(selected)} rank-one modules, expected {expected}")
    for name, module in selected:
        parent_name, leaf = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        setattr(parent, leaf, RankOneLinear(module.weight, module.bias, expert_scale_mode))
    return [name for name, _ in selected]


@dataclasses.dataclass
class ExtractionResult:
    changed: bool
    events: list[dict[str, Any]]
    replacements: dict[str, tuple[nn.Parameter, nn.Parameter]]
    checks: list[dict[str, Any]] = dataclasses.field(default_factory=list)


@torch.no_grad()
def spectral_check(model: nn.Module, step: int, tolerance: float = 1e-6,
                   module_names: set[str] | None = None,
                   reason: str = "scheduled_exact",
                   extraction_mode: str = "sequential",
                   threshold_multiplier: float = 1.0) -> ExtractionResult:
    """Rank 0 computes exact FP32 SVD; every worker appends broadcast-identical columns."""
    distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    events: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    replacements: dict[str, tuple[nn.Parameter, nn.Parameter]] = {}
    if not math.isfinite(threshold_multiplier) or threshold_multiplier <= 0:
        raise ValueError("extraction threshold multiplier must be positive and finite")
    if extraction_mode not in {"sequential", "batch"}:
        raise ValueError(f"unknown exact extraction mode: {extraction_mode}")
    for name, module in rankone_modules(model):
        if module_names is not None and name not in module_names:
            continue
        check_start = time.perf_counter()
        directions_before = module.rank
        final_sigma = float("nan")
        exact_svd_calls = 0
        if extraction_mode == "batch" and module.rank < module.max_rank:
            start = time.perf_counter()
            if rank == 0:
                r = module.projected_residual().float()
                left_all, values, vh_all = torch.linalg.svd(r, full_matrices=False)
                exact_svd_calls = 1
                if not torch.isfinite(module.tau):
                    module.tau.copy_(values[0])
                threshold = module.tau * threshold_multiplier
                eligible = (values >= threshold * (1.0 - tolerance)) & (values > 0)
                take_count = int(eligible.sum())
                take_count = min(take_count, module.max_rank - module.rank)
                final_sigma = float(values[take_count]) if take_count < values.numel() else 0.0
                header = torch.tensor([take_count, float(module.tau), final_sigma], device=r.device)
            else:
                header = torch.empty(3, device=module.residual.device, dtype=torch.float32)
            if distributed:
                dist.broadcast(header, 0)
                dist.broadcast(module.tau, 0)
            take_count = int(header[0].item())
            # Scheduling decisions use this value on every rank, not just rank zero.
            final_sigma = float(header[2].item())
            if rank != 0:
                left_all = torch.empty(module.out_features, take_count,
                                       device=module.residual.device, dtype=torch.float32)
                vh_all = torch.empty(take_count, module.in_features,
                                     device=module.residual.device, dtype=torch.float32)
                values = torch.empty(take_count, device=module.residual.device, dtype=torch.float32)
            else:
                left_all = left_all[:, :take_count].contiguous()
                vh_all = vh_all[:take_count, :].contiguous()
                values = values[:take_count].contiguous()
            if distributed and take_count:
                dist.broadcast(left_all, 0)
                dist.broadcast(vh_all, 0)
                dist.broadcast(values, 0)
            svd_seconds = time.perf_counter() - start
            for column in range(take_count):
                before = module.effective_weight().clone() if rank == 0 else None
                old_scales = module.expert_scales if module.expert_scale_mode == "learnable" else None
                old_u, old_v = module.append(
                    left_all[:, column], vh_all[column, :], values[column]
                )
                for suffix, old, new in (("u", old_u, module.u), ("v", old_v, module.v)):
                    key = f"{name}.{suffix}"
                    first_old = replacements[key][0] if key in replacements else old
                    replacements[key] = (first_old, new)
                if old_scales is not None:
                    key = f"{name}.expert_scales"
                    first_old = replacements[key][0] if key in replacements else old_scales
                    replacements[key] = (first_old, module.expert_scales)
                after = module.effective_weight() if rank == 0 else None
                relative_change = 0.0 if rank != 0 else float(
                    (after - before).norm() / before.norm().clamp_min(1e-30)
                )
                events.append({"event": "rankone_extraction", "step": step, "module": name,
                               "expert_index": module.rank - 1,
                               "sigma_before": float(values[column]), "tau": float(module.tau),
                               "sigma_over_tau": float(values[column] / module.tau),
                               "extraction_threshold_multiplier": threshold_multiplier,
                               "sigma_over_extraction_threshold": float(
                                   values[column] / (module.tau * threshold_multiplier)),
                               "reason": "threshold", "svd_seconds": svd_seconds if column == 0 else 0.0,
                               "effective_weight_relative_fro_change": relative_change,
                               "exact_extraction_mode": "batch", **module.diagnostics()})
            checks.append({"event": "rankone_check", "step": step, "module": name,
                           "family": module_family(name), "reason": reason,
                           "directions_extracted": module.rank - directions_before,
                           "exact_svd_calls": exact_svd_calls, "final_sigma": final_sigma,
                           "tau": float(module.tau),
                           "final_sigma_over_tau": final_sigma / float(module.tau),
                           "extraction_threshold_multiplier": threshold_multiplier,
                           "final_sigma_over_extraction_threshold": final_sigma / float(
                               module.tau * threshold_multiplier),
                           "exact_extraction_mode": "batch",
                           "check_seconds": time.perf_counter() - check_start})
            continue
        while module.rank < module.max_rank:
            start = time.perf_counter()
            before = module.effective_weight().clone() if rank == 0 else None
            if rank == 0:
                r = module.projected_residual().float()
                left, values, vh = torch.linalg.svd(r, full_matrices=False)
                exact_svd_calls += 1
                sigma = values[0]
                final_sigma = float(sigma)
                a, b = left[:, 0], vh[0, :]
                if not torch.isfinite(module.tau):
                    module.tau.copy_(sigma)
                threshold = module.tau * threshold_multiplier
                take = bool(sigma >= threshold * (1.0 - tolerance) and sigma > 0)
                header = torch.tensor([float(take), float(sigma), float(module.tau)], device=r.device)
            else:
                header = torch.empty(3, device=module.residual.device, dtype=torch.float32)
                a = torch.empty(module.out_features, device=module.residual.device)
                b = torch.empty(module.in_features, device=module.residual.device)
            if distributed:
                dist.broadcast(header, 0)
                dist.broadcast(module.tau, 0)
            take = bool(header[0].item())
            if not take:
                break
            if rank == 0 and torch.dot(a, module.projected_residual() @ b) < 0:
                b.neg_()
            if distributed:
                dist.broadcast(a, 0)
                dist.broadcast(b, 0)
            old_scales = module.expert_scales if module.expert_scale_mode == "learnable" else None
            old_u, old_v = module.append(a, b, header[1])
            for suffix, old, new in (("u", old_u, module.u), ("v", old_v, module.v)):
                key = f"{name}.{suffix}"
                first_old = replacements[key][0] if key in replacements else old
                replacements[key] = (first_old, new)
            if old_scales is not None:
                key = f"{name}.expert_scales"
                first_old = replacements[key][0] if key in replacements else old_scales
                replacements[key] = (first_old, module.expert_scales)
            after = module.effective_weight() if rank == 0 else None
            relative_change = 0.0 if rank != 0 else float(
                (after - before).norm() / before.norm().clamp_min(1e-30)
            )
            event = {"event": "rankone_extraction", "step": step, "module": name,
                     "expert_index": module.rank - 1, "sigma_before": float(header[1]),
                     "tau": float(module.tau), "sigma_over_tau": float(header[1] / header[2]),
                     "extraction_threshold_multiplier": threshold_multiplier,
                     "sigma_over_extraction_threshold": float(
                         header[1] / (header[2] * threshold_multiplier)),
                     "reason": "threshold", "svd_seconds": time.perf_counter() - start,
                     "effective_weight_relative_fro_change": relative_change,
                     **module.diagnostics()}
            events.append(event)
        checks.append({"event": "rankone_check", "step": step, "module": name,
                       "family": module_family(name), "reason": reason,
                       "directions_extracted": module.rank - directions_before,
                       "exact_svd_calls": exact_svd_calls, "final_sigma": final_sigma,
                       "tau": float(module.tau),
                       "final_sigma_over_tau": final_sigma / float(module.tau),
                       "extraction_threshold_multiplier": threshold_multiplier,
                       "final_sigma_over_extraction_threshold": final_sigma / float(
                           module.tau * threshold_multiplier),
                       "check_seconds": time.perf_counter() - check_start})
    return ExtractionResult(bool(events), events, replacements, checks)


def _interval_for(name: str, step: int, schedule: dict[str, Any], default: int) -> int:
    entries = schedule.get(module_family(name), [])
    for entry in entries:
        until = entry.get("until_step")
        if until is None or step <= int(until):
            return int(entry["interval"])
    return int(default)


class ExtractionScheduler:
    """Select exact checks directly or gate them with deterministic low-rank probes."""

    def __init__(self, cfg: dict[str, Any], model: nn.Module):
        self.cfg = cfg
        self.strategy = str(cfg.get("strategy", "fixed_exact"))
        self.default_interval = int(cfg.get("extraction_interval_optimizer_steps", 25))
        self.schedule = dict(cfg.get("family_stage_intervals", {}))
        self.probe_q = int(cfg.get("probe_q", 4))
        self.probe_niter = int(cfg.get("probe_niter", 2))
        self.trigger_ratio = float(cfg.get("probe_trigger_ratio", 0.9))
        self.family_trigger_ratios = {
            str(name): float(value)
            for name, value in cfg.get("family_probe_trigger_ratios", {}).items()
        }
        self.prediction_safety = float(cfg.get("prediction_safety", 0.5))
        self.audit_interval = int(cfg.get("audit_interval", 100))
        self.extraction_mode = str(cfg.get("exact_extraction_mode", "sequential"))
        self.threshold_multiplier = float(cfg.get("extraction_threshold_multiplier", 1.0))
        if not math.isfinite(self.threshold_multiplier) or self.threshold_multiplier <= 0:
            raise ValueError("extraction_threshold_multiplier must be positive and finite")
        stability = dict(cfg.get("direction_stability", {}))
        self.stability_interval = int(stability.get("interval_steps", 500))
        self.stability_phase_offset = int(stability.get("phase_offset_steps", 0))
        self.stability_score_threshold = float(stability.get("score_threshold", 0.995))
        self.stability_required_windows = int(stability.get("required_consecutive_windows", 3))
        self.stability_min_gap_ratio = float(stability.get("min_spectral_gap_ratio", 1.02))
        self.stability_previous: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.stability_streak = {name: 0 for name, _ in rankone_modules(model)}
        self.exact_prediction_enabled = bool(cfg.get("exact_prediction_enabled", False))
        self.exact_prediction_safety = float(cfg.get("exact_prediction_safety", 0.5))
        self.exact_prediction_min_interval = int(cfg.get("exact_prediction_min_interval", 5))
        self.exact_near_ratio = float(cfg.get("exact_near_ratio", 0.995))
        self.exact_near_max_interval = int(cfg.get("exact_near_max_interval", 15))
        self.exact_very_near_ratio = float(cfg.get("exact_very_near_ratio", 0.999))
        self.exact_very_near_max_interval = int(cfg.get("exact_very_near_max_interval", 5))
        self.next_probe = {name: self.default_interval for name, _ in rankone_modules(model)}
        self.samples: dict[str, list[tuple[int, float]]] = defaultdict(list)
        self.exact_samples: dict[str, list[tuple[int, float]]] = defaultdict(list)
        self.exact_deadline: dict[str, int | None] = {
            name: None for name, _ in rankone_modules(model)
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "next_probe": self.next_probe,
            "samples": dict(self.samples),
            "exact_samples": dict(self.exact_samples),
            "exact_deadline": self.exact_deadline,
            "stability_previous": self.stability_previous,
            "stability_streak": self.stability_streak,
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        if set(payload["next_probe"]) != set(self.next_probe):
            raise ValueError("scheduler module set does not match checkpoint")
        self.next_probe = {str(name): int(step) for name, step in payload["next_probe"].items()}
        self.samples = defaultdict(list, {
            str(name): [(int(step), float(value)) for step, value in values]
            for name, values in payload.get("samples", {}).items()
        })
        self.exact_samples = defaultdict(list, {
            str(name): [(int(step), float(value)) for step, value in values]
            for name, values in payload.get("exact_samples", {}).items()
        })
        self.exact_deadline = {
            str(name): None if value is None else int(value)
            for name, value in payload.get("exact_deadline", {}).items()
        }
        for name in self.next_probe:
            self.exact_deadline.setdefault(name, None)
        self.stability_previous = {
            str(name): (value[0].cpu(), value[1].cpu())
            for name, value in payload.get("stability_previous", {}).items()
        }
        self.stability_streak = {
            name: int(payload.get("stability_streak", {}).get(name, 0))
            for name in self.next_probe
        }

    def _max_interval(self, name: str, step: int) -> int:
        return _interval_for(name, step, self.schedule, self.default_interval)

    def due_exact_modules(self, model: nn.Module, step: int) -> set[str]:
        due = set()
        for name, _ in rankone_modules(model):
            interval = (self.default_interval if self.strategy == "fixed_exact"
                        else self._max_interval(name, step))
            if step % interval == 0:
                due.add(name)
        return due

    @torch.no_grad()
    def _lowrank_sigma(self, matrix: torch.Tensor, seed: int) -> float:
        q = min(self.probe_q, matrix.shape[0], matrix.shape[1])
        devices = [matrix.device.index or 0] if matrix.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            if matrix.is_cuda:
                torch.cuda.manual_seed(seed)
            _, values, _ = torch.svd_lowrank(matrix.float(), q=q, niter=self.probe_niter)
        return float(values.max())

    def _trigger_ratio(self, name: str) -> float:
        return self.family_trigger_ratios.get(module_family(name), self.trigger_ratio)

    def _next_delay(self, name: str, step: int, ratio: float) -> int:
        minimum = min(25, self._max_interval(name, step))
        maximum = self._max_interval(name, step)
        history = self.samples[name]
        trigger_ratio = self._trigger_ratio(name)
        if ratio >= trigger_ratio:
            return minimum
        if len(history) >= 2:
            previous_step, previous_ratio = history[-2]
            slope = (ratio - previous_ratio) / max(1, step - previous_step)
            if slope > 0:
                predicted = (trigger_ratio - ratio) / slope
                return max(minimum, min(maximum, int(math.ceil(self.prediction_safety * predicted))))
        return maximum

    def _refine_after_exact(self, step: int, checks: list[dict[str, Any]]) -> None:
        if not self.exact_prediction_enabled:
            return
        for check in checks:
            name = str(check["module"])
            ratio = float(check.get(
                "final_sigma_over_extraction_threshold", check["final_sigma_over_tau"]
            ))
            if int(check["directions_extracted"]) > 0:
                self.exact_samples[name] = [(step, ratio)]
                self.exact_deadline[name] = None
                check["exact_predicted_crossing_steps"] = None
                check["next_probe_step"] = self.next_probe[name]
                continue
            history = self.exact_samples[name]
            history.append((step, ratio))
            if len(history) > 2:
                del history[:-2]
            predicted = None
            delay = None
            if len(history) == 2 and math.isfinite(ratio) and ratio < 1.0:
                previous_step, previous_ratio = history[0]
                slope = (ratio - previous_ratio) / max(1, step - previous_step)
                if slope > 0:
                    predicted = (1.0 - ratio) / slope
                    delay = int(math.ceil(self.exact_prediction_safety * predicted))
                    delay = max(self.exact_prediction_min_interval,
                                min(self._max_interval(name, step), delay))
            if math.isfinite(ratio) and ratio >= self.exact_very_near_ratio:
                delay = min(delay if delay is not None else self._max_interval(name, step),
                            self.exact_very_near_max_interval)
            elif math.isfinite(ratio) and ratio >= self.exact_near_ratio:
                delay = min(delay if delay is not None else self._max_interval(name, step),
                            self.exact_near_max_interval)
            self.exact_deadline[name] = None
            if delay is not None:
                deadline = step + max(self.exact_prediction_min_interval, delay)
                self.exact_deadline[name] = deadline
                self.next_probe[name] = min(self.next_probe[name], deadline)
            check["exact_predicted_crossing_steps"] = predicted
            check["exact_deadline_step"] = self.exact_deadline[name]
            check["next_probe_step"] = self.next_probe[name]

    def direction_probe_eligible(self, name: str) -> bool:
        return True

    @torch.no_grad()
    def _run_direction_stability(self, model: nn.Module, step: int) -> ExtractionResult:
        if (self.stability_interval <= 0 or step < self.stability_phase_offset
                or (step - self.stability_phase_offset) % self.stability_interval):
            return ExtractionResult(False, [], {}, [])
        distributed = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if distributed else 0
        events: list[dict[str, Any]] = []
        checks: list[dict[str, Any]] = []
        replacements: dict[str, tuple[nn.Parameter, nn.Parameter]] = {}
        for name, module in rankone_modules(model):
            if not self.direction_probe_eligible(name):
                self.stability_previous.pop(name, None)
                self.stability_streak[name] = 0
                continue
            if module.rank >= module.max_rank:
                continue
            if module.expert_scale_mode != "fixed_at_extraction":
                raise ValueError("direction_stability requires fixed_at_extraction expert scales")
            started = time.perf_counter()
            if rank == 0:
                residual = module.projected_residual().float()
                left_all, values, vh_all = torch.linalg.svd(residual, full_matrices=False)
                left, right = left_all[:, 0].contiguous(), vh_all[0, :].contiguous()
                sigma = float(values[0])
                second = float(values[1]) if values.numel() > 1 else 0.0
                if not torch.isfinite(module.tau):
                    module.tau.copy_(values[0])
                previous = self.stability_previous.get(name)
                if previous is None:
                    left_cosine = right_cosine = score = 0.0
                else:
                    left_cosine = float(torch.dot(previous[0].to(left), left).abs())
                    right_cosine = float(torch.dot(previous[1].to(right), right).abs())
                    score = left_cosine * right_cosine
                gap_ratio = sigma / max(second, 1e-30)
                stable = previous is not None and score >= self.stability_score_threshold \
                    and gap_ratio >= self.stability_min_gap_ratio
                self.stability_streak[name] = self.stability_streak[name] + 1 if stable else 0
                take = self.stability_streak[name] >= self.stability_required_windows
                self.stability_previous[name] = (left.detach().cpu(), right.detach().cpu())
                header = torch.tensor(
                    [sigma, second, left_cosine, right_cosine, score, gap_ratio,
                     float(self.stability_streak[name]), float(take)],
                    device=residual.device, dtype=torch.float32,
                )
            else:
                header = torch.empty(8, device=module.residual.device, dtype=torch.float32)
                left = torch.empty(module.out_features, device=module.residual.device)
                right = torch.empty(module.in_features, device=module.residual.device)
            if distributed:
                dist.broadcast(header, 0)
                dist.broadcast(module.tau, 0)
            take = bool(header[7].item())
            relative_change = None
            if take:
                if distributed:
                    dist.broadcast(left, 0)
                    dist.broadcast(right, 0)
                before = module.effective_weight().clone() if rank == 0 else None
                old_u, old_v = module.append(left, right, header[0])
                replacements[f"{name}.u"] = (old_u, module.u)
                replacements[f"{name}.v"] = (old_v, module.v)
                after = module.effective_weight() if rank == 0 else None
                relative_change = 0.0 if rank != 0 else float(
                    (after - before).norm() / before.norm().clamp_min(1e-30)
                )
                self.stability_previous.pop(name, None)
                self.stability_streak[name] = 0
                events.append({
                    "event": "rankone_extraction", "step": step, "module": name,
                    "expert_index": module.rank - 1, "sigma_before": float(header[0]),
                    "tau": float(module.tau), "sigma_over_tau": float(header[0] / module.tau),
                    "reason": "direction_stability", "direction_stability_score": float(header[4]),
                    "direction_stability_windows": self.stability_required_windows,
                    "spectral_gap_ratio": float(header[5]),
                    "effective_weight_relative_fro_change": relative_change,
                    **module.diagnostics(),
                })
            checks.append({
                "event": "direction_stability_check", "step": step, "module": name,
                "family": module_family(name), "sigma": float(header[0]),
                "second_sigma": float(header[1]), "left_cosine": float(header[2]),
                "right_cosine": float(header[3]), "stability_score": float(header[4]),
                "spectral_gap_ratio": float(header[5]), "stable_streak": int(header[6]),
                "required_consecutive_windows": self.stability_required_windows,
                "score_threshold": self.stability_score_threshold,
                "min_spectral_gap_ratio": self.stability_min_gap_ratio,
                "extracted": take, "check_seconds": time.perf_counter() - started,
            })
        return ExtractionResult(bool(events), events, replacements, checks)

    @torch.no_grad()
    def run(self, model: nn.Module, step: int, tolerance: float) -> ExtractionResult:
        if self.strategy == "direction_stability":
            return self._run_direction_stability(model, step)
        if self.strategy in {"fixed_exact", "staged_exact"}:
            due = self.due_exact_modules(model, step)
            if not due:
                return ExtractionResult(False, [], {}, [])
            return spectral_check(model, step, tolerance, due, self.strategy, self.extraction_mode,
                                  self.threshold_multiplier)
        if self.strategy != "adaptive_lowrank":
            raise ValueError(f"unknown extraction strategy: {self.strategy}")
        distributed = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if distributed else 0
        probes: list[dict[str, Any]] = []
        exact_names: set[str] = set()
        for index, (name, module) in enumerate(rankone_modules(model)):
            if step < self.next_probe[name] or module.rank >= module.max_rank:
                continue
            started = time.perf_counter()
            if rank == 0:
                sigma_tensor = torch.tensor(
                    self._lowrank_sigma(module.projected_residual(), seed=step * 1009 + index),
                    device=module.residual.device, dtype=torch.float32,
                )
            else:
                sigma_tensor = torch.empty((), device=module.residual.device, dtype=torch.float32)
            if distributed:
                dist.broadcast(sigma_tensor, 0)
            sigma = float(sigma_tensor)
            ratio = sigma / float(module.tau * self.threshold_multiplier)
            self.samples[name].append((step, ratio))
            delay = self._next_delay(name, step, ratio)
            self.next_probe[name] = step + delay
            if self.exact_deadline[name] is not None:
                self.next_probe[name] = min(self.next_probe[name],
                                            int(self.exact_deadline[name]))
            trigger_ratio = self._trigger_ratio(name)
            forced_by_deadline = (self.exact_deadline[name] is not None
                                  and step >= int(self.exact_deadline[name]))
            trigger = ratio >= trigger_ratio or forced_by_deadline
            if trigger:
                exact_names.add(name)
            probes.append({"event": "rankone_probe", "step": step, "module": name,
                           "family": module_family(name), "estimated_sigma": sigma,
                           "estimated_sigma_over_extraction_threshold": ratio,
                           "extraction_threshold_multiplier": self.threshold_multiplier,
                           "trigger_exact": trigger,
                           "probe_trigger_ratio": trigger_ratio,
                           "forced_by_exact_deadline": forced_by_deadline,
                           "next_probe_step": self.next_probe[name], "probe_q": self.probe_q,
                           "probe_niter": self.probe_niter,
                           "probe_seconds": time.perf_counter() - started})
        result = (spectral_check(model, step, tolerance, exact_names, "adaptive_trigger",
                                 self.extraction_mode, self.threshold_multiplier)
                  if exact_names else ExtractionResult(False, [], {}, []))
        self._refine_after_exact(step, result.checks)
        checks = probes + result.checks
        if self.audit_interval > 0 and step % self.audit_interval == 0:
            for name, module in rankone_modules(model):
                started = time.perf_counter()
                if rank == 0:
                    sigma_tensor = torch.linalg.svdvals(module.projected_residual().float())[0]
                else:
                    sigma_tensor = torch.empty((), device=module.residual.device, dtype=torch.float32)
                if distributed:
                    dist.broadcast(sigma_tensor, 0)
                sigma = float(sigma_tensor)
                checks.append({"event": "rankone_audit", "step": step, "module": name,
                               "family": module_family(name), "exact_sigma": sigma,
                               "exact_sigma_over_tau": sigma / float(module.tau),
                               "exact_sigma_over_extraction_threshold": sigma / float(
                                   module.tau * self.threshold_multiplier),
                               "extraction_threshold_multiplier": self.threshold_multiplier,
                               "threshold_violated": sigma >= float(
                                   module.tau * self.threshold_multiplier) * (1.0 - tolerance),
                               "audit_seconds": time.perf_counter() - started})
        return ExtractionResult(result.changed, result.events, result.replacements, checks)


class GeometryAdamW:
    """AdamW whose preconditioned directions are projected for U, V and residual."""

    def __init__(self, model: nn.Module, lr: float, betas=(0.9, 0.95), eps=1e-8,
                 weight_decay=0.1, step_mode: str = "interleaved"):
        if step_mode not in {"interleaved", "grouped"}:
            raise ValueError(f"unknown GeometryAdamW step mode: {step_mode}")
        self.model = model
        self.step_mode = step_mode
        self.defaults = {"lr": float(lr), "betas": tuple(betas), "eps": float(eps),
                         "weight_decay": float(weight_decay)}
        self.param_groups = [self.defaults]
        self.state: dict[str, dict[str, Any]] = {}

    def zero_grad(self, set_to_none: bool = True) -> None:
        for parameter in self.model.parameters():
            if parameter.grad is not None:
                if set_to_none:
                    parameter.grad = None
                else:
                    parameter.grad.zero_()

    def _kind(self, name: str) -> str:
        if name.endswith(".u"): return "u"
        if name.endswith(".v"): return "v"
        if name.endswith(".expert_scales"): return "scale"
        if name.endswith(".residual"): return "residual"
        return "ordinary"

    def _module(self, name: str) -> RankOneLinear | None:
        if "." not in name:
            return None
        owner = name.rsplit(".", 1)[0]
        module = self.model.get_submodule(owner)
        return module if isinstance(module, RankOneLinear) else None

    def _new_state(self, name, parameter):
        return {"exp_avg": torch.zeros_like(parameter, dtype=torch.float32),
                "exp_avg_sq": torch.zeros_like(parameter, dtype=torch.float32),
                "age": torch.zeros(parameter.shape[1], device=parameter.device, dtype=torch.int64)
                if self._kind(name) in {"u", "v"} else
                torch.zeros_like(parameter, dtype=torch.int64) if self._kind(name) == "scale" else
                torch.zeros((), device=parameter.device, dtype=torch.int64)}

    def residual_lr_scale(self, module: RankOneLinear) -> float:
        base = float(self.defaults.get("residual_lr_multiplier", 1.0))
        if module.rank:
            return base * float(self.defaults.get("post_extraction_residual_lr_multiplier", 1.0))
        return base

    def _decay(self, name, parameter):
        return self.defaults["weight_decay"] if parameter.ndim >= 2 and name != "log_alpha" else 0.0

    @torch.no_grad()
    def step(self) -> None:
        if self.step_mode == "grouped":
            self._step_grouped()
            return
        beta1, beta2 = self.defaults["betas"]
        lr, eps, wd = self.defaults["lr"], self.defaults["eps"], self.defaults["weight_decay"]
        proposals: dict[str, torch.Tensor] = {}
        for name, parameter in self.model.named_parameters():
            if parameter.grad is None:
                continue
            grad = parameter.grad.float()
            if name not in self.state:
                self.state[name] = self._new_state(name, parameter)
            state = self.state[name]
            state["exp_avg"].mul_(beta1).add_(grad, alpha=1 - beta1)
            state["exp_avg_sq"].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
            state["age"].add_(1)
            if self._kind(name) in {"u", "v"}:
                age = state["age"].float()[None, :]
            else:
                age = state["age"].float()
            m = state["exp_avg"] / (1.0 - beta1 ** age)
            v = state["exp_avg_sq"] / (1.0 - beta2 ** age)
            direction = m / (v.sqrt() + eps)
            kind = self._kind(name)
            module = self._module(name)
            if kind in {"u", "v"}:
                project = tangent if module.expert_mutual_orthogonality else column_tangent
                direction = project(parameter.float(), direction)
                proposals[name] = parameter.float() - lr * float(
                    self.defaults.get("direction_lr_multiplier", 1.0)) * direction
            elif kind == "scale":
                proposals[name] = parameter.float() - lr * direction
            elif kind == "residual":
                if module.expert_mutual_orthogonality:
                    direction = complement(direction, module.u, module.v)
                proposals[name] = parameter.float() * (1.0 - lr * wd) - lr * self.residual_lr_scale(module) * direction
            else:
                decay = self._decay(name, parameter)
                proposals[name] = parameter.float() * (1.0 - lr * decay) - lr * direction
        named = dict(self.model.named_parameters())
        for name, proposal in proposals.items():
            if self._kind(name) not in {"u", "v", "residual"}:
                named[name].copy_(proposal)
        for module_name, module in rankone_modules(self.model):
            if float(self.defaults.get("direction_lr_multiplier", 1.0)) == 0.0:
                u, v, repaired_u, repaired_v = module.u.float(), module.v.float(), False, False
            elif not module.expert_mutual_orthogonality:
                u = normalize_columns(proposals.get(f"{module_name}.u", module.u.float()))
                v = normalize_columns(proposals.get(f"{module_name}.v", module.v.float()))
                repaired_u = repaired_v = False
            else:
                u, repaired_u = retract(proposals.get(f"{module_name}.u", module.u.float()))
                v, repaired_v = retract(proposals.get(f"{module_name}.v", module.v.float()))
            module.u.copy_(u)
            module.v.copy_(v)
            residual = proposals.get(f"{module_name}.residual", module.residual.float())
            projector = complement if module.expert_mutual_orthogonality else span_complement
            module.residual.copy_(projector(residual, module.u, module.v))
            module.qr_repairs += int(repaired_u) + int(repaired_v)

    @torch.no_grad()
    def _step_grouped(self) -> None:
        """Apply the same update while grouping similar operations across parameters."""
        beta1, beta2 = self.defaults["betas"]
        lr, eps, wd = self.defaults["lr"], self.defaults["eps"], self.defaults["weight_decay"]
        directions: dict[str, torch.Tensor] = {}
        for name, parameter in self.model.named_parameters():
            if parameter.grad is None:
                continue
            grad = parameter.grad.float()
            if name not in self.state:
                self.state[name] = self._new_state(name, parameter)
            state = self.state[name]
            state["exp_avg"].mul_(beta1).add_(grad, alpha=1 - beta1)
            state["exp_avg_sq"].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
            state["age"].add_(1)
            age = state["age"].float()[None, :] if self._kind(name) in {"u", "v"} else state["age"].float()
            first = state["exp_avg"] / (1.0 - beta1 ** age)
            second = state["exp_avg_sq"] / (1.0 - beta2 ** age)
            directions[name] = first / (second.sqrt() + eps)

        named = dict(self.model.named_parameters())
        proposals: dict[str, torch.Tensor] = {}
        for name, direction in directions.items():
            if self._kind(name) in {"ordinary", "scale"}:
                parameter = named[name]
                decay = 0.0 if self._kind(name) == "scale" else self._decay(name, parameter)
                proposals[name] = parameter.float() * (1.0 - lr * decay) - lr * direction
        for name, direction in directions.items():
            if self._kind(name) in {"u", "v"}:
                parameter = named[name]
                module = self._module(name)
                project = tangent if module.expert_mutual_orthogonality else column_tangent
                proposals[name] = parameter.float() - lr * float(
                    self.defaults.get("direction_lr_multiplier", 1.0)) * project(parameter.float(), direction)
        for name, direction in directions.items():
            if self._kind(name) == "residual":
                parameter = named[name]
                module = self._module(name)
                if not module.expert_mutual_orthogonality:
                    proposals[name] = parameter.float() * (1.0 - lr * wd) - lr * self.residual_lr_scale(module) * direction
                    continue
                proposals[name] = parameter.float() * (1.0 - lr * wd) - lr * self.residual_lr_scale(module) * complement(
                    direction, module.u, module.v
                )

        for name, proposal in proposals.items():
            if self._kind(name) in {"ordinary", "scale"}:
                named[name].copy_(proposal)
        for module_name, module in rankone_modules(self.model):
            if float(self.defaults.get("direction_lr_multiplier", 1.0)) == 0.0:
                u, v, repaired_u, repaired_v = module.u.float(), module.v.float(), False, False
            elif not module.expert_mutual_orthogonality:
                u = normalize_columns(proposals.get(f"{module_name}.u", module.u.float()))
                v = normalize_columns(proposals.get(f"{module_name}.v", module.v.float()))
                repaired_u = repaired_v = False
            else:
                u, repaired_u = retract(proposals.get(f"{module_name}.u", module.u.float()))
                v, repaired_v = retract(proposals.get(f"{module_name}.v", module.v.float()))
            module.u.copy_(u)
            module.v.copy_(v)
            residual = proposals.get(f"{module_name}.residual", module.residual.float())
            projector = complement if module.expert_mutual_orthogonality else span_complement
            module.residual.copy_(projector(residual, module.u, module.v))
            module.qr_repairs += int(repaired_u) + int(repaired_v)

    def on_extraction(self, replacements: dict[str, tuple[nn.Parameter, nn.Parameter]]) -> None:
        for name, (old, new) in replacements.items():
            state = self.state.get(name)
            if state is None:
                continue
            extra_shape = list(new.shape)
            axis = 1 if self._kind(name) in {"u", "v"} else 0
            extra_shape[axis] -= old.shape[axis]
            zeros = torch.zeros(extra_shape, device=new.device, dtype=torch.float32)
            state["exp_avg"] = torch.cat((state["exp_avg"], zeros), dim=axis)
            state["exp_avg_sq"] = torch.cat((state["exp_avg_sq"], zeros.clone()), dim=axis)
            added = extra_shape[axis]
            state["age"] = torch.cat((state["age"], torch.zeros(
                added, device=new.device, dtype=torch.int64)))

    def state_dict(self) -> dict[str, Any]:
        return {"defaults": self.defaults, "state": self.state, "step_mode": self.step_mode}

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        self.defaults.update(payload["defaults"])
        saved_mode = payload.get("step_mode")
        if saved_mode is not None and saved_mode != self.step_mode:
            raise ValueError(f"GeometryAdamW step mode mismatch: checkpoint={saved_mode}, config={self.step_mode}")
        device = next(self.model.parameters()).device
        self.state = {name: {key: value.to(device) if torch.is_tensor(value) else value
                             for key, value in state.items()}
                      for name, state in payload["state"].items()}

