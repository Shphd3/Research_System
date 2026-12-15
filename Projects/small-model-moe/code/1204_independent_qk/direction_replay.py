"""Fine-grained singular-direction tracing for controlled checkpoint replays."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch

from rankone import rankone_modules


def _q_inner(a_u: torch.Tensor, a_v: torch.Tensor,
             b_u: torch.Tensor, b_v: torch.Tensor) -> float:
    # Direction increments are differences between nearly identical rank-one
    # matrices.  Their inner products suffer catastrophic cancellation in
    # float32, so do the four vector dot products in float64.
    au, av = a_u.double(), a_v.double()
    bu, bv = b_u.double(), b_v.double()
    left = torch.dot(au, bu) / (au.norm() * bu.norm()).clamp_min(1e-30)
    right = torch.dot(av, bv) / (av.norm() * bv.norm()).clamp_min(1e-30)
    return float((left * right).clamp(-1, 1))


def _angle_from_cosine(value: float) -> float:
    return math.acos(max(-1.0, min(1.0, value)))


def _subspace_metrics(previous: torch.Tensor, current: torch.Tensor) -> dict[str, float]:
    cross = previous.double().transpose(0, 1) @ current.double()
    singular_values = torch.linalg.svdvals(cross).clamp(0, 1)
    angles = torch.acos(singular_values)
    return {
        "max_principal_angle": float(angles.max()),
        "rms_sine": float(torch.sqrt(torch.mean(1.0 - singular_values.square()))),
    }


class DirectionReplayTracer:
    """Observe selected projected residuals without changing training state."""

    def __init__(self, cfg: dict[str, Any], model, out_dir: Path, rank: int, start_step: int):
        self.enabled = bool(cfg.get("enabled", False))
        self.rank = rank
        if not self.enabled or rank != 0:
            return
        self.module_names = tuple(str(name) for name in cfg["modules"])
        self.interval = int(cfg.get("interval_steps", 25))
        if self.interval <= 0:
            raise ValueError("direction replay interval_steps must be positive")
        self.windows = [tuple(map(int, window)) for window in cfg.get("every_step_windows", [])]
        if any(len(window) != 2 or window[1] < window[0] for window in self.windows):
            raise ValueError("each direction replay window must be [start_step, end_step]")
        available = dict(rankone_modules(model))
        missing = sorted(set(self.module_names) - set(available))
        if missing:
            raise ValueError(f"direction replay modules not found: {missing}")
        self.trace_dir = out_dir / "direction_replay_trace"
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.summary_path = out_dir / "direction_replay.jsonl"
        if self.summary_path.exists():
            self.summary_path.unlink()
        self.previous: dict[str, dict[str, Any]] = {}
        self.start_step = start_step

    def due(self, step: int) -> bool:
        if not self.enabled or self.rank != 0:
            return False
        return step == self.start_step or step % self.interval == 0 or any(
            begin <= step <= end for begin, end in self.windows
        )

    @torch.no_grad()
    def observe(self, model, step: int, phase: str, force: bool = False,
                extraction_events: list[dict[str, Any]] | None = None) -> None:
        if not self.enabled or self.rank != 0 or (not force and not self.due(step)):
            return
        modules = dict(rankone_modules(model))
        extracted = {
            str(event["module"]): event for event in (extraction_events or [])
            if event.get("event") == "rankone_extraction"
        }
        for name in self.module_names:
            started = time.perf_counter()
            module = modules[name]
            residual = module.projected_residual().detach().float()
            left_all, values, vh_all = torch.linalg.svd(residual, full_matrices=False)
            count = min(4, values.numel())
            left = left_all[:, :count].contiguous()
            right = vh_all[:count, :].transpose(0, 1).contiguous()
            current = {
                "residual": residual.clone(),
                "u": left[:, 0].clone(),
                "v": right[:, 0].clone(),
                "u4": left.clone(),
                "v4": right.clone(),
                "rank": module.rank,
                "step": step,
                "phase": phase,
            }
            previous = self.previous.get(name)
            metrics: dict[str, Any] = {}
            if previous is not None:
                q_cosine = _q_inner(current["u"], current["v"],
                                    previous["u"], previous["v"])
                delta = residual - previous["residual"]
                pu, pv = previous["u"], previous["v"]
                delta_v = delta @ pv
                delta_t_u = delta.transpose(0, 1) @ pu
                radial = torch.dot(pu, delta_v)
                left_rotation = delta_v - pu * radial
                right_rotation = delta_t_u - pv * radial
                metrics.update({
                    "previous_step": previous["step"],
                    "previous_phase": previous["phase"],
                    "rank_changed": bool(previous["rank"] != module.rank),
                    "q_cosine_previous": q_cosine,
                    "q_angle_previous": _angle_from_cosine(q_cosine),
                    "delta_residual_fro": float(delta.norm()),
                    "radial_update": float(radial),
                    "left_rotation_update_norm": float(left_rotation.norm()),
                    "right_rotation_update_norm": float(right_rotation.norm()),
                })
                for k in (2, 4):
                    actual = min(k, count, previous["u4"].shape[1])
                    for side in ("u", "v"):
                        a = previous[f"{side}4"][:, :actual]
                        b = current[f"{side}4"][:, :actual]
                        for key, value in _subspace_metrics(a, b).items():
                            metrics[f"{side}_top{actual}_{key}_previous"] = value
                older = previous.get("previous_direction")
                if older is not None:
                    c_p = q_cosine
                    c_o = _q_inner(current["u"], current["v"], older["u"], older["v"])
                    p_o = _q_inner(previous["u"], previous["v"], older["u"], older["v"])
                    dot = c_p - c_o - 1.0 + p_o
                    norm_now = math.sqrt(max(0.0, 2.0 - 2.0 * c_p))
                    norm_before = math.sqrt(max(0.0, 2.0 - 2.0 * p_o))
                    metrics["direction_increment_inner_product"] = dot
                    metrics["direction_increment_cosine"] = (
                        dot / (norm_now * norm_before)
                        if norm_now > 0 and norm_before > 0 else None
                    )
            payload = {
                "step": step,
                "phase": phase,
                "module": name,
                "rank": module.rank,
                "singular_values": values[:count].detach().cpu(),
                "left_vectors": left.detach().cpu(),
                "right_vectors": right.detach().cpu(),
                "extraction_event": extracted.get(name),
            }
            safe_name = name.replace(".", "_")
            path = self.trace_dir / f"{step:08d}_{phase}_{safe_name}.pt"
            temporary = path.with_suffix(".tmp")
            torch.save(payload, temporary)
            os.replace(temporary, path)
            row = {
                "event": "direction_replay_observation",
                "step": step,
                "phase": phase,
                "module": name,
                "rank": module.rank,
                "sigma1": float(values[0]),
                "sigma2": float(values[1]) if values.numel() > 1 else 0.0,
                "spectral_gap_ratio": float(values[0] / values[1].clamp_min(1e-30))
                    if values.numel() > 1 else float("inf"),
                "extracted": name in extracted,
                "trace_file": str(path),
                "observation_seconds": time.perf_counter() - started,
                **metrics,
            }
            with self.summary_path.open("a") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
            current["previous_direction"] = None if previous is None else {
                "u": previous["u"], "v": previous["v"]
            }
            self.previous[name] = current
