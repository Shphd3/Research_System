from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import signal
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from dense_sae.distributed_context import ParallelContext


CHECKPOINT_SCHEMA_VERSION = 2
PREEMPTION_REASON_CODE = 3
MILESTONE_REASON_CODE = 4
# EX_TEMPFAIL: the checkpoint is complete, but the logical training run is not.
# Returning success here can make ACP fault tolerance treat a preempted run as
# finished instead of retrying the same RUN_NAME.
PREEMPTION_EXIT_CODE = 75


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json_dump(value: Any, path: Path) -> None:
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, path)


def _atomic_torch_save(value: Any, path: Path) -> None:
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("wb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def directory_size_bytes(path: Path) -> int:
    """Return the current apparent size of one run directory.

    The value deliberately covers only the selected run. Filesystem-wide free
    space is not useful on shared AFS because the user's directory quota can be
    much smaller than the mounted filesystem.
    """

    total = 0
    for root, _, files in os.walk(path):
        root_path = Path(root)
        for name in files:
            file_path = root_path / name
            try:
                # Training and validation corpora are intentionally linked
                # into a run for provenance. Their target bytes belong to the
                # dataset store, not to this run's checkpoint quota.
                if file_path.is_symlink():
                    continue
                total += file_path.stat().st_size
            except FileNotFoundError:
                # A concurrent atomic rename or retention pass can remove a
                # path between directory enumeration and stat.
                continue
    return total


def capture_rng_state(generators=None) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    state["generators"] = {k: g.get_state() for k, g in (generators or {}).items()}
    return state


def restore_rng_state(state: dict[str, Any], generators=None) -> None:
    if set(state.get("generators", {})) != set(generators or {}):
        raise ValueError("Dedicated RNG generator keys differ on resume")
    for k, g in (generators or {}).items():
        g.set_state(state["generators"][k].cpu())
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


@dataclass
class PreemptionMonitor:
    """Record a termination request and defer saving to an optimizer boundary."""

    request_file: Path
    requested: bool = False
    signal_name: str | None = None

    def install(self) -> None:
        def request(signum: int, _frame: Any) -> None:
            self.requested = True
            try:
                self.signal_name = signal.Signals(signum).name
            except ValueError:
                self.signal_name = str(signum)

        for signal_name in ("SIGTERM", "SIGUSR1", "SIGINT"):
            candidate = getattr(signal, signal_name, None)
            if candidate is not None:
                signal.signal(candidate, request)

    def local_requested(self) -> bool:
        return self.requested or self.request_file.exists()


def synchronize_checkpoint_reason(
    *,
    device: torch.device,
    world_size: int,
    preemption_requested: bool,
    step_due: bool,
    time_due: bool,
    milestone_due: bool = False,
) -> int:
    # A milestone is also a complete recovery checkpoint, so it wins when two
    # triggers coincide and avoids writing the same state twice.
    local_reason = (
        MILESTONE_REASON_CODE
        if milestone_due
        else PREEMPTION_REASON_CODE
        if preemption_requested
        else 2
        if step_due
        else 1
        if time_due
        else 0
    )
    reason = torch.tensor(local_reason, dtype=torch.int32, device=device)
    if world_size > 1:
        dist.all_reduce(reason, op=dist.ReduceOp.MAX)
    return int(reason.item())


def _parallel_record(context: ParallelContext) -> dict[str, int]:
    return {
        "world_size": context.world_size,
        "expert_parallel_size": context.expert_parallel_size,
        "data_parallel_size": context.data_parallel_size,
    }


def _state_payload(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    optimizer_step: int,
    tokens_seen: int,
    epoch: int,
    batch_in_epoch: int,
    parallel_context: ParallelContext,
    extra_training_state: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "optimizer_step": optimizer_step,
        "tokens_seen": tokens_seen,
        "epoch": epoch,
        "batch_in_epoch": batch_in_epoch,
        "parallel": {
            **_parallel_record(parallel_context),
            "rank": parallel_context.rank,
            "expert_parallel_rank": parallel_context.expert_parallel_rank,
        },
        "extra_training_state": extra_training_state or {},
    }


def _remove_old_checkpoints(checkpoint_root: Path, keep_last_n: int) -> None:
    if keep_last_n <= 0:
        return
    complete: list[tuple[int, Path]] = []
    for step_dir in checkpoint_root.glob("step_*"):
        if not step_dir.is_dir() or not (step_dir / "manifest.json").is_file():
            continue
        try:
            step = int(step_dir.name.removeprefix("step_"))
        except ValueError:
            continue
        complete.append((step, step_dir))
    complete.sort()
    for _, old_dir in complete[:-keep_last_n]:
        shutil.rmtree(old_dir)


def save_training_checkpoint(
    *,
    run_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    optimizer_step: int,
    tokens_seen: int,
    epoch: int,
    batch_in_epoch: int,
    parallel_context: ParallelContext,
    reason: str,
    keep_last_n: int,
    checksum: bool,
    checkpoint_kind: str = "recovery",
    milestone_target_tokens: int | None = None,
    extra_training_state: dict[str, Any] | None = None,
    generators=None,
) -> tuple[Path, float]:
    """Atomically publish one complete same-topology training checkpoint.

    Recovery checkpoints are rolling and subject to ``keep_last_n``. Milestone
    checkpoints retain the identical full training state permanently under a
    token-addressed directory. Both kinds update ``latest_checkpoint.json`` and
    are therefore valid automatic-resume sources.
    """

    if checkpoint_kind not in {"recovery", "milestone"}:
        raise ValueError("checkpoint_kind must be 'recovery' or 'milestone'")
    if checkpoint_kind == "milestone":
        if milestone_target_tokens is None or milestone_target_tokens < 0:
            raise ValueError(
                "a milestone checkpoint requires nonnegative milestone_target_tokens"
            )
        checkpoint_root = run_dir / "milestones"
        checkpoint_dir = checkpoint_root / (
            f"token_{milestone_target_tokens:012d}"
        )
    else:
        if milestone_target_tokens is not None:
            raise ValueError(
                "milestone_target_tokens is only valid for milestone checkpoints"
            )
        checkpoint_root = run_dir / "checkpoints"
        checkpoint_dir = checkpoint_root / f"step_{optimizer_step:08d}"

    started = time.monotonic()
    if (checkpoint_dir / "manifest.json").is_file():
        raise FileExistsError(
            f"refusing to overwrite a published checkpoint: {checkpoint_dir}"
        )
    if parallel_context.rank == 0:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    barrier()

    if (
        parallel_context.expert_parallel_enabled
        and parallel_context.data_parallel_rank == 0
    ):
        state_name = (
            f"state_ep_rank_{parallel_context.expert_parallel_rank:05d}.pt"
        )
        _atomic_torch_save(
            _state_payload(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                optimizer_step=optimizer_step,
                tokens_seen=tokens_seen,
                epoch=epoch,
                batch_in_epoch=batch_in_epoch,
                parallel_context=parallel_context,
                extra_training_state=extra_training_state,
            ),
            checkpoint_dir / state_name,
        )
    elif parallel_context.rank == 0:
        _atomic_torch_save(
            _state_payload(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                optimizer_step=optimizer_step,
                tokens_seen=tokens_seen,
                epoch=epoch,
                batch_in_epoch=batch_in_epoch,
                parallel_context=parallel_context,
                extra_training_state=extra_training_state,
            ),
            checkpoint_dir / "state.pt",
        )

    _atomic_torch_save(
        capture_rng_state(generators),
        checkpoint_dir / f"rng_rank_{parallel_context.rank:05d}.pt",
    )
    barrier()

    if parallel_context.rank == 0:
        if parallel_context.expert_parallel_enabled:
            expected_names = [
                f"state_ep_rank_{expert_rank:05d}.pt"
                for expert_rank in range(parallel_context.expert_parallel_size)
            ]
        else:
            expected_names = ["state.pt"]
        expected_names.extend(
            f"rng_rank_{rank:05d}.pt"
            for rank in range(parallel_context.world_size)
        )
        files: list[dict[str, Any]] = []
        for name in expected_names:
            path = checkpoint_dir / name
            if not path.is_file():
                raise FileNotFoundError(f"checkpoint shard was not published: {path}")
            record: dict[str, Any] = {
                "path": name,
                "size_bytes": path.stat().st_size,
            }
            if checksum:
                record["sha256"] = _sha256(path)
            files.append(record)

        manifest = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "complete": True,
            "created_at": _utc_now(),
            "reason": reason,
            "checkpoint_kind": checkpoint_kind,
            "milestone_target_tokens": milestone_target_tokens,
            "optimizer_step": optimizer_step,
            "tokens_seen": tokens_seen,
            "state_layout": (
                "expert_sharded_deduplicated"
                if parallel_context.expert_parallel_enabled
                else "replicated"
            ),
            "parallel": _parallel_record(parallel_context),
            "files": files,
        }
        _atomic_json_dump(manifest, checkpoint_dir / "manifest.json")
        pointer = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "path": str(checkpoint_dir.relative_to(run_dir)),
            "checkpoint_kind": checkpoint_kind,
            "optimizer_step": optimizer_step,
            "tokens_seen": tokens_seen,
        }
        if milestone_target_tokens is not None:
            pointer["milestone_target_tokens"] = milestone_target_tokens
        _atomic_json_dump(pointer, run_dir / "latest_checkpoint.json")
        if checkpoint_kind == "milestone":
            _atomic_json_dump(pointer, run_dir / "latest_milestone.json")
        else:
            _remove_old_checkpoints(checkpoint_root, keep_last_n)

    barrier()
    duration = time.monotonic() - started
    if parallel_context.rank == 0:
        with (run_dir / "checkpoint_events.jsonl").open(
            "a", encoding="utf-8"
        ) as handle:
            handle.write(
                json.dumps(
                    {
                        "created_at": _utc_now(),
                        "reason": reason,
                        "optimizer_step": optimizer_step,
                        "tokens_seen": tokens_seen,
                        "checkpoint_kind": checkpoint_kind,
                        "milestone_target_tokens": milestone_target_tokens,
                        "duration_seconds": duration,
                        "path": str(checkpoint_dir.relative_to(run_dir)),
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    return checkpoint_dir, duration


def _validate_manifest(
    step_dir: Path,
    *,
    parallel_context: ParallelContext,
) -> dict[str, Any]:
    manifest_path = step_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"checkpoint has no complete manifest: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported checkpoint schema: {manifest.get('schema_version')}"
        )
    if manifest.get("complete") is not True:
        raise ValueError(f"checkpoint manifest is not complete: {manifest_path}")

    expected_parallel = _parallel_record(parallel_context)
    for key in ("world_size", "expert_parallel_size", "data_parallel_size"):
        observed = int(manifest["parallel"][key])
        if observed != expected_parallel[key]:
            raise ValueError(
                f"checkpoint {key} is {observed}, current value is "
                f"{expected_parallel[key]}"
            )

    expected_layout = (
        "expert_sharded_deduplicated"
        if parallel_context.expert_parallel_enabled
        else "replicated"
    )
    if manifest.get("state_layout") != expected_layout:
        raise ValueError(
            f"checkpoint state_layout is {manifest.get('state_layout')!r}, "
            f"current topology requires {expected_layout!r}"
        )

    records = manifest.get("files")
    if not isinstance(records, list) or not records:
        raise ValueError("checkpoint manifest has no file inventory")
    expected_names = {
        *(
            f"state_ep_rank_{expert_rank:05d}.pt"
            for expert_rank in range(parallel_context.expert_parallel_size)
        ),
        *(
            f"rng_rank_{rank:05d}.pt"
            for rank in range(parallel_context.world_size)
        ),
    } if parallel_context.expert_parallel_enabled else {
        "state.pt",
        *(
            f"rng_rank_{rank:05d}.pt"
            for rank in range(parallel_context.world_size)
        ),
    }
    observed_names = [str(record.get("path", "")) for record in records]
    if len(observed_names) != len(set(observed_names)):
        raise ValueError("checkpoint manifest contains duplicate file paths")
    if set(observed_names) != expected_names:
        raise ValueError(
            "checkpoint file inventory differs from the current topology: "
            f"missing={sorted(expected_names - set(observed_names))}, "
            f"unexpected={sorted(set(observed_names) - expected_names)}"
        )

    resolved_step_dir = step_dir.resolve(strict=True)
    for record in records:
        path = (resolved_step_dir / str(record["path"])).resolve()
        try:
            path.relative_to(resolved_step_dir)
        except ValueError as error:
            raise ValueError(
                f"checkpoint manifest path escapes its directory: {path}"
            ) from error
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint file is missing: {path}")
        observed_size = path.stat().st_size
        if observed_size != int(record["size_bytes"]):
            raise ValueError(
                f"checkpoint file size mismatch for {path}: "
                f"{observed_size} != {record['size_bytes']}"
            )
        if "sha256" in record and _sha256(path) != record["sha256"]:
            raise ValueError(f"checkpoint checksum mismatch: {path}")
    return manifest


def resolve_checkpoint_path(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value).resolve()
    if path.is_dir() and (path / "latest_checkpoint.json").is_file():
        run_dir = path
        with (path / "latest_checkpoint.json").open("r", encoding="utf-8") as handle:
            path = (path / json.load(handle)["path"]).resolve()
        try:
            path.relative_to(run_dir)
        except ValueError as error:
            raise ValueError(
                f"latest checkpoint pointer escapes its run directory: {path}"
            ) from error
    return path


def load_training_checkpoint(
    *,
    value: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    parallel_context: ParallelContext,
    expected_training_contract_sha256: str | None = None,
    generators=None,
) -> dict[str, Any]:
    path = resolve_checkpoint_path(value)
    if path is None:
        raise ValueError("resume path is empty")

    if path.is_dir() and (path / "manifest.json").is_file():
        manifest = _validate_manifest(path, parallel_context=parallel_context)
        if parallel_context.expert_parallel_enabled:
            state_path = (
                path
                / f"state_ep_rank_{parallel_context.expert_parallel_rank:05d}.pt"
            )
        else:
            state_path = path / "state.pt"
        rng_path = path / f"rng_rank_{parallel_context.rank:05d}.pt"
        checkpoint = torch.load(state_path, map_location="cpu", weights_only=False)
        rng_state = torch.load(rng_path, map_location="cpu", weights_only=False)
    else:
        # Backward-compatible reader for checkpoints created by schema v1.
        legacy_path = (
            path / f"rank_{parallel_context.rank:05d}.pt"
            if path.is_dir()
            else path
        )
        manifest = None
        checkpoint = torch.load(legacy_path, map_location="cpu", weights_only=False)
        rng_state = None

    if manifest is not None:
        if checkpoint.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError(
                "checkpoint state schema differs from its schema-v2 manifest"
            )
        for key in ("optimizer_step", "tokens_seen"):
            if int(checkpoint.get(key, -1)) != int(manifest.get(key, -2)):
                raise ValueError(
                    f"checkpoint state {key} differs from its manifest"
                )

    if expected_training_contract_sha256 is not None:
        restored_contract = checkpoint.get("extra_training_state", {}).get(
            "training_contract_sha256"
        )
        if restored_contract != expected_training_contract_sha256:
            raise ValueError(
                "checkpoint training contract is missing or differs from the "
                "current resolved contract; refusing an inexact resume"
            )

    checkpoint_parallel = checkpoint.get("parallel", {})
    checkpoint_world_size = int(checkpoint_parallel.get("world_size", 1))
    checkpoint_ep_size = int(checkpoint_parallel.get("expert_parallel_size", 1))
    if checkpoint_world_size != parallel_context.world_size:
        raise ValueError(
            f"checkpoint world_size is {checkpoint_world_size}, "
            f"current value is {parallel_context.world_size}"
        )
    if checkpoint_ep_size != parallel_context.expert_parallel_size:
        raise ValueError(
            f"checkpoint expert_parallel_size is {checkpoint_ep_size}, "
            f"current value is {parallel_context.expert_parallel_size}"
        )
    if parallel_context.expert_parallel_enabled:
        checkpoint_ep_rank = int(
            checkpoint_parallel.get("expert_parallel_rank", -1)
        )
        if checkpoint_ep_rank != parallel_context.expert_parallel_rank:
            raise ValueError(
                f"checkpoint expert_parallel_rank is {checkpoint_ep_rank}, "
                f"current value is {parallel_context.expert_parallel_rank}"
            )

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    if rng_state is not None:
        restore_rng_state(rng_state, generators)
    progress: dict[str, Any] = {
        "optimizer_step": int(checkpoint["optimizer_step"]),
        "tokens_seen": int(checkpoint["tokens_seen"]),
        "epoch": int(checkpoint["epoch"]),
        "batch_in_epoch": int(checkpoint["batch_in_epoch"]),
    }
    if checkpoint.get("extra_training_state"):
        progress["extra_training_state"] = checkpoint["extra_training_state"]
    return progress


def load_observer_model(value, device="cpu"):
    """Read either a validated training manifest or the draft model-only format."""
    from dense_sae.model import Qwen3SAEConfig, Qwen3SAEForCausalLM
    path = resolve_checkpoint_path(str(value))
    if (path / "manifest.json").is_file():
        manifest = json.loads((path / "manifest.json").read_text())
        world = int(manifest["parallel"]["world_size"])
        _validate_manifest(path, parallel_context=ParallelContext(0, world))
        payload = torch.load(path / "state.pt", map_location="cpu", weights_only=False)
        config = payload["extra_training_state"]["model_config"]
        weights = payload["model"]
    else:
        config = json.loads((path / "config.json").read_text())
        weights = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    # Initialization used to allocate the reader must not consume training RNG.
    with torch.random.fork_rng(devices=[]):
        model = Qwen3SAEForCausalLM(Qwen3SAEConfig.from_dict(config))
    model.load_state_dict(weights)
    return model.to(device).eval()
