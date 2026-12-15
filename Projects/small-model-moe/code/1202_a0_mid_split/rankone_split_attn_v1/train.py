#!/usr/bin/env python3
"""Four-setting, restartable DDP trainer for Qwen3-0.6B rank-one experiments."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import signal
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from data import BinaryTokenCorpus
from architecture_metrics import UpdateMetrics, open_tensorboard
from model import Qwen3Config, Qwen3LM
from growth_scheduler import GrowthAwareExtractionScheduler
from dense_lr import DecoderMatrixAdamW, ramp_multiplier
from update_diagnostics import UpdateDiagnostics
from direction_replay import DirectionReplayTracer
from rankone import (
    ExtractionScheduler,
    GeometryAdamW,
    TARGET_SUFFIXES,
    convert_rankone,
    normalize_target_spectral_norms,
    rankone_modules,
    spectral_check,
)


def is_distributed() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def setup(device_name: str):
    if is_distributed():
        dist.init_process_group("nccl" if device_name == "cuda" else "gloo")
        rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    if device_name == "cuda":
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = torch.device(device_name)
    if is_distributed() and device.type == "cuda":
        # PPU accl-lite must discover and initialize its devices before model
        # allocation. Delaying the first collective until DDP construction can
        # make network discovery fail in this DSW environment.
        probe = torch.tensor(float(rank + 1), device=device)
        dist.all_reduce(probe)
        expected = world * (world + 1) / 2
        if float(probe) != expected:
            raise RuntimeError(f"distributed pre-model probe failed: {float(probe)} != {expected}")
        dist.barrier()
    return rank, world, local, device


def resolve_config(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text())
    parent = raw.pop("extends", None)
    if parent:
        base = resolve_config((path.parent / parent).resolve())
        for key, value in raw.items():
            if isinstance(value, dict) and isinstance(base.get(key), dict):
                base[key].update(value)
            else:
                base[key] = value
        raw = base
    return raw


ARCHITECTURE_SWITCHES = ("split_attention", "shared_kv_pool", "hier_qo_experts")


def new_architecture(cfg: dict) -> bool:
    return any(cfg["model"].get(name, {}).get("enabled", False) for name in ARCHITECTURE_SWITCHES)


def configure_rankone_layers(model, cfg: dict) -> list[str]:
    """Install the original rank-one layers only where the resolved config requests them."""
    rank_cfg, model_cfg = cfg["rankone"], cfg["model"]
    split = model_cfg.get("split_attention", {})
    if not rank_cfg["enabled"]:
        if split.get("enabled"):
            raise ValueError("split_attention requires rankone.enabled")
        return []
    suffixes = tuple(rank_cfg.get("target_suffixes", TARGET_SUFFIXES))
    layers = rank_cfg.get("target_layers")
    split_layers = set(split.get("target_layers", range(len(model.layers)))) if split.get("enabled") else set()
    if layers is None and split_layers:
        layers = sorted(split_layers)
    required = []
    pool = model_cfg.get("shared_kv_pool", {})
    for index in sorted(split_layers):
        producer = int(pool.get("producer_last_layer", len(model.layers) // 2 - 1))
        kv_index = min(index, producer) if pool.get("enabled") else index
        required.extend([f"layers.{index}.self_attn.q_proj", f"layers.{kv_index}.self_attn.k_proj",
                         f"layers.{kv_index}.self_attn.v_proj"])
    selected = convert_rankone(model, suffixes, rank_cfg.get("expert_scale_mode", "fixed_tau"),
                               target_layers=layers, extra_names=tuple(required))
    for _, layer in rankone_modules(model):
        layer.forward_mode = str(rank_cfg.get("forward_mode", "factorized"))
        layer.expert_mutual_orthogonality = bool(rank_cfg.get("expert_mutual_orthogonality", True))
    return selected


def architecture_objective(logits, targets, raw_aux, cfg):
    """Return the objective, unregularized LM loss and separately weighted components."""
    lm_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
    settings = cfg["model"].get("hier_qo_experts", {})
    weights = {"orthogonality": settings.get("ortho_loss_weight", 0.0),
               "load_balance": settings.get("load_balance_weight", 0.0)}
    weighted = {key: value * float(weights[key]) for key, value in raw_aux.items()}
    return sum(weighted.values(), lm_loss), lm_loss, weighted


def component_registry(cfg):
    settings = cfg["model"].get("hier_qo_experts", {})
    enabled = bool(settings.get("enabled"))
    learned = settings.get("router_mode", "annealed_gate") in {"annealed_gate", "readout_only"}
    orth_weight = float(settings.get("ortho_loss_weight", 0.0))
    balance_weight = float(settings.get("load_balance_weight", 0.0))
    if not all(math.isfinite(w) and w >= 0 for w in (orth_weight, balance_weight)):
        raise ValueError("auxiliary loss coefficients must be nonnegative and finite")
    return {
        "orthogonality": {"coefficient": orth_weight, "recorded": enabled and orth_weight > 0,
                          "definition": "ordered distinct leaf pairs summed over Q and O, mean across participating layers",
                          "when_omitted": "no Q/O leaf banks or geometry disabled; monitor can sample detached overlap"},
        "load_balance": {"coefficient": balance_weight, "recorded": enabled and learned,
                         "definition": "expert count times sum of hard load times mean soft probability on non-BOS tokens, mean across participating layers",
                         "when_omitted": "no learned Q/O router"}
    }


def backbone_model_config(settings):
    options = asdict(Qwen3Config(**settings))
    for name in (*ARCHITECTURE_SWITCHES, "spectral_monitor"):
        options.pop(name, None)
    return options


def checkpoint_architecture(cfg):
    return {key: cfg["model"].get(key, {}) for key in (*ARCHITECTURE_SWITCHES, "a0_moe")}


class FamilyLabeledCorpus(BinaryTokenCorpus):
    """Oracle labels indexed by the same deterministic global sequence IDs as the token reader."""
    def __init__(self, manifest_path, seq_len, vocab, sidecars):
        super().__init__(manifest_path, seq_len, vocab)
        self.family_ids = {}
        self.label_hashes = {}
        for split in ("train", "val"):
            path = Path(sidecars[split])
            labels = np.load(path, mmap_mode="r", allow_pickle=False)
            if labels.ndim != 1 or labels.dtype.kind not in "iu" or len(labels) != self.ends[split][-1]:
                raise ValueError(f"{split} family IDs must be one integer per global sequence")
            self.family_ids[split] = labels
            with path.open("rb") as file:
                checksum = hashlib.sha256()
                for block in iter(lambda: file.read(1024 * 1024), b""):
                    checksum.update(block)
                self.label_hashes[split] = checksum.hexdigest()

    def batch(self, split, step, micro_step, rank, batch_size, world_size, accumulation, device):
        x, y = super().batch(split, step, micro_step, rank, batch_size, world_size, accumulation, device)
        position = (step * world_size + rank) * batch_size
        if split == "train":
            position = self.train_sequence_offset + ((step * accumulation + micro_step) * world_size + rank) * batch_size
        families = np.array(self.family_ids[split][position:position + batch_size], dtype=np.int64)
        return x, y, torch.from_numpy(families).to(device)

    def contract(self, *args):
        return {**super().contract(*args), "family_ids_sha256": self.label_hashes}


@torch.no_grad()
def load_backbone(model, cfg, path, *, saved=None):
    """Warm start from the original trainer. Native resume remains a separate operation."""
    path = Path(path)
    source_cfg_path = Path(cfg["run"].get("backbone_config") or path.parent / "resolved_config.json")
    if saved is None:
        saved = torch.load(path, map_location="cpu", weights_only=False)
    if "model_config" in saved and not saved.get("rankone_ranks"):
        source_cfg = {"model": saved["model_config"], "rankone": {"enabled": False}}
    elif source_cfg_path.is_file():
        source_cfg = resolve_config(source_cfg_path)
    else:
        raise ValueError("warm start requires the source resolved_config.json or run.backbone_config")
    if new_architecture(source_cfg) or backbone_model_config(source_cfg["model"]) != backbone_model_config(cfg["model"]):
        raise ValueError("warm start expects matching original Qwen3 backbone configuration")
    src_rank = source_cfg.get("rankone", {})
    if src_rank.get("amplitude_mode") in {"learnable_core", "single_event_spectrum", "independent_blocks"}:
        raise ValueError("warm start expects the original dense or rank-one parameterization")
    # A meta skeleton validates every original parameter without allocating another dense model.
    with torch.device("meta"):
        source = Qwen3LM(Qwen3Config(**source_cfg["model"]))
        if saved.get("rankone_ranks"):
            configure_rankone_layers(source, source_cfg)
            prepare_rank_shapes(source, saved["rankone_ranks"])
    source.load_state_dict(saved["model"], strict=True, assign=True)
    src_modules, dst_modules = dict(rankone_modules(source)), dict(rankone_modules(model))
    for name in src_modules.keys() & dst_modules.keys():
        old, new = src_modules[name], dst_modules[name]
        if (old.expert_scale_mode, old.expert_mutual_orthogonality) != (new.expert_scale_mode, new.expert_mutual_orthogonality):
            raise ValueError(f"factor semantics changed at {name}; match source rankone config")
    prepare_rank_shapes(model, {name: layer.rank for name, layer in src_modules.items()})
    output = model.state_dict()
    # Keep newly introduced leaves and gates at their configured initialization.
    pool = cfg["model"].get("shared_kv_pool", {})

    def dropped_consumer(name):
        fields = name.split(".")
        return (pool.get("enabled") and len(fields) >= 4 and fields[0] == "layers"
                and int(fields[1]) > int(pool.get("producer_last_layer", len(model.layers) // 2 - 1))
                and fields[2] == "self_attn" and fields[3] in {"k_proj", "v_proj", "k_norm"})

    for name, value in source.state_dict().items():
        if dropped_consumer(name):
            continue
        prefix, _, suffix = name.rpartition(".")
        if prefix in src_modules and prefix not in dst_modules:
            if suffix == "residual":
                output[f"{prefix}.weight"] = src_modules[prefix].effective_weight()
            elif suffix == "bias":
                output[name] = value
        elif prefix in dst_modules and suffix == "weight":
            output[f"{prefix}.residual"] = value
        elif name in output:
            output[name] = value
        else:
            raise RuntimeError(f"unmapped source backbone key: {name}")
    model.load_state_dict(output, strict=True)
    return {"checkpoint": str(path.resolve()), "source_step": saved.get("step"),
            "preserved_rankone_layers": sorted(src_modules.keys() & dst_modules.keys())}


def dense_initial_hash(model: Qwen3LM) -> str:
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        if name == "log_alpha":
            continue
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def effective_hash(model: Qwen3LM) -> str:
    logical = {}
    rank_prefixes = set()
    switches = {name: getattr(getattr(model, "cfg", None), name, {})
                for name in (*ARCHITECTURE_SWITCHES, "a0_moe")}
    track_branches = any(value and value.get("enabled") for value in switches.values())
    for name, module in rankone_modules(model):
        logical[f"{name}.weight"] = module
        if track_branches:
            # Two decompositions can have equal W yet produce different attention maps.
            for role in ("u", "v", "residual"):
                logical[f"{name}.{role}"] = getattr(module, role).detach()
            logical[f"{name}.active_scales"] = module.scales().detach()
            if module.bias is not None:
                logical[f"{name}.bias"] = module.bias.detach()
        rank_prefixes.add(name)
    for name, parameter in model.named_parameters():
        if (name == "log_alpha" and not track_branches) or any(name.startswith(prefix + ".") for prefix in rank_prefixes):
            continue
        logical[name] = parameter.detach()
    if track_branches:
        for name, value in model.named_buffers():
            if name.endswith(".load_bias"):
                logical[name] = value.detach()
    digest = hashlib.sha256()
    if track_branches:
        digest.update(json.dumps(switches, sort_keys=True).encode())
    for name, tensor in sorted(logical.items()):
        digest.update(name.encode())
        if isinstance(tensor, torch.nn.Module):
            tensor = tensor.effective_weight()
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def tensor_state_hash(state: dict[str, torch.Tensor]) -> str:
    """Exact serialized parameter/buffer audit, without recomputing effective weights."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def lr_at(step: int, cfg: dict[str, Any]) -> float:
    warmup, total = int(cfg["warmup_steps"]), int(cfg.get("schedule_steps", cfg["max_steps"]))
    peak, floor = float(cfg["lr"]), float(cfg["min_lr_ratio"])
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


def ordinary_optimizer(model: Qwen3LM, cfg: dict[str, Any]):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (decay if p.ndim >= 2 and name != "log_alpha" else no_decay).append(p)
    optimizer_type = DecoderMatrixAdamW if cfg.get("decoder_matrix_lr", {}).get("enabled", False) else torch.optim.AdamW
    extra = {"model": model} if optimizer_type is DecoderMatrixAdamW else {}
    return optimizer_type([
        {"params": decay, "weight_decay": float(cfg["weight_decay"])},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=float(cfg["lr"]), betas=(float(cfg["beta1"]), float(cfg["beta2"])), eps=float(cfg["eps"]), **extra)


def append_jsonl(path: Path, row: dict[str, Any], rank: int) -> None:
    if rank == 0:
        with path.open("a") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


@torch.no_grad()
def audit_boundary(model, step, history, rank):
    for name, module in rankone_modules(model):
        if rank == 0:
            sigma = torch.linalg.svdvals(module.projected_residual().float())[0]
            row = {"event": "rankone_audit", "step": step, "module": name,
                   "boundary": True, "exact_sigma": float(sigma),
                   "exact_sigma_over_tau": float(sigma/module.tau),
                   "threshold_violated": bool(sigma >= module.tau*(1.-1e-6)),
                   **module.diagnostics()}
            append_jsonl(history, row, rank)
    if is_distributed():
        dist.barrier()


@torch.no_grad()
def evaluate(model: Qwen3LM, corpus: BinaryTokenCorpus, batches: int, micro_batch: int,
             rank: int, world: int, device: torch.device, amp, batch_offset: int = 0,
             architecture_step: int | None = None):
    model.eval()
    total = torch.zeros(2, device=device, dtype=torch.float64)
    head_stats = torch.zeros(3, device=device, dtype=torch.float64)
    for batch_index in range(batches):
        x, y, *families = corpus.batch("val", batch_index + batch_offset, 0, rank, micro_batch, world, 1, device)
        with amp():
            logits = (model(x) if architecture_step is None else
                      model(x, step=architecture_step, family_id=families[0] if families else None))
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
        total[0] += loss.double()
        total[1] += (y != -100).sum()
        if batch_index == 0 and model.log_alpha is not None:
            probe = logits.reshape(-1, logits.shape[-1])[:16].float()
            log_prob = F.log_softmax(probe, dim=-1)
            head_stats[0] = probe.square().mean().double()
            head_stats[1] = -(log_prob.exp() * log_prob).sum(-1).mean().double()
            head_stats[2] = 1
    if is_distributed():
        dist.all_reduce(total)
        dist.all_reduce(head_stats)
    model.train()
    nll = float(total[0] / total[1])
    result = {"validation_nll": nll, "validation_ppl": math.exp(min(nll, 50.0)),
              "validation_labels": int(total[1])}
    if float(head_stats[2]) > 0:
        result.update(alpha=float(model.log_alpha.exp()),
                      probe_logit_rms=math.sqrt(float(head_stats[0]/head_stats[2])),
                      probe_entropy=float(head_stats[1]/head_stats[2]))
    return result


def save_checkpoint(path: Path, model: Qwen3LM, optimizer, step: int, rank: int,
                    world: int, data_contract: dict[str, Any], events: list[dict[str, Any]],
                    scheduler: ExtractionScheduler | None = None, active_elapsed_seconds: float | None = None,sampler_contract=None,
                    lr_schedule: dict | None = None) -> None:
    rng = {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
           "numpy": np.random.get_state(), "python": random.getstate()}
    states = [None] * world
    if is_distributed():
        dist.all_gather_object(states, rng)
    else:
        states[0] = rng
    if rank == 0:
        ranks = {name: module.rank for name, module in rankone_modules(model)}
        payload = {"step": step, "world_size": world, "data_contract": data_contract,
                   "model": model.state_dict(), "rankone_ranks": ranks,
                   "optimizer": optimizer.state_dict(), "rng_states": states,
                   "extraction_events": events,
                   "scheduler": None if scheduler is None else scheduler.state_dict()}
        switches = {key: getattr(getattr(model, "cfg", None), key, {})
                    for key in (*ARCHITECTURE_SWITCHES, "a0_moe")}
        if any(value and value.get("enabled") for value in switches.values()):
            payload["architecture"] = switches
            payload["architecture_state_sha256"] = tensor_state_hash(payload["model"])
        payload['rankone_blocks']={name:module.sizes for name,module in rankone_modules(model) if hasattr(module,'blocks')}
        if active_elapsed_seconds is not None:payload['active_elapsed_seconds']=active_elapsed_seconds
        if sampler_contract is not None:payload['sampler_contract']=sampler_contract
        if getattr(optimizer,'continuation_metadata',None):payload['continuation_metadata']=optimizer.continuation_metadata
        if ranks:
            payload['rankone_identity']=dict(tracked_since_step=getattr(optimizer,'identity_tracked_since',0),
                prefix_verified=getattr(optimizer,'identity_prefix_verified',True),
                qr_repairs={name:int(module.qr_repairs) for name,module in rankone_modules(model)},
                update_rule='append-only columns; continuous Newton retraction; QR repairs can mix columns')
        if lr_schedule is not None:
            schedule_config={k:lr_schedule[k] for k in ['lr','warmup_steps','min_lr_ratio','max_steps']}
            if 'schedule_steps' in lr_schedule:schedule_config['schedule_steps']=lr_schedule['schedule_steps']
            reference_offset = int(data_contract.get('reference_step_offset', 0))
            reference_scale = int(data_contract.get('reference_step_scale', 1))
            reference_completed = reference_offset + step * reference_scale
            payload['lr_scheduler']=dict(type='linear_warmup_cosine',config=schedule_config,
                completed_steps=step,
                reference_completed_steps=reference_completed,
                last_learning_rate=lr_at(reference_completed-reference_scale,lr_schedule) if step else None,
                next_learning_rate=lr_at(reference_completed,lr_schedule))
            token_offset = int(data_contract.get('training_token_offset', 0))
            sequence_offset = int(data_contract.get('train_sequence_offset', 0))
            payload['data_position']=dict(completed_optimizer_steps=step,
                tokens_seen=token_offset+step*data_contract['tokens_per_optimizer_step'],
                next_global_sequence=sequence_offset+step*data_contract['tokens_per_optimizer_step']//data_contract['sequence_length'],
                reference_step=reference_offset+step*reference_scale)
        temporary = path.with_suffix(".tmp")
        torch.save(payload, temporary)
        os.replace(temporary, path)
    if is_distributed():
        dist.barrier()


def prepare_rank_shapes(model: Qwen3LM, ranks: dict[str, int], blocks=None) -> None:
    for name, module in rankone_modules(model):
        if hasattr(module,'allocate'):
            module.allocate((blocks or {}).get(name,[]))
            continue
        q = int(ranks.get(name, 0))
        module.u = torch.nn.Parameter(torch.empty(module.out_features, q, device=module.residual.device))
        module.v = torch.nn.Parameter(torch.empty(module.in_features, q, device=module.residual.device))
        if hasattr(module, "expert_scales") and module.expert_scale_mode != "fixed_tau":
            values = torch.empty(q, device=module.residual.device)
            if module.expert_scale_mode == "learnable":
                module.expert_scales = torch.nn.Parameter(values)
            else:
                module.expert_scales = values
        if hasattr(module, "core"):
            module.core = torch.nn.Parameter(torch.empty(q, q, device=module.residual.device))
        if hasattr(module, "fixed_spectrum"):
            module.fixed_spectrum = torch.empty(q, device=module.residual.device)


def restore_rng(state: dict[str, Any]) -> None:
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def main() -> None:
    process_started=time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir")
    parser.add_argument("--resume")
    parser.add_argument("--stop-after-step", type=int, help="test-only cooperative stop boundary")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    cfg = resolve_config(config_path)
    if args.out_dir:
        cfg["run"]["out_dir"] = args.out_dir
    if args.dry_run:
        print(json.dumps(cfg, indent=2))
        return
    if "a0_reference" in cfg:
        from a0_formal import run
        run(cfg, args)
        return
    if cfg["run"].get("require_backbone_checkpoint"):
        selected_checkpoint = args.resume or cfg["run"].get("resume") or cfg["run"].get("backbone_checkpoint")
        if not selected_checkpoint:
            raise ValueError("this post-training config requires run.backbone_checkpoint or a matching --resume/run.resume checkpoint")
        if not Path(selected_checkpoint).is_file():
            raise FileNotFoundError(f"post-training checkpoint does not exist: {selected_checkpoint}")
    rank, world, local, device = setup(cfg["run"]["device"])
    if world != int(cfg["distributed"]["world_size"]):
        raise RuntimeError(f"expected world size {cfg['distributed']['world_size']}, got {world}")
    seed = int(cfg["run"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        # Each torchrun worker must touch only its assigned PPU. manual_seed_all()
        # creates contexts on every local device and breaks accl-lite discovery.
        torch.cuda.manual_seed(seed)
    model = Qwen3LM(Qwen3Config(**cfg["model"])).to(device)
    source_initial_hash = dense_initial_hash(model)
    normalization_cfg = cfg.get("spectral_normalization", {})
    normalization_records: list[dict[str, Any]] = []
    initial_state_path = cfg["run"].get("initial_state")
    transfer_initial = None
    warm_start = cfg["run"].get("backbone_checkpoint")
    resume_path = args.resume or cfg["run"].get("resume")
    if warm_start and initial_state_path:
        raise ValueError("choose either run.initial_state or run.backbone_checkpoint")
    if warm_start and not resume_path and normalization_cfg.get("enabled"):
        raise ValueError("disable initialization spectral normalization when importing a trained checkpoint")
    if initial_state_path and not resume_path:
        initial_state = torch.load(initial_state_path, map_location="cpu", weights_only=False)
        if initial_state["model_config"] == cfg["model"]:
            model.load_state_dict(initial_state["model"])
        elif new_architecture(cfg) and backbone_model_config(initial_state["model_config"]) == backbone_model_config(cfg["model"]):
            transfer_initial = initial_state
        else:
            raise RuntimeError("shared initial state model configuration mismatch")
        normalization_records = initial_state["normalization_records"]
    elif not resume_path and bool(normalization_cfg.get("enabled", False)):
        normalization_records = normalize_target_spectral_norms(
            model, float(normalization_cfg.get("target", 1.0))
        )
    post_normalization_hash = dense_initial_hash(model)
    use_rankone = bool(cfg["rankone"]["enabled"])
    use_core = use_rankone and cfg["rankone"].get("amplitude_mode") == "learnable_core"
    use_spectrum = use_rankone and cfg["rankone"].get("amplitude_mode") == "single_event_spectrum"
    use_blocks = use_rankone and cfg["rankone"].get("amplitude_mode") == "independent_blocks"
    if cfg.get('multi_extract'):
        from multiblock import convert_blocks,BlockAdamW,MultiScheduler
    if use_core:
        from subspace_extraction import convert_core, CoreAdamW, SubspaceScheduler
    if use_spectrum:
        from spectral_mechanism import convert_spectrum, SpectrumAdamW, EventScheduler
    configured_suffixes = tuple(cfg["rankone"].get("target_suffixes", TARGET_SUFFIXES))
    expert_scale_mode = str(cfg["rankone"].get("expert_scale_mode", "fixed_tau"))
    has_architecture = new_architecture(cfg)
    has_a0_moe = bool(cfg["model"].get("a0_moe", {}).get("enabled"))
    if has_architecture and (use_blocks or use_spectrum or use_core):
        raise ValueError("split architecture requires the dense or standard rank-one scheme")
    scope = (convert_blocks(model) if use_blocks else convert_spectrum(model) if use_spectrum else convert_core(model) if use_core else
             configure_rankone_layers(model, cfg))
    rankone_forward_mode = str(cfg["rankone"].get("forward_mode", "factorized"))
    expert_mutual_orthogonality = bool(cfg["rankone"].get("expert_mutual_orthogonality", True))
    if not expert_mutual_orthogonality and (use_blocks or use_spectrum or use_core):
        raise ValueError("expert_mutual_orthogonality=false is supported only by the rank-one expert scheme")
    if use_rankone:
        for _, module in rankone_modules(model):
            module.forward_mode = rankone_forward_mode
            module.expert_mutual_orthogonality = expert_mutual_orthogonality
    warm_start_record = load_backbone(model, cfg, warm_start) if warm_start and not resume_path else None
    if transfer_initial is not None:
        warm_start_record = load_backbone(model, cfg, initial_state_path, saved=transfer_initial)
        del transfer_initial, initial_state
    if warm_start_record:
        # The imported original checkpoint owns its own initialization provenance.
        # Record the effective hash of the transferred state below.
        post_normalization_hash = None
    scheduler_type = (GrowthAwareExtractionScheduler if cfg.get("rankone", {}).get(
        "strategy") == "adaptive_growth" else ExtractionScheduler)
    scheduler = (EventScheduler(cfg["rankone"], model) if use_spectrum else SubspaceScheduler(cfg["rankone"], model) if use_core else
                 scheduler_type(cfg["rankone"], model)) if use_rankone else None
    if cfg.get("dense_dynamics"):
        from dense_dynamics import DenseDynamicsObserver
        scheduler = DenseDynamicsObserver(cfg['dense_dynamics'], model)
    if cfg.get('multi_extract'):scheduler=MultiScheduler(cfg['multi_extract'],model)
    corpus_args = (cfg["data"]["manifest"], model.cfg.max_seq_len, model.cfg.vocab_size)
    oracle = cfg["model"].get("hier_qo_experts", {})
    if oracle.get("enabled") and oracle.get("router_mode") == "oracle":
        if cfg.get("suffix_sampler"):
            raise ValueError("oracle sidecars require deterministic sequential sequence IDs")
        if not cfg["data"].get("family_ids"):
            raise ValueError("oracle training requires data.family_ids with train/val integer .npy sidecars")
        corpus = FamilyLabeledCorpus(*corpus_args, cfg["data"]["family_ids"])
    else:
        corpus = BinaryTokenCorpus(*corpus_args)
    micro, accumulation = int(cfg["training"]["micro_batch_size"]), int(cfg["training"]["grad_accum_steps"])
    token_continuation = dict(cfg.get("token_continuation", {}))
    if token_continuation.get("enabled", False):
        corpus.train_sequence_offset = int(token_continuation["train_sequence_offset"])
    sampler_contract=None
    if cfg.get('suffix_sampler'):
        from group_lr import PairedSuffixCorpus
        corpus=PairedSuffixCorpus(cfg['data']['manifest'],model.cfg.max_seq_len,model.cfg.vocab_size,cfg['suffix_sampler'],micro,accumulation,world)
        sampler_contract=corpus.sampler_contract
    data_contract = corpus.contract(micro, accumulation, world)
    if token_continuation.get("enabled", False):
        data_contract.update(
            training_token_offset=int(token_continuation["training_token_offset"]),
            train_sequence_offset=int(token_continuation["train_sequence_offset"]),
            reference_step_offset=int(token_continuation["reference_step_offset"]),
            reference_step_scale=int(token_continuation["reference_step_scale"]),
        )
    if cfg.get("experiment_contract"):
        data_contract["experiment_contract"] = cfg["experiment_contract"]
    max_steps = int(cfg["training"]["max_steps"])
    budget_steps=min(max_steps,int(cfg['run'].get('end_step',max_steps)))
    training_token_offset = int(data_contract.get("training_token_offset", 0))
    reference_step_offset = int(data_contract.get("reference_step_offset", 0))
    reference_step_scale = int(data_contract.get("reference_step_scale", 1))
    tokens_seen_at = lambda completed: training_token_offset + completed * data_contract["tokens_per_optimizer_step"]
    reference_step_at = lambda completed: reference_step_offset + completed * reference_step_scale
    if tokens_seen_at(budget_steps) > data_contract["usable_train_tokens"]:
        raise RuntimeError("configured token budget exceeds the sequential corpus")
    # Keep serialized RNG states on CPU. Model.load_state_dict and
    # optimizer.load_state_dict move parameter-associated tensors to the
    # destination device, while torch.set_rng_state requires a CPU ByteTensor.
    payload = torch.load(resume_path, map_location="cpu", weights_only=False) if resume_path else None
    continuation_metadata=None
    if payload and payload.get('continuation_metadata'):
        from continuation import validate,contract
        continuation_metadata=dict(validate(cfg,payload))
        continuation_metadata['allowed_contracts']=[contract(cfg)]
    elapsed_offset=float(payload.get('active_elapsed_seconds',0.)) if payload and not payload.get('fork_reset_optimizer',False) else 0.
    active_elapsed=lambda:elapsed_offset+time.perf_counter()-process_started
    if payload:
        if (has_architecture or has_a0_moe) and payload.get("architecture") != checkpoint_architecture(cfg):
            raise ValueError("resume architecture differs from checkpoint; use backbone_checkpoint for adaptation")
        if not (has_architecture or has_a0_moe) and payload.get("architecture"):
            raise ValueError("resume requires the checkpoint architecture")
        if not payload.get('fork_reset_optimizer',False) and payload.get('sampler_contract')!=sampler_contract:raise RuntimeError('resume sampler contract changed')
        if payload["world_size"] != world or payload["data_contract"] != data_contract:
            raise RuntimeError("checkpoint data/distributed contract mismatch")
        if use_rankone:
            prepare_rank_shapes(model, payload["rankone_ranks"],payload.get('rankone_blocks'))
        model.load_state_dict(payload["model"])
        if "architecture_state_sha256" in payload and tensor_state_hash(model.state_dict()) != payload["architecture_state_sha256"]:
            raise RuntimeError("restored parameter/buffer hash differs from checkpoint")
        if scheduler is not None and payload.get("scheduler") is not None:
            if cfg.get('group_lr_study') and payload.get('fork_reset_optimizer',False):scheduler.bootstrap_fork(payload['scheduler'],model)
            else:scheduler.load_state_dict(payload["scheduler"])
    events: list[dict[str, Any]] = list(payload.get("extraction_events", [])) if payload else []
    initial = None
    if use_rankone and not payload and bool(cfg["rankone"].get("step0_check", True)):
        initial = spectral_check(model, 0, float(cfg["rankone"]["threshold_tolerance"]),
                                 reason="step0_exact",
                                 extraction_mode=str(cfg["rankone"].get(
                                     "exact_extraction_mode", "sequential")),
                                 threshold_multiplier=float(cfg["rankone"].get(
                                     "extraction_threshold_multiplier", 1.0)))
        events.extend(initial.events)
    initial_hash = effective_hash(model)
    opt_cfg = {**cfg["optimizer"], "max_steps": max_steps}
    if payload and payload.get('lr_scheduler') and not payload.get('fork_reset_optimizer',False):
        saved=payload['lr_scheduler']
        expected={k:opt_cfg[k] for k in ['lr','warmup_steps','min_lr_ratio','max_steps']}
        if 'schedule_steps' in opt_cfg:expected['schedule_steps']=opt_cfg['schedule_steps']
        if saved['completed_steps']!=payload['step'] or saved['config']!=expected:
            raise RuntimeError('checkpoint learning-rate schedule changed')
    run_end_step = min(max_steps, int(cfg["run"].get("end_step", max_steps)))
    if use_rankone:
        optimizer = (BlockAdamW if use_blocks else SpectrumAdamW if use_spectrum else CoreAdamW if use_core else GeometryAdamW)(model, float(opt_cfg["lr"]),
                                  (float(opt_cfg["beta1"]), float(opt_cfg["beta2"])),
                                  float(opt_cfg["eps"]), float(opt_cfg["weight_decay"]),
                                  str(cfg["rankone"].get("geometry_step_mode", "interleaved")))
        if use_spectrum:
            optimizer.policy = cfg['rankone']['spectral_mechanism']['policy']
        if use_blocks:optimizer.policy=cfg['multi_extract']['policy']
        if use_blocks and cfg.get('block_lr_study'):optimizer.scale_unextracted=True
        if use_blocks and cfg.get('group_lr_study'):optimizer.record_effective_updates=True
    else:
        optimizer = ordinary_optimizer(model, opt_cfg)
    if cfg.get('group_lr_study'):
        optimizer.lr_contract=dict(groups={key:cfg['rankone'].get(key) for key in ['residual_lr','direction_lr','core_lr']} if use_rankone else cfg['optimizer']['decoder_matrix_lr'],
            optimizer=cfg['optimizer'],max_steps=max_steps,version=1)
    if cfg.get('multi_extract'):scheduler.optimizer=optimizer
    if payload:
        if not payload.get("fork_reset_optimizer", False):
            optimizer.load_state_dict(payload["optimizer"])
        if continuation_metadata:optimizer.continuation_metadata=continuation_metadata
        identity=payload.get('rankone_identity',{})
        optimizer.identity_tracked_since=int(identity.get('tracked_since_step',payload['step']))
        optimizer.identity_prefix_verified=bool(identity.get('prefix_verified',False))
        for name,module in rankone_modules(model):module.qr_repairs=int(identity.get('qr_repairs',{}).get(name,0))
        restore_rng(payload["rng_states"][rank])
        if payload.get('fork_reset_optimizer',False) and cfg.get('group_lr_study') and cfg.get('suffix_sampler'):
            paired_seed=int(cfg['suffix_sampler']['seed'])+rank
            torch.manual_seed(paired_seed);np.random.seed(paired_seed);random.seed(paired_seed)
            if device.type=='cuda':torch.cuda.manual_seed(paired_seed)
    start_step = int(payload["step"]) if payload else 0
    if run_end_step <= start_step:
        raise ValueError("run end step must be after resumed checkpoint")
    ddp_options = dict(device_ids=[local] if device.type == "cuda" else None, broadcast_buffers=True,
                       find_unused_parameters=has_architecture or has_a0_moe or bool(cfg['rankone'].get('find_unused_parameters', False)))
    train_model: torch.nn.Module = DDP(model, **ddp_options) if is_distributed() else model
    dtype = torch.bfloat16 if cfg["run"]["dtype"] == "bfloat16" else torch.float16
    track_metrics = has_architecture or bool(cfg["training"].get("architecture_metrics", False))
    registry = component_registry(cfg) if track_metrics else {}
    cpu_bf16 = device.type == "cpu" and dtype == torch.bfloat16 and track_metrics
    amp = (lambda: torch.autocast(device.type, dtype=dtype)) if device.type == "cuda" or cpu_bf16 else contextlib.nullcontext
    out_dir = Path(cfg["run"]["out_dir"])
    control_cfg = cfg.get("control", {})
    stop_file = Path(control_cfg.get("stop_file", out_dir / "STOP"))
    signal_stop = False

    def request_signal_stop(signum, frame):
        nonlocal signal_stop
        signal_stop = True

    signal.signal(signal.SIGTERM, request_signal_stop)
    signal.signal(signal.SIGINT, request_signal_stop)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        if payload is None:
            (out_dir / "resolved_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
            manifest = {"setting": cfg["run"]["setting"], "scope": scope, "scope_count": len(scope),
                        "shared_dense_initial_parameter_sha256": source_initial_hash,
                        "post_normalization_parameter_sha256": post_normalization_hash,
                        "shared_initial_state": initial_state_path,
                        "backbone_warm_start": warm_start_record,
                        "loss_component_registry": registry,
                        "initial_effective_parameter_sha256": initial_hash, "data_contract": data_contract,
                        "spectral_normalization": normalization_cfg,
                        "tied_embedding_lm_head": model.lm_head_weight is model.embed_tokens.weight,
                        "rankone_amplitude": expert_scale_mode if use_rankone else None,
                        "expert_scale_mode": expert_scale_mode if use_rankone else None,
                        "rankone_target_suffixes": list(configured_suffixes) if use_rankone else None,
                        "extraction_strategy": cfg["rankone"].get("strategy") if use_rankone else None,
                        "extraction_threshold_multiplier": cfg["rankone"].get(
                            "extraction_threshold_multiplier", 1.0) if use_rankone else None,
                        "direction_stability": cfg["rankone"].get(
                            "direction_stability") if use_rankone else None,
                        "expert_mutual_orthogonality": expert_mutual_orthogonality if use_rankone else None,
                        "cosine_alpha": "exp(log_alpha), init=sqrt(hidden_size), fp32, no weight decay"
                            if model.cfg.head_type == "cosine" else None}
            (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            if normalization_records:
                (out_dir / "normalization.json").write_text(
                    json.dumps(normalization_records, indent=2) + "\n"
                )
        else:
            if not (out_dir / "manifest.json").is_file():
                if not bool(cfg["run"].get("allow_new_resume_dir", False)):
                    raise RuntimeError("resume output directory is missing its original manifest")
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "resolved_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
                fork_manifest = {
                    "setting": cfg["run"]["setting"], "scope": scope,
                    "scope_count": len(scope), "data_contract": data_contract,
                    "forked_from_checkpoint": str(Path(resume_path).resolve()),
                    "forked_from_step": int(payload["step"]),
                    "initial_effective_parameter_sha256": initial_hash,
                    "restored_model_state_sha256": tensor_state_hash(model.state_dict()),
                    "model": cfg["model"],
                    "spectral_normalization": normalization_cfg,
                    "tied_embedding_lm_head": model.lm_head_weight is model.embed_tokens.weight,
                    "rankone_forward_mode": rankone_forward_mode,
                    "expert_mutual_orthogonality": expert_mutual_orthogonality,
                    "expert_scale_mode": expert_scale_mode,
                    "rankone_target_suffixes": list(configured_suffixes),
                    "extraction_strategy": cfg["rankone"].get("strategy"),
                    "extraction_threshold_multiplier": cfg["rankone"].get(
                        "extraction_threshold_multiplier", 1.0),
                    "direction_stability": cfg["rankone"].get("direction_stability"),
                    "geometry_step_mode": str(cfg["rankone"].get(
                        "geometry_step_mode", "interleaved")),
                    "fork_optimizer_reset": bool(payload.get("fork_reset_optimizer", False)),
                    "amplitude_mode": cfg["rankone"].get("amplitude_mode"),
                    "subspace_settings": cfg["rankone"].get("subspace"),
                    "decoder_matrix_lr_target_names": sorted(optimizer.target_names)
                        if isinstance(optimizer, DecoderMatrixAdamW) else None,
                }
                (out_dir / "manifest.json").write_text(json.dumps(fork_manifest, indent=2) + "\n")
            resume_record = {"checkpoint": str(Path(resume_path).resolve()),
                             "resumed_from_step": int(payload["step"]), "config": cfg}
            (out_dir / "last_resume.json").write_text(json.dumps(resume_record, indent=2) + "\n")
        write_json_atomic(out_dir / "run_status.json", {
            "status": "running", "step": start_step, "pid": os.getpid(),
            "resumed": payload is not None, "stop_file": str(stop_file),
        })
    if is_distributed(): dist.barrier()
    history = out_dir / "history.jsonl"
    if rank == 0 and start_step == 0 and history.exists(): history.unlink()
    writer = open_tensorboard(out_dir, rank, start_step) if track_metrics else None
    monitor_cfg = cfg["model"].get("spectral_monitor", cfg.get("spectral_monitor", {}))
    monitor_every = int(monitor_cfg.get("interval", monitor_cfg.get("every", 100))) if monitor_cfg.get("enabled") else 0
    if monitor_cfg.get("enabled") and monitor_every <= 0:
        raise ValueError("spectral_monitor.interval must be positive")
    direction_tracer = DirectionReplayTracer(
        dict(cfg.get("direction_replay", {})), model, out_dir, rank, start_step
    )
    if bool(cfg["run"].get("audit_first_batch", False)):
        hashes_by_micro_step = []
        for audit_micro_step in range(accumulation):
            audit_x, audit_y, *audit_families = corpus.batch("train", start_step, audit_micro_step, rank,
                                                              micro, world, accumulation, device)
            digest = hashlib.sha256()
            digest.update(audit_x.cpu().contiguous().numpy().tobytes())
            digest.update(audit_y.cpu().contiguous().numpy().tobytes())
            for family in audit_families:
                digest.update(family.cpu().contiguous().numpy().tobytes())
            hashes = [None] * world
            if is_distributed():
                dist.all_gather_object(hashes, digest.hexdigest())
            else:
                hashes[0] = digest.hexdigest()
            hashes_by_micro_step.append(hashes)
        if rank == 0:
            write_json_atomic(out_dir / f"batch_audit_{start_step:08d}.json", {
                "step": start_step, "hashes_by_rank": hashes_by_micro_step[0],
                "hashes_by_micro_step_and_rank": hashes_by_micro_step,
                "training_tokens_seen": tokens_seen_at(start_step),
                "reference_step": reference_step_at(start_step),
            })
        del audit_x, audit_y
    if initial is not None:
        for row in initial.events + initial.checks:
            append_jsonl(history, row, rank)
    direction_tracer.observe(model, start_step, "resume")
    if cfg.get('dense_dynamics') or cfg.get('multi_extract'):
        for row in scheduler.run(model, start_step).checks:
            append_jsonl(history, row, rank)
    eval_row = evaluate(model, corpus, int(cfg["evaluation"]["batches"]),
                        int(cfg["evaluation"]["micro_batch_size"]), rank, world, device, amp,
                        architecture_step=start_step if has_architecture else None)
    append_jsonl(history, {"event": "evaluation", "step": start_step,
                           "active_elapsed_seconds": active_elapsed(),
                           "training_tokens_seen": tokens_seen_at(start_step),
                           "reference_step": reference_step_at(start_step), **eval_row,
                           "alpha": None if model.log_alpha is None else float(model.log_alpha.exp())}, rank)
    model.train()
    if use_rankone and cfg["rankone"].get("audit_boundaries", False):
        audit_boundary(model, start_step, history, rank)
    last = time.perf_counter()
    last_log_step = start_step
    paused = False
    final_step = start_step
    interval_ce = torch.zeros((), device=device, dtype=torch.float64)
    interval_count = 0
    diagnostic_interval = int(cfg.get("diagnostics", {}).get("every", 0))
    diagnostics = None
    if diagnostic_interval > 0 and rank == 0:
        probe_x = corpus.batch("val", 0, 0, 0, 1, 1, 1, device)[0]
        diagnostics = UpdateDiagnostics(model, probe_x[:, :16], amp)
    for step in range(start_step, run_end_step):
        profile_due=bool(cfg.get('multi_extract') or cfg.get('block_lr_study')) and (step+1)%32==0
        if profile_due and device.type=='cuda':torch.cuda.synchronize()
        phase_start=time.perf_counter()
        lr = lr_at(reference_step_at(step), opt_cfg)
        if use_rankone:
            optimizer.defaults["lr"] = lr
            residual_cfg = cfg["rankone"].get("residual_lr", {})
            target_multiplier = float(residual_cfg.get("multiplier", 1.0))
            if target_multiplier < 1.0 and not cfg.get('group_lr_study'):
                raise ValueError("residual LR multiplier must be at least one")
            ramp_start = int(residual_cfg.get("start_step", 0))
            ramp_steps = max(1, int(residual_cfg.get("ramp_steps", 1)))
            fraction = min(1.0, max(0.0, (step - ramp_start + 1) / ramp_steps))
            optimizer.defaults["residual_lr_multiplier"] = 1.0 + (target_multiplier - 1.0) * fraction
            direction_cfg = cfg["rankone"].get("direction_lr", {})
            direction_target = float(direction_cfg.get("multiplier", 1.0))
            if not math.isfinite(direction_target) or direction_target<0 or (direction_target>1 and not cfg.get('group_lr_study')):
                raise ValueError("direction LR multiplier must be finite and within [0,1]")
            direction_fraction = min(1.0, max(0.0, (step - int(direction_cfg.get(
                "start_step", 0)) + 1) / max(1, int(direction_cfg.get("ramp_steps", 64)))))
            optimizer.defaults["direction_lr_multiplier"] = 1.0 + (direction_target - 1.0) * direction_fraction
            if cfg.get('group_lr_study'):
                from group_lr import multiplier
                optimizer.defaults['residual_lr_multiplier']=multiplier(step,residual_cfg)
                optimizer.defaults['direction_lr_multiplier']=multiplier(step,direction_cfg,allow_zero=True)
                optimizer.defaults['core_lr_multiplier']=multiplier(step,cfg['rankone']['core_lr'])
        else:
            for group in optimizer.param_groups: group["lr"] = lr
            if isinstance(optimizer, DecoderMatrixAdamW):
                optimizer.matrix_lr_multiplier = ramp_multiplier(step, opt_cfg["decoder_matrix_lr"])
        optimizer.zero_grad(set_to_none=True)
        ce_sum = torch.zeros((), device=device)
        step_metrics = UpdateMetrics(device) if track_metrics else None
        monitor_values = None
        for micro_step in range(accumulation):
            x, y, *families = corpus.batch("train", step, micro_step, rank, micro, world, accumulation, device)
            sync = train_model.no_sync() if is_distributed() and micro_step + 1 < accumulation else contextlib.nullcontext()
            with sync:
                with amp():
                    record = bool(monitor_every and (step + 1) % monitor_every == 0
                                  and rank == 0 and micro_step == accumulation - 1)
                    if has_architecture or monitor_every:
                        logits, raw, metrics = train_model(x, family_id=families[0] if families else None,
                                                           step=step, return_details=True, monitor=record)
                        if record:
                            monitor_values = metrics
                    else:
                        logits, raw = train_model(x), {}
                    if track_metrics:
                        raw = {name: value for name, value in raw.items() if registry[name]["recorded"]}
                    objective, lm_loss, weighted = architecture_objective(logits, y, raw, cfg)
                    loss = objective / accumulation
                loss.backward()
            ce_sum += lm_loss.detach() / accumulation
            if step_metrics is not None:
                step_metrics.add(y, lm_loss, objective, raw, weighted)
        if step_metrics is not None:
            valid_targets, metric_values = step_metrics.reduce(data_contract["tokens_per_optimizer_step"])
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(opt_cfg["grad_clip"]),
            error_if_nonfinite=False)
        if cfg["training"].get("fail_on_nonfinite", False):
            bad = (~torch.isfinite(ce_sum) | ~torch.isfinite(grad_norm)).to(torch.int32)
            if step_metrics is not None and not math.isfinite(metric_values["train_total_loss"]):
                bad.fill_(1)
            if is_distributed(): dist.all_reduce(bad, op=dist.ReduceOp.MAX)
            if bool(bad.item()):
                append_jsonl(history, {"event": "nonfinite", "step": step + 1,
                    "train_nll": float(ce_sum), "grad_norm": float(grad_norm),
                    "learning_rate": lr, "active_elapsed_seconds": active_elapsed()}, rank)
                if rank == 0:
                    write_json_atomic(out_dir / "run_status.json", {
                        "status": "failed", "reason": "nonfinite", "step": step + 1})
                raise FloatingPointError("nonfinite loss or gradient; optimizer update not applied")
        diagnostic_due = diagnostics is not None and (step + 1) % diagnostic_interval == 0
        if diagnostic_due:
            diagnostics.before()
        if profile_due and device.type=='cuda':torch.cuda.synchronize()
        backward_done=time.perf_counter()
        dense_before={n:p.detach().clone() for n,p in model.named_parameters() if n in optimizer.target_names} if profile_due and cfg.get('block_lr_study') and not use_rankone and rank==0 else {}
        if use_blocks:optimizer.record_updates=profile_due and bool(cfg.get('block_lr_study'))
        optimizer.step()
        if has_a0_moe:
            from a0_moe import update_load_bias
            update_load_bias(model)
        direction_tracer.observe(model, step + 1, "pre_extraction")
        if profile_due:
            if device.type=='cuda':torch.cuda.synchronize()
            if dense_before:
                optimizer.last_updates={n:dict(relative=float((p-dense_before[n]).norm()/dense_before[n].norm().clamp_min(1e-30)),absolute=float((p-dense_before[n]).norm())) for n,p in model.named_parameters() if n in dense_before}
            append_jsonl(history,dict(event='training_stage_profile',step=step+1,
                forward_backward_seconds=backward_done-phase_start,optimizer_seconds=time.perf_counter()-backward_done,
                optimizer_stages=getattr(optimizer,'last_profile',{}),retraction=getattr(optimizer,'last_retraction',{}),
                effective_weight_updates=getattr(optimizer,'last_effective_updates',{}),
                update_diagnostics_seconds=getattr(optimizer,'last_update_diagnostics_seconds',0.),
                parameter_updates=getattr(optimizer,'last_updates',{})),rank)
            if cfg.get('block_lr_study') and not use_rankone and rank==0:
                for name,p in model.named_parameters():
                    if name in optimizer.target_names:
                        sigma=float(torch.linalg.svdvals(p.detach().cpu().double())[0])
                        append_jsonl(history,dict(event='dense_spectral_observation',step=step+1,module=name[:-7],effective_weight_norm=sigma),rank)
        if diagnostic_due:
            for row in diagnostics.after(step + 1, grad_norm):
                append_jsonl(history, row, rank)
        interval_ce += ce_sum.double()
        interval_count += 1
        completed = step + 1
        final_step = completed
        if step_metrics is not None:
            step_metrics.write(writer, metric_values, valid_targets, completed, tokens_seen_at(completed), lr)
            append_jsonl(history, {"event": "update_metrics", "step": completed,
                                   "training_tokens_seen": tokens_seen_at(completed),
                                   "valid_targets": valid_targets, **metric_values}, rank)
        if monitor_values is not None:
            append_jsonl(history, {"event": "spectral_monitor", "step": completed,
                                   "training_tokens_seen": tokens_seen_at(completed),
                                   "sample": "rank0_last_microbatch_pre_update", **monitor_values}, rank)
        if use_rankone:
            if isinstance(scheduler, GrowthAwareExtractionScheduler):
                scheduler.set_learning_rate(lr, optimizer.defaults["residual_lr_multiplier"],
                                            target_multiplier)
            result = scheduler.run(model, completed, float(cfg["rankone"]["threshold_tolerance"]))
            if result.changed:
                state_changes=optimizer.on_extraction(result.replacements)
                if state_changes:
                    result.checks.append(dict(event='optimizer_state_audit',step=completed,matrices=state_changes))
            events.extend(result.events)
            for event in result.events + result.checks:
                event.setdefault("training_tokens_seen", tokens_seen_at(completed))
                event.setdefault("reference_step", reference_step_at(completed))
            for event in result.events + result.checks:
                append_jsonl(history, event, rank)
            target_extractions = [
                event for event in result.events
                if event.get("module") in getattr(direction_tracer, "module_names", ())
            ]
            if target_extractions:
                direction_tracer.observe(
                    model, completed, "post_extraction", force=True,
                    extraction_events=target_extractions,
                )
            if result.changed:
                if is_distributed():
                    del train_model
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    dist.barrier()
                    train_model = DDP(model, **ddp_options)
        elif cfg.get('dense_dynamics') or cfg.get('multi_extract'):
            result=scheduler.run(model,completed)
            events.extend(result.events)
            for row in result.events+result.checks:
                append_jsonl(history, row, rank)
        stop_requested = signal_stop or (rank == 0 and stop_file.exists())
        if args.stop_after_step is not None and completed >= args.stop_after_step:
            stop_requested = True
        stop_tensor = torch.tensor(int(stop_requested), device=device, dtype=torch.int32)
        if is_distributed():
            dist.all_reduce(stop_tensor, op=dist.ReduceOp.MAX)
        stopping = (bool(stop_tensor.item()) and completed < run_end_step) or (bool(cfg['run'].get('pause_at_end',False)) and completed==run_end_step)
        checkpoint_due = (completed % int(cfg["run"]["checkpoint_every"]) == 0
                          or completed in cfg['run'].get('checkpoint_steps',[])
                          or completed == run_end_step) and not stopping
        if (completed % int(cfg["run"]["log_every"]) == 0 or completed == 1
                or checkpoint_due or stopping):
            stats = torch.stack(((interval_ce / interval_count).float(), grad_norm.float()))
            if is_distributed(): dist.all_reduce(stats)
            stats /= world
            memory_stats={}
            if device.type=='cuda':
                memory=torch.tensor([torch.cuda.memory_allocated(),torch.cuda.memory_reserved(),
                    torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()],device=device,dtype=torch.float64)
                if is_distributed():dist.all_reduce(memory,op=dist.ReduceOp.MAX)
                memory_stats=dict(zip(['max_rank_allocated_gib','max_rank_reserved_gib',
                    'max_rank_peak_allocated_gib','max_rank_peak_reserved_gib'],(memory/2**30).tolist()))
            now = time.perf_counter()
            interval_steps = completed - last_log_step
            append_jsonl(history, {"event": "train", "step": completed, "train_nll": float(stats[0]), **memory_stats,
                                   "active_elapsed_seconds": active_elapsed(),
                                   "grad_norm": float(stats[1]), "learning_rate": lr,
                                   "decoder_matrix_lr_multiplier": optimizer.matrix_lr_multiplier
                                       if isinstance(optimizer, DecoderMatrixAdamW) else None,
                                   "tokens_per_second": data_contract["tokens_per_optimizer_step"] * interval_steps / (now - last),
                                   "log_interval_steps": interval_steps,
                                   "log_interval_seconds": now - last,
                                   "training_tokens_seen": tokens_seen_at(completed),
                                   "reference_step": reference_step_at(completed),
                                   "loss_interval_tokens": interval_count * data_contract["tokens_per_optimizer_step"],
                                   "loss_aggregation": "all_tokens_since_previous_train_record",
                                   "residual_lr_multiplier": float(optimizer.defaults.get(
                                       "residual_lr_multiplier", 1.0)) if use_rankone else None,
                                   "direction_lr_multiplier": float(optimizer.defaults.get(
                                       "direction_lr_multiplier", 1.0)) if use_rankone else None,
                                   "core_lr_multiplier":float(optimizer.defaults.get('core_lr_multiplier',1.)) if use_rankone else None,
                                   "alpha": None if model.log_alpha is None else float(model.log_alpha.exp())}, rank)
            last = now
            last_log_step = completed
            interval_ce.zero_()
            interval_count = 0
        if (completed % int(cfg["run"]["eval_every"]) == 0 or completed == run_end_step
                or completed in cfg["evaluation"].get("steps", [])):
            row = evaluate(model, corpus, int(cfg["evaluation"]["batches"]),
                           int(cfg["evaluation"]["micro_batch_size"]), rank, world, device, amp,
                           architecture_step=completed if has_architecture else None)
            append_jsonl(history, {"event": "evaluation", "step": completed,
                                   "active_elapsed_seconds": active_elapsed(),
                                   "training_tokens_seen": tokens_seen_at(completed),
                                   "reference_step": reference_step_at(completed), **row}, rank)
            if cfg["training"].get("fail_on_nonfinite", False) and not math.isfinite(row["validation_nll"]):
                append_jsonl(history, {"event": "nonfinite", "step": completed, "phase": "evaluation"}, rank)
                if rank == 0:
                    write_json_atomic(out_dir / "run_status.json", {"status": "failed", "reason": "nonfinite", "step": completed})
                raise FloatingPointError("nonfinite validation NLL")
            if completed == run_end_step and cfg["evaluation"].get("final_holdout", False):
                holdout = evaluate(model, corpus, int(cfg["evaluation"]["batches"]),
                    int(cfg["evaluation"]["micro_batch_size"]), rank, world, device, amp,
                    batch_offset=int(cfg["evaluation"]["batches"]),
                    architecture_step=completed if has_architecture else None)
                append_jsonl(history, {"event": "holdout_evaluation", "step": completed,
                    "training_tokens_seen": tokens_seen_at(completed),
                    "reference_step": reference_step_at(completed), **holdout}, rank)
            if completed==run_end_step and cfg['evaluation'].get('final_test'):
                test_cfg=cfg['evaluation']['final_test']
                test=evaluate(model,corpus,int(test_cfg['batches']),int(cfg['evaluation']['micro_batch_size']),rank,world,device,amp,batch_offset=int(test_cfg['batch_offset']),architecture_step=completed if has_architecture else None)
                append_jsonl(history,dict(event='final_test_evaluation',step=completed,
                    training_tokens_seen=tokens_seen_at(completed),
                    reference_step=reference_step_at(completed),**test),rank)
        if checkpoint_due:
            if completed == run_end_step and use_rankone and cfg["rankone"].get("audit_boundaries", False):
                audit_boundary(model, completed, history, rank)
            checkpoint_path = out_dir / f"checkpoint_{completed:08d}.pt"
            save_checkpoint(checkpoint_path, model, optimizer,
                            completed, rank, world, data_contract, events, scheduler,active_elapsed_seconds=active_elapsed(),sampler_contract=sampler_contract,lr_schedule=opt_cfg)
            if rank == 0:
                write_json_atomic(out_dir / "latest_checkpoint.json", {
                    "step": completed, "path": str(checkpoint_path.resolve()), "kind": "periodic"
                })
                keep = int(cfg["run"].get("keep_last_checkpoints", 0))
                if keep:
                    periodic = sorted(out_dir.glob("checkpoint_[0-9]*.pt"))
                    for old in periodic[:-keep]: old.unlink()

        if stopping:
            paused = True
            pause_path = out_dir / f"checkpoint_paused_{completed:08d}.pt"
            append_jsonl(history, {"event": "stop_requested", "step": completed,
                                   "checkpoint": str(pause_path.resolve())}, rank)
            save_checkpoint(pause_path, model, optimizer, completed, rank, world,
                            data_contract, events, scheduler,active_elapsed_seconds=active_elapsed(),sampler_contract=sampler_contract,lr_schedule=opt_cfg)
            if rank == 0:
                write_json_atomic(out_dir / "latest_checkpoint.json", {
                    "step": completed, "path": str(pause_path.resolve()), "kind": "paused"
                })
                write_json_atomic(out_dir / "run_status.json", {
                    "status": "paused", "step": completed,
                    "checkpoint": str(pause_path.resolve()), "stop_file": str(stop_file),
                })
            break
    if rank == 0:
        if not paused:
            write_json_atomic(out_dir / "run_status.json", {
                "status": "complete", "step": final_step,
                "checkpoint": str((out_dir / f"checkpoint_{final_step:08d}.pt").resolve()),
            })
    if writer is not None:
        writer.close()
    if is_distributed(): dist.destroy_process_group()


if __name__ == "__main__":
    main()

