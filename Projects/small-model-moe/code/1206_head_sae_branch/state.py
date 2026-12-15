"""Checkpoint lineage and optimizer state migration for the two attention stages."""

import math
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F

from attention import LAYERS, channel_indices
from dense_sae.checkpoint import _validate_manifest, capture_rng_state, restore_rng_state
from dense_sae.distributed_context import ParallelContext
from rankone import ExtractionScheduler, GeometryAdamW, rankone_modules


def load_verified(path, rank, world, contract, expected_source_hash=None):
    path = Path(path)
    if rank == 0:
        import json
        raw = json.loads((path / "manifest.json").read_text())
        saved_world = raw["parallel"]["world_size"]
        expected_world = 4 if expected_source_hash is not None else world
        if saved_world != expected_world:
            raise ValueError(f"Checkpoint world size {saved_world}, expected {expected_world}.")
        manifest = _validate_manifest(path, parallel_context=ParallelContext(rank, saved_world))
        if expected_source_hash is not None:
            state_hash = next(f["sha256"] for f in manifest["files"] if f["path"] == "state.pt")
            if state_hash != expected_source_hash:
                raise ValueError("Parent weight/optimizer payload SHA-256 changed.")
    if dist.is_initialized():
        dist.barrier()
    source = torch.load(path / "state.pt", map_location="cpu", mmap=True, weights_only=False)
    extra = source["extra_training_state"]
    if extra["training_contract_sha256"] != contract:
        raise ValueError("Training contract mismatch on resume.")
    rng = torch.load(path / f"rng_rank_{rank:05d}.pt", map_location="cpu", weights_only=False)
    return source, rng


def restore_rank_rng(rng, rank, device):
    old_cuda = rng["torch_cuda"]
    if not old_cuda:
        raise ValueError("Checkpoint is missing the rank's CUDA RNG state.")
    expected = old_cuda[rank % len(old_cuda)]
    # A0 was saved with four visible devices. Restore its active logical rank
    # on the new local ordinal even when each node exposes only two devices.
    new_cuda = torch.cuda.get_rng_state_all()
    new_cuda[device.index] = expected
    restore_rng_state(dict(rng, torch_cuda=new_cuda))
    actual = capture_rng_state()
    assert torch.equal(actual["torch_cpu"], rng["torch_cpu"])
    assert torch.equal(actual["torch_cuda"][device.index], expected)
    assert actual["python"] == rng["python"]
    assert actual["numpy"][0] == rng["numpy"][0]
    np.testing.assert_array_equal(actual["numpy"][1], rng["numpy"][1])
    assert actual["numpy"][2:] == rng["numpy"][2:]


def names_in_a0_groups(model):
    return [[n for n, p in model.named_parameters() if p.ndim >= 2],
            [n for n, p in model.named_parameters() if p.ndim < 2]]


def native_optimizer_states(source, names):
    source_groups = source["optimizer"]["param_groups"]
    assert len(source_groups) == len(names) == 2
    state = source["optimizer"]["state"]
    result = {}
    for group, group_names in zip(source_groups, names):
        assert len(group["params"]) == len(group_names)
        for key, name in zip(group["params"], group_names):
            if key not in state:
                raise ValueError(f"A0 has no optimizer state for {name}.")
            result[name] = state[key]
    return result


class ActiveSlots:
    """Present only the used columns to the established GeometryAdamW routine."""

    def __init__(self, model):
        self.model = model

    def named_parameters(self):
        for name, module in rankone_modules(self.model):
            yield name + ".residual", module.residual
            if module.rank:
                for label, storage in (("u", module.left), ("v", module.right)):
                    view = storage[:, :module.rank].detach()
                    if storage.grad is not None:
                        view.grad = storage.grad[:, :module.rank].contiguous()
                    yield name + "." + label, view

    def parameters(self):
        for _, value in self.named_parameters():
            yield value

    def named_modules(self):
        return self.model.named_modules()

    def get_submodule(self, name):
        return self.model.get_submodule(name)


def extra_optimizers(model, native, branch, cut_step):
    view = ActiveSlots(model)
    special = {id(p) for _, module in rankone_modules(model) for p in module.parameters()}
    weights, norms, added = [], [], []
    for name, value in model.named_parameters():
        if id(value) in special:
            continue
        if ".attn.sae." in name or ".attn.experts." in name:
            added.append(value)
        elif value.ndim >= 2:
            weights.append(value)
        else:
            norms.append(value)
    lr = native["learning_rate"]
    wd = native["weight_decay"]
    adam = torch.optim.AdamW([
        dict(params=weights, weight_decay=wd), dict(params=norms, weight_decay=0.0),
        dict(params=added, weight_decay=wd),
    ], lr=lr, betas=tuple(native["betas"]), eps=native["epsilon"], fused=native["fused_optimizer"])

    def main_lr(step):
        return min(1.0, step / native["warmup_steps"])

    def added_lr(step):
        update = max(0, step + 1 - cut_step)
        return main_lr(step) * min(1.0, update / branch["detail_warmup_updates"])

    scheduler = torch.optim.lr_scheduler.LambdaLR(adam, [main_lr, main_lr, added_lr])
    geometry = GeometryAdamW(view, lr=lr, betas=tuple(native["betas"]),
                             eps=native["epsilon"], weight_decay=wd, step_mode="grouped")
    geometry.defaults["post_extraction_residual_lr_multiplier"] = branch["post_extraction_residual_lr_multiplier"]
    return adam, scheduler, geometry, ExtractionScheduler(branch["rankone"], model)


def migrate_optimizers(model, old, raw_scheduler, optimizer, scheduler, geometry, extras_horizon):
    kept = {id(p) for group in optimizer.param_groups[:2] for p in group["params"]}
    for name, p in model.named_parameters():
        if id(p) in kept and not any(name == f"blocks.{i}.attn.o.weight" for i in LAYERS):
            before = old[name]
            if before["exp_avg"].shape != p.shape or before["exp_avg_sq"].shape != p.shape:
                raise ValueError(f"Bad original optimizer state for {name}.")
            optimizer.state[p] = {k: t.to(p.device) for k, t in before.items()}
            continue
        if name.endswith((".attn.q.residual", ".attn.k.residual", ".attn.o.weight")):
            before_name = name.replace(".residual", ".weight")
            layer = int(name.split(".")[1])
            cut = channel_indices(layer, device="cpu")
            before = {}
            for key, value in old[before_name].items():
                if key == "step" or name.endswith(".attn.k.residual"):
                    before[key] = value.to(p.device)
                else:
                    axis = 1 if name.endswith(".attn.o.weight") else 0
                    before[key] = value.index_select(axis, cut).to(p.device)
            assert before["exp_avg"].shape == p.shape == before["exp_avg_sq"].shape
            if name.endswith(".residual"):
                geometry.state[name] = dict(
                    exp_avg=before["exp_avg"], exp_avg_sq=before["exp_avg_sq"],
                    age=before["step"].to(torch.int64),
                )
            else:
                optimizer.state[p] = before
    assert len(geometry.state) == 8
    assert not any(p in optimizer.state for p in optimizer.param_groups[2]["params"])
    base_lr = raw_scheduler["_last_lr"][0]
    rates = [*raw_scheduler["_last_lr"], base_lr / extras_horizon]
    for group, rate in zip(optimizer.param_groups, rates):
        group["lr"] = rate
    scheduler.load_state_dict(dict(raw_scheduler, _last_lr=rates,
        base_lrs=[*raw_scheduler["base_lrs"], raw_scheduler["base_lrs"][0]],
        lr_lambdas=[None, None, None]))


def extend_geometry_state(geometry, model, result):
    by_name = dict(rankone_modules(model))
    with torch.no_grad():
        for event in result.events:
            name = event["module"]
            if event["effective_weight_relative_fro_change"] > 1e-6:
                raise FloatingPointError(f"RankOne extraction moved the full matrix: {event}")
            module = by_name[name]
            for label, storage in (("u", module.left), ("v", module.right)):
                state = geometry.state.get(name + "." + label)
                if state is None:
                    continue
                for key in ("exp_avg", "exp_avg_sq"):
                    state[key] = torch.cat((state[key], storage.new_zeros(storage.size(0), 1)), dim=1)
                state["age"] = torch.cat((state["age"], state["age"].new_zeros(1)))
                assert state["age"].numel() == module.rank


@torch.inference_mode()
def readout_probe(model, input_ids, target_ids, mode):
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mode == "bf16"):
        h = model.forward_features(input_ids)[1]
        picked = torch.arange(0, h.size(1), max(1, h.size(1) // 8), device=h.device)
        logits = F.linear(h[:, picked], model.output_weight)
        target = target_ids[:, picked]
        nll = float(F.cross_entropy(logits.float().flatten(0, 1), target.flatten()))
    return logits.float().cpu(), nll


def cutover_probe(before, after):
    result = {}
    for mode, (logits, nll) in before.items():
        logits_after, nll_after = after[mode]
        relative = float((logits - logits_after).norm() / logits.norm().clamp_min(1e-30))
        delta = nll_after - nll
        assert math.isfinite(relative) and math.isfinite(delta)
        # FP32 verifies the algebra; BF16 paths use different GEMM dimensions.
        if relative > (1e-4 if mode == "fp32" else 0.015) or abs(delta) > (
            0.0001 if mode == "fp32" else 0.01
        ):
            raise RuntimeError(f"Physical cutover diverged: {mode}, {relative=}, {delta=}")
        result[mode] = dict(relative_logits_l2=relative, delta_nll=delta,
                            masked_nll=nll, compact_nll=nll_after)
    return result
