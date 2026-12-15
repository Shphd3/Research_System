"""Execute the native A0 data contract with RankOne detail attention."""
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist

from a0_formal import emit, evaluate, import_native, norm, optimizers, sha, snapshot, wrap, write
from detail_model import RankOneDetailA0
from rankone import ExtractionScheduler, rankone_modules
from train import prepare_rank_shapes, setup


class ActiveLeavesScheduler(ExtractionScheduler):
    def __init__(self, cfg, model):
        super().__init__(cfg["rankone"], model)
        opt = cfg["detail_qk"]
        self.names = [f"layers.{layer}.self_attn.q_side.experts.{expert}"
                      for layer in model.detail_layers for expert in range(opt["groups"])]
        self.minimum = opt["min_leaf_tokens_per_window"]
        self.activity = dict.fromkeys(self.names, 0)
        self.window_counts = None

    def direction_probe_eligible(self, name):
        return name not in self.activity or self.activity[name] >= self.minimum

    def update(self, model, step, counts, tolerance):
        for name, count in zip(self.names, counts):
            self.activity[name] += count
        due = (step >= self.stability_phase_offset
               and (step - self.stability_phase_offset) % self.stability_interval == 0)
        self.window_counts = dict(self.activity) if due else None
        result = self.run(model, step, tolerance)
        if due:
            self.activity = dict.fromkeys(self.names, 0)
        return result

    def state_dict(self):
        return dict(super().state_dict(), leaf_token_counts=self.activity.copy())

    def load_state_dict(self, data):
        super().load_state_dict(data)
        self.activity = data["leaf_token_counts"].copy()


def write_metrics(writer, row, weights):
    step, tokens = row["step"], row["training_tokens_seen"]
    writer.add_scalar("tokens/train_lm_loss", row["train_nll"], tokens)
    writer.add_scalar("updates/train_lm_loss", row["train_nll"], step)
    writer.add_scalar("tokens/train_total_loss", row["total_loss"], tokens)
    writer.add_scalar("updates/learning_rate", row["learning_rate"], step)
    writer.add_scalar("progress/tokens_seen", tokens, step)
    writer.add_scalar("progress/optimizer_step", step, tokens)
    writer.add_scalar("progress/effective_tokens_per_update", row["valid_targets"], step)
    for name, weight in zip(("sae_reconstruction", "expert_balance"), weights):
        for axis, coordinate in (("tokens", tokens), ("updates", step)):
            writer.add_scalar(f"{axis}/loss_component/{name}_raw", row[name], coordinate)
            writer.add_scalar(f"{axis}/loss_component/{name}_weighted", weight * row[name], coordinate)


def frozen_eval(model, config, rank, device, step, tokens, out, cache):
    from paired_readout import CONTEXT, SEQUENCES, compare, load_eval, score

    if cache is None:
        cache = load_eval(config)
    world = dist.get_world_size() if dist.is_initialized() else 1
    if SEQUENCES % (2 * world) or cache[0].shape != (SEQUENCES * CONTEXT + 1,):
        raise ValueError("Frozen EVAL panel shape or GPU partition mismatch.")
    width = SEQUENCES // world
    was_training = model.training
    model.eval()
    before = [block.moe.load_bias.detach().clone() for block in model.blocks]
    local = score(model, *cache, device, rank*width, (rank+1)*width)
    if any(not torch.equal(old, block.moe.load_bias) for old, block in zip(before, model.blocks)):
        raise RuntimeError("Frozen EVAL modified an A0 load bias.")
    model.train(was_training)
    if world > 1:
        gathered = torch.empty((SEQUENCES, 11, 2), device=device, dtype=torch.float64)
        dist.all_gather_into_tensor(gathered, torch.from_numpy(local).to(device))
        values = gathered.cpu().numpy()
    else:
        values = local
    summed = values.sum(0)
    if not np.isfinite(summed).all() or summed[0, 1] != SEQUENCES*CONTEXT or (summed[:, 1] <= 0).any():
        raise FloatingPointError("Frozen EVAL has nonfinite values or invalid target counts.")
    result = dict(lm_loss=float(summed[0, 0]/summed[0, 1]), valid_tokens=int(summed[0, 1]),
                  bias_unchanged=True, bins=[dict(bin=j, nll=float(total/count), occurrences=int(count))
                                             for j,(total,count) in enumerate(summed[1:])])
    if rank != 0:
        return result, cache
    dest = out / "eval"
    dest.mkdir(parents=True, exist_ok=True)
    artifact = dest / f"positions_{step:06d}.npz"
    temporary = artifact.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, results=values, step=step, tokens=tokens)
    temporary.replace(artifact)
    result["position_artifact"] = str(artifact)
    match = next((row for row in read_rows(config["evaluation"]["paired_a0_eval"])
                  if row.get("tokens_seen") == tokens and row.get("valid_tokens") == result["valid_tokens"]
                  and row.get("bins") and all(a["occurrences"] == b["occurrences"]
                                           for a, b in zip(row["bins"], result["bins"]))), None)
    reference_boundary = config["a0_reference"]["native_contract"]["milestone_tokens"][0]
    if match and tokens < reference_boundary:
        result["paired_a0"] = {
            "optimizer_step": match["optimizer_step"], "overall_nll": match["lm_loss"],
            "lowest_frequency_nll": match["bins"][0]["nll"],
            "overall_delta_nll": result["lm_loss"] - match["lm_loss"],
            "lowest_frequency_delta_nll": result["bins"][0]["nll"] - match["bins"][0]["nll"],
            "lowest_frequency_occurrences": result["bins"][0]["occurrences"],
        }
        reference = Path(config["run"]["out_dir"]).parent / "receipts/a0_200_positions.npz"
        if tokens == 52_428_800 and reference.is_file():
            with np.load(reference) as baseline:
                if int(baseline["tokens"]) != tokens:
                    raise ValueError("First EVAL paired A0 checkpoint has the wrong training token count.")
                comparison = compare(values, baseline["results"])
            if not math.isclose(comparison[0]["a0_nll"], match["lm_loss"], abs_tol=1e-3):
                raise ValueError("Frozen A0 replay disagrees with the reference EVAL.")
            result["paired_bootstrap"] = comparison
    write(dest / f"eval_{step:06d}.json", dict(step=step, tokens=tokens, **result))
    return result, cache


def read_rows(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.endswith("\n"):
                yield json.loads(line)


def train(config, args):
    native_class, dataset_class, stream_class, fingerprint, next_limit = import_native(config)
    rank, world, _, device = setup("cuda")
    smoke = args.stop_after_step is not None and (
        args.stop_after_step <= 5 or (args.resume and args.stop_after_step == 6)
    )
    serial = world == 1 and smoke
    if world != config["distributed"]["world_size"] and not serial:
        raise RuntimeError("Production requires four physical ranks.")
    if world > 1:
        from rdma import require_rdma
        if "H100" not in torch.cuda.get_device_name(device) or "MIG" in torch.cuda.get_device_name(device):
            raise RuntimeError("Production requires full H100 devices.")
        require_rdma(device)

    out = Path(args.out_dir or config["run"]["out_dir"]).resolve()
    log = out / "history.jsonl"
    writer = None
    if rank == 0:
        from torch.utils.tensorboard import SummaryWriter
        out.mkdir(parents=True, exist_ok=True)
        if not args.resume and any(out.iterdir()):
            raise FileExistsError(out)
        segment = f"resume_{time.time_ns()}" if args.resume else ""
        writer = SummaryWriter(str(out / "tensorboard" / segment))
    if world > 1:
        dist.barrier()

    reference = config["a0_reference"]
    base = reference["native_contract"]
    identity = sha(args.config)
    native_receipt = reference["resolved_config"]
    if sha(native_receipt) != reference["resolved_sha256"] or sha(base["data_manifest_path"]) != base["data_manifest_sha256"]:
        raise ValueError("A0 recipe or data manifest hash changed.")
    if base != json.loads(Path(native_receipt).read_text())["config"]:
        raise ValueError("A0 native contract differs from its source.")
    initial = reference["initial_identity"]["path"]
    if rank == 0 and sha(initial) != reference["initial_identity"]["sha256"]:
        raise ValueError("A0 initial-state hash changed.")
    if world > 1:
        dist.barrier()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed = base["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    native = native_class(base["model"])
    ck = torch.load(initial, map_location="cpu", mmap=True, weights_only=False)
    if ck["model_config"] != base["model"] or ck["seed"] != seed:
        raise ValueError("Initial checkpoint contract mismatch.")
    native.load_state_dict(ck["model"], strict=True)
    del ck
    model = RankOneDetailA0(native, config).to(device)
    del native
    params = sum(p.numel() for p in model.parameters())
    config_digest = identity
    start = tokens = 0
    restored = None
    if args.resume:
        restored = torch.load(args.resume, map_location="cpu", mmap=True, weights_only=False)
        if restored["config_digest"] != config_digest or len(restored["workers"]) != world:
            raise ValueError("Resume recipe or worker topology changed.")
        prepare_rank_shapes(model, restored["ranks"])
        model.load_state_dict(restored["model"], strict=True)
        start, tokens = restored["step"], restored["tokens"]

    regular, geometry = optimizers(model, config)
    geometry.defaults["post_extraction_residual_lr_multiplier"] = config["optimizer"]["post_extraction_residual_lr_multiplier"]
    scheduler = ActiveLeavesScheduler(config, model)
    ddp = wrap(model, device, world)
    train_data = dataset_class(base["data_dir"], base["seq_len"], max_tokens=base["unique_data_tokens"])
    val_data = dataset_class(base["validation_dir"], base["seq_len"])
    lanes = list(range(4)) if serial else [rank]
    streams = []
    for lane in lanes:
        state = restored["workers"][rank]["lanes"][lane] if restored else {}
        stream = stream_class(train_data, base, lane, state.get("updates_in_epoch", 0), state.get("epoch", 0))
        if restored and stream.state() != state:
            raise RuntimeError("Data stream restoration failed.")
        streams.append(stream)
    if restored:
        regular.load_state_dict(restored["optimizer"])
        geometry.load_state_dict(restored["geometry"])
        scheduler.load_state_dict(restored["scheduler"])
        saved = restored["workers"][rank]
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state(saved["cuda"])
        np.random.set_state(saved["numpy"])
        random.setstate(saved["python"])
        del restored

    milestones = set(base["milestone_tokens"])
    cap = base["global_valid_tokens_per_update"]
    total_steps = sum(math.ceil((b-a)/cap) for a, b in zip((0, *base["milestone_tokens"]), base["milestone_tokens"]))
    if total_steps != base["max_steps"] or config["training"]["max_steps"] != total_steps:
        raise ValueError("50B step count and milestone mask schedule disagree.")
    reference_history = json.loads((Path(reference["source_dir"]) / "audit/dense10b_expected_fingerprints.json").read_text())
    last = min(args.stop_after_step or total_steps, total_steps)
    if last <= start:
        raise ValueError("The stopping boundary must be after the restored update.")
    if rank == 0:
        record = dict(event="start", time_utc=time.time(), parameters=params, physical_world=world,
                      device=torch.cuda.get_device_name(device), serial_real_data_smoke=serial,
                      config_sha256=identity, target_tokens=base["target_tokens"], start_step=start,
                      target_rankone_modules=model.target_names)
        emit(log, record)
        write(out / "run_status.json", dict(status="RUNNING", **record))
        write(out / "resolved_config.json", config)

    if not start:
        results = evaluate(model, val_data, lanes, config, device, world, 0)
        if rank == 0:
            emit(log, dict(event="validation", scope="A0_native_32_sequences", step=0, **results))
        if not smoke:
            snapshot(out / "initial_00000000.pt", model, regular, geometry, scheduler, config,
                     identity, 0, 0, streams, rank, world)

    options = config["detail_qk"]
    base_weights = (options["reconstruction_weight"], options["balance_weight"])
    cache = None
    for index in range(start, last):
        step = index + 1
        limit = next_limit(tokens, base["target_tokens"], milestones, cap)
        tick = time.monotonic()
        batches, sample_ids, masks = [], [], []
        for stream in streams:
            chunk, picked = stream.batches(config["training"]["micro_batch_size"], limit)
            batches.extend(chunk)
            sample_ids.extend(picked)
            masks.extend(targets.ne(-100).numpy() for _, targets in chunk)
        signature = None
        if index < len(reference_history):
            local_batch = (sample_ids, np.concatenate(masks))
            gathered = [local_batch] if serial else [None] * world
            if not serial:
                dist.all_gather_object(gathered, local_batch)
            sig, _, _, count = fingerprint([i for ids, _ in gathered for i in ids],
                                            np.concatenate([mask for _, mask in gathered]))
            if [sig, count, tokens + limit] != reference_history[index]:
                raise ValueError(f"Exact 50B A0 data fingerprint disagreement at step {step}.")
            signature = sig

        lr = base["learning_rate"] * min(1., index / base["warmup_steps"])
        for group in regular.param_groups:
            group["lr"] = lr
        geometry.defaults["lr"] = lr
        model.zero_grad(set_to_none=True)
        for block in model.layers:
            block.moe.begin_load_step()

        stats = torch.zeros(4 + len(scheduler.names), dtype=torch.float64, device=device)
        weights = (0., 0.) if index == 0 else base_weights
        for batch_index, (x, y) in enumerate(batches):
            sync = ddp.no_sync() if world > 1 and batch_index + 1 < len(batches) else contextlib.nullcontext()
            with sync:
                with torch.autocast("cuda", torch.bfloat16):
                    ce, count, reconstruction, balance, loads = ddp(x.to(device), y.to(device), index)
                    loss = (ce + weights[0] * reconstruction + weights[1] * balance) * (world / limit)
                loss.backward()
            stats[:4] += torch.stack((ce.detach(), count, reconstruction.detach(), balance.detach())).double()
            stats[4:] += loads.detach().double().flatten()
        if world > 1:
            dist.all_reduce(stats)
        if not stats.isfinite().all() or int(stats[1]) != limit:
            raise FloatingPointError(f"Invalid reduced loss or target count at step {step}.")
        if index == 0:
            gradients = {name: float(p.grad.float().norm())
                         for name, p in model.named_parameters() if name.endswith("q_side.encoder.weight")}
            if len(gradients) != len(model.detail_layers) or any(not math.isfinite(v) or v <= 0 for v in gradients.values()):
                raise FloatingPointError(f"Pure NTP router gradients are unusable: {gradients}")
            if rank == 0:
                emit(log, dict(event="first_step_gradients", step=1, pure_ntp=True, groups=gradients))
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), base["grad_clip"], error_if_nonfinite=True))
        regular.step()
        geometry.step()
        for block in model.layers:
            receipt = block.moe.end_load_step(base["model"]["load_bias_update_rate"])
            if int(receipt["valid_tokens"]) != limit:
                raise ValueError("Native FFN load-bias target count mismatch.")
        loads = [int(v) for v in stats[4:].tolist()]
        change = scheduler.update(model, step, loads, config["rankone"]["threshold_tolerance"])
        if change.changed:
            geometry.on_extraction(change.replacements)
            if world > 1:
                del ddp
                dist.barrier()
                ddp = wrap(model, device, world)
        tokens += limit
        torch.cuda.synchronize()
        memory = torch.tensor((time.monotonic() - tick, torch.cuda.max_memory_allocated(),
                               torch.cuda.max_memory_reserved()), device=device, dtype=torch.float64)
        if world > 1:
            dist.all_reduce(memory, op=dist.ReduceOp.MAX)
        if rank == 0:
            ce, _, reconstruction, balance = (float(v) / limit for v in stats[:4])
            row = dict(event="train", step=step, training_tokens_seen=tokens, valid_targets=limit, train_nll=ce,
                       sae_reconstruction=reconstruction, expert_balance=balance, grad_norm=grad, learning_rate=lr,
                       total_loss=ce + weights[0] * reconstruction + weights[1] * balance,
                       batch_mask_sha256=signature, tokens_per_second=limit / float(memory[0]),
                       peak_allocated_gib=float(memory[1])/2**30, peak_reserved_gib=float(memory[2])/2**30,
                       gpumem_gib=torch.cuda.get_device_properties(device).total_memory / 2**30,
                       attention_mix={str(l): float(model.layers[l].self_attn.mix_logit.detach().sigmoid())
                                      for l in model.detail_layers},
                       query_expert_counts=dict(zip(scheduler.names, loads)),
                       post_extraction_matrices=sum(m.rank > 0 for _, m in rankone_modules(model)))
            if step <= 20 or step % config["run"]["log_every"] == 0 or tokens in milestones:
                emit(log, row)
                write_metrics(writer, row, weights)
            write(out / "run_status.json", dict(status="RUNNING", **row))
            for event in change.events + change.checks:
                if event["event"] == "rankone_extraction":
                    module = model.get_submodule(event["module"])
                    event["next_update_residual_lr_multiplier"] = geometry.residual_lr_scale(module)
                emit(log, dict(event, training_tokens_seen=tokens))
            if scheduler.window_counts is not None:
                emit(log, dict(event="leaf_probe_window", step=step, counts=scheduler.window_counts))

        early_eval = step == config["evaluation"]["at_reference_stage_step"]
        milestone = tokens in milestones
        if early_eval or milestone or step % config["run"]["checkpoint_every"] == 0 or step == last:
            prefix = "milestone" if (early_eval or milestone) else "checkpoint"
            checkpoint = out / f"{prefix}_{step:08d}.pt"
            snapshot(checkpoint, model, regular, geometry, scheduler, config, identity, step, tokens, streams, rank, world)
            if rank == 0:
                for old in sorted(out.glob("checkpoint_*.pt"))[:-config["run"]["keep_last_checkpoints"]]:
                    old.unlink()
                    old.with_suffix(".json").unlink(missing_ok=True)

        if smoke and step == last:
            result = evaluate(model, val_data, lanes, config, device, world, step)
            if not math.isfinite(result["validation_nll"]):
                raise FloatingPointError("Smoke validation failed.")
            emit(log, dict(event="validation", scope="real_A0_smoke", step=step, training_tokens_seen=tokens, **result))
        elif early_eval or milestone or step % base["validation_every_updates"] == 0:
            if rank == 0:
                write(out / "run_status.json", dict(status="EVALUATING", **row))
            result, cache = frozen_eval(model, config, rank, device, step, tokens, out, cache)
            if rank == 0:
                emit(log, dict(event="validation", scope="full_frozen_EVAL", step=step, training_tokens_seen=tokens,
                               validation_nll=result["lm_loss"], **result))
                writer.add_scalar("tokens/eval_nll", result["lm_loss"], tokens)
                writer.add_scalar("tokens/eval_lowest_sae_frequency_nll", result["bins"][0]["nll"], tokens)
                writer.flush()
                if early_eval:
                    write(out / "first_eval_receipt.json", dict(status="PASS", training_tokens_seen=tokens,
                          step=step, validation=result, checkpoint=str(checkpoint)))
                write(out / "run_status.json", dict(status="RUNNING", **row))
        if tokens == base["target_tokens"]:
            break
    if rank == 0:
        writer.close()
        status = "SMOKE_PASS" if smoke else "COMPLETE" if tokens == base["target_tokens"] else "PAUSED"
        write(out / "run_status.json", dict(status=status, step=step, training_tokens_seen=tokens))
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir")
    parser.add_argument("--resume")
    parser.add_argument("--stop-after-step", type=int)
    args = parser.parse_args()
    train(json.loads(Path(args.config).read_text()), args)
