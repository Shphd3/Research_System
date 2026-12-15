"""Resume native A0, then train its compact per-head-SAE branch."""

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter

from attention import BASE_PARAMETERS, BranchA0, EXPERTS, HEADS, LAYERS, RETIRED, SIDE_PARAMETERS
from dense_sae.checkpoint import (
    PreemptionMonitor, _atomic_json_dump, resolve_checkpoint_path, save_training_checkpoint,
)
from dense_sae.data import BinaryTokenDataset
from dense_sae.data_contract import verify_frozen_training_view, verify_frozen_validation_view
from dense_sae.distributed_context import ParallelContext
from dense_sae.tokenizer_contract import fingerprint_tokenizer
from eval_panel import frozen_eval, load_panel
from moe_baseline.data_stream import DenseReferenceStream, global_fingerprint
from moe_baseline.token_policy import next_token_limit
from moe_baseline.train import append, digest, evaluate, json_digest, optimizer, seed_all, setup
from rankone import rankone_modules
from rdma import require_rdma
from route_policy import install_policy, read_policy
from state import (
    cutover_probe, extend_geometry_state, extra_optimizers, load_verified,
    migrate_optimizers, names_in_a0_groups, native_optimizer_states, readout_probe, restore_rank_rng,
)


def synchronize(world):
    if world > 1:
        dist.barrier()


def sum_all(value, world):
    if world > 1:
        dist.all_reduce(value)
    return value


def load_config(path, local):
    branch = json.loads(Path(path).read_text())
    root = Path(branch["a0_root"])
    frozen = json.loads((root / "runs/formal/resolved_config.json").read_text())
    native = frozen["config"]
    assert json_digest(native) == branch["a0_contract_sha256"] == frozen["contract_sha256"]
    assert native["world_size"] == 4 and native["global_valid_tokens_per_update"] == 262144
    assert native["target_tokens"] == 50_000_000_000 and branch["load_balance_weight"] == 0
    if local:
        branch = dict(branch, fade_updates=2, detail_warmup_updates=2,
                      first_frozen_eval_detail_updates=2)
    return branch, native, root


def setup_local():
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return 0, 1, torch.device("cuda", 0)


def sample_pair(path, device):
    from numpy import load
    raw = load(Path(path) / "EVAL_tokens.npy", mmap_mode="r")
    x = torch.tensor(raw[:512].copy(), device=device, dtype=torch.long).view(2, 256)
    y = torch.tensor(raw[1:513].copy(), device=device, dtype=torch.long).view(2, 256)
    return x, y


def load_stage(args, branch, native, root, rank, world, device, output, contract, policy):
    compact = args.stage == "detail"
    cut_step = branch["source_step"] + branch["fade_updates"]
    current = resolve_checkpoint_path(str(output)) if (output / "latest_checkpoint.json").is_file() else None
    policy_parent = policy is not None and current is None
    first_cutover = compact and current is None and not policy_parent
    original_source = not compact and current is None
    if current is not None:
        source_dir = current
    elif policy_parent:
        source_dir = Path(policy["parent_checkpoint"])
    elif compact:
        fade = Path(args.run_root) / "fade"
        if not (fade / "completion.json").is_file():
            raise RuntimeError("Fade has no completed endpoint.")
        completion = json.loads((fade / "completion.json").read_text())
        if completion["optimizer_step"] != cut_step:
            raise RuntimeError("Fade endpoint has the wrong training step.")
        source_dir = resolve_checkpoint_path(str(fade))
    else:
        source_dir = Path(branch["a0_1b_staged"])
    origin_contract, expected_digest = contract, None
    if original_source:
        origin_contract, expected_digest = branch["a0_contract_sha256"], branch["source_state_sha256"]
    elif policy_parent:
        origin_contract = json_digest(dict(branch=branch, a0=native, smoke=False))
        expected_digest = policy["parent_state_sha256"]
    ck, rng = load_verified(source_dir, rank, world, origin_contract, expected_digest)
    step, tokens = ck["optimizer_step"], ck["tokens_seen"]
    if first_cutover:
        assert step == cut_step and ck["extra_training_state"]["stage"] == "fade"
    if original_source:
        assert (step, tokens) == (branch["source_step"], branch["source_tokens"])
    if current is not None or policy_parent:
        assert ck["extra_training_state"]["stage"] == args.stage
    if policy_parent:
        assert step == policy["parent_step"]
    seed_all(native["seed"])
    model = BranchA0(native["model"])
    geometry = extraction = migration = None
    probe = sample_pair(branch["frozen_eval_root"], device) if rank == 0 and (first_cutover or original_source) else None
    if compact and not first_cutover:
        model.compact(branch["sae_chunk_tokens"])
        model.load_state_dict(ck["model"], strict=True)
        model.to(device)
        opt, sched, geometry, extraction = extra_optimizers(model, native, branch, cut_step)
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        geometry.load_state_dict(ck["extra_training_state"]["geometry"])
        extraction.load_state_dict(ck["extra_training_state"]["extraction"])
    else:
        model.load_state_dict(ck["model"], strict=True)
        model.to(device)
        source_reference = readout_probe(model, *probe, "bf16") if original_source and probe else None
        model.fade()
        if source_reference is not None:
            logits, nll = readout_probe(model, *probe, "bf16")
            torch.testing.assert_close(logits, source_reference[0], rtol=0, atol=0)
            assert nll == source_reference[1]
            _atomic_json_dump(dict(status="PASS", step=step, tokens=tokens, absolute_nll=nll,
                                  logits_bitwise_equal=True), output / "source_forward.json")
        if first_cutover:
            model.set_alpha(0.0)
            before = {mode: readout_probe(model, *probe, mode) for mode in ("fp32", "bf16")} if probe else None
            old = native_optimizer_states(ck, names_in_a0_groups(model))
            model.compact(branch["sae_chunk_tokens"])
            opt, sched, geometry, extraction = extra_optimizers(model, native, branch, cut_step)
            migrate_optimizers(model, old, ck["scheduler"], opt, sched, geometry,
                               branch["detail_warmup_updates"])
            if before:
                migration = cutover_probe(before, {
                    mode: readout_probe(model, *probe, mode) for mode in before
                })
                moment_steps = [int(s["age"]) for s in geometry.state.values()]
                assert moment_steps == [step] * 8, moment_steps
                _atomic_json_dump(dict(status="PASS", source=str(source_dir),
                    step=step, tokens=tokens, comparisons=migration, residual_optimizer_ages=moment_steps,
                    new_optimizer_state_entries=0, parameters=model.parameters_contract()),
                    output / "migration.json")
        else:
            opt, sched = optimizer(model, native)
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
    lane_states = ck["extra_training_state"]["lane_states"]
    assert len(lane_states) == 4 and sched.last_epoch == step
    assert opt.param_groups[0]["lr"] == native["learning_rate"]
    assert sum(p.numel() for p in model.parameters()) == BASE_PARAMETERS + (SIDE_PARAMETERS if compact else 0)
    if any(p.device != device for p in model.parameters()):
        raise RuntimeError("A migrated parameter is not on its training rank device.")
    return model, opt, sched, geometry, extraction, lane_states, rng, int(step), int(tokens), str(source_dir)


def route_statistics(routing, targets):
    valid = targets.ne(-100).flatten()
    result = []
    for gate, selected in routing:
        load = torch.zeros((HEADS, EXPERTS), dtype=torch.float64, device=gate.device)
        load.scatter_add_(1, selected, valid.expand_as(selected).to(load))
        info = torch.stack(((gate * valid).sum().double(),
                           ((gate > .999) & valid).sum().double()))
        result.append(torch.cat((load.flatten(), info)))
    return torch.stack(result)


def write_scalars(writer, row):
    for axis, coordinate in (("tokens", row["tokens_seen"]), ("updates", row["optimizer_step"])):
        for key in ("train_lm_loss", "train_total_loss"):
            writer.add_scalar(f"{axis}/{key}", row[key], coordinate)
        if row["sae_reconstruction_raw"] is not None:
            for key in ("raw", "weighted"):
                writer.add_scalar(f"{axis}/loss_component/sae_reconstruction_{key}",
                                  row[f"sae_reconstruction_{key}"], coordinate)
        writer.add_scalar(f"{axis}/fade_alpha", row["alpha"], coordinate)
        writer.add_scalar(f"{axis}/detail_gamma", row["gamma"], coordinate)
    step = row["optimizer_step"]
    for key in ("learning_rate", "gradient_norm", "valid_tokens_per_second",
                "peak_allocated_gib", "peak_reserved_gib"):
        writer.add_scalar(f"updates/{key}", row[key], step)
    writer.add_scalar("progress/tokens_seen", row["tokens_seen"], step)
    writer.add_scalar("progress/optimizer_step", step, row["tokens_seen"])
    writer.add_scalar("progress/effective_tokens_per_update", row["effective_tokens_per_update"], step)
    writer.flush()


def run(args):
    policy = None
    if args.router_common_policy:
        if args.stage != "detail":
            raise ValueError("Feature-score correction starts from an existing detail checkpoint.")
        policy, score_weights, policy_digest = read_policy(args.router_common_policy)
    branch, native, root = load_config(args.config, args.local_smoke and policy is None)
    rank, world, device = setup_local() if args.local_smoke else setup()
    if not args.local_smoke:
        assert world == 4
        require_rdma(device)
    cut = branch["source_step"] + branch["fade_updates"]
    identity = dict(branch=branch, a0=native, smoke=args.local_smoke)
    if policy is not None:
        identity["router_common_policy_sha256"] = policy_digest
    contract = json_digest(identity)
    run_root = Path(args.run_root)
    output = run_root / args.stage
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    synchronize(world)
    model, opt, sched, geometry, extractor, states, rng, step, tokens, source = load_stage(
        args, branch, native, root, rank, world, device, output, contract, policy
    )
    if policy is not None:
        if not args.local_smoke and not any(m.rank for _, m in rankone_modules(model)):
            raise RuntimeError("The formal common restart requires an extracted RankOne checkpoint.")
        install_policy(model, score_weights)
    if rank == 0:
        data_args = dict(manifest_path=native["data_manifest_path"], expected_sha256=native["data_manifest_sha256"])
        identities = dict(
            train=verify_frozen_training_view(data_dir=native["data_dir"], **data_args),
            validation=verify_frozen_validation_view(data_dir=native["validation_dir"], **data_args),
            tokenizer=fingerprint_tokenizer(native["tokenizer_name_or_path"], require_local=True),
        )
        _atomic_json_dump(identities, output / "data_identity.json")
        _atomic_json_dump(dict(status="START", native=native, branch=branch, stage=args.stage,
            contract_sha256=contract, checkpoint_source=source, optimizer_step=step, tokens_seen=tokens,
            logical_data_ranks=4, physical_ranks=world, torch=torch.__version__,
            router_common_policy=policy,
            main_parameters=BASE_PARAMETERS, sae_parameters=SIDE_PARAMETERS if geometry else 0,
            head_retirement={str(k): list(v) for k, v in RETIRED.items()}, smoke=args.local_smoke),
            output / "resolved_config.json")
    synchronize(world)
    dataset = BinaryTokenDataset(native["data_dir"], 2048, max_tokens=native["unique_data_tokens"])
    valset = BinaryTokenDataset(native["validation_dir"], 2048)
    lanes = list(range(4)) if world == 1 else [rank]
    streams = [DenseReferenceStream(dataset, native, lane, states[lane]["updates_in_epoch"],
                                    states[lane]["epoch"]) for lane in lanes]
    assert [s.state() for s in streams] == [states[i] for i in lanes]
    model.train()
    parallel = DDP(model, device_ids=[device.index], broadcast_buffers=False,
                   find_unused_parameters=False, gradient_as_bucket_view=True,
                   bucket_cap_mb=25) if world > 1 else model
    restore_rank_rng(rng, rank, device)
    del rng
    _atomic_json_dump(dict(step=step, tokens=tokens, lanes=lanes, data_exact=True,
        logical_cuda_rng_exact=True, learning_rates=[g["lr"] for g in opt.param_groups]),
        output / f"restore_{args.stage}_{step:08d}_rank{rank}.json")
    history = json.loads((root / "audit/dense10b_expected_fingerprints.json").read_text()) if rank == 0 else None
    validation_history = set()
    if rank == 0:
        for file in ("validation.jsonl", "frozen_eval.jsonl"):
            p = output / file
            if p.is_file():
                for line in p.read_text().splitlines():
                    row = json.loads(line)
                    if row["optimizer_step"] <= step:
                        validation_history.add((file, row["optimizer_step"]))
        path = output / "history.jsonl"
        if path.is_file():
            rows = [json.loads(x) for x in path.read_text().splitlines()]
            uncommitted = [x for x in rows if x["optimizer_step"] > step]
            if uncommitted:
                _atomic_json_dump(uncommitted, output / f"uncommitted_{time.time_ns()}.json")
                tmp = path.with_suffix(".tmp")
                tmp.write_text("".join(json.dumps(x) + "\n" for x in rows if x["optimizer_step"] <= step))
                tmp.replace(path)
    writer = SummaryWriter(str(output / "tensorboard" / f"from_{step:08d}_{time.time_ns()}")) if rank == 0 else None
    monitor = PreemptionMonitor(output / "PREEMPT")
    monitor.install()
    source_progress = step
    is_resume = Path(source).is_relative_to(output.resolve())
    last_saved_step = step if is_resume else -1
    last_saved = Path(source) if is_resume else None
    is_detail = args.stage == "detail"

    def save(reason, milestone=None):
        nonlocal last_saved_step, last_saved
        local_lanes = [s.state() for s in streams]
        if world > 1:
            state_lists = [None] * world
            dist.all_gather_object(state_lists, local_lanes)
            local_lanes = [lane for records in state_lists for lane in records]
        assert [x["reference_rank"] for x in local_lanes] == list(range(4))
        extra = dict(training_contract_sha256=contract, stage=args.stage, lane_states=local_lanes,
                     architecture="head_sae_14" if is_detail else "fade_16",
                     source_a0_sha256=branch["source_state_sha256"])
        if geometry is not None:
            extra.update(geometry=geometry.state_dict(), extraction=extractor.state_dict())
        path, seconds = save_training_checkpoint(
            run_dir=output, model=model, optimizer=opt, scheduler=sched,
            optimizer_step=step, tokens_seen=tokens, epoch=streams[0].epoch,
            batch_in_epoch=streams[0].progress, parallel_context=ParallelContext(rank, world),
            reason=reason, keep_last_n=3, checksum=True,
            checkpoint_kind="milestone" if milestone is not None else "recovery",
            milestone_target_tokens=milestone, extra_training_state=extra,
        )
        last_saved_step, last_saved = step, path
        if rank == 0:
            append(output / "checkpoint_events_branch.jsonl",
                   dict(step=step, tokens=tokens, path=str(path), reason=reason, seconds=seconds))

    panel = None

    def set_evaluation_gamma():
        if is_detail:
            model.set_gamma(branch["gamma_end"] * min(1., max(0., step - cut) / branch["detail_warmup_updates"]))
        else:
            model.set_alpha(1. - min(1., (step - branch["source_step"]) / branch["fade_updates"]))

    def run_eval(full):
        nonlocal panel
        key = "frozen_eval.jsonl" if full else "validation.jsonl"
        due = [rank != 0 or (key, step) not in validation_history]
        if world > 1:
            dist.broadcast_object_list(due, src=0)
        if not due[0]:
            return
        set_evaluation_gamma()
        if full:
            if panel is None:
                panel = load_panel(branch["frozen_eval_root"])
            result = frozen_eval(model, panel, rank, world, device, output / f"eval_{step:08d}.npz")
        elif world > 1:
            result = evaluate(model, valset, native, rank, device)
        else:
            return
        if rank == 0:
            payload = dict(optimizer_step=step, tokens_seen=tokens, stage=args.stage, **result)
            append(output / key, payload)
            writer.add_scalar("tokens/frozen_eval_nll" if full else "tokens/validation_lm_loss",
                              result["overall_nll"] if full else result["lm_loss"], tokens)
            writer.flush()
            print("FROZEN_EVAL" if full else "VALIDATION", json.dumps(payload), flush=True)
            validation_history.add((key, step))

    detail_start = policy["parent_step"] if policy is not None else cut
    first_eval_step = (detail_start + 5 if policy is not None else
                       cut + branch["first_frozen_eval_detail_updates"])
    if is_detail and step == cut and not is_resume:
        # Preserve the exact compact, detail-off parent of this trajectory.
        save("compact_gamma_zero", milestone=tokens)
    if is_detail and (step == first_eval_step or tokens in branch["frozen_eval_tokens"]):
        run_eval(full=True)
    stop = args.stop_step if args.stop_step is not None else (native["max_steps"] if is_detail else cut)
    if not is_detail:
        stop = min(stop, cut)
    if args.local_smoke and is_detail and args.stop_step is None:
        raise ValueError("Local smoke requires an explicit stop after a bounded number of updates.")

    while step < stop and tokens < native["target_tokens"]:
        new_step = step + 1
        alpha = 0. if is_detail else 1. - (new_step - branch["source_step"]) / branch["fade_updates"]
        gamma = branch["gamma_end"] * min(1., (new_step - cut) / branch["detail_warmup_updates"]) if is_detail else 0.
        if is_detail:
            model.set_gamma(gamma)
        else:
            model.set_alpha(alpha)
        limit = next_token_limit(tokens, native["target_tokens"], native["milestone_tokens"], 262144)
        micro = native["micro_batch_size"]
        items = [stream.batches(micro, limit) for stream in streams]
        batches = [batch for lane_bs, _ in items for batch in lane_bs]
        local_count = sum(int(y.ne(-100).sum()) for _, y in batches)
        total = int(sum_all(torch.tensor(local_count, device=device), world))
        if total != limit:
            raise RuntimeError(f"Expected exact valid-token limit {limit}, got {total}.")
        masks = torch.cat([y.ne(-100) for _, y in batches]).to(device)
        ids = [lane_ids for _, lane_ids in items]
        if world > 1:
            all_ids = [None] * world
            dist.all_gather_object(all_ids, ids[0])
            all_masks = [torch.empty_like(masks) for _ in range(world)]
            dist.all_gather(all_masks, masks)
            masks = torch.cat(all_masks)
            ids = all_ids
        assert len(set(j for lane_ids in ids for j in lane_ids)) == 128
        if rank == 0:
            fingerprint, _, _, eligible = global_fingerprint(ids, masks.cpu().numpy())
            assert eligible == total
            if step < len(history):
                assert [fingerprint, total, tokens + total] == history[step], (step, "A0 sample/target mismatch")
        torch.cuda.synchronize(device)
        tick = time.monotonic()
        model.zero_grad(set_to_none=True)
        model.begin_load_step()
        totals = torch.zeros(2, dtype=torch.float64, device=device)
        route = torch.zeros((4, HEADS * EXPERTS + 2), dtype=torch.float64, device=device)
        task_scale = world / total
        rec_scale = task_scale / (len(LAYERS) * HEADS)
        lr = opt.param_groups[0]["lr"]
        added_lr = opt.param_groups[-1]["lr"] if is_detail else None
        for i, (x, y) in enumerate(batches):
            sync = parallel.no_sync() if world > 1 and i + 1 < len(batches) else nullcontext()
            target = y.to(device)
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = parallel(input_ids=x.to(device), target_ids=target, auxiliary=is_detail)
                    loss = result.lm_loss_sum * task_scale
                    if is_detail:
                        loss = loss + branch["sae_reconstruction_weight"] * rec_scale * result.reconstruction_sum
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite total loss.")
                loss.backward()
            totals[0] += result.lm_loss_sum.detach().double()
            if is_detail:
                totals[1] += result.reconstruction_sum.detach().double()
                route += route_statistics(result.routes, target)
        gradients = {}
        if is_detail and (new_step <= detail_start + 5 or new_step % 100 == 0):
            for layer in LAYERS:
                block = model.blocks[layer].attn
                values = (block.sae.encoder, block.sae.decoder, block.experts.inputs, block.experts.outputs)
                gradients[str(layer)] = [float(p.grad.float().norm()) for p in values]
            if not all(math.isfinite(v) and v > 0 for vals in gradients.values() for v in vals):
                raise RuntimeError(f"Missing or nonfinite gradients for an enabled path: {gradients}")
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), native["grad_clip"])
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite language/SAE gradient.")
        opt.step()
        if geometry is not None:
            geometry.defaults["lr"] = lr
            geometry.step()
        sched.step()
        load = list(model.end_load_step().values())
        assert all(x["valid_tokens"] == total and x["dropped_assignments"] == 0 for x in load)
        sum_all(totals, world)
        if is_detail:
            sum_all(route, world)
            assert torch.all(route[:, :HEADS * EXPERTS].reshape(4, HEADS, EXPERTS).sum(-1) == total)
        step = new_step
        tokens += total
        if extractor is not None:
            extraction = extractor.run(model, step - cut, 1e-6)
            extend_geometry_state(geometry, model, extraction)
            if rank == 0:
                for event in (*extraction.checks, *extraction.events):
                    append(output / "rankone.jsonl", dict(global_step=step, tokens_seen=tokens, **event))
        torch.cuda.synchronize(device)
        stats = torch.tensor([time.monotonic() - tick, torch.cuda.max_memory_allocated(device),
                              torch.cuda.max_memory_reserved(device)], device=device, dtype=torch.float64)
        if world > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        elapsed, allocated, reserved = stats.tolist()
        lm = float(totals[0] / total)
        raw = float(totals[1] / (total * len(LAYERS) * HEADS)) if is_detail else None
        weighted = raw * branch["sae_reconstruction_weight"] if is_detail else None
        if rank == 0:
            row = dict(optimizer_step=step, tokens_seen=tokens, effective_tokens_per_update=total,
                stage=args.stage, alpha=alpha, gamma=gamma, learning_rate=lr, added_learning_rate=added_lr,
                train_lm_loss=lm, train_total_loss=lm + (weighted or 0.),
                sae_reconstruction_raw=raw, sae_reconstruction_weighted=weighted,
                gradient_norm=float(norm), detail_gradient_norms=gradients, step_seconds=elapsed,
                valid_tokens_per_second=total / elapsed, peak_allocated_gib=allocated / 2**30,
                peak_reserved_gib=reserved / 2**30, sample_mask_sha256=fingerprint,
                a0_mlp_loads=[x["expert_counts"] for x in load])
            if is_detail:
                row["head_expert_loads"] = route[:, :-2].to(torch.long).reshape(4, HEADS, EXPERTS).tolist()
                row["selected_gate_mean"] = (route[:, -2] / (total * HEADS)).tolist()
                row["selected_gate_saturation"] = (route[:, -1] / (total * HEADS)).tolist()
                row["rankone_ranks"] = {n: m.rank for n, m in rankone_modules(model)}
                row["residual_lr"] = {n: lr * geometry.residual_lr_scale(m) for n, m in rankone_modules(model)}
            append(output / "history.jsonl", row)
            write_scalars(writer, row)
            if step <= source_progress + 20 or step % 10 == 0:
                print("PROGRESS", json.dumps({k: row[k] for k in (
                    "optimizer_step", "tokens_seen", "train_lm_loss", "gradient_norm", "valid_tokens_per_second",
                    "peak_allocated_gib", "peak_reserved_gib", "alpha", "gamma"
                )}), flush=True)
        milestone = tokens if tokens in native["milestone_tokens"] or tokens == native["target_tokens"] else None
        full = is_detail and (step == first_eval_step or tokens in branch["frozen_eval_tokens"])
        small = not args.local_smoke and (step % native["validation_every_updates"] == 0 or
                                         milestone is not None or (not is_detail and step == cut))
        requested = int(sum_all(torch.tensor(int(monitor.local_requested()), device=device), world))
        due = step % native["checkpoint_every_updates"] == 0 or step == stop or full or requested
        if milestone is not None or due:
            save("milestone" if milestone else "completed_update_boundary", milestone)
        if small:
            run_eval(full=False)
        if full:
            run_eval(full=True)
        if requested and step < stop:
            if rank == 0:
                writer.close()
            return 75

    if is_detail and not args.local_smoke and tokens != native["target_tokens"] and args.stop_step is None:
        raise RuntimeError("Step ceiling reached before the exact 50B target.")
    if last_saved_step != step:
        save("stage_endpoint")
    if rank == 0:
        writer.close()
        _atomic_json_dump(dict(status="PASS", stage=args.stage, optimizer_step=step, tokens_seen=tokens,
            checkpoint=str(last_saved), smoke=args.local_smoke), output / "completion.json")
    synchronize(world)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    p.add_argument("--run-root", required=True)
    p.add_argument("--stage", choices=("fade", "detail"), required=True)
    p.add_argument("--stop-step", type=int)
    p.add_argument("--local-smoke", action="store_true")
    p.add_argument("--router-common-policy")
    args = p.parse_args()
    try:
        result = run(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    raise SystemExit(result)
