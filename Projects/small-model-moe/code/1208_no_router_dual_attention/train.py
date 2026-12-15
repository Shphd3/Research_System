"""A0 data, optimizer and resume loop for a parameter-preserving attention split."""

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter

from dense_sae.checkpoint import PreemptionMonitor, _atomic_json_dump, resolve_checkpoint_path, save_training_checkpoint
from dense_sae.data import BinaryTokenDataset
from dense_sae.data_contract import verify_frozen_training_view, verify_frozen_validation_view
from dense_sae.distributed_context import ParallelContext
from dense_sae.tokenizer_contract import fingerprint_tokenizer
from eval_panel import frozen_eval, load_panel
from moe_baseline.data_stream import DenseReferenceStream, global_fingerprint
from moe_baseline.model import DenseAlignedMoE
from moe_baseline.token_policy import next_token_limit
from moe_baseline.train import append, digest, json_digest, optimizer, seed_all, setup
from transport import require_rdma
from split_model import LAYERS, RANKS, fit_bases, install_split
from state import load_verified, restore_rank_rng

BASE = Path("/data/250010109/MoE_Router/experiments")
A0 = BASE / "20261031_dense_order_aligned_moe_baseline"
SOURCE = BASE / "1206_head_sae_branch/input_a0_1b"
PANEL = BASE / "20261109_teacher_routing_signal_concentration/data"
SOURCE_HASH = "fe8dd63750fe12b1ec7f7edb8cf8d058e1e5d961e4afac7b57a8942c2bd22b8a"


def gather(item, world):
    if world == 1:
        return [item]
    values = [None] * world
    dist.all_gather_object(values, item)
    return values


def sum_all(value, world):
    if world > 1:
        dist.all_reduce(value)
    return value


@torch.no_grad()
def probe(model, x, y, device):
    with torch.autocast(device.type, dtype=torch.bfloat16):
        out = model(input_ids=x, target_ids=y)
    return float(out.lm_loss_sum / out.lm_tokens)


def branch_gradients(model, device):
    test = {}
    for layer in LAYERS:
        attn = model.blocks[layer].attn
        x = torch.randn(1, 32, model.config.hidden_size, device=device)
        positions = torch.arange(32, device=device)[None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = attn.branches(x, positions, None)
        gradients = []
        for index, output in enumerate(outputs):
            assert torch.isfinite(output).all()
            grad = torch.autograd.grad(output.float().square().mean(),
                                       (attn.q.weight, attn.k.weight),
                                       retain_graph=index == 0)
            sizes = [float(g.float().norm()) for g in grad]
            assert all(math.isfinite(v) and v > 0 for v in sizes), (layer, index, sizes)
            gradients.append(sizes)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            shorter = attn(x[:, :16], positions[:, :16], None)
            longer = attn(x, positions, None)[:, :16]
        torch.testing.assert_close(shorter, longer, atol=0.02, rtol=0.02)
        test[layer] = dict(common_qk_grad=gradients[0], tail_qk_grad=gradients[1],
                           causal_prefix_max_abs=float((shorter-longer).detach().abs().max()))
    return test


def run(args):
    if args.smoke:
        assert args.stop_step is not None
        torch.cuda.set_device(0)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        rank, world, device = 0, 1, torch.device("cuda", 0)
    else:
        rank, world, device = setup()
        assert world == args.physical_ranks
        require_rdma(device)

    output = Path(args.output)
    frozen = json.loads((A0 / "runs/formal/resolved_config.json").read_text())
    cfg = frozen["config"]
    assert json_digest(cfg) == frozen["contract_sha256"]
    assert cfg["global_valid_tokens_per_update"] == 262_144
    basis_file = Path(args.bases).resolve()
    descriptor = dict(native=cfg, parent_sha256=SOURCE_HASH, bases_sha256=digest(basis_file),
                      layers=LAYERS, ranks=RANKS, mixing=[0.5, 0.5],
                      physical_ranks=world, smoke=args.smoke)
    contract = json_digest(descriptor)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        verify = dict(manifest_path=cfg["data_manifest_path"], expected_sha256=cfg["data_manifest_sha256"])
        data = verify_frozen_training_view(data_dir=cfg["data_dir"], **verify)
        validation = verify_frozen_validation_view(data_dir=cfg["validation_dir"], **verify)
        tokenizer = fingerprint_tokenizer(cfg["tokenizer_name_or_path"], require_local=True)
        _atomic_json_dump(dict(training=data, validation=validation, tokenizer=tokenizer),
                          output / "data_identity.json")
    if world > 1:
        dist.barrier()
    resumed = (output / "latest_checkpoint.json").is_file()
    source = resolve_checkpoint_path(str(output)) if resumed else SOURCE
    state, rng = load_verified(source, rank, world,
                               contract if resumed else frozen["contract_sha256"],
                               None if resumed else SOURCE_HASH)
    step, tokens = state["optimizer_step"], state["tokens_seen"]
    if not resumed:
        assert (step, tokens) == (3816, 1_000_000_000)
    start_step = step
    base_model = DenseAlignedMoE(cfg["model"])
    base_model.load_state_dict(state["model"], strict=True)
    base_model.to(device)
    if args.smoke and not resumed:
        panel = np.load(PANEL / "EVAL_tokens.npy", mmap_mode="r")
        x = torch.tensor(panel[:8192].copy(), device=device, dtype=torch.long).view(4, 2048)
        y = torch.tensor(panel[1:8193].copy(), device=device, dtype=torch.long).view(4, 2048)
        base_model.eval()
        a0_nll = probe(base_model, x, y, device)

    bases = torch.load(basis_file, map_location=device, weights_only=True)
    for layer in LAYERS:
        for name, capacity in RANKS.items():
            basis = bases[layer][name]
            weight = getattr(base_model.blocks[layer].attn, name).weight
            assert basis.shape == (weight.shape[0], capacity)
            torch.testing.assert_close(basis.T @ basis, torch.eye(capacity, device=device), atol=2e-5, rtol=2e-5)
    model = install_split(base_model, bases)
    if args.smoke and not resumed:
        checks = branch_gradients(model, device)
        split_nll = probe(model, x, y, device)
        _atomic_json_dump(dict(parameters=model.parameter_counts(), branch_gradients=checks,
                              a0_nll=a0_nll, split_nll=split_nll, shared_probe_valid_tokens=8192),
                          output / "architecture.json")
    model.train()
    opt, sched = optimizer(model, cfg)
    opt.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    assert sched.last_epoch == step and opt.param_groups[0]["lr"] == cfg["learning_rate"]
    dataset = BinaryTokenDataset(cfg["data_dir"], 2048, max_tokens=cfg["unique_data_tokens"])
    lanes_per_rank = 4 // world
    lanes = list(range(rank * lanes_per_rank, (rank + 1) * lanes_per_rank))
    micro = 8 if args.smoke else cfg["micro_batch_size"]
    streams = [DenseReferenceStream(dataset, cfg, lane, state["batch_in_epoch"], state["epoch"]) for lane in lanes]
    for lane, stream in zip(lanes, streams):
        assert stream.state() == state["extra_training_state"]["lane_states"][lane]
    del state
    parallel = model if world == 1 else DDP(
        model, device_ids=[device.index], broadcast_buffers=False,
        find_unused_parameters=False, gradient_as_bucket_view=True, bucket_cap_mb=25,
    )
    restore_rank_rng(rng, rank, device)
    _atomic_json_dump(dict(optimizer_step=step, tokens_seen=tokens, source=str(source), lanes=lanes,
                          rng_verified=True, optimizer_entries=len(opt.state), scheduler_epoch=sched.last_epoch),
                      output / f"restore_{step:08d}_rank{rank}.json")
    writer = None
    if rank == 0:
        _atomic_json_dump(dict(contract=descriptor, sha256=contract, counts=model.parameter_counts(),
                              micro_batch_size=micro, actual_physical_ranks=world,
                              accumulation_steps=lanes_per_rank * (32 // micro)),
                          output / "resolved_config.json")
        writer = SummaryWriter(str(output / "tensorboard" / f"from_{step}_{time.time_ns()}"))

    history = json.loads((A0 / "audit/dense10b_expected_fingerprints.json").read_text())
    valset = BinaryTokenDataset(cfg["validation_dir"], 2048)
    monitor = PreemptionMonitor(output / "PREEMPT")
    monitor.install()
    context = ParallelContext(rank, world)

    def save(kind="recovery"):
        lane_states = [s for shard in gather([stream.state() for stream in streams], world) for s in shard]
        save_training_checkpoint(
            run_dir=output, model=model, optimizer=opt, scheduler=sched, optimizer_step=step,
            tokens_seen=tokens, epoch=streams[0].epoch, batch_in_epoch=streams[0].progress,
            parallel_context=context, reason="spectral_dual", keep_last_n=2, checksum=True,
            checkpoint_kind=kind, milestone_target_tokens=tokens if kind == "milestone" else None,
            extra_training_state=dict(training_contract_sha256=contract, lane_states=lane_states),
        )

    @torch.no_grad()
    def validation():
        model.eval()
        before = [b.moe.load_bias.clone() for b in model.blocks]
        totals = torch.zeros(2, dtype=torch.float64, device=device)
        eval_micro = cfg["eval_micro_batch_size"]
        for first in range(lanes[0] * 8, (lanes[-1] + 1) * 8, eval_micro):
            pairs = [valset[i] for i in range(first, first + eval_micro)]
            x, y = [torch.stack([p[j] for p in pairs]).to(device) for j in (0, 1)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=x, target_ids=y)
            totals += torch.stack([out.lm_loss_sum.double(), out.lm_tokens.double()])
        sum_all(totals, world)
        assert all(torch.equal(old, b.moe.load_bias) for old, b in zip(before, model.blocks))
        assert int(totals[1]) == 65_536 and torch.isfinite(totals[0])
        model.train()
        if writer:
            result = dict(lm_loss=float(totals[0] / totals[1]), valid_tokens=int(totals[1]), sequences=32)
            append(output / "validation.jsonl", dict(optimizer_step=step, tokens_seen=tokens, **result))
            writer.add_scalar("tokens/validation_lm_loss", result["lm_loss"], tokens)
            print("VALIDATION", json.dumps(dict(step=step, **result)), flush=True)

    if not resumed:
        validation()

    stop = args.stop_step or cfg["max_steps"]
    target = cfg["target_tokens"]
    milestones = cfg["milestone_tokens"]
    last_saved = None
    while step < stop and tokens < target:
        limit = next_token_limit(tokens, target, milestones, cfg["global_valid_tokens_per_update"])
        planned = [stream.batches(micro, limit) for stream in streams]
        batches = [batch for lane_batches, _ in planned for batch in lane_batches]
        assert len(batches) == (32 // micro) * len(lanes)
        ids = [ids for shard in gather([ids for _, ids in planned], world) for ids in shard]
        local_mask = torch.cat([y.ne(-100) for _, y in batches]).to(device)
        if world == 1:
            mask = local_mask
        else:
            all_masks = [torch.empty_like(local_mask) for _ in range(world)]
            dist.all_gather(all_masks, local_mask)
            mask = torch.cat(all_masks)
        fingerprint, _, _, valid = global_fingerprint(ids, mask.cpu().numpy())
        assert valid == limit and len(set(i for row in ids for i in row)) == 128
        if step < len(history):
            assert [fingerprint, valid, tokens + valid] == history[step]
        torch.cuda.synchronize()
        began = time.monotonic()
        opt.zero_grad(set_to_none=True)
        model.begin_load_step()
        nll = torch.zeros((), device=device, dtype=torch.float64)
        lr = opt.param_groups[0]["lr"]
        for i, (x, y) in enumerate(batches):
            sync = parallel.no_sync() if world > 1 and i + 1 < len(batches) else nullcontext()
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = parallel(input_ids=x.to(device), target_ids=y.to(device))
                    loss = result.lm_loss_sum * (world / valid)
                assert torch.isfinite(loss)
                loss.backward()
            nll += result.lm_loss_sum.detach().double()
        if step == start_step:
            qk_norm = {str(layer): [float(getattr(model.blocks[layer].attn, n).weight.grad.norm())
                                    for n in ("q", "k")] for layer in LAYERS}
            assert all(math.isfinite(x) and x > 0 for pair in qk_norm.values() for x in pair)
        else:
            qk_norm = None
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"]))
        assert math.isfinite(grad) and grad > 0
        opt.step()
        sched.step()
        load = model.end_load_step().values()
        assert all(row["valid_tokens"] == valid and row["dropped_assignments"] == 0 for row in load)
        loss_value = float(sum_all(nll, world) / valid)
        step, tokens = step + 1, tokens + valid
        torch.cuda.synchronize()
        elapsed = time.monotonic() - began
        peak = torch.tensor([torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
                            device=device, dtype=torch.float64)
        if world > 1:
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        if writer:
            row = dict(optimizer_step=step, tokens_seen=tokens, effective_tokens_per_update=valid,
                       lm_loss=loss_value, total_loss=loss_value, gradient_norm=grad,
                       global_sample_mask_sha256=fingerprint, qk_gradient_norms=qk_norm,
                       learning_rate=lr, step_seconds=elapsed, valid_tokens_per_second=valid/elapsed,
                       peak_allocated_gib=float(peak[0] / 2**30), peak_reserved_gib=float(peak[1] / 2**30))
            append(output / "metrics.jsonl", row)
            for axis, coord in (("tokens", tokens), ("updates", step)):
                writer.add_scalar(axis + "/train_lm_loss", loss_value, coord)
                writer.add_scalar(axis + "/train_total_loss", loss_value, coord)
            writer.add_scalar("updates/learning_rate", lr, step)
            writer.add_scalar("progress/tokens_seen", tokens, step)
            writer.add_scalar("progress/optimizer_step", step, tokens)
            writer.add_scalar("progress/effective_tokens_per_update", valid, step)
            writer.flush()
            if step <= start_step + 20 or step % 10 == 0:
                print("PROGRESS", json.dumps(row), flush=True)
        requested = torch.tensor(int(monitor.local_requested()), device=device)
        if world > 1:
            dist.all_reduce(requested, op=dist.ReduceOp.MAX)
        milestone = tokens in milestones
        if milestone or step % cfg["checkpoint_every_updates"] == 0 or int(requested):
            save("milestone" if milestone else "recovery")
            last_saved = step
        if milestone or step % cfg["validation_every_updates"] == 0 or step == start_step + 10:
            validation()
        if not args.smoke and milestone:
            details = frozen_eval(model, load_panel(PANEL), rank, world, device, output / f"eval_{step:08d}.npz")
            if writer:
                append(output / "frozen_eval.jsonl", dict(optimizer_step=step, tokens_seen=tokens, **details))
                print("FROZEN_EVAL", json.dumps(details), flush=True)
        if int(requested):
            if writer:
                writer.close()
            if world > 1:
                dist.destroy_process_group()
            return 75

    assert args.stop_step is not None or tokens == target
    if last_saved != step:
        save()
    if args.smoke:
        validation()
    if writer:
        _atomic_json_dump(dict(status="PASS" if args.smoke else "COMPLETE",
                              optimizer_step=step, tokens_seen=tokens), output / "completion.json")
        writer.close()
    if world > 1:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--bases", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--physical-ranks", type=int, choices=(2, 4), default=4)
    p.add_argument("--stop-step", type=int)
    args = p.parse_args()
    seed_all(17)
    raise SystemExit(run(args))
