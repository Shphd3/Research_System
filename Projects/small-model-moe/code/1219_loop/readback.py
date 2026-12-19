"""Continue d160 V6 training with four prefix slots or evaluate a read mode.

Training starts at original corpus row 32768. Evaluation arrays retain the
original row order and use one column per target at positions 1 through 255.
"""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import model
import train


TRAIN_ARMS = ("v6", "pool", "aligned")
ARMS = (*TRAIN_ARMS, "shift")
GROUP_SIZE, N_GROUPS = 32, 4
PREFIX = GROUP_SIZE * N_GROUPS
ROW_TOKENS = 256
FIRST_TRAIN_ROW = 32768
BASE_STEP = 1024
PEAK_LR = 0.00015
WARMUP = 5
WRITE_LOOP, LAST_READ_LOOP = 6, 9


def prefix_groups(values):
    return values[..., :PREFIX, :].unflatten(-2, (N_GROUPS, GROUP_SIZE))


def shallow_read(q, k0, v0, shift=False):
    """Use each group's final Q6 and average query-head probabilities for each KV head."""
    kv_heads = k0.shape[1]
    queries = q[..., GROUP_SIZE - 1:PREFIX:GROUP_SIZE, :]
    queries = queries.unflatten(1, (kv_heads, q.shape[1] // kv_heads))
    keys, values = prefix_groups(k0), prefix_groups(v0)
    if shift:
        keys, values = keys.roll(-1, dims=-3), values.roll(-1, dims=-3)
    with torch.autocast(q.device.type, enabled=False):
        scores = torch.einsum("bhrgd,bhgtd->bhrgt", queries.float(), keys.float())
        probabilities = (scores / math.sqrt(k0.shape[-1])).softmax(-1).mean(dim=2)
        return (probabilities.unsqueeze(-1) * values.float()).sum(dim=-2)


def compressed_prefix(arm, q, k6, values, k0=None, gate0=None):
    pooled_k = prefix_groups(k6).float().mean(dim=-2).to(k6.dtype)
    raw, fused = values.chunk(2, dim=-1)
    raw_mean = prefix_groups(raw).float().mean(dim=-2)
    fused_mean = prefix_groups(fused).float().mean(dim=-2)
    if arm != "pool":
        read = shallow_read(q, k0, raw, shift=arm == "shift")
        gate_mean = prefix_groups(gate0.unsqueeze(-1)).float().mean(dim=-2)
        fused_mean = fused_mean + gate_mean * (read - raw_mean)
        raw_mean = read
    return pooled_k, torch.cat((raw_mean, fused_mean), dim=-1).to(values.dtype)


def suffix_bias(length, device):
    positions = torch.arange(length, device=device)
    future = positions[None, :] > positions[:, None]
    suffix = torch.zeros((length, length), device=device, dtype=torch.float32).masked_fill(future, -torch.inf)
    prefix = suffix.new_full((length, N_GROUPS), math.log(GROUP_SIZE))
    return torch.cat((prefix, suffix), dim=-1)


def build_model(arm, cfg):
    if arm not in ARMS:
        raise ValueError(arm)
    net = model.build_model("v6", cfg)
    if arm == "v6":
        return net
    cache = {}

    def fusion(loop, _v0, _slots, gates, fused):
        if loop == WRITE_LOOP:
            cache["gate0"] = gates[..., :PREFIX, 0]
        return fused

    def attention(loop, q, k, values, mask, _window, native):
        if loop == 0:
            cache.clear()
            cache["k0"] = k[..., :PREFIX, :]
        if loop < WRITE_LOOP:
            return native(q, k, values, mask)

        prefix = native(q[..., :PREFIX, :], k[..., :PREFIX, :], values[..., :PREFIX, :], None)
        if loop == WRITE_LOOP:
            pooled_k, pooled_v = compressed_prefix(arm, q, k, values, cache["k0"], cache["gate0"])
            keys = torch.cat((pooled_k, k[..., PREFIX:, :]), dim=-2)
            vals = torch.cat((pooled_v, values[..., PREFIX:, :]), dim=-2)
            cache["kv"] = model.expand_kv(q, keys, vals)
            cache["bias"] = suffix_bias(q.shape[-2] - PREFIX, q.device)
        keys, vals = cache["kv"]
        tail = F.scaled_dot_product_attention(q[..., PREFIX:, :].to(vals.dtype), keys.to(vals.dtype), vals,
                                              attn_mask=cache["bias"])
        if loop == LAST_READ_LOOP:
            cache.clear()
        return torch.cat((prefix, tail), dim=-2)

    net.attention_transform = attention
    net.fusion_transform = fusion
    return net


def load_rows(directory, split):
    rows = np.load(directory / f"{split}.npy", mmap_mode="r")
    if rows.dtype != np.uint16 or rows.ndim != 2 or rows.shape[1] != train.ROW_LENGTH:
        raise ValueError(f"{split}.npy must contain uint16 rows of length 512")
    return rows


def split_batch(rows, device):
    return train.split_batch(rows[:, :ROW_TOKENS], device)


@torch.inference_mode()
def evaluate(net, rows, batch, device):
    previous_mode = net.training
    net.eval()
    batches = []
    try:
        for start in range(0, len(rows), batch):
            inputs, targets = split_batch(rows[start:start + batch], device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = net(inputs)
            nll = F.cross_entropy(logits.float().flatten(0, 1), targets.reshape(-1), reduction="none")
            batches.append(nll.reshape_as(targets).cpu().numpy())
    finally:
        net.train(previous_mode)
    result = np.concatenate(batches)
    if not np.isfinite(result).all():
        raise FloatingPointError("Non-finite validation NLL")
    return result


def save_nll(path, result):
    with path.open("xb") as stream:
        np.save(stream, result, allow_pickle=False)


def eval_checkpoint(net, val, batch, device, out, writer, log, step, tokens):
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    nll = evaluate(net, val, batch, device)
    loss = float(nll.mean(dtype=np.float64))
    save_nll(out / f"eval_{step:06d}.npy", nll)
    train.write_record(log, {"event": "eval", "step": step, "tokens_seen": tokens,
                             "eval_targets": nll.size, "loss": loss, "seconds": time.perf_counter() - started,
                             **train.memory_record(device)})
    writer.add_scalar("tokens/val_lm_loss", loss, tokens)
    writer.add_scalar("updates/val_lm_loss", loss, step)
    writer.flush()
    print(f"eval step={step} tokens={tokens} val_loss={loss:.6f} eval_targets={nll.size}", flush=True)


def continue_training(args, net, source, val, device):
    from torch.utils.tensorboard import SummaryWriter

    stop = args.steps if args.stop_at is None else args.stop_at
    corpus = load_rows(args.data, "train")
    if len(corpus) < FIRST_TRAIN_ROW + args.steps * args.batch:
        raise ValueError("Training data do not cover the full readback schedule")
    corpus = corpus[FIRST_TRAIN_ROW:]
    hashes = {name: train.sha256_file(args.data / f"{name}.npy") for name in ("train", "val")}
    source_config = source["config"]
    if hashes != source_config["data_sha256"]:
        raise ValueError("Training and validation hashes must match the base checkpoint")
    config = {
        "arm": args.arm, "model": source_config["model"], "seed": source_config["seed"],
        "base_sha256": train.sha256_file(args.base), "base_step": source["step"],
        "base_tokens_seen": source["tokens_seen"], "steps": args.steps, "batch": args.batch,
        "eval_every": args.eval_every, "eval_rows": args.eval_rows, "row_tokens": ROW_TOKENS,
        "targets_per_row": ROW_TOKENS - 1, "first_train_row": FIRST_TRAIN_ROW,
        "eval_start": 0, "data_sha256": hashes, "loss": "mean next-token CE over all targets",
        "loss_components": [], "precision": "FP32 weights, CUDA BF16 autocast",
        "optimizer": {"name": "fused AdamW", "base_lr": PEAK_LR, "betas": train.BETAS,
                      "matrix_weight_decay": train.WEIGHT_DECAY, "clip_norm": train.CLIP,
                      "warmup_updates": WARMUP, "schedule": "linear warmup then cosine",
                      "lr_floor_fraction": train.LR_FLOOR},
    }
    initial = train.initial_summary(net)
    optimizer = train.build_optimizer(net)
    for group in optimizer.param_groups:
        group["lr"] = PEAK_LR
    args.out.mkdir()
    params = sum(parameter.numel() for parameter in net.parameters())
    info = {"config": config, "initial": initial, "params_total": params,
            "params_nonembedding": params - net.emb.weight.numel(), "base_path": str(args.base.resolve()),
            "start_step": 0, "start_tokens": 0, "stop_at": stop,
            "device": torch.cuda.get_device_name(device), "torch_version": str(torch.__version__)}
    with (args.out / "config.json").open("x", encoding="utf-8") as stream:
        json.dump(info, stream, indent=2, allow_nan=False)
        stream.write("\n")

    tokens = 0
    with SummaryWriter(str(args.out / "tensorboard" / "initial")) as writer, \
            (args.out / "metrics.jsonl").open("x", encoding="utf-8") as log:
        eval_checkpoint(net, val, args.batch, device, args.out, writer, log, 0, tokens)
        train.checkpoint(args.out, net, optimizer, config, initial, 0, tokens)
        for step in range(1, stop + 1):
            torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            inputs, targets = split_batch(train.train_rows(corpus, step, args.batch), device)
            lr = train.learning_rate(step, args.steps, WARMUP) * (PEAK_LR / train.BASE_LR)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss = train.ce(net, inputs, targets)
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite training CE at step {step}")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), train.CLIP, error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize(device)
            effective = targets.numel()
            tokens += effective
            record = {"event": "train", "step": step, "tokens_seen": tokens, "effective_tokens": effective,
                      "loss": value, "lr": lr, "grad_norm": norm.item(), "seconds": time.perf_counter() - started,
                      **train.memory_record(device)}
            train.write_record(log, record)
            train.record_update(writer, record)
            if step == 1 or step % 20 == 0 or step == stop:
                print(f"{args.arm} step={step} tokens={tokens} loss={value:.6f} lr={lr:.4g}", flush=True)
            if step % args.eval_every == 0 or step == stop:
                eval_checkpoint(net, val, args.batch, device, args.out, writer, log, step, tokens)
                train.checkpoint(args.out, net, optimizer, config, initial, step, tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=48)
    parser.add_argument("--eval-rows", type=int, default=128)
    parser.add_argument("--eval-start", type=int, default=0)
    parser.add_argument("--stop-at", type=int)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if min(args.batch, args.eval_rows) <= 0 or args.eval_start < 0:
        parser.error("Expected a positive batch and evaluation row count and a nonnegative start")
    if not args.evaluate:
        if args.arm not in TRAIN_ARMS or args.eval_start != 0 or args.eval_rows != 128:
            parser.error("Training requires v6, pool or aligned and the first 128 validation rows")
        if args.steps <= WARMUP or args.eval_every <= 0:
            parser.error("Training requires a schedule longer than warmup and a positive evaluation interval")
        if args.stop_at is not None and not 0 <= args.stop_at <= args.steps:
            parser.error("--stop-at must be between 0 and --steps")

    state = torch.load(args.base, map_location="cpu", weights_only=True)
    config = state["config"]
    if config["model"] != model.model_config("v6") or config["arm"] not in TRAIN_ARMS:
        raise ValueError("Expected a d160 V6-family checkpoint")
    if not args.evaluate and (config["arm"] != "v6" or state["step"] != BASE_STEP
                              or config["batch"] * BASE_STEP != FIRST_TRAIN_ROW):
        raise ValueError("Continuation requires the original V6 checkpoint at step 1024 and row 32768")
    val = load_rows(args.data, "val")
    end = args.eval_start + args.eval_rows
    if end > len(val):
        raise ValueError("Validation data do not cover the requested rows")
    val = val[args.eval_start:end]
    torch.manual_seed(config["seed"])
    net = build_model(args.arm, config["model"])
    net.load_state_dict(state.pop("model"), strict=True)
    device = torch.device("cuda")
    net.to(device=device, dtype=torch.float32)
    if args.evaluate:
        save_nll(args.out, evaluate(net, val, args.batch, device))
    else:
        continue_training(args, net, state, val, device)


if __name__ == "__main__":
    main()
