"""Train one arm in fixed corpus order. Resume into a fresh --out directory.

--steps is the full schedule length. --stop-at is an absolute update number.
Evaluations and checkpoint filenames use absolute update numbers on resume.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F

from model import ARMS, build_model, model_config


ROW_LENGTH = 512
TARGETS_PER_ROW = ROW_LENGTH - 1
BASE_LR = 6e-4
LR_FLOOR = 0.1
BETAS = (0.9, 0.95)
WEIGHT_DECAY = 0.1
CLIP = 1.0


def learning_rate(step, steps, warmup):
    if step <= warmup:
        return BASE_LR * step / warmup
    fraction = (step - warmup) / (steps - warmup)
    return BASE_LR * (LR_FLOOR + (1 - LR_FLOOR) * (1 + math.cos(math.pi * fraction)) / 2)


def train_rows(rows, step, batch):
    start = (step - 1) * batch
    result = rows[start:start + batch]
    if len(result) != batch:
        raise ValueError(f"Training data ended before the complete batch for update {step}")
    return result


def split_batch(rows, device):
    ids = torch.from_numpy(rows.astype(np.int64)).to(device)
    return ids[:, :-1], ids[:, 1:]


def ce(model, inputs, targets, reduction="mean"):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(inputs)
    return F.cross_entropy(logits.flatten(0, 1).float(), targets.reshape(-1), reduction=reduction)


@torch.inference_mode()
def evaluate(model, validation, batch, device):
    model.eval()
    total, count = 0.0, 0
    try:
        for start in range(0, len(validation), batch):
            inputs, targets = split_batch(validation[start:start + batch], device)
            total += ce(model, inputs, targets, reduction="sum").item()
            count += targets.numel()
    finally:
        model.train()
    loss = total / count
    if not math.isfinite(loss):
        raise FloatingPointError("Validation CE is non-finite")
    return loss, count


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_digest(tensors):
    digest = hashlib.sha256()
    for name, tensor in tensors:
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(f"{name}|{array.dtype}|{array.shape}\n".encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def initial_summary(model):
    summary = {"model_sha256": tensor_digest(model.state_dict().items()),
               "embedding_sha256": tensor_digest(model.emb.state_dict().items())}
    if model.arm in ("loop", "stack"):
        summary["first_block_sha256"] = tensor_digest(model.blocks[0].state_dict().items())
    return summary


def build_optimizer(model):
    decay, no_decay = [], []
    for parameter in model.parameters():
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0}],
        lr=BASE_LR, betas=BETAS, fused=True,
    )


def save_exclusive(path, state):
    # Publish a complete checkpoint atomically without replacing an existing file.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)


def checkpoint(out, model, optimizer, config, initial, step, tokens):
    save_exclusive(out / f"step_{step:06d}.pt", {
        "config": config, "initial": initial, "step": step, "tokens_seen": tokens,
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
    })


def record_update(writer, record):
    step, tokens = record["step"], record["tokens_seen"]
    effective, loss = record["effective_tokens"], record["loss"]
    writer.add_scalar("tokens/train_lm_loss", loss, tokens)
    writer.add_scalar("tokens/train_total_loss", loss, tokens)
    writer.add_scalar("updates/train_lm_loss", loss, step)
    writer.add_scalar("updates/learning_rate", record["lr"], step)
    writer.add_scalar("progress/tokens_seen", tokens, step)
    writer.add_scalar("progress/optimizer_step", step, tokens)
    writer.add_scalar("progress/effective_tokens_per_update", effective, step)


def write_record(stream, record):
    stream.write(json.dumps(record, allow_nan=False) + "\n")
    stream.flush()


def memory_record(device):
    return {"cuda_allocated_bytes": torch.cuda.memory_allocated(device),
            "cuda_reserved_bytes": torch.cuda.memory_reserved(device),
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)}


def main():
    from torch.utils.tensorboard import SummaryWriter

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--batch", required=True, type=int)
    parser.add_argument("--eval-every", required=True, type=int)
    parser.add_argument("--eval-rows", required=True, type=int)
    parser.add_argument("--stop-at", type=int)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if min(args.steps, args.batch, args.eval_every, args.eval_rows) <= 0:
        parser.error("--steps, --batch, --eval-every and --eval-rows must be positive")
    stop = args.steps if args.stop_at is None else args.stop_at
    if not 0 <= stop <= args.steps:
        parser.error("--stop-at must be between zero and --steps")

    paths = {name: args.data / f"{name}.npy" for name in ("train", "val")}
    train, val = (np.load(path, mmap_mode="r") for path in paths.values())
    for name, array in (("train", train), ("val", val)):
        if array.dtype != np.uint16 or array.ndim != 2 or array.shape[1] != ROW_LENGTH:
            raise ValueError(f"{name}.npy must be uint16 with 512 columns")
    if len(train) < args.steps * args.batch or len(val) < args.eval_rows:
        raise ValueError("Corpus sizes do not cover the fixed training schedule and evaluation panel")
    val = val[:args.eval_rows]
    warmup = max(1, math.ceil(args.steps * 0.05))
    config = {
        "arm": args.arm, "model": model_config(args.arm), "seed": args.seed, "steps": args.steps,
        "batch": args.batch, "eval_every": args.eval_every, "eval_rows": args.eval_rows,
        "targets_per_row": TARGETS_PER_ROW, "training_row_order": "original, no wrap",
        "eval_row_order": "first eval_rows", "loss": "mean next-token CE over all targets",
        "loss_components": [], "precision": "FP32 weights, CUDA BF16 autocast",
        "optimizer": {"name": "fused AdamW", "base_lr": BASE_LR, "betas": BETAS,
                      "matrix_weight_decay": WEIGHT_DECAY, "clip_norm": CLIP,
                      "warmup_updates": warmup, "schedule": "linear warmup then cosine",
                      "lr_floor_fraction": LR_FLOOR},
        "data_sha256": {name: sha256_file(path) for name, path in paths.items()},
    }
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    model = build_model(args.arm, config["model"])
    initial = initial_summary(model)
    model.to(device=device, dtype=torch.float32)
    optimizer = build_optimizer(model)
    step, tokens = 0, 0
    if args.resume is not None:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["config"] != config or state["initial"] != initial:
            raise ValueError("Resume checkpoint does not match the frozen run configuration or initialization")
        step, tokens = state["step"], state["tokens_seen"]
        if not 0 <= step < stop or tokens != step * args.batch * TARGETS_PER_ROW:
            raise ValueError("Resume checkpoint has invalid coordinates for the requested segment")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state

    args.out.mkdir()
    start_step = step
    run_info = {"config": config, "initial": initial,
                "params_total": sum(p.numel() for p in model.parameters()),
                "params_nonembedding": sum(p.numel() for p in model.parameters()) - model.emb.weight.numel(),
                "data_paths": {name: str(path.resolve()) for name, path in paths.items()},
                "resume_from": str(args.resume.resolve()) if args.resume is not None else None,
                "start_step": step, "start_tokens": tokens, "stop_at": stop,
                "device": torch.cuda.get_device_name(device), "torch_version": str(torch.__version__)}
    with (args.out / "config.json").open("x", encoding="utf-8") as stream:
        json.dump(run_info, stream, indent=2, allow_nan=False)
        stream.write("\n")

    segment = "initial" if args.resume is None else f"resume_from_{start_step:06d}"
    with SummaryWriter(str(args.out / "tensorboard" / segment)) as writer, \
            (args.out / "metrics.jsonl").open("x", encoding="utf-8") as log:
        if args.resume is None:
            run_evaluation(model, val, args.batch, device, writer, log, step, tokens)
            checkpoint(args.out, model, optimizer, config, initial, step, tokens)
        for step in range(start_step + 1, stop + 1):
            torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            inputs, targets = split_batch(train_rows(train, step, args.batch), device)
            lr = learning_rate(step, args.steps, warmup)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss = ce(model, inputs, targets)
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite training CE at update {step}")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP, error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize(device)
            effective = targets.numel()
            tokens += effective
            record = {"event": "train", "step": step, "tokens_seen": tokens,
                      "effective_tokens": effective, "loss": value, "lr": lr,
                      "grad_norm": norm.item(), "seconds": time.perf_counter() - started,
                      **memory_record(device)}
            write_record(log, record)
            record_update(writer, record)
            if step == start_step + 1 or step % 20 == 0 or step == stop:
                print(f"{args.arm} step={step} tokens={tokens} loss={value:.6f} lr={lr:.3g}", flush=True)
            if step % args.eval_every == 0 or step == stop:
                run_evaluation(model, val, args.batch, device, writer, log, step, tokens)
                checkpoint(args.out, model, optimizer, config, initial, step, tokens)


def run_evaluation(model, validation, batch, device, writer, log, step, tokens):
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    value, count = evaluate(model, validation, batch, device)
    write_record(log, {"event": "eval", "step": step, "tokens_seen": tokens,
                       "eval_targets": count, "loss": value, "seconds": time.perf_counter() - started,
                       **memory_record(device)})
    writer.add_scalar("tokens/val_lm_loss", value, tokens)
    writer.add_scalar("updates/val_lm_loss", value, step)
    writer.flush()
    print(f"eval step={step} tokens={tokens} val_loss={value:.6f} eval_targets={count}", flush=True)


if __name__ == "__main__":
    main()
