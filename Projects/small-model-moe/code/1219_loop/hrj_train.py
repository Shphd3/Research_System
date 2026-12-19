"""Train the original six-pass author Loop or Stack on the original token stream.

--stop-at is an absolute optimizer update. Resume writes to a new run directory.
"""

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import replay
from replay import AuthorLoop, LOOPS
from train import checkpoint, memory_record, record_update, sha256_file, tensor_digest, write_record


STEPS, BATCH, SEQ = 3000, 64, 512
WIDTH, HEADS, VOCAB = 512, 8, 8192
WARMUP, LR, WD, CLIP = 150, 1e-3, 0.1, 1.0
BETAS = (0.9, 0.95)
EVAL_BATCH, SAVE_EVERY = 16, 500
TOKENS_PER_STEP = BATCH * SEQ
SPLIT_COUNTS = {"train": STEPS * TOKENS_PER_STEP + 1, "valid": 512 * SEQ + 1}


def read_split(path, entry, expected_count):
    dtype = np.dtype(np.uint16)
    expected_bytes = expected_count * dtype.itemsize
    if entry["n"] != expected_count or path.stat().st_size != expected_bytes:
        raise ValueError(f"{path}: expected {expected_count} uint16 entries ({expected_bytes} bytes)")
    digest = sha256_file(path)
    if digest != entry["sha"]:
        raise ValueError(f"{path}: SHA256 mismatch, expected {entry['sha']}, got {digest}")
    return np.memmap(path, dtype=dtype, mode="r"), digest


def load_data(directory):
    manifest_path = directory / "loop13_data.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits, hashes = {}, {}
    for name, count in SPLIT_COUNTS.items():
        splits[name], hashes[name] = read_split(directory / f"loop13_{name}.bin", manifest[name], count)
    hashes["metadata"] = sha256_file(manifest_path)
    hashes["tokenizer"] = sha256_file(directory / "loop13_tok.json")
    return splits, hashes


def stream_batch(stream, offset, batch, device):
    targets = batch * SEQ
    stop = offset + targets + 1
    if offset < 0 or stop > stream.size:
        raise ValueError(f"Token interval [{offset}, {stop}) exceeds the stream of {stream.size} entries")
    ids = torch.from_numpy(stream[offset:stop].astype(np.int32)).to(device).long()
    return ids[:-1].view(batch, SEQ), ids[1:].view(batch, SEQ)


def learning_rate(step):
    factor = (step / WARMUP if step <= WARMUP else
              0.55 + 0.45 * math.cos(math.pi * (step - WARMUP) / (STEPS - WARMUP)))
    return LR * factor


def validation_batches(step):
    if step == 0:
        return 2
    return 32 if step == STEPS else 4


def cross_entropy(net, inputs, targets, device):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return F.cross_entropy(net(inputs).flatten(0, 1), targets.flatten())


@torch.no_grad()
def evaluate(net, stream, batches, device):
    previous_mode = net.training
    net.eval()
    try:
        losses = []
        for index in range(batches):
            inputs, targets = stream_batch(stream, index * EVAL_BATCH * SEQ, EVAL_BATCH, device)
            losses.append(cross_entropy(net, inputs, targets, device))
        loss = torch.stack(losses).mean().item()
    finally:
        net.train(previous_mode)
    if not math.isfinite(loss):
        raise FloatingPointError("Non-finite validation CE")
    return loss, batches * EVAL_BATCH * SEQ


def run_evaluation(net, stream, device, writer, log, step, tokens):
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    loss, count = evaluate(net, stream, validation_batches(step), device)
    write_record(log, {"event": "eval", "step": step, "tokens_seen": tokens,
                       "eval_targets": count, "loss": loss, "seconds": time.perf_counter() - started,
                       **memory_record(device)})
    writer.add_scalar("tokens/val_lm_loss", loss, tokens)
    writer.add_scalar("updates/val_lm_loss", loss, step)
    writer.flush()
    print(f"eval step={step} tokens={tokens} loss={loss:.6f} eval_targets={count}", flush=True)


def run_config(kind, seed, hashes):
    return dict(kind=kind, seed=seed, steps=STEPS, batch=BATCH, seq=SEQ, width=WIDTH, heads=HEADS,
                passes=LOOPS, tokens=STEPS * TOKENS_PER_STEP, dtype="bf16-autocast",
                optimizer="AdamW", foreach=True, lr=LR, betas=list(BETAS), warmup=WARMUP,
                wd=WD, clip=CLIP, data=hashes["metadata"], source=sha256_file(Path(__file__)),
                model_source=sha256_file(Path(replay.__file__)), data_sha256=hashes,
                loss="mean next-token CE over every contiguous +1 target", loss_components=[],
                eval_batch=EVAL_BATCH, eval_batches={"initial": 2, "intermediate": 4, "final": 32},
                save_every=SAVE_EVERY)


def main():
    from torch.utils.tensorboard import SummaryWriter

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("loop", "stack"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stop-at", type=int, default=STEPS)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=1213)
    args = parser.parse_args()
    if not 0 <= args.stop_at <= STEPS:
        parser.error(f"--stop-at must be between 0 and {STEPS}")

    streams, hashes = load_data(args.data)
    config = run_config(args.kind, args.seed, hashes)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    net = AuthorLoop(args.kind)
    initial = {"model_sha256": tensor_digest(net.state_dict().items()),
               "embedding_sha256": tensor_digest(net.emb.state_dict().items()),
               "first_block_sha256": tensor_digest(net.blocks[0].state_dict().items())}
    device = torch.device("cuda")
    net.to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD, betas=BETAS, foreach=True)
    start, tokens = 0, 0
    if args.resume is not None:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["config"] != config or state["initial"] != initial:
            raise ValueError("Resume configuration or initial weights differ from this run")
        start, tokens = state["step"], state["tokens_seen"]
        if not 0 <= start < args.stop_at or tokens != start * TOKENS_PER_STEP:
            raise ValueError("Resume checkpoint coordinates do not match this segment")
        net.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state

    args.out.mkdir()
    info = {"config": config, "initial": initial, "data_directory": str(args.data.resolve()),
            "params_total": sum(parameter.numel() for parameter in net.parameters()),
            "resume_from": str(args.resume.resolve()) if args.resume is not None else None,
            "start_step": start, "start_tokens": tokens, "stop_at": args.stop_at,
            "device": torch.cuda.get_device_name(device), "torch_version": str(torch.__version__)}
    with (args.out / "config.json").open("x", encoding="utf-8") as output:
        json.dump(info, output, indent=2, allow_nan=False)
        output.write("\n")

    segment = "initial" if args.resume is None else f"resume_from_{start:06d}"
    with SummaryWriter(str(args.out / "tensorboard" / segment)) as writer, \
            (args.out / "metrics.jsonl").open("x", encoding="utf-8") as log:
        if args.resume is None:
            run_evaluation(net, streams["valid"], device, writer, log, 0, 0)
            checkpoint(args.out, net, optimizer, config, initial, 0, 0)
        for step in range(start + 1, args.stop_at + 1):
            torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            inputs, targets = stream_batch(streams["train"], (step - 1) * TOKENS_PER_STEP, BATCH, device)
            lr = learning_rate(step)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy(net, inputs, targets, device)
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite training CE at update {step}")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP, error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize(device)
            effective = targets.numel()
            tokens += effective
            record = {"event": "train", "step": step, "tokens_seen": tokens,
                      "effective_tokens": effective, "loss": value, "lr": lr, "grad_norm": norm.item(),
                      "seconds": time.perf_counter() - started, **memory_record(device)}
            write_record(log, record)
            record_update(writer, record)
            if step == start + 1 or step % 100 == 0 or step == args.stop_at:
                print(f"{args.kind} seed={args.seed} step={step} tokens={tokens} loss={value:.6f} lr={lr:.4g}",
                      flush=True)
            if step % SAVE_EVERY == 0 or step == args.stop_at:
                run_evaluation(net, streams["valid"], device, writer, log, step, tokens)
                checkpoint(args.out, net, optimizer, config, initial, step, tokens)


if __name__ == "__main__":
    main()
