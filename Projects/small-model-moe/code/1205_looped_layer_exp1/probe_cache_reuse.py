"""Evaluate pass-specific K/V reuse at one frozen checkpoint on fixed text."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiment1 import Config, LoopedTransformer, TokenSequences, load_sae_masks


GROUPS = ("all", "low_token", "sae_rare", "sae_matched", "sae_control")


def reuse_projection(layer, source_pass, receiver):
    """Store this variant's own source-pass projection, then return it on later passes."""
    seen = 0
    saved = None

    def replace(module, inputs, projected):
        nonlocal seen, saved
        seen += 1
        if seen == source_pass:
            saved = projected
        if seen > source_pass and (receiver is None or seen == receiver):
            return saved
        return projected

    return layer.register_forward_hook(replace)


def forward_loss(model, sequences, loops, source, mode, amp, receiver):
    with ExitStack() as stack:
        if "K" in mode:
            stack.callback(reuse_projection(model.layer.w_k, source, receiver).remove)
        if "V" in mode:
            stack.callback(reuse_projection(model.layer.w_v, source, receiver).remove)
        with torch.autocast(device_type=sequences.device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(sequences[:, :-1], loops)
        targets = sequences[:, 1:]
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1),
                               reduction="none").reshape_as(targets)


@torch.inference_mode()
def evaluate(model, sequences, masks, low_ids, loops, sources, device, batch_size, amp, receiver):
    variants = [(0, "")] + [(r, mode) for r in sources for mode in ("K", "V", "KV")]
    array = np.zeros((len(variants), len(GROUPS), len(sequences)), dtype=np.float64)
    counts = np.zeros((len(GROUPS), len(sequences)), dtype=np.int64)
    for start in range(0, len(sequences), batch_size):
        part = slice(start, start + batch_size)
        batch = sequences[part].to(device)
        label = torch.as_tensor(masks[part], device=device)
        selected = torch.stack((torch.ones_like(label, dtype=torch.bool), low_ids[batch[:, 1:]],
                                (label & 1) != 0, (label & 2) != 0, (label & 4) != 0))
        counts[:, part] = selected.sum(dim=-1).cpu().numpy()
        for i, (source, mode) in enumerate(variants):
            loss = forward_loss(model, batch, loops, source, mode, amp, receiver)
            if i == 0 and start == 0:
                # Hooking the final pass must leave every loss unchanged.
                identity = forward_loss(model, batch, loops, loops, "KV", amp, receiver)
                torch.testing.assert_close(loss, identity, atol=0, rtol=0)
            if not torch.isfinite(loss).all():
                raise ValueError(f"Nonfinite next-token losses in {source=} {mode=}")
            array[i, :, part] = torch.where(selected, loss, 0).sum(dim=-1, dtype=torch.float64).cpu().numpy()
        print(f"Scored {min(start + batch_size, len(sequences))}/{len(sequences)} sequences", flush=True)
    return variants, array, counts


def confidence_intervals(array, counts, replicates=4000):
    rng = np.random.default_rng(0)
    n = counts.shape[-1]
    draw = rng.multinomial(n, np.full(n, 1 / n), size=replicates)
    delta = array - array[0]
    means = delta.sum(axis=-1) / counts.sum(axis=-1)
    sampled_counts = counts @ draw.T
    sampled = (delta @ draw.T) / np.where(sampled_counts > 0, sampled_counts, np.nan)
    lower, upper = np.nanquantile(sampled, [0.025, 0.975], axis=-1)
    return means, lower, upper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sequences", type=int, default=32)
    parser.add_argument("--start-sequence", type=int, default=0)
    parser.add_argument("--source", type=int, action="append")
    parser.add_argument("--only-final", action="store_true")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    loops = checkpoint["state"]["loops"]
    step = checkpoint["state"]["step"]
    sources = args.source if args.source else range(1, loops)
    if any(not 1 <= r < loops for r in sources):
        parser.error("source passes must precede the final pass")
    model = LoopedTransformer(Config(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"], strict=True)
    model = model.to(args.device).eval()
    data = args.run / "input/bins"
    corpus = TokenSequences(str(data), "heldout", model.cfg.context)
    start, end = args.start_sequence, args.start_sequence + args.sequences
    assert 0 <= start < end <= 1024 <= len(corpus)
    sequences = corpus.get(range(start, end))
    masks = load_sae_masks(str(args.run / "teacher_sae/heldout_labels.npz"), str(data),
                           (1024, model.cfg.context))[start:end]
    low_ids = torch.as_tensor(np.load(data / "target_groups.npy") == 0, device=args.device)
    receiver = loops if args.only_final else None
    variants, array, counts = evaluate(model, sequences, masks, low_ids, loops, sources, args.device, args.batch,
                                       checkpoint["args"]["amp"] == "bf16", receiver)
    gain, lo, hi = confidence_intervals(array, counts)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "cache_reuse_sequence_sums.npz", loss_sums=array, counts=counts)
    rows = []
    for i, (source, mode) in enumerate(variants):
        for j, group in enumerate(GROUPS):
            rows.append(dict(source_pass=source, reuse=mode or "native", group=group, positions=int(counts[j].sum()),
                             nll=float(array[i, j].sum() / counts[j].sum()), penalty=float(gain[i, j]),
                             bootstrap_lower=float(lo[i, j]), bootstrap_upper=float(hi[i, j])))
    result = dict(step=step, loops=loops, sequences=args.sequences, sequence_start=start, receiver_pass=receiver,
                  checkpoint=str(args.checkpoint),
                  resampling_unit="packed held-out sequence; paired bootstrap", rows=rows)
    (args.output / "cache_reuse_probe.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved {len(rows)} rows from step {step}", flush=True)


if __name__ == "__main__":
    main()
