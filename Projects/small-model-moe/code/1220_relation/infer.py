"""Score P0 at the native final layer of one frozen V6-d384 checkpoint."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.nn.functional import cross_entropy
from v6score import load_net


def batch_inputs(rows):
    return tuple(torch.tensor([r[key] for r in rows], device="cuda", dtype=torch.long)
                 for key in ("ids", "labels", "ans"))


def last_token(module, args):
    return (args[0][:, -1:],)


def preflight(net, sample):
    ids, labels, _ = batch_inputs(sample)
    original = net(ids)[:, -1].contiguous()
    with net.head.register_forward_pre_hook(last_token):
        fast = net(ids)[:, 0]
        replay = net(ids)[:, 0]
    if not torch.isfinite(original).all() or not torch.isfinite(fast).all():
        raise ValueError("Nonfinite smoke logits")
    error = (original - fast).abs()
    candidate_error = error.gather(1, labels).max().item()
    repeat = torch.equal(fast, replay)
    print(f"smoke shape={tuple(ids.shape)} max_candidate_error={candidate_error:.8g} "
          f"max_vocab_error={error.max().item():.8g} exact_replay={repeat}", flush=True)
    if not repeat or candidate_error >= 1e-3:
        raise RuntimeError("Last-token readout or replay check failed")


@torch.inference_mode()
def main(args):
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    with args.panel.open() as source:
        rows = sorted(map(json.loads, source), key=lambda r: r["id"])
    n = len(rows)
    if not n or [r["id"] for r in rows] != list(range(n)) or args.batch <= 0:
        raise ValueError("Expected a nonempty contiguous panel and a positive batch size")
    groups = defaultdict(list)
    for row in rows:
        if (len(set(row["labels"])) != 2 or len(row["labels"]) != 2
                or row["ans"] not in (0, 1) or not 0 < len(row["ids"]) <= 256):
            raise ValueError(f"Invalid prompt or candidates at id={row['id']}")
        groups[len(row["ids"])].append(row)

    net = load_net(args.checkpoint)
    expected = "v6" if args.arm == "full" else "latest"
    if (net.checkpoint_step, net.arm, net.d, net.cfg["seed"], net.n_loops) != (30518, expected, 384, 42, 10):
        raise ValueError("Unexpected checkpoint step, arm, width, seed or depth")
    if net.head.weight.dtype != torch.float32 or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Expected FP32 with TF32 disabled")
    print(f"step=30518 arm={net.arm} seed=42 width=384 FP32 batch={args.batch} "
          f"rows={n} lengths={sorted(groups)}", flush=True)
    for group in groups.values():
        preflight(net, group[:min(4, args.batch)])

    logits = np.full((n, 2), np.nan, dtype=np.float32)
    nll = np.full(n, np.nan, dtype=np.float32)
    count = 0
    with net.head.register_forward_pre_hook(last_token):
        for group in groups.values():
            for start in range(0, len(group), args.batch):
                batch = group[start:start + args.batch]
                ids, labels, answer = batch_inputs(batch)
                index = [r["id"] for r in batch]
                scores = net(ids)[:, 0]
                target = labels.gather(1, answer[:, None]).squeeze(1)
                logits[index] = scores.gather(1, labels).cpu().numpy()
                nll[index] = cross_entropy(scores, target, reduction="none").cpu().numpy()
                count += len(batch)
                if count % 1024 == 0:
                    print(f"{args.arm} scored {count}/{n}", flush=True)
    if not np.isfinite(logits).all() or not np.isfinite(nll).all():
        raise ValueError("Incomplete panel or nonfinite scores")
    np.savez(args.out, logits=logits, nll=nll, id=np.arange(n), ans=[r["ans"] for r in rows])
    print(f"{args.arm} saved {n} rows to {args.out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("arm", choices=("full", "latest"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--batch", type=int, default=32)
    main(parser.parse_args())
