"""Replay the held-out loss and per-pass Q/K/V at shared starts and paired ends."""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from experiment1 import Config, LatentSVD, LoopedTransformer, TokenSequences
from migrate_checkpoint import sha


CONTEXT = 4096
TARGETS_PER_UPDATE = 64 * CONTEXT
FORKS = (
    (1, 17000, 30000, "fixed_r1_parallel", "main/plateau_R2.pt"),
    (2, 30000, 41000, "fixed_r2_matched", "main/plateau_R3.pt"),
    (3, 41000, 51000, "fixed_r3_parallel", "paired_r4_finish/final.pt"),
)


def read_evaluation(path, step, loops):
    if not path.is_file():
        return None
    matching = []
    for line in path.read_bytes().replace(b"\0", b"").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row["step"] == step and row["loops"] == loops:
            if row["kind"] == "eval":
                matching.append(row["eval/loss"])
            elif row["kind"] == "loop_added":
                matching.append(row["eval/loss_after_add"])
    return matching[-1] if matching else None


def checkpoints(root, phase):
    listed = set()
    for r, start, end, fixed, added_path in FORKS:
        if phase is not None and r != phase:
            continue
        for tag, source, step, native, depth in (
            ("fork", f"main/plateau_R{r}.pt", start, r, r),
            ("instant", f"main/plateau_R{r}.pt", start, r, r + 1),
            ("fixed", f"{fixed}/final.pt", end, r, r),
            ("added", added_path, end, r + 1, r + 1),
        ):
            key = f"{step}_r{native}_eval{depth}"
            if key in listed:
                continue
            listed.add(key)
            path = root / source
            if path.is_file():
                reference = read_evaluation(path.parent / "log.jsonl", step, depth)
                if reference is None:
                    raise ValueError(f"{tag}: missing native/instant log evaluation for {path} at {step}/{depth}")
                yield key, path, step, native, depth, reference
    if phase in (None, 3):
        path = root / "analysis_checkpoints/r4_resume_step48800.pt"
        if path.is_file():
            reference = read_evaluation(root / "paired_r4_finish/log.jsonl", 48800, 4)
            yield "48800_r4_eval4", path, 48800, 4, 4, reference
        finish = root / "paired_r4_finish"
        before_final = finish / "eval_checkpoints/ckpt_step00050000.pt"
        if before_final.is_file() and (finish / "final.pt").is_file():
            reference = read_evaluation(finish / "log.jsonl", 50000, 4)
            assert reference is not None
            yield "50000_r4_eval4", before_final, 50000, 4, 4, reference
        fixed = root / "fixed_r3_parallel"
        matched = fixed / "eval_checkpoints/ckpt_step00050000.pt"
        if matched.is_file():
            reference = read_evaluation(fixed / "log.jsonl", 50000, 3)
            assert reference is not None
            yield "50000_r3_eval3", matched, 50000, 3, 3, reference


@torch.inference_mode()
def replay(model, seqs, depth, device, autocast):
    losses = np.empty((len(seqs), CONTEXT), dtype=np.float32)
    for lo in range(0, len(seqs), 4):
        hi = min(lo + 4, len(seqs))
        batch = seqs.get(range(lo, hi)).to(device)
        with autocast():
            logits = model(batch[:, :-1], depth)
            nll = F.cross_entropy(logits.flatten(0, 1).float(), batch[:, 1:].reshape(-1), reduction="none")
        losses[lo:hi] = nll.view(hi - lo, CONTEXT).cpu().numpy()
    if not np.isfinite(losses).all():
        raise ValueError("Non-finite per-position NLL")
    return losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    seqs = TokenSequences(str(args.run / "input/bins"), "heldout", CONTEXT, limit=1024)
    assert len(seqs) == 1024
    device = torch.device("cuda")
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    torch.set_num_threads(4)
    for key, path, step, native, depth, reference in checkpoints(args.run, args.phase):
        folder = args.output / "replay" / key
        receipt = folder / "receipt.json"
        if receipt.is_file():
            continue
        folder.mkdir(exist_ok=True, parents=True)
        print(f"Replaying {path.name} at {step} R={native} as R={depth}", flush=True)
        ck = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
        assert ck["state"]["step"] == step and ck["state"]["loops"] == native
        model = LoopedTransformer(Config(**ck["config"])).to(device).eval()
        model.load_state_dict(ck["model"])
        del ck
        losses = replay(model, seqs, depth, device, autocast)
        actual = float(losses.mean(dtype=np.float64))
        if reference is not None and not math.isclose(actual, reference, abs_tol=0.003):
            raise ValueError((step, native, depth, actual, reference))
        with (folder / "nll.tmp").open("wb") as handle:
            np.save(handle, losses)
        (folder / "nll.tmp").replace(folder / "nll.npy")
        specs = SimpleNamespace(svd_sequences=32, svd_top=32, measure_query_svd=True)
        LatentSVD(model, seqs, specs, device, autocast, str(folder)).measure(step, depth)
        record = dict(step=step, train_loops=native, eval_loops=depth, checkpoint=str(path),
                      checkpoint_sha256=sha(path), log_nll=reference, replay_nll=actual,
                      targets=int(losses.size), spectrum_positions=32 * CONTEXT)
        temporary = receipt.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(receipt)
        print(json.dumps(record), flush=True)
        del model, losses


if __name__ == "__main__":
    main()
