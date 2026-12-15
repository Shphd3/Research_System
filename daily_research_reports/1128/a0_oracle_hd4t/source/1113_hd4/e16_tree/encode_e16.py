"""Deterministic token-aligned DEV/EVAL shards on one GPU per process."""
import argparse
import fcntl
from pathlib import Path
import os
import time

import numpy as np
import torch

from e16_native import encode, load_teacher
from lm_step import configure_runtime

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "20261109_atom_concentration_regularizer/data"
SHARDS = ROOT / "shards"
N_SHARDS = 32
ROWS_PER_SHARD = 32
LENGTH = 2048
MICRO = 16


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=0)
    args = parser.parse_args()
    configure_runtime()
    torch.set_num_threads(2)
    SHARDS.mkdir(exist_ok=True)
    model, sae = load_teacher()
    jobs = [(s, i) for s in ("DEV", "EVAL") for i in range(N_SHARDS)]
    tokens = {s: np.load(DATA / f"{s}_tokens.npy", mmap_mode="r")[:-1].reshape(-1, LENGTH)
              for s in ("DEV", "EVAL")}
    order = [j for offset in range(4) for j in jobs if j[1] % 4 == (offset + args.worker) % 4]
    for split, index in order:
        dst = SHARDS / f"{split}_{index:02}.npz"
        if dst.exists():
            continue
        with dst.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if dst.exists():
                continue
            start = time.monotonic()
            lo = index * ROWS_PER_SHARD
            ids, vals = [], []
            for chunk in range(lo, lo + ROWS_PER_SHARD, MICRO):
                batch = torch.as_tensor(tokens[split][chunk:chunk + MICRO].copy(), device="cuda")
                i, v = encode(model, sae, batch)
                ids.append(i.to(torch.int16).cpu().numpy())
                vals.append(v.cpu().numpy())
            temp = dst.with_name(f"{dst.stem}.{os.getpid()}.tmp.npz")
            np.savez(temp, indices=np.concatenate(ids), values=np.concatenate(vals),
                     row_start=lo, row_stop=lo+ROWS_PER_SHARD, precision="qwen_bf16_sae_fp32")
            temp.replace(dst)
            print(f"{dst.name} {time.monotonic()-start:.3f}s", flush=True)


if __name__ == "__main__":
    main()
