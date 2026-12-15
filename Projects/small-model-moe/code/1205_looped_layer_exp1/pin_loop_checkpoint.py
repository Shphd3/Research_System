"""Retain one exact adaptive-run checkpoint before the rolling window expires."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import torch


def pin(run, step, loops, wait_seconds):
    primary = run / "main"
    archive = run / "analysis_checkpoints"
    archive.mkdir(exist_ok=True)
    dest = archive / f"r{loops}_paired_step{step:08d}.pt"
    receipt = dest.with_suffix(".json")
    candidates = (primary / f"ckpt_step{step:08d}.pt", primary / f"plateau_R{loops}.pt")
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() <= deadline:
        for source in candidates:
            tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
            try:
                os.link(source, tmp)
            except FileNotFoundError:
                continue
            try:
                state = torch.load(tmp, map_location="cpu", weights_only=True, mmap=True)["state"]
                if state["step"] != step:
                    continue
                with (primary / "log.jsonl").open() as log_file:
                    matching_eval = False
                    for line in log_file:
                        try:
                            event = json.loads(line.replace("\0", ""))
                        except json.JSONDecodeError:
                            continue
                        if (event.get("kind"), event.get("step"), event.get("loops")) == ("eval", step, loops):
                            matching_eval = True
                            break
                if not matching_eval:
                    continue
                # A plateau may add a pass before the rolling save, with the same weights.
                if state["loops"] not in (loops, loops + 1):
                    raise ValueError(f"Unexpected {state['loops']=} in {source}")
                os.replace(tmp, dest)
                result = dict(status="PINNED", step=step, evaluated_loops=loops, saved_loops=state["loops"],
                              checkpoint=str(dest), source=str(source),
                              time=datetime.now(timezone.utc).isoformat())
                receipt.write_text(json.dumps(result, indent=2) + "\n")
                print(result, flush=True)
                return
            finally:
                tmp.unlink(missing_ok=True)
        time.sleep(5)
    raise TimeoutError(f"Step {step} did not become available in the rolling or plateau checkpoint")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--loops", type=int, required=True)
    parser.add_argument("--wait-seconds", type=int, required=True)
    args = parser.parse_args()
    pin(args.run, args.step, args.loops, args.wait_seconds)
