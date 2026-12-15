"""Launch the startup and continuing trajectory inside one 2×H100 + 2×H100 job."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from multinode import launch, node_rank, publish, read, rendezvous


HERE = Path(__file__).resolve().parent
REPORT = Path("/data/250010109/Research_System/Projects/small-model-moe/code/render_conditional_capacity.py")


def refresh_report(experiment):
    if REPORT.is_file():
        subprocess.run([sys.executable, str(REPORT), "--experiment", str(experiment)], check=False)


def update_report(experiment):
    while True:
        refresh_report(experiment)
        time.sleep(60)


def gate(run, steps):
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [row["optimizer_step"] for row in rows] == list(range(1, steps + 1))
    for index, row in enumerate(rows, 1):
        assert row["tokens_seen"] == index * 262_144
        assert row["effective_tokens_per_update"] == row["global_eligible_tokens"] == 262_144
        assert math.isfinite(row["lm_loss"]) and math.isfinite(row["total_loss"])
        assert all(layer["assignments"] == 4 * 262_144 for layer in row["layers"])
        for layer in row["layers"][4:]:
            assert sum(layer["expert_counts"][:4]) == 262_144
            assert sum(layer["expert_counts"][4:]) == 3 * 262_144
    assert rows[-1]["router_parameter_max_change"] > 0
    accumulator = EventAccumulator(str(run / "tensorboard")).Reload()
    tags = {
        "tokens/train_lm_loss": "tokens_seen",
        "updates/train_lm_loss": "optimizer_step",
        "tokens/train_total_loss": "tokens_seen",
        "updates/learning_rate": "optimizer_step",
        "progress/tokens_seen": "optimizer_step",
        "progress/optimizer_step": "tokens_seen",
        "progress/effective_tokens_per_update": "optimizer_step",
    }
    for tag, coordinate in tags.items():
        events = accumulator.Scalars(tag)
        assert [event.step for event in events] == [row[coordinate] for row in rows]
        assert all(math.isfinite(event.value) for event in events), tag
    completion = read(run / "completion.json")
    assert completion["status"] == "BOUNDED_TEST_COMPLETE"
    checkpoint = Path(completion["checkpoint"])
    manifest = read(checkpoint / "manifest.json")
    assert manifest["optimizer_step"] == steps and manifest["tokens_seen"] == steps * 262_144
    for rank in range(4):
        assert (checkpoint / f"rng_rank_{rank:05d}.pt").is_file()
    (run / "completion.json").replace(run / "startup_completion.json")
    return {"status": "PASS", "optimizer_step": steps, "effective_tokens": steps * 262_144,
            "loss": rows[-1]["lm_loss"], "checkpoint": str(checkpoint), "tensorboard_tags": list(tags)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    node = node_rank()
    devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    if len(devices) != 2 or any("H100" not in d.name or "MIG" in d.name or d.total_memory < 70 * 2**30 for d in devices):
        raise RuntimeError(f"Expected exactly two full 80 GB H100 devices on {socket.gethostname()}: {devices}")
    coordinator = run.parent / "coord" / run.name
    coordinator.mkdir(parents=True, exist_ok=True)
    with (coordinator / f"node-{node}.log").open("a", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        print(f"node={node} host={socket.gethostname()} devices={devices}", flush=True)
        print(subprocess.check_output(["nvidia-smi", "--list-gpus"], text=True), flush=True)
        session, address = rendezvous(coordinator, node)
        print(f"rendezvous={session} master={address}", flush=True)
        if run.exists():
            if node == 0:
                publish(session / "startup_gate.json", {"status": "FAILED", "reason": "run directory already exists"})
            return 1
        if node == 0:
            threading.Thread(target=update_report, args=(run.parents[1],), daemon=True).start()
        config = HERE / "config.json"
        steps = read(config)["embedded_startup_updates"]
        base = [str(HERE / "train_candidate.py"), "--config", str(config), "--run-dir", str(run), "--save-final", "--evaluate"]
        status = launch(session, node, address, 1, [*base, "--stop-step", str(steps)])
        if status:
            if node == 0:
                publish(session / "startup_gate.json", {"status": "FAILED", "returncode": status})
            return status
        decision_file = session / "startup_gate.json"
        if node == 0:
            try:
                decision = gate(run, steps)
            except Exception as exc:
                publish(decision_file, {"status": "FAILED", "reason": repr(exc)})
                raise
            decision["at_utc"] = datetime.now(timezone.utc).isoformat()
            publish(decision_file, decision)
            publish(run / "startup_gate.json", decision)
            print("STARTUP", json.dumps(decision), flush=True)
        else:
            deadline = time.monotonic() + 180
            while not decision_file.is_file() and time.monotonic() < deadline:
                time.sleep(1)
            if not decision_file.is_file():
                raise TimeoutError("Master did not publish the startup decision")
            decision = read(decision_file)
        if decision["status"] != "PASS":
            return 1
        status = launch(session, node, address, 2, [*base, "--resume"])
        if node == 0:
            refresh_report(run.parents[1])
        return status


if __name__ == "__main__":
    sys.exit(main())
