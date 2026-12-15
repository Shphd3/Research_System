"""Run both checkpoint-separated training segments in one Reserved job."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import torch

from multinode import node_rank, rendezvous


def main(root, attempt, policy=None):
    if os.environ["RESOURCE_PROFILE"] != "h100-2x2-reserved-sd-moe":
        raise RuntimeError("Expected the registered four-H100 Reserved profile.")
    release = Path.cwd()
    receipts = root / "receipts"
    subprocess.run(["sha256sum", "--check", "--quiet", str(receipts / f"release_{attempt}.sha256")],
                   check=True, cwd=release)
    subprocess.run(["sha256sum", "--check", "--quiet", str(receipts / "dependencies.sha256")], check=True)
    devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    if len(devices) != 2 or any("H100" not in d.name or "MIG" in d.name or
                                d.total_memory < 75 * 2**30 for d in devices):
        raise RuntimeError(f"Expected two full 80 GB H100s per node, got {devices}.")
    node = node_rank()
    coordination = receipts / f"coord_{attempt}"
    coordination.mkdir(parents=True, exist_ok=True)
    run_root = root / ("formal_common" if policy else "formal")
    with (coordination / f"node-{node}.log").open("a", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        print(f"node={node} host={socket.gethostname()} devices={devices} torch={torch.__version__}", flush=True)
        subprocess.run(["nvidia-smi", "-L"], check=True)
        session, address = rendezvous(coordination, node)
        for key in ("MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK"):
            os.environ.pop(key, None)
        config = json.loads((release / "config.json").read_text())
        cut = config["source_step"] + config["fade_updates"]
        completed = run_root / "fade" / "completion.json"
        if policy or (completed.is_file() and json.loads(completed.read_text())["optimizer_step"] == cut):
            stages = ("detail",)
        else:
            stages = ("fade", "detail")
        for stage in stages:
            log_dir = session / stage
            log_dir.mkdir(exist_ok=True)
            env = dict(os.environ, NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,NET,GRAPH",
                       NCCL_DEBUG_FILE=str(log_dir / "nccl.%h.%p.log"), NCCL_IB_DISABLE="0",
                       SD_NCCL_LOG_DIR=str(log_dir), TORCH_NCCL_ENABLE_MONITORING="0",
                       TORCH_NCCL_ASYNC_ERROR_HANDLING="1")
            port = 29785 if stage == "fade" else 29786
            cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes=2", "--nproc-per-node=2",
                   f"--node-rank={node}", f"--master-addr={address}", f"--master-port={port}",
                   "--max-restarts=0", "train_branch.py", "--config", "config.json", "--stage", stage,
                   "--run-root", str(run_root)]
            if policy:
                cmd.extend(["--router-common-policy", policy])
            print("LAUNCH", json.dumps(cmd), flush=True)
            subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], *sys.argv[3:])
