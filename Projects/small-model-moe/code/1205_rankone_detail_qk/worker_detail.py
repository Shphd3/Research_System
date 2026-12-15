"""Validate the ACP hardware, rendezvous and launch the frozen formal recipe."""
import os
from pathlib import Path
import socket
import subprocess
import sys

import torch

from multinode import node_rank, rendezvous


root = Path(sys.argv[1])
node = node_rank()
attempt = os.environ.get("DETAIL_ATTEMPT", "01")
output_name = os.environ.get("DETAIL_OUTPUT_NAME", "formal")
if Path(output_name).name != output_name or not output_name:
    raise ValueError("DETAIL_OUTPUT_NAME must be a single run directory name.")
coordination = root / "receipts" / f"coord_{attempt}"
coordination.mkdir(parents=True, exist_ok=True)
with (coordination / f"node-{node}.log").open("a", buffering=1) as log:
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    if os.environ["RESOURCE_PROFILE"] != "h100-2x2-reserved-sd-moe":
        raise ValueError("Unexpected resource profile.")
    subprocess.run(["sha256sum", "--check", "--quiet", str(root / "receipts" / f"release_{attempt}.sha256")], check=True)
    devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    if len(devices) != 2 or any("H100" not in d.name or "MIG" in d.name or d.total_memory < 75 * 2**30 for d in devices):
        raise ValueError(f"Expected two full H100s per worker, received {devices}")
    print(node, socket.gethostname(), devices, torch.__version__, flush=True)
    subprocess.run(["nvidia-smi", "-L"], check=True)
    session, address = rendezvous(coordination, node)
    print(session, address, flush=True)
    for key in ("MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK"):
        os.environ.pop(key, None)
    os.environ.update(NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,NET,GRAPH",
                      NCCL_DEBUG_FILE=str(session / "nccl.%h.%p.log"), NCCL_IB_DISABLE="0",
                      SD_NCCL_LOG_DIR=str(session), TORCH_NCCL_ENABLE_MONITORING="0")
    resume = ["--resume", os.environ["DETAIL_RESUME"]] if os.environ.get("DETAIL_RESUME") else []
    os.execv(sys.executable, [sys.executable, "-m", "torch.distributed.run", "--nnodes=2", "--nproc-per-node=2",
                             f"--node-rank={node}", f"--master-addr={address}", "--master-port=29785",
                             "--max-restarts=0", "run_detail.py", "--config", "config.json", "--out-dir", str(root / output_name), *resume])
