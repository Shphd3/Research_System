"""Launch the four training ranks across the two Reserved workers."""

import os
from pathlib import Path
import socket
import subprocess
import sys

import torch

from multinode import node_rank, rendezvous

root = Path(__file__).resolve().parents[1]
release = Path(__file__).resolve().parent
subprocess.run(["sha256sum", "-c", "--quiet", str(root / "receipts/release.sha256")],
               cwd=release, check=True)
subprocess.run(["sha256sum", "-c", "--quiet", str(root / "receipts/dependencies.sha256")],
               check=True)
per_node = {"h100-2x2-reserved-sd-moe": 2, "h100-2x1-reserved-attention-pair": 1}[
    os.environ["RESOURCE_PROFILE"]
]
devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
assert len(devices) == per_node and all("H100" in d.name and "MIG" not in d.name and
                                 d.total_memory > 75 * 2**30 for d in devices), devices
node = node_rank()
coord = root / "receipts" / "coord"
coord.mkdir(exist_ok=True)
print(f"node={node} host={socket.gethostname()} devices={devices}", flush=True)
session, address = rendezvous(coord, node)
for key in ("MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK"):
    os.environ.pop(key, None)
env = dict(os.environ, NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,NET,GRAPH",
           NCCL_DEBUG_FILE=str(session / "nccl.%h.%p.log"), NCCL_IB_DISABLE="0",
           SD_NCCL_LOG_DIR=str(session), TORCH_NCCL_ENABLE_MONITORING="0",
           TORCH_NCCL_ASYNC_ERROR_HANDLING="1")
cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes=2", f"--nproc-per-node={per_node}",
       f"--node-rank={node}", f"--master-addr={address}", "--master-port=29786",
       "--max-restarts=0", str(release / "train.py"), "--bases", str(root / "bases.pt"),
       "--output", str(root / "formal"), "--physical-ranks", str(per_node * 2)]
print("LAUNCH", cmd, flush=True)
raise SystemExit(subprocess.call(cmd, env=env))
