"""Check real cross-host NCCL data channels before accepting a train stage."""
from collections import Counter
import json
import os
from pathlib import Path
import re
import socket
import time

import torch
import torch.distributed as dist


def check_channel_logs(log_dir):
    deadline = time.monotonic() + 25
    rdma = re.compile(r"via NET/IB[^\s]*/GDRDMA\b")
    socket_transport = re.compile(r"via NET/Socket\b|Using network Socket\b")
    examples = {}
    while time.monotonic() < deadline:
        files = sorted(log_dir.glob("nccl.*.log"))
        for path in files:
            lines = path.read_text(errors="replace").splitlines()
            if any(socket_transport.search(line) for line in lines):
                raise RuntimeError(f"NCCL selected Socket data transport in {path}")
            channels = [line.strip() for line in lines if rdma.search(line)]
            if channels:
                host = path.name.removeprefix("nccl.").rsplit(".", 2)[0]
                examples.setdefault(host, channels[0])
        if len(examples) == 2:
            return examples
        time.sleep(.5)
    raise RuntimeError(f"Missing cross-node IB/GDRDMA channel evidence from both workers in {log_dir}")


def require_rdma(device):
    rank = dist.get_rank()
    hosts = [None] * dist.get_world_size()
    dist.all_gather_object(hosts, (socket.gethostname(), device.index))
    assert sorted(Counter(host for host, _ in hosts).values()) == [2, 2] and len(set(hosts)) == 4, hosts
    x = torch.full((1024 * 1024,), float(rank + 1), device=device)
    dist.all_reduce(x)
    assert torch.all(x == 10)
    torch.cuda.synchronize()
    receipt = [None]
    if rank == 0:
        root = Path(os.environ["SD_NCCL_LOG_DIR"])
        try:
            receipt[0] = dict(passed=True, ranks=hosts, bytes=x.numel() * x.element_size(),
                              channel_examples=check_channel_logs(root))
        except RuntimeError as error:
            receipt[0] = dict(passed=False, ranks=hosts, reason=str(error))
        (root / "rdma-receipt.json").write_text(json.dumps(receipt[0], indent=2) + "\n")
        print("RDMA", json.dumps(receipt[0]), flush=True)
    dist.broadcast_object_list(receipt)
    if not receipt[0]["passed"]:
        raise RuntimeError(receipt[0]["reason"])
