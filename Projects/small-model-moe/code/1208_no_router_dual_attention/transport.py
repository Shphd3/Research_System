"""Check the measured cross-node NCCL data path on either Reserved shape."""

from collections import Counter
import json
import os
from pathlib import Path
import socket

import torch
import torch.distributed as dist

from rdma import check_channel_logs


def require_rdma(device):
    world, rank = dist.get_world_size(), dist.get_rank()
    ranks = [None] * world
    dist.all_gather_object(ranks, (socket.gethostname(), device.index))
    assert sorted(Counter(host for host, _ in ranks).values()) == [world // 2] * 2
    assert len(set(ranks)) == world
    x = torch.full((1024 * 1024,), rank + 1.0, device=device)
    dist.all_reduce(x)
    assert torch.all(x == world * (world + 1) // 2)
    torch.cuda.synchronize()
    result = [None]
    if rank == 0:
        path = Path(os.environ["SD_NCCL_LOG_DIR"])
        try:
            result[0] = dict(passed=True, ranks=ranks,
                             channel_examples=check_channel_logs(path, ranks))
        except RuntimeError as error:
            result[0] = dict(passed=False, ranks=ranks, error=str(error))
        (path / "rdma-receipt.json").write_text(json.dumps(result[0], indent=2) + "\n")
        print("RDMA", json.dumps(result[0]), flush=True)
    dist.broadcast_object_list(result)
    if not result[0]["passed"]:
        raise RuntimeError(result[0]["error"])
