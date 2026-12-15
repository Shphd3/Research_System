"""Start the validated native A0 data lanes on two ACP hosts."""
import os
import socket
import subprocess
import sys
from pathlib import Path

import torch
from multinode import node_rank, rendezvous

root=Path(sys.argv[1])
node=node_rank()
attempt=os.environ.get("E06_ATTEMPT", "")
receipt=root/"receipts"/f"coord{attempt}"
receipt.mkdir(parents=True,exist_ok=True)
with (receipt/f"node-{node}.log").open("a",buffering=1) as log:
    os.dup2(log.fileno(),1)
    os.dup2(log.fileno(),2)
    assert os.environ["RESOURCE_PROFILE"]=="h100-2x2-reserved-sd-moe"
    subprocess.run(["sha256sum","--check","--quiet",str(root/"receipts"/f"release{attempt}.sha256")],check=True)
    devices=[torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    assert len(devices)==2 and all("H100" in d.name and "MIG" not in d.name and d.total_memory>=75*2**30
                                  for d in devices),devices
    print(node,socket.gethostname(),devices,torch.__version__,flush=True)
    subprocess.run(["nvidia-smi","-L"],check=True)
    session,address=rendezvous(receipt,node)
    print(session,address,flush=True)
    for key in ("MASTER_ADDR","MASTER_PORT","WORLD_SIZE","RANK","LOCAL_RANK","LOCAL_WORLD_SIZE","GROUP_RANK"):
        os.environ.pop(key,None)
    os.environ.update(NCCL_DEBUG="INFO",NCCL_DEBUG_SUBSYS="INIT,NET,GRAPH",NCCL_DEBUG_FILE=str(session/"nccl.%h.%p.log"),
                      NCCL_IB_DISABLE="0",SD_NCCL_LOG_DIR=str(session),TORCH_NCCL_ENABLE_MONITORING="0")
    os.execv(sys.executable,[sys.executable,"-m","torch.distributed.run","--nnodes=2","--nproc-per-node=2",
             f"--node-rank={node}",f"--master-addr={address}","--master-port=29780","--max-restarts=0",
             "train.py","--config","config.json","--out-dir",str(root/"formal")])
