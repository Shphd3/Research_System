"""Run the SD-MoE stages serially with both ACP workers on every launch."""
import contextlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from uuid import uuid4


def publish(path, value):
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value) + "\n")
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def node_rank():
    for key in ("PET_NODE_RANK", "NODE_RANK"):
        if os.environ.get(key) in ("0", "1"):
            return int(os.environ[key])
    match = re.search(r"-(master|worker)-(\d+)(?:\.|$)", socket.gethostname())
    if match:
        # ACP names its sole follower worker-0, alongside master-0.
        return 0 if match[1] == "master" else 1
    if os.environ.get("RANK") in ("0", "1"):
        return int(os.environ["RANK"])
    raise RuntimeError("ACP worker has no usable node rank")


def rendezvous(root, node):
    nonce = uuid4().hex
    if node == 0:
        address = (os.environ.get("PET_MASTER_ADDR") or os.environ.get("MASTER_ADDR")
                   or subprocess.check_output(["hostname", "-i"], text=True).split()[0])
        session = root / nonce
        session.mkdir()
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if node == 0:
            peer = read(root / "peer.json")
            if peer:
                publish(root / "offer.json", {"peer": peer, "master": nonce, "address": address})
                if read(session / "ack.json") == peer:
                    publish(session / "go.json", peer)
                    return session, address
        else:
            publish(root / "peer.json", nonce)
            offer = read(root / "offer.json")
            if offer and offer["peer"] == nonce:
                session = root / offer["master"]
                publish(session / "ack.json", nonce)
                if read(session / "go.json") == nonce:
                    return session, offer["address"]
        time.sleep(1)
    raise TimeoutError("Both ACP workers did not confirm rendezvous")


def launch(session, node, address, index, arguments):
    logs = session / f"nccl-{index:03d}"
    logs.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in (
        "MASTER_ADDR", "MASTER_PORT", "WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK")}
    root = Path(__file__).resolve().parent
    base = root.parent / "20261031_dense_order_aligned_moe_baseline"
    env.update(PYTHONPATH=os.pathsep.join(map(str, (root, base, base / "vendor"))),
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               TOKENIZERS_PARALLELISM="false", PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python",
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="2",
               TORCH_NCCL_ASYNC_ERROR_HANDLING="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    env.update(NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,NET,GRAPH",
               NCCL_DEBUG_FILE=str(logs / "nccl.%h.%p.log"), NCCL_IB_DISABLE="0",
               SD_NCCL_LOG_DIR=str(logs), TORCH_NCCL_ENABLE_MONITORING="0")
    return subprocess.call(["torchrun", "--nnodes=2", "--nproc-per-node=2",
        f"--node-rank={node}", f"--master-addr={address}", f"--master-port={29760 + index}",
        *arguments], env=env)


def dispatch(arguments):
    session = Path(os.environ["SD_COORDINATOR_DIR"])
    index_path = session / "producer.json"
    index = (read(index_path) or 0) + 1
    publish(index_path, index)
    publish(session / f"command-{index:03d}.json", arguments)
    address = os.environ["SD_MASTER"]
    code = launch(session, 0, address, index, arguments)
    if code:
        return code
    done = session / f"return-{index:03d}.json"
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        result = read(done)
        if result is not None:
            return result
        time.sleep(1)
    raise TimeoutError("Worker 1 did not acknowledge stage exit")


def follower(session, address):
    index = 1
    while True:
        final_code = read(session / "finished.json")
        if final_code is not None:
            return final_code
        arguments = read(session / f"command-{index:03d}.json")
        if arguments is None:
            time.sleep(1)
            continue
        code = launch(session, 1, address, index, arguments)
        publish(session / f"return-{index:03d}.json", code)
        if code:
            return code
        index += 1


def worker(launch_key, stage="all"):
    import torch

    node = node_rank()
    root = Path.cwd() / "acp_receipts" / "multinode" / launch_key
    root.mkdir(parents=True, exist_ok=True)
    with (root / f"node-{node}.log").open("a", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
            assert len(devices) == 2 and all(
                "H100" in device.name and "MIG" not in device.name and device.total_memory >= 70 * 2**30
                for device in devices), devices
            print(f"node={node} host={socket.gethostname()} devices={devices}", flush=True)
            session, address = rendezvous(root, node)
            print(f"rendezvous={session} master={address}", flush=True)
            if node == 1:
                return follower(session, address)
            os.environ.update(SD_COORDINATOR_DIR=str(session), SD_MASTER=address,
                              SD_RUN_ROOT=str(Path.cwd() / "runs-14-2x2"))
            code = 1
            try:
                code = subprocess.call(["bash", "worker.sh", "14", stage])
                return code
            finally:
                publish(session / "finished.json", code)


if __name__ == "__main__":
    action, *arguments = sys.argv[1:]
    if action == "dispatch":
        raise SystemExit(dispatch(arguments))
    if action != "worker" or len(arguments) not in (1, 2):
        raise SystemExit("usage: multinode.py worker LAUNCH_KEY [STAGE] | dispatch COMMAND...")
    raise SystemExit(worker(*arguments))
