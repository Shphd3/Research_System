"""Run independent, atomically claimed, single-GPU experiment specifications on shared storage."""
import datetime
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import uuid

ROOT = Path("/data/250010109/MoE_Router/experiments/1202_twohop_sae_routing")
CODE = Path(__file__).resolve().parent
QUEUE = ROOT / "queue"


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(path, record):
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(record, indent=2))
    os.replace(tmp, path)


def enqueue(name, argv):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError(name)
    if not argv:
        raise ValueError("command is empty")
    dest = QUEUE / (name + ".task")
    if dest.exists() and json.loads(dest.read_text()) != argv:
        raise ValueError("refusing to replace a previous task")
    save(dest, argv)


def work(lane):
    log_dir = ROOT / "telemetry"
    inventory = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader"], text=True).strip()
    if "H100" not in inventory or len(inventory.splitlines()) != 1:
        raise RuntimeError(inventory)
    identity = dict(lane=lane, host=socket.gethostname(), inventory=inventory, start=now())
    save(ROOT / "receipts" / ("device-" + lane + ".json"), identity)
    print(identity, flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python")
    env["PYTHONPATH"] = "/data/250010109/dependency_packages/hf_transformers_qwen3:" + str(CODE) + ":" + str(CODE.parent / "1201_spectral_training") + ":" + env.get("PYTHONPATH", "")
    idle = time.monotonic()
    while time.monotonic() - idle < 5400:
        for task in sorted(QUEUE.glob("*.task")):
            claim = task.with_suffix(".claim")
            try:
                claim.mkdir()
            except FileExistsError:
                continue
            cmd = json.loads(task.read_text())
            call = dict(**identity, argv=cmd, task=task.stem, task_start=now())
            save(claim / "claim.json", call)
            print(call, flush=True)
            with (log_dir / (task.stem + ".log")).open("a", buffering=1) as out:
                try:
                    proc = subprocess.run(cmd, env=env, cwd=CODE, stdout=out, stderr=subprocess.STDOUT)
                    status = proc.returncode
                except OSError as error:
                    print(error, file=out)
                    status = 1
            call.update(exit=status, end=now())
            save(task.with_suffix(".ok" if status == 0 else ".failed"), call)
            print(task.stem, call["end"], status, flush=True)
            idle = time.monotonic()
            break
        else:
            if (QUEUE / "CLOSE").exists():
                break
            time.sleep(3)


if __name__ == "__main__":
    if sys.argv[1] == "enqueue":
        enqueue(sys.argv[2], sys.argv[3:])
    elif sys.argv[1] == "worker":
        work(sys.argv[2])
    else:
        raise ValueError(sys.argv[1])
