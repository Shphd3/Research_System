"""Run independent paired trials on the four GPUs in one reserved worker."""
import concurrent.futures
import datetime
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import tempfile

ROOT = Path("/data/250010109/MoE_Router/experiments/1201_spectral_training")
QUEUE = ROOT / "queue"
CODE = Path(__file__).resolve().parent

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def atomic_json(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as output:
        json.dump(value, output)
        path_tmp = output.name
    os.replace(path_tmp, path)

def run_lane(device):
    last_work = time.monotonic()
    while time.monotonic() - last_work < 3600:
        for spec in sorted(QUEUE.glob("*.task")):
            name = spec.stem
            cmd = json.loads(spec.read_text())
            if not all((QUEUE / (key + ".ok")).is_file() for key in cmd.get("requires", [])):
                continue
            try:
                (QUEUE / (name + ".claimed")).mkdir()
            except FileExistsError:
                continue
            output = ROOT / "runs" / name
            output.mkdir(exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device))
            start = now()
            print(start, "start", name, "gpu", device, flush=True)
            with (output / "worker.log").open("a") as log:
                proc = subprocess.run([sys.executable, *cmd["args"]], cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT)
            result = dict(start=start, end=now(), gpu=device, host=socket.gethostname(), exit=proc.returncode, argv=cmd["args"])
            atomic_json(QUEUE / (name + (".ok" if proc.returncode == 0 else ".failed")), result)
            print(result["end"], "finish", name, proc.returncode, flush=True)
            last_work = time.monotonic()
            break
        else:
            if (QUEUE / "CLOSE").exists():
                return
            time.sleep(2)

if __name__ == "__main__":
    inv = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader"], text=True)
    tag=os.environ.get("SPECTRAL_LANE","single-node")
    (ROOT / "receipts" / f"devices-{tag}.csv").write_text(inv)
    devices = [row for row in inv.strip().splitlines() if row]
    print(inv, flush=True)
    expected=int(os.environ.get("SPECTRAL_DEVICE_COUNT",4))
    if len(devices) != expected or any("H100" not in row for row in devices):
        raise RuntimeError(f"Expected {expected} H100 GPU(s); inventory mismatch")
    with concurrent.futures.ThreadPoolExecutor(expected) as pool:
        list(pool.map(run_lane, range(expected)))
