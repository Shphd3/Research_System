"""Launch the registered single-node four-GPU E06 panel; save durable evidence."""
import argparse
import concurrent.futures
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

ROOT = Path("/data/250010109/MoE_Router/experiments/1203_attention_encoder_split")
RECEIPTS = ROOT / "receipts"
PLAN = ROOT / "config/plan.json"
SOURCE = ROOT / "source"
ARMS = ["dense_narrow", "dense_wide", "post_e4", "pre_e4", "pre_e4_fast_common",
        "pre_e2", "pre_e8", "pre_random_e4", "sharedkv_dense", "sharedkv_pre_e4",
        "sharedkv_post_e4", "dual_noexpert", "pre_e4_freq"]
SEEDS = (17, 29, 43)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def prepare():
    here = Path(__file__).resolve().parent
    audited = json.loads((RECEIPTS / "paired_data_preflight.json").read_text())
    train, val = (audited["rows"][key]["path"] for key in ("train", "validation"))
    cfg = {"common_args": ["--train-bin", train, "--val-bin", val, "--steps", "512",
           "--batch", "16", "--seq", "128", "--vocab", "151936", "--dtype", "uint32",
           "--device", "cuda", "--eval-every", "64", "--eval-batches", "64"],
           "runs": [], "source_sha256": {}, "device_count": 4, "seeds": SEEDS}
    for i, seed in enumerate(SEEDS):
        for k, arm in enumerate(ARMS):
            cfg["runs"].append({"arm": arm, "seed": seed, "slot": (k+i)%4})
    SOURCE.mkdir(parents=True, exist_ok=True)
    if not (here/"train.py").is_file():
        raise FileNotFoundError(here/"train.py")
    paths = [here / "train.py", here / "launch_workers.py", here / "launch_reserved.sh"]
    for name in ("model.py", "network.py"):
        if (here/name).is_file():
            paths.append(here/name)
    if PLAN.is_file():
        old = json.loads(PLAN.read_text())
        if old.get("source_sha256") != {p.name: sha(p) for p in paths}:
            raise RuntimeError("Existing manifest has different sources; keep first immutable receipt")
    for p in paths:
        dest = SOURCE / p.name
        if dest.exists() and sha(dest) != sha(p):
            raise RuntimeError(f"Conflicting frozen source {dest.name}")
        if not dest.exists():
            shutil.copy2(p, dest)
        cfg["source_sha256"][p.name] = sha(dest)
    atomic(PLAN, cfg)


def hardware():
    import torch
    if torch.cuda.device_count() != 4:
        raise RuntimeError(f"Expected 4 devices, found {torch.cuda.device_count()}")
    gpus = []
    for i in range(4):
        prop = torch.cuda.get_device_properties(i)
        if "H100" not in prop.name or prop.total_memory < 75*2**30:
            raise RuntimeError(f"Unexpected GPU {prop}")
        bus = ctypes.create_string_buffer(32)
        cuda = ctypes.CDLL("libcudart.so.12")
        if cuda.cudaDeviceGetPCIBusId(bus, len(bus), i) != 0:
            raise RuntimeError(f"Cannot determine PCI bus for GPU {i}")
        result = subprocess.check_output(["nvidia-smi", "-i", bus.value.decode(),
              "--query-gpu=uuid,name,memory.total", "--format=csv,noheader,nounits"], text=True)
        uid, name, mib = map(str.strip, result.strip().split(","))
        tensor = torch.eye(4, device=f"cuda:{i}")
        assert (tensor @ tensor).sum().item() == 4
        gpus.append(dict(slot=i, pci_bus=bus.value.decode(), uuid=uid, name=name, memory_MiB=int(mib)))
    if len({gpu["uuid"] for gpu in gpus}) != 4:
        raise RuntimeError("CUDA ordinals must resolve to four distinct physical devices")
    atomic(RECEIPTS/"hardware.json", dict(state="PASS", utc=utc(), host=socket.gethostname(),
           python=sys.version, torch=torch.__version__, cuda=torch.version.cuda, devices=gpus))


def run_lane(slot, plan, devices):
    lane = [x for x in plan["runs"] if x["slot"] == slot]
    status_dir = RECEIPTS/"tasks"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[slot]["uuid"], PYTHONUNBUFFERED="1",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    for task in lane:
        arm, seed = task["arm"], task["seed"]
        key = f"{arm}_s{seed}"
        folder = ROOT/"runs"/key
        state = status_dir/(key+".json")
        if state.is_file():
            prior = json.loads(state.read_text())
            if prior["state"] == "SUCCEEDED" and all((folder/n).is_file() for n in ("result.json","final.pt")):
                continue
        folder.mkdir(parents=True, exist_ok=True)
        args = [sys.executable, "-u", str(SOURCE/"train.py"), "--arm", arm,
                "--seed", str(seed), "--out", str(folder), *plan["common_args"]]
        receipt = dict(task=key, slot=slot, gpu=devices[slot]["uuid"], utc_start=utc(),
                       state="RUNNING", argv=args, source_sha256=plan["source_sha256"]["train.py"])
        atomic(state, receipt)
        print(f"{utc()} START {key} slot={slot}", flush=True)
        with (folder/"console.log").open("a") as log:
            p = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, env=env)
        ok = p.returncode == 0 and all((folder/n).is_file() and (folder/n).stat().st_size
                                        for n in ("result.json","final.pt","metrics.jsonl"))
        receipt.update(utc_end=utc(), returncode=p.returncode, state="SUCCEEDED" if ok else "FAILED")
        atomic(state, receipt)
        if not ok:
            raise RuntimeError(f"{key} failed ({p.returncode}); see {folder}/console.log")
        print(f"{utc()} DONE {key} slot={slot}", flush=True)


def run():
    plan = json.loads(PLAN.read_text())
    for name, digest in plan["source_sha256"].items():
        if sha(SOURCE/name) != digest:
            raise RuntimeError(f"Frozen code mismatch: {name}")
    # Verify source identity again from within the allocated pod; no cached local
    # result can establish that the remote worker sees the intended bins.
    data = json.loads((RECEIPTS/"paired_data_preflight.json").read_text())
    for data_spec in data["rows"].values():
        p = Path(data_spec["path"])
        if sha(p) != data_spec["sha256"]:
            raise RuntimeError(f"Data digest mismatch: {p}")
    subprocess.run([sys.executable, __file__, "hardware"], check=True)
    devices = json.loads((RECEIPTS/"hardware.json").read_text())["devices"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        handles = [pool.submit(run_lane, i, plan, devices) for i in range(4)]
        for h in concurrent.futures.as_completed(handles):
            h.result()
    atomic(RECEIPTS/"workers_complete.json", dict(utc=utc(), state="SUCCEEDED", runs=len(plan["runs"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare","hardware","run"))
    opts = parser.parse_args()
    {"prepare": prepare, "hardware": hardware, "run": run}[opts.mode]()
