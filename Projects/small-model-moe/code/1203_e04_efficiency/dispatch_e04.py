"""Run the paired single-device E04 tasks on a fresh shared queue."""
import importlib.util
import os
from pathlib import Path
import sys
import json
import socket
import subprocess
import time

CODE = Path(__file__).resolve().parent
RUN = Path("/data/250010109/MoE_Router/experiments/1203_e04_efficiency")
previous = CODE.parent / "1202_twohop_sae_routing" / "dispatch.py"
spec = importlib.util.spec_from_file_location("entity_worker", previous)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
worker.CODE, worker.ROOT, worker.QUEUE = CODE, RUN, RUN / "queue"
os.environ["PYTHONPATH"] = os.pathsep.join([
    str(CODE.parent / "1202_twohop_sae_routing"),
    "/data/250010109/dependency_packages/hf_transformers_qwen3",
    os.environ.get("PYTHONPATH", ""),
])

def borrow_pending_lane():
    """Claim one queued task while remote lane four is waiting for a device."""
    marker=RUN/"receipts"/"reserved_lane4_arrived"
    slot=RUN/"receipts"/"local_slot4.active"
    if marker.exists() or (RUN/"queue"/"CLOSE").exists():return
    try:slot.mkdir()
    except FileExistsError:return
    try:
        if marker.exists():return
        import torch
        if not torch.cuda.is_available() or torch.cuda.mem_get_info(0)[0] < 28*(2**30):return
        env=dict(os.environ,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",PYTHONUNBUFFERED="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python",TOKENIZERS_PARALLELISM="false",
                 PYTHONPATH=str(CODE)+":"+str(CODE.parent/"1201_spectral_training")+":"+os.environ["PYTHONPATH"])
        for task in sorted((RUN/"queue").glob("*.task")):
            if marker.exists():return
            claim=task.with_suffix(".claim")
            try:claim.mkdir()
            except FileExistsError:continue
            argv=json.loads(task.read_text());start=worker.now()
            info=dict(lane="local-slot4",host=socket.gethostname(),inventory=torch.cuda.get_device_name(0),
                      start=start,argv=argv,task=task.stem,task_start=start)
            worker.save(claim/"claim.json",info)
            with (RUN/"telemetry"/(task.stem+".log")).open("a",buffering=1) as log:
                run=subprocess.run(argv,cwd=CODE,env=env,stdout=log,stderr=subprocess.STDOUT)
            info.update(exit=run.returncode,end=worker.now())
            worker.save(task.with_suffix(".ok" if run.returncode==0 else ".failed"),info)
            print(task.stem,run.returncode, flush=True)
            break
    finally:
        slot.rmdir()
if __name__ == "__main__":
    (RUN / "telemetry").mkdir(exist_ok=True)
    if sys.argv[1] == "worker":
        if sys.argv[2]=="4":
            (RUN/"receipts"/"reserved_lane4_arrived").touch()
            while (RUN/"receipts"/"local_slot4.active").exists():
                time.sleep(2)
        worker.work(sys.argv[2])
    elif sys.argv[1]=="borrow":
        borrow_pending_lane()
    elif sys.argv[1] == "enqueue":
        worker.enqueue(sys.argv[2], sys.argv[3:])
    else:
        raise SystemExit("expected worker or enqueue")
