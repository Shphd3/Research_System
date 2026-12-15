"""Reuse the E02 single-device worker and its atomic task receipts in the E03 run root."""
import importlib.util
import os
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parent
ROOT = Path("/data/250010109/MoE_Router/experiments/1202_entity_routing")
previous = CODE.parent / "1202_twohop_sae_routing"
spec = importlib.util.spec_from_file_location("e02_queue", previous / "dispatch.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
worker.ROOT, worker.CODE, worker.QUEUE = ROOT, CODE, ROOT / "queue"
os.environ["PYTHONPATH"] = os.pathsep.join([str(previous), "/data/250010109/dependency_packages/hf_transformers_qwen3", os.environ.get("PYTHONPATH", "")])
if __name__ == "__main__":
    if sys.argv[1] == "worker":
        # Use at most four live training slots when the already-mounted development
        # H100 starts one course while the reserved devices are still scheduling.
        if sys.argv[2] == "4":
            import time
            (ROOT / "receipts" / "reserved-4-arrived").touch()
            while any((ROOT / "receipts" / f).exists() for f in ("local-course-slot.active","local-micro-slot.active","local-shared-kv.active")):
                time.sleep(5)
        worker.work(sys.argv[2])
    elif sys.argv[1] == "enqueue":
        worker.enqueue(sys.argv[2], sys.argv[3:])
    else:
        raise SystemExit("expected worker or enqueue")
