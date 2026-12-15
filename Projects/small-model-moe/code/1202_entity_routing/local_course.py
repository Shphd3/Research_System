"""Borrow the fourth training slot on an already-mounted H100 partition until its reserved worker arrives."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

from queue_e03 import ROOT, CODE, worker


def execute(name):
    task = ROOT/'queue'/(name+'.task')
    claim = task.with_suffix('.claim')
    try:
        claim.mkdir()
    except FileExistsError:
        return
    import torch
    cmd = json.loads(task.read_text())
    receipt = dict(lane='local-H100-partition',host=socket.gethostname(),start=worker.now(),task_start=worker.now(),
                   inventory=torch.cuda.get_device_name(),argv=cmd,task=name)
    worker.save(claim/'claim.json',receipt)
    env = dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
               HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',
               PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python')
    with (ROOT/'telemetry'/(name+'.log')).open('a') as log:
        status = subprocess.call(cmd,cwd=CODE,env=env,stdout=log,stderr=subprocess.STDOUT)
    receipt.update(exit=status,end=worker.now())
    worker.save(task.with_suffix('.ok' if status==0 else '.failed'),receipt)
    return status

def main():
    import time
    stop = ROOT/'receipts/reserved-4-arrived'
    micro_only = '--micro' in sys.argv
    focus = '--shared-kv' in sys.argv
    flag = ROOT/'receipts'/('local-shared-kv.active' if focus else ('local-micro-slot.active' if micro_only else 'local-course-slot.active'))
    flag.write_text(str(os.getpid())+'\n')
    try:
        while not stop.exists() and not (ROOT/'queue/CLOSE').exists():
            available=[p for p in sorted((ROOT/'queue').glob('*-micro-*.task' if micro_only else '*.task')) if not p.with_suffix('.claim').exists()]
            if focus:
                rank = {a:i for i,a in enumerate(('G2','G4','G5gate','G5cluster','G4free','G3'))}
                available = [p for p in available if '-micro-' in p.stem and p.stem.split('-')[-2] in rank]
                available.sort(key=lambda p:(p.stem.split('-')[-1],rank[p.stem.split('-')[-2]]))
            if available:
                execute(available[0].stem)
            else:
                time.sleep(5)
    finally:
        flag.unlink(missing_ok=True)

if __name__=='__main__':main()
