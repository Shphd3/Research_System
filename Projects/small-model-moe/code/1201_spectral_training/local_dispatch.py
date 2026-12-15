"""Keep the local MIG active while the reserved worker is pending."""
import argparse
from pathlib import Path
import json
import os
import subprocess
import sys
import time
from reserved_worker import ROOT, QUEUE, CODE
p=argparse.ArgumentParser()
p.add_argument('--wait-for',required=True)
a=p.parse_args()
while not any((QUEUE/(a.wait_for+s)).is_file() for s in ('.ok','.failed')):
    if (ROOT/'receipts'/'devices.csv').exists():sys.exit(0)
    time.sleep(2)
while not (ROOT/'receipts'/'devices.csv').exists() and not (QUEUE/'CLOSE').exists():
    ready=[]
    for spec in sorted(QUEUE.glob('*.task')):
        if 'remote-parity' in spec.stem or (QUEUE/(spec.stem+'.claimed')).exists():continue
        task=json.loads(spec.read_text())
        if all((QUEUE/(k+'.ok')).exists() for k in task['requires']):ready.append(spec.stem)
    if not ready:
        time.sleep(3)
        continue
    subprocess.run([sys.executable,'local_lane.py',ready[0]],cwd=CODE,check=False)
