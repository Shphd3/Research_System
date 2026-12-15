"""Start paired trials during remote scheduling, using the same atomic queue."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
from reserved_worker import ROOT, QUEUE, CODE, now, atomic_json
p=argparse.ArgumentParser()
p.add_argument('trials',nargs='+')
args=p.parse_args()
for name in args.trials:
    try:
        (QUEUE/(name+'.claimed')).mkdir()
    except FileExistsError:
        continue
    cmd=json.loads((QUEUE/(name+'.task')).read_text())
    output=ROOT/'runs'/name
    output.mkdir(exist_ok=True)
    start=now()
    with (output/'worker.log').open('a') as log:
        rc=subprocess.run([sys.executable,*cmd['args']],cwd=CODE,stdout=log,stderr=subprocess.STDOUT).returncode
    result=dict(start=start,end=now(),gpu='local H100 MIG 3g.40gb',host=socket.gethostname(),exit=rc,argv=cmd['args'])
    atomic_json(QUEUE/(name+('.ok' if rc==0 else '.failed')),result)
    print(name,rc,flush=True)
    if rc: sys.exit(rc)
