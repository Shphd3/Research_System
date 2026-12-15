"""Record the current platform, hardware, gates and completed update counts."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys

parser=argparse.ArgumentParser()
parser.add_argument('job_id')
args=parser.parse_args()
root=Path('/data/250010109/MoE_Router/experiments/1202_a0_mid_split/spot5090')
guide='/data/250010109/MoE_Router/experiments/20261108_p12_four_gpu_storage_smoke/agent_submission_guide/sco_workspace.py'
def cli(*args):
    return subprocess.check_output([sys.executable,guide,'--workspace','share','jobs',*args],text=True,timeout=40)
def read(p):
    return json.loads(p.read_text()) if p.is_file() else {}
r=root/'receipts'
job=json.loads(cli('describe','-o','json',args.job_id))
assert job['display_name'].startswith('e05-a0-mid-qo-s17-5090-full')
workers=cli('get-workers',args.job_id)
(r/'workers.txt').write_text(workers)
(r/'live.json').write_text(json.dumps(job,indent=2))
data=read(root/'formal/run_status.json')
gate=read(root/'gates_remote/audit_results.json')
hw=read(r/'hardware/remote_hardware.json')
snapshot=dict(job_id=args.job_id,at_utc=datetime.now(timezone.utc).isoformat(),submitted=job['create_time'],
              platform=job['state'],workers=workers,remote_hardware=hw.get('status'),tests=[t['status'] for t in gate.get('tests',[])],
              update=data.get('step',0),tokens=data.get('training_tokens_seen',0))
with (r/'spot_status.jsonl').open('a') as f:f.write(json.dumps(snapshot,ensure_ascii=False)+'\n')
print({k:v for k,v in snapshot.items() if k!='workers'})
