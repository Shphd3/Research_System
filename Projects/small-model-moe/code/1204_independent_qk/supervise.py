"""Observe the authorized first 40 minutes and persist a final snapshot."""
import datetime as dt
import json
from pathlib import Path
import subprocess
import sys
import time

root=Path('/data/250010109/MoE_Router/experiments/1204_independent_qk')
r=root/'receipts'
guide='/data/250010109/MoE_Router/experiments/20261108_p12_four_gpu_storage_smoke/agent_submission_guide/sco_workspace.py'
job=sys.argv[1]
start=dt.datetime.strptime(sys.argv[2],'%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=dt.timezone.utc).timestamp()
def call(op):
    remaining=max(2,min(25,start+2400-time.time()))
    return subprocess.check_output([sys.executable,guide,'--workspace','share','jobs',op,'-o','json',job],
                                   timeout=remaining,text=True)
while True:
    elapsed=time.time()-start
    p=root/'formal/run_status.json'
    row={'job_id':job,'observed_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
         'elapsed_seconds':elapsed,'training':json.loads(p.read_text()) if p.exists() else None}
    try:
        info=json.loads(call('describe'))
        assert info['name']==job and info['display_name']=='e06-independent-qk-s17-full'
        row['platform']=info['state']
    except (subprocess.SubprocessError, ValueError) as err:
        row['platform_query_error']=str(err)
    with (r/'supervision.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)
    if elapsed>=2400 or row.get('platform') in ('FAILED','SUSPENDED','SUCCEEDED','TERMINATED'):
        row['rdma_receipts']=[str(f) for f in (r/'coord').glob('*/rdma-receipt.json')]
        (r/'supervision_final.json').write_text(json.dumps(row,indent=2)+'\n')
        break
    time.sleep(max(0,min(50,start+2400-time.time())))
