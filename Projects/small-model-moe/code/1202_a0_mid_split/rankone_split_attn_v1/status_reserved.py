"""Read-only inspection of the submitted E05 job, rank receipts and step logs."""
import argparse
import datetime
import json
import re
import subprocess
import sys
import time
from pathlib import Path
ROOT=Path('/data/250010109/MoE_Router/experiments/1202_a0_mid_split')
RECEIPTS=ROOT/'receipts'
NAME='e05-a0-mid-split-qo-s17-full'
GATEWAY=Path('/data/250010109/MoE_Router/experiments/20261108_p12_four_gpu_storage_smoke/agent_submission_guide/sco_workspace.py')

def live(*args):
    p=subprocess.run([sys.executable,str(GATEWAY),'--workspace','share',*args],capture_output=True,text=True,timeout=45)
    if p.returncode:
        raise RuntimeError((p.stderr or p.stdout)[-1100:])
    return json.loads(p.stdout)
def history():
    path=ROOT/'runs/formal/history.jsonl'
    events=[]
    if path.exists():
        with path.open() as s:
            for line in s:
                if line.endswith('\n'):
                    events.append(json.loads(line))
    return [r for r in events if r['event']=='train']
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--id');parser.add_argument('--record',action='store_true')
    args=parser.parse_args()
    job_id=args.id
    if not job_id:
        hits=[]
        for f in RECEIPTS.glob('submit-'+NAME+'-*.json'):
            row=json.loads(f.read_text())
            if row['status']=='SUBMITTED':
                hits.extend(re.findall(r'\bpt-[a-z0-9]+\b',row['raw_output']))
        ids=set(hits)
        if len(ids)!=1:
            jobs=live('jobs','list','--user-name','250010109','--page-size','100','-o','json')
            ids={j['name'] for j in jobs if j.get('display_name')==NAME}
        if len(ids)!=1: raise SystemExit(f'No unique job for {NAME}. Matching IDs {ids}')
        job_id=ids.pop()
    obj=live('jobs','describe','-o','json',job_id)
    if obj['display_name']!=NAME or obj['name']!=job_id:raise RuntimeError('Returned job identity mismatch')
    readings=history()
    now=time.time()
    result=dict(job_id=job_id, observed_utc=datetime.datetime.fromtimestamp(now,datetime.timezone.utc).isoformat(),
                platform={k:v for k,v in obj.items() if k in ('name','display_name','status','state','phase','worker_nodes','worker_spec',
                'quota_type','create_time','creation_timestamp','creation_time','start_time','end_time','queue_position','queue_name','reason','message','conditions','started_at','created_at','update_time','workspace_name','resource_pool','resource_group_name','waiting_message','status_message','status_reason','duration','running_state')},
                observed_training_updates=len(readings),last_update=(readings[-1] if readings else None))
    stamp=RECEIPTS/'monitor_start.json'
    if stamp.exists():result['elapsed_seconds']=now-json.loads(stamp.read_text())['start_unix']
    if args.record:
        sched=obj.get('scheduling') or {}
        if isinstance(sched,dict):
            result['platform']['scheduling']={k:v for k,v in sched.items() if k in ('priority','queue','queue_name','queue_position','reason','priority_class','quota_type')}
        (RECEIPTS/'last_platform_snapshot.json').write_text(json.dumps(result,default=str,ensure_ascii=False,indent=2))
        with (RECEIPTS/'queue_snapshots.jsonl').open('a') as f:f.write(json.dumps(result,default=str,ensure_ascii=False)+'\n')
    print(json.dumps(result,default=str,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
