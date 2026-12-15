"""Refresh platform states and local task receipts for the E04 run."""
from datetime import datetime, timezone
from pathlib import Path
import json
import re
import subprocess
import sys
import os

CODE=Path(__file__).resolve().parent
BASE=Path("/data/250010109/MoE_Router/experiments")
RUN=BASE/"1203_e04_efficiency"
REC=RUN/"receipts"
CLI=BASE/"20261108_p12_four_gpu_storage_smoke/agent_submission_guide/sco_workspace.py"
def save(path, data):
    tmp=path.with_name(path.name+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    tmp.replace(path)

def read_lane(path, live):
    data=json.loads(path.read_text())
    lane=data["job_name"].split("-")[-1]
    job=re.search(r"\bpt-[a-z0-9]+\b", data["raw_output"]).group()
    state=live.get(job)
    if not state:
        fresh=subprocess.run([sys.executable,str(CLI),"--workspace","share","jobs","describe","-o","json",job],
                             text=True,capture_output=True,timeout=50,check=True)
        state=json.loads(fresh.stdout)
    assert state['display_name']==data['job_name']
    row={k:state.get(k) for k in ("name","display_name","state","create_time","start_time","complete_time","update_time","workspace_name","scheduling")}
    row['lane']=lane
    save(REC/("state-"+job+".json"),row)
    return row

def refresh():
    submissions=sorted(REC.glob("submit-eff-e04-lane-*.json"))
    fresh=subprocess.run([sys.executable,str(CLI),"--workspace","share","jobs","list","--user-name","250010109",
                          "--page-size","64","-o","json"],text=True,capture_output=True,timeout=50,check=True)
    live={row['name']:row for row in json.loads(fresh.stdout)}
    states=[read_lane(path,live) for path in submissions]
    devices={p.stem:json.loads(p.read_text())['inventory'] for p in sorted(REC.glob("device-*.json"))}
    tasks=[]
    for path in sorted((RUN/"queue").glob("*.task")):
        state, details="queued",{}
        for suffix, label in ((".ok","completed"),(".failed","failed"),(".claim","running")):
            chk=path.with_suffix(suffix)
            if suffix==".claim": chk=chk/"claim.json"
            if chk.is_file():
                state,details=label,json.loads(chk.read_text())
                break
        tasks.append(dict(task=path.stem,state=state,lane=details.get('lane'),start=details.get('task_start'),end=details.get('end'),exit=details.get('exit')))
    result=dict(as_of=datetime.now(timezone.utc).isoformat(),jobs=states,devices=devices,tasks=tasks)
    save(REC/'latest_state.json',result)
    print([(r['name'],r['state']) for r in states])
    print('monitored H100',len(devices),' / queued, running, finished, failed',*[sum(x['state']==v for x in tasks) for v in ('queued','running','completed','failed')])
    print([(x['lane'],x['task']) for x in tasks if x['state'] in ('running','failed')])
if __name__=="__main__":refresh()
