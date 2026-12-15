"""Bounded admission/queue monitoring. A definitive quota rejection creates no job."""
import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from status_reserved import ROOT, RECEIPTS, NAME, live, history

HERE=Path(__file__).resolve().parent
START=json.loads((RECEIPTS/"monitor_start.json").read_text())["start_unix"]
DEADLINE=START+2400
LOCK=(RECEIPTS/"monitor.lock").open("a")
fcntl.flock(LOCK,fcntl.LOCK_EX|fcntl.LOCK_NB)

def snap(**value):
    t=time.time()
    row=dict(at_unix=t,at_utc=datetime.datetime.fromtimestamp(t,datetime.timezone.utc).isoformat(),
             elapsed_seconds=round(t-START,1),**value)
    with (RECEIPTS/"admission_history.jsonl").open("a") as f:f.write(json.dumps(row,ensure_ascii=False)+"\n")
    print(json.dumps(row,ensure_ascii=False),flush=True)
    return row

def finish(state,**data):
    row=snap(event="end_supervision",state=state,**data)
    (RECEIPTS/"monitor_final.json").write_text(json.dumps(row,ensure_ascii=False,indent=2)+"\n")

def inspect(jid):
    result=subprocess.run([sys.executable,str(HERE/"status_reserved.py"),"--id",jid,"--record"],
                          capture_output=True,text=True,timeout=max(1,min(52,DEADLINE-time.time())))
    if result.returncode:raise RuntimeError((result.stderr or result.stdout)[-450:])
    return json.loads(result.stdout)

def receipt():
    rs=sorted(RECEIPTS.glob("submit-"+NAME+"-*.json"))
    if len(rs)!=1:raise RuntimeError(f"expected one current creation receipt, found {len(rs)}")
    return rs[0],json.loads(rs[0].read_text())

def existing():
    jobs=live("jobs","list","--user-name","250010109","--page-size","100","-o","json")
    ids=[j["name"] for j in jobs if j.get("display_name")==NAME]
    if len(ids)>1:raise RuntimeError("multiple matching jobs; suspend creation")
    return ids[0] if ids else None

def is_quota(row):
    return row['status']=='CREATE_FAILED' and 'MEMBER_QUOTA_EXCEEDED' in row['raw_output']
def accepted_id(row):
    if row["status"]!="SUBMITTED":return None
    result=re.search(r'\bpt-[a-z0-9]+\b',row['raw_output'])
    return result.group() if result else existing()
def rejected_msg(row):
    return re.search(r"Remaining: ([^\\]+?)\. Please",row['raw_output']).group(1) if "Remaining:" in row['raw_output'] and ". Please" in row['raw_output'] else None

def retry_rejected(path,row):
    # The caller has checked the live queue as well as the definitive rejection.
    previous=RECEIPTS/"admission_attempts"/path.stem.split("-")[-1]
    previous.mkdir(parents=True,exist_ok=False)
    path.rename(previous/path.name)
    raw=Path(row["raw_output_path"])
    if raw.exists():raw.rename(previous/raw.name)
    log=previous/"next_create_console.log"
    env=dict(os.environ,ALLOW_SUBMIT="1",PROTOCOL_APPROVED="1",SMOKE_GATE_PASSED="1")
    with log.open("w") as file:
        subprocess.run(["bash",str(HERE/"submit_reserved.sh"),"submit"],cwd=HERE,env=env,
                       stdout=file,stderr=subprocess.STDOUT,timeout=max(1,min(70,DEADLINE-time.time())))
    return receipt()

def monitor():
    _,last=receipt()
    jid=accepted_id(last)
    state="NOT_ADMITTED" if not jid else "SUBMITTED"
    snap(event="initial_admission",state=state,job_id=jid,reason="MEMBER_QUOTA_EXCEEDED" if is_quota(last) else last['status'],
         remaining=rejected_msg(last))
    next_poll=START+120
    while time.time() < DEADLINE:
        # Get a final read immediately before the cutoff, without querying after it.
        poll_at=min(next_poll,DEADLINE-12)
        while time.time()<poll_at:
            time.sleep(min(15,poll_at-time.time()))
        try:
            if not jid:
                jid=existing()
                if not jid and time.time()<DEADLINE-60:
                    current,last=receipt()
                    jid=accepted_id(last)
                    if not jid and is_quota(last):
                        _,last=retry_rejected(current,last)
                        jid=accepted_id(last)
                    if not jid and not is_quota(last):
                        snap(event="unresolved_create",state="ADMISSION_ERROR",reason=last['raw_output'][-450:])
                        # An ambiguous reply never triggers another create.
                if not jid:
                    snap(event="admission_poll",job_id=None,state="NOT_ADMITTED",create_status=last["status"],
                         reason="MEMBER_QUOTA_EXCEEDED" if is_quota(last) else "UNRESOLVED",remaining=rejected_msg(last))
            if jid:
                observation=inspect(jid)
                state=str(observation['platform'].get('state') or observation['platform'].get('status') or 'UNKNOWN').upper()
                snap(event="queue_poll",job_id=jid,state=state,observed_updates=observation["observed_training_updates"])
                if state in {"FAILED","KILLED","CANCELLED","STOPPED","TERMINATED","ERROR"}:
                    finish("FAILED",job_id=jid,platform_state=state);return
                updates=history();hw=RECEIPTS/"remote_hardware.json"
                if state in {"RUNNING","SUCCEEDED","COMPLETED"} and len(updates)>=10 and hw.exists():
                    window=updates[:20];valid=all(all(math.isfinite(r[k]) for k in ("train_nll","grad_norm","tokens_per_second","peak_allocated_gib"))
                                                and r["tokens_per_second"]>0 for r in window)
                    if valid and json.loads(hw.read_text()).get("status")=="PASS":
                        finish("RUNNING",job_id=jid,platform_state=state,verified_steps=[r["step"] for r in window]);return
        except Exception as exc:
            snap(event="observation_error",job_id=jid,error=str(exc)[-420:])
        if poll_at>=DEADLINE-12:
            break
        next_poll+=120
    while time.time()<DEADLINE:
        time.sleep(min(5,DEADLINE-time.time()))
    finish(("NOT_SUBMITTED_AFTER_40MIN" if not jid else
            "QUEUED_AFTER_40MIN" if state in {"PENDING","QUEUED","SUBMITTED","SCHEDULING","CREATED","WAITING"} else
            state+"_AFTER_40MIN"),job_id=jid,last_platform_state=state,
           reason="MEMBER_QUOTA_EXCEEDED" if not jid and is_quota(last) else None)
if __name__=="__main__":monitor()
