"""One-shot dependency for this approved d384 comparison. No changes to any active run."""
import fcntl
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from qualify import qualify, require

workspace = Path(os.environ['Q'])
root = Path(os.environ['R'])
receipts = root / 'receipts'
ref = Path(os.environ['C']) / 'run_full'


def note(message):
    text = datetime.now(timezone.utc).isoformat(timespec='seconds')+' · '+message
    print(text, flush=True)
    with (receipts / 'stages.md').open('a') as stream:
        stream.write(text+'\n\n')


def check_status(job, expected):
    result = subprocess.run(['timeout','30','bash',os.environ['ACP'],'acp','jobs','describe',
                             '--workspace-name','share-space','-o','json',job], capture_output=True)
    if result.returncode:
        print('No status. No submission.', result.returncode, flush=True)
        return None
    status = json.loads(result.stdout)
    require(status['name']==job and status['display_name']==expected, 'Unexpected job identity')
    path = receipts / f'{job}-latest.json'
    path.write_bytes(result.stdout)
    return status['state']


def wait_smoke(job, mb):
    last = None
    while True:
        state = check_status(job,f'v7base384-smoke{mb}-1220')
        if state and state != last:
            note(f'测试 [{job}]({job}-latest.json) {state}，微批 {mb}。')
            last = state
        if state and state not in ('STARTING','PENDING','RUNNING','CREATING','QUEUED'):
            return state
        time.sleep(45 if state!='RUNNING' else 20)


def receipt_id(name):
    path, = receipts.glob('submit-'+name+'-*.json')
    doc = json.loads(path.read_text())
    require(doc['exit_code']==0 and doc['job_name']==name, 'Submission receipt not accepted')
    return re.search(r'job ([\w-]+) submitted successfully',doc['raw_output']).group(1)


def main():
    require(not (receipts/'submit-long.log').exists() and not (root/'run').exists(), 'Long job already attempted')
    for mb in (8,4):
        if mb==4 and not (receipts/'submit-smoke4.log').exists():
            subprocess.run(['bash',workspace/'submit_smoke.sh','4'],check=True)
        name=f'v7base384-smoke{mb}-1220'
        job=receipt_id(name)
        state=wait_smoke(job,mb)
        status=receipts/f'{job}-latest.json'
        logs=list((root/'acp_receipts/pod').glob(name+'-*.log'))
        if state=='FAILED' and mb==8 and any('CUDA out of memory' in log.read_text(errors='replace') for log in logs):
            note('微批 8 实测显存不足。保留原日志，仅改为微批 4，累积 16，另做完整测试。')
            continue
        require(state=='SUCCEEDED' and logs, 'No successful qualification with worker log')
        try:
            passed=qualify(root,mb,ref,status)
        except ValueError as error:
            if mb==8 and str(error).startswith('Insufficient headroom'):
                note('微批 8 未达到 10% 显存余量，改微批 4 并重新检查。')
                continue
            raise
        require(passed['job']==job, 'Smoke receipt mismatch')
        note(f'[双卡检查](pass{mb}.json) 通过。每卡微批 {mb}，累积 {64//mb}。')
        subprocess.run(['bash',workspace/'release.sh',str(mb),status],check=True)
        long_id=receipt_id('v7base-d384-full-1220')
        note(f'已提交唯一长训 {long_id}。[回执](submit-long.log)')
        for _ in range(6):
            state=check_status(long_id,'v7base-d384-full-1220')
            if state and (state not in ('STARTING','RUNNING','PENDING') or (root/'run/smoke.json').exists()):
                break
            time.sleep(30)
        note(f'长训 [{long_id}]({long_id}-latest.json) 状态 {state}，首步凭据存在性 {(root/"run/smoke.json").exists()}。')
        return


if __name__=='__main__':
    with (receipts/'dependency.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            main()
        except (ValueError, FileNotFoundError, subprocess.CalledProcessError) as exc:
            note(f'流程停止，先查回执与日志，不重复提交。{exc}')
            raise
