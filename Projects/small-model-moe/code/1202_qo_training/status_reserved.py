"""Read a reserved training job and its durable first-update evidence, or audit the two registered routes."""
import argparse
import concurrent.futures
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
BASE = Path('/data/250010109/MoE_Router/experiments')
RECEIPTS = BASE / '1202_qo_training/receipts'
RUN = RECEIPTS.parent / 'runs/shared_s17'
EXPLICIT = BASE / '20261108_p12_four_gpu_storage_smoke/agent_submission_guide/sco_workspace.py'
JOB = 'e04-qo-retention-s17-full'
PROFILES = dict(share='h100-4-reserved', p12='p12-h100-4-reserved')


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def command(argv, env=None):
    return subprocess.run(argv, env=env, capture_output=True, text=True, timeout=45)


def platform(workspace, *args):
    run = command([sys.executable, str(EXPLICIT), '--workspace', workspace, *args])
    if run.returncode:
        error = (run.stderr.strip() or run.stdout.strip()).splitlines()[0]
        raise RuntimeError(error[:500])
    return run.stdout


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def check_route(workspace):
    profile = PROFILES[workspace]
    args = ['python', str(REPO/'templates/execution/resolve_execution_envelope.py'), '--profile', profile]
    resolved = json.loads(command(args).stdout)
    output = dict(profile=profile, workspace=resolved['workspace'], worker_spec=resolved['worker_spec'],
                  gpus=resolved['gpus'], quota=resolved['quota_type'], pool=resolved['aec2'])
    try:
        jobs = json.loads(platform(workspace,'jobs','list','--user-name','250010109','--page-size','1','-o','json'))
        output['jobs_read'] = 'PASS'
        output['returned_rows'] = len(jobs)
        spec_lines = platform(workspace, 'aec2','clusters','list-workerspec','--aec2-name',resolved['aec2'])
        output['spec'] = next(line.strip() for line in spec_lines.splitlines()
                              if len(line.split('|'))>2 and line.split('|')[1].strip()==resolved['worker_spec'])
    except (RuntimeError, StopIteration, subprocess.TimeoutExpired) as err:
        output['error'] = str(err)
    return output


def preflight():
    # Prime the shared port once; the workspace helper reuses the existing authenticated bridge.
    share = check_route('share')
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        other = pool.submit(check_route, 'p12')
        profile = json.loads(command(['python',str(REPO/'templates/execution/resolve_execution_envelope.py'),
                                      '--profile', PROFILES['share']]).stdout)
        run = command(['bash', profile['submission_entry_point'], 'aec2', 'clusters','usage',
                       '--name', profile['aec2']], env=dict(os.environ, ACP_COMPAT_PORT='18087'))
    raw = run.stdout.strip() if not run.returncode else run.stderr.strip().splitlines()[0][:500]
    readings = {}
    for line in raw.splitlines():
        fields = [v.strip() for v in line.strip('|').split('|')]
        if len(fields) == 7 and fields[0] in ('GPU_NUMBER', 'vCPU_NUMBER', 'MEMORY (GiB)', 'GPU_MEMORY (GB)'):
            readings[fields[0]] = dict(zip(('total','used','idle'), map(int, fields[1:4])))
    evidence = dict(as_of_utc=now(), live_routes=[share,other.result()], reserved_pool_snapshot=readings,
                    pool_source=raw, requested_nodes=1, requested_gpus=4, owner='250010109')
    save(RECEIPTS/'resource_preflight.json',evidence)
    print(json.dumps(evidence, indent=2))


def observe():
    receipts = sorted(RECEIPTS.glob('submit-' + JOB + '-*.json'))
    accepted = [json.loads(p.read_text()) for p in receipts if json.loads(p.read_text())['status']=='SUBMITTED']
    if len(accepted) != 1:
        raise SystemExit(f'Expected one accepted E04 submission, found {len(accepted)}.')
    receipt = accepted[0]
    jobid = re.search(r'\bpt-[a-z0-9]+\b',receipt['raw_output']).group()
    workspace = next(k for k,v in PROFILES.items() if v==receipt['resolved_tuple']['RESOURCE_PROFILE'])
    live = json.loads(platform(workspace, 'jobs','describe','-o','json',jobid))
    if live['display_name'] != JOB or live['name'] != jobid:
        raise RuntimeError('Unexpected ACP job identity.')
    summary={k:live.get(k) for k in ('name','display_name','create_time','start_time','complete_time','state','workspace_name','scheduling')}
    summary['observed_at']=now()
    try:
        summary['worker_table'] = platform(workspace, 'jobs','get-workers',jobid).strip()
    except (RuntimeError,subprocess.TimeoutExpired) as err:
        summary['worker_table_error'] = str(err)
    evidence=RECEIPTS/'remote_hardware.json'
    summary['four_h100'] = json.loads(evidence.read_text()) if evidence.is_file() else None
    progress=RUN/'train.jsonl'
    # Ignore an incomplete final append while the job is active.
    record=None
    if progress.exists():
        for line in reversed(progress.read_text().splitlines()[-2:]):
            try:
                record=json.loads(line)
                break
            except json.JSONDecodeError:
                continue
    summary['last_update'] = ({k:record[k] for k in ('step','total','entity_ce','wiki_ce','train_lm_loss','tokens_seen','grad_norm')}
                              if record is not None else None)
    summary['four_gpu_training_verified'] = bool(summary['four_h100'] and summary['four_h100']['status']=='PASS'
        and record and int(record['step'])>0 and int(record['tokens_seen'])>0 and math.isfinite(record['total']))
    summary['checkpoint_bytes']=(RUN/'checkpoint.pt').stat().st_size if (RUN/'checkpoint.pt').exists() else 0
    save(RECEIPTS/'latest_platform_and_training.json', summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('preflight','observe'))
    opts=parser.parse_args()
    preflight() if opts.mode=='preflight' else observe()
