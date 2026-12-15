"""Observe this run's own ACP receipts and regenerate evidence plots as logs arrive."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import time

from plot_run import draw, fixed_r1_directory, read


COMPAT = '/data/250010109/MoE_Router/experiments/20260808_online_spectral_router_30b_v1/scripts/sco_acp_compat.sh'


def own_job(root, prefix='submit-loop-layer-exp1-spot-'):
    for path in reversed(sorted((root / 'receipts').glob(f'{prefix}*.json'))):
        receipt = json.loads(path.read_text())
        if receipt['status'] == 'SUBMITTED':
            return re.search(r'\bpt-[a-z0-9]+\b', receipt['raw_output']).group()
    return None


def status(job):
    if not job:
        return {}
    try:
        process = subprocess.run(['bash', COMPAT, 'acp', 'jobs', 'describe', '--workspace-name', 'share-space',
                                  '-o', 'json', job], env={**os.environ, 'ACP_COMPAT_PORT': '18093'},
                                 capture_output=True, text=True, timeout=35)
        if process.returncode:
            return {'query_error': process.stderr.strip()[-600:]}
        raw = json.loads(process.stdout)
    except (subprocess.TimeoutExpired, OSError, ValueError) as error:
        return {'query_error': str(error)}
    return {k: raw[k] for k in ('state', 'update_time', 'scheduling') if k in raw}


def snapshot(root):
    prepared = [int(p.read_text().split()[0]) for p in (root / 'input/bins/train').glob('*.bin.done')]
    progress = {'prepared_files': len(prepared), 'prepared_tokens_including_unselected': sum(prepared)}
    fixed = fixed_r1_directory(root)
    progress['fixed_r1_output'] = fixed.name
    for name, folder in [('main', root / 'main'), ('fixed_r1', fixed), ('fixed_r2', root / 'fixed_r2_parallel')]:
        rows = read(folder / 'log.jsonl')
        for kind in ('train', 'eval', 'plateau', 'loop_added', 'end'):
            row = next((r for r in reversed(rows) if r['kind'] == kind), None)
            if row is not None:
                progress.setdefault(name, {})[kind] = row
    return progress


def watch(root, interval):
    receipts = root / 'receipts'
    previous_plot = None
    while True:
        job = own_job(root)
        report = {'time': datetime.now(timezone.utc).isoformat(), 'job_id': job}
        for branch in ('fixed_r1', 'fixed_r2'):
            control = own_job(root, f'submit-loop-layer-exp1-{branch.replace("_", "-")}-spot-')
            if control:
                report[f'{branch}_job_id'] = control
                report[f'{branch}_platform'] = status(control)
        local = receipts / 'local_status.json'
        if local.is_file() and json.loads(local.read_text())['state'] != 'MIGRATED_TO_ACP':
            report['execution_surface'] = 'local-h100-mig'
            report['job_id'] = None
            report['platform'] = json.loads(local.read_text())
        else:
            report['platform'] = status(job)
        try:
            report.update(snapshot(root))
        except (OSError, ValueError) as error:
            report['snapshot_error'] = str(error)
        with (receipts / 'monitor.jsonl').open('a') as f:
            f.write(json.dumps(report) + '\n')
        completed = (receipts / 'completed.json').exists()
        eval_steps = tuple(report.get(b, {}).get('eval', {}).get('step') for b in ('main', 'fixed_r1', 'fixed_r2'))
        try:
            replay = root / 'teacher_sae/points.json'
            plot_inputs = (*eval_steps, report.get('fixed_r1_output'),
                           replay.stat().st_mtime_ns if replay.is_file() else None)
            pending_control = any(report.get(f'{b}_job_id') and report[f'{b}_platform'].get('state')
                                  not in ('SUCCEEDED', 'FAILED', 'SUSPENDED') for b in ('fixed_r1', 'fixed_r2'))
            if completed and not pending_control:
                draw(root, root / 'artifacts')
                assert (root / 'artifacts/paired_endpoint.json').is_file()
                (receipts / 'plots_complete.json').write_text(json.dumps({'time': report['time'], 'job': job}) + '\n')
                return
            if eval_steps[0] is not None and plot_inputs != previous_plot:
                draw(root, root / 'artifacts/progress')
                previous_plot = plot_inputs
        except (OSError, ValueError, KeyError, StopIteration) as error:
            print(f'Plot generation at {report["time"]}: {error}', flush=True)
        time.sleep(interval)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--interval', type=int, default=60)
    args = parser.parse_args()
    watch(args.root, args.interval)
