"""Qualify and run both Experiment 1 branches on the local H100 slice."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import torch

ROOT = Path('/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1')
REPO = Path('/data/250010109/Research_System')
SOURCE = Path(__file__).resolve().parent
RELEASE = ROOT / 'release_local_02'
RECEIPTS = ROOT / 'receipts'
DATA = ROOT / 'input/bins'
os.environ.setdefault('LOOP_ATTEMPT', 'local')
sys.path.insert(0, str(RELEASE))
from worker import checkpoint, evidence, fixture, publish, resume_path, verify_status, wait_for
from prepare_data import read_done, train_jobs


def status(state, **fields):
    publish(RECEIPTS / 'local_status.json', {'state': state, 'time': time.time(), **fields})


def stage(label, folder, micro_batch, flags=(), data=DATA, resume=(), qualification=False):
    if (folder / 'final.pt').is_file():
        return
    log = RECEIPTS / f'local_{label}.log'
    args = [sys.executable, '-u', str(RELEASE / 'experiment1.py'), '--data_dir', str(data),
            '--out_dir', str(folder), '--micro_batch', str(micro_batch),
            '--ckpt_every', '1' if qualification else '100', *resume, *flags]
    with log.open('a', buffering=1) as output:
        print(f'{time.time()} {args!r}', file=output, flush=True)
        subprocess.run(args, stdout=output, stderr=subprocess.STDOUT, check=True)
    verify_status(folder)


def qualify():
    passed = RECEIPTS / 'local_qualification.json'
    if passed.exists():
        return json.loads(passed.read_text())['micro_batch']
    fixture()
    sample = ROOT / 'input/smoke_bins'
    flags = ('--heldout_sequences', '4', '--eval_every', '1', '--log_every', '1', '--no_svd')
    for micro in (4, 2, 1):
        smoke = ROOT / f'qualification-local-micro{micro}'
        first = smoke / 'first'
        restored = smoke / 'restored'
        try:
            stage(f'micro{micro}_first', first, micro,
                  (*flags, '--min_stage_steps', '2', '--window', '1', '--margin', '100', '--max_steps', '2'),
                  data=sample, qualification=True)
            first_state = verify_status(first, 2)
            assert first_state['loops'] == 2
            stage(f'micro{micro}_restore', restored, micro, (*flags, '--no_grow', '--max_steps', '1'),
                  data=sample, resume=('--resume', str(first / 'final.pt')), qualification=True)
            second_state = verify_status(restored, 3)
            assert second_state['loops'] == 2 and second_state['micro_step'] == 3 * 64 // micro
            report = {'status': 'PASS', 'device': str(torch.cuda.get_device_properties(0)),
                      'micro_batch': micro, 'first_update': evidence(first, 1),
                      'first_depth2_update': evidence(restored, 3), 'recovered_from_step': 2}
            publish(passed, report)
            return micro
        except subprocess.CalledProcessError:
            logs = [RECEIPTS / f'local_micro{micro}_{name}.log' for name in ('first', 'restore')]
            if not any(p.exists() and 'out of memory' in p.read_text().lower() for p in logs):
                raise
            print(f'Microbatch {micro} exceeded local memory. Retrying the same global batch.', flush=True)
    raise RuntimeError('No qualified microbatch for the available H100 MIG slice')


def build_prefix():
    folder = ROOT / 'input/local_prefix'
    folder.mkdir(exist_ok=True)
    manifest = folder / 'manifest.json'
    if not manifest.is_file():
        files = []
        for source, bin_path, _ in list(train_jobs(DATA))[:12]:
            digests = Path(bin_path + '.stats.json')
            result = read_done(bin_path)
            if result is None or not digests.is_file():
                raise RuntimeError(f'Missing complete prefix shard: {bin_path}')
            tokens, documents = result
            files.append(dict(file=Path(bin_path).name, source=source, tokens=tokens, documents=documents,
                              **json.loads(digests.read_text())))
        for split in ('train', 'heldout'):
            if not (folder / split).exists():
                (folder / split).symlink_to(DATA / split, target_is_directory=True)
        publish(manifest, {'context': 4096, 'train': {'files': files},
                           'heldout': json.loads((DATA / 'heldout.json').read_text())})
    subprocess.run([sys.executable, str(REPO / 'tools/check_assets.py'), '--strict', '--asset',
                    'dclm_gpt2_loop_exp1_prefix_20261205'], check=True)
    return folder


def freeze_data():
    manifest = wait_for(DATA / 'manifest.json', 16200)
    subprocess.run([sys.executable, str(REPO / 'tools/check_assets.py'), '--strict', '--asset',
                    'dclm_gpt2_loop_exp1_bins_20261205'], check=True)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    frozen = RECEIPTS / 'data_freeze.json'
    if frozen.exists():
        assert json.loads(frozen.read_text())['manifest_sha256'] == digest
    else:
        m = json.loads(manifest.read_text())
        publish(frozen, {'manifest_sha256': digest, 'train_tokens': m['train']['tokens'],
                         'train_sequences': m['train']['sequences'], 'heldout_sequences': 1024})


def main():
    for n in ('01', '02'):
        state = json.loads((RECEIPTS / f'job{n}-terminal.json').read_text())['state']
        assert state in {'SUSPENDED', 'STOPPED'}, state
    subprocess.run(['sha256sum', '--check', '--quiet', str(RECEIPTS / 'release_local_02.sha256')],
                   cwd=RELEASE, check=True)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    gpu = torch.cuda.get_device_properties(0)
    assert 'H100' in gpu.name and gpu.total_memory >= 39 * 2**30, gpu
    device = {'host': socket.gethostname(), 'device_name': gpu.name, 'memory_bytes': gpu.total_memory,
              'world_size': 1, 'torch': torch.__version__, 'cuda': torch.version.cuda}
    publish(RECEIPTS / 'local_device.json', device)
    subprocess.run([sys.executable, str(REPO / 'tools/check_assets.py'), '--strict', '--asset',
                    'dclm_gpt2_loop_exp1_source_20261205'], check=True)
    status('QUALIFYING', **device)
    micro = qualify()
    prefix = build_prefix()
    plot = SOURCE / 'plot_run.py'
    primary = ROOT / 'main'
    status('RUNNING_MAIN', micro_batch=micro, effective_batch=262144, data_bootstrap=str(prefix))
    stage('main', primary, micro, ('--bootstrap_data_dir', str(prefix),
          '--bootstrap_ready', str(RECEIPTS / 'data_freeze.json')), resume=resume_path(primary))
    digest = json.loads((RECEIPTS / 'data_freeze.json').read_text())['manifest_sha256']
    main_state = verify_status(primary)
    origin = primary / 'plateau_R1.pt'
    begin = checkpoint(origin)['step']
    end = checkpoint(primary / 'plateau_R2.pt')['step']
    assert begin < end, (begin, end)
    fixed = ROOT / 'fixed_r1'
    control_resume = resume_path(fixed) or ['--resume', str(origin)]
    status('RUNNING_CONTROL', first_step=begin, target_step=end)
    stage('fixed_r1', fixed, micro, ('--no_grow', '--target_step', str(end),
          '--branch_from_step', str(begin), '--eval_on_start'), resume=control_resume)
    fixed_state = verify_status(fixed, end)
    publish(RECEIPTS / 'completed.json', {'status': 'SUCCEEDED', 'main_step': main_state['step'],
            'main_stop': main_state['finished'], 'paired_from_step': begin, 'paired_target_step': end,
            'control_step': fixed_state['step'], 'manifest_sha256': digest, 'world_size': 1,
            'execution_surface': 'local-h100-mig'})
    subprocess.run([sys.executable, '-B', str(plot), str(ROOT)], check=True)
    status('SUCCEEDED', main_step=main_state['step'], control_step=fixed_state['step'])


if __name__ == '__main__':
    if sys.argv[1:] == ['--freeze-data']:
        freeze_data()
        sys.exit(0)
    try:
        main()
    except Exception as error:
        status('FAILED', error=str(error))
        raise
