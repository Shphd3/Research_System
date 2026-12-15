"""ACP worker: qualify the allocated GPUs and train on the pinned corpus."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

from multinode import node_rank, rendezvous
from prepare_data import publish, read_done, train_jobs

ROOT = Path('/data/250010109/MoE_Router/experiments/1205_looped_layer_exp1')
DATA = ROOT / 'input/bins'
RECEIPTS = ROOT / 'receipts'
ATTEMPT = os.environ['LOOP_ATTEMPT']
PER_NODE = int(os.environ.get('LOOP_PER_NODE', '2'))
PROFILES = {1: 'h100-2x1-spot-loop-exp1', 2: 'h100-2x2-spot-sd-moe'}
RTX_PROFILES = {2: '5090-2-spot', 4: '5090-4-spot'}
HERE = Path(__file__).resolve().parent
PY = sys.executable
PAIRWISE = {
    'fixed_r2_matched': (2, 30000, 30000, 41000, 'main/plateau_R2.pt', 'loop_exp1_plateau_r2_20261206'),
    'fixed_r3_parallel': (3, 41000, 41000, 51000, 'main/plateau_R3.pt', 'loop_exp1_plateau_r3_20261206'),
    'paired_r4_finish': (4, 41000, 48800, 51000, 'analysis_checkpoints/r4_resume_step48800.pt',
                         'loop_exp1_r4_resume_step48800_20261207'),
}


def wait_for(path, limit):
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        if path.exists():
            return path
        time.sleep(10)
    raise TimeoutError(str(path))


def fixture():
    path = ROOT / 'input/smoke_bins'
    path.mkdir(exist_ok=True)
    if (path / 'manifest.json').exists():
        return
    train_src, train_bin, _ = next(train_jobs(DATA))
    completed = wait_for(Path(train_bin + '.done'), 5400)
    n, docs = read_done(train_bin)
    for split in ('train', 'heldout'):
        dest = path / split
        if not dest.exists():
            dest.symlink_to(DATA / split, target_is_directory=True)
    tmp = path / 'target_groups.npy.tmp'
    with tmp.open('wb') as f:
        np.save(f, np.zeros(50257, dtype=np.int64))
    tmp.replace(path / 'target_groups.npy')
    heldout = json.loads(wait_for(DATA / 'heldout.json', 5400).read_text())
    publish(path / 'manifest.json', {
        'source': train_src, 'context': 4096,
        'train': {'files': [{'file': Path(train_bin).name, 'tokens': n, 'documents': docs}]},
        'heldout': heldout,
    })


def evidence(path, step, expected_tokens=262144):
    rows = [json.loads(line) for line in (path / 'log.jsonl').read_text().splitlines()]
    event = next(r for r in reversed(rows) if r['kind'] == 'train' and r['step'] == step)
    assert event['tokens'] == step * expected_tokens and event['train/target_tokens_per_update'] == expected_tokens
    assert torch.isfinite(torch.tensor([event['train/loss'], event['train/grad_norm']])).all()
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    for coord, tag, expected in [('tokens', 'tokens/train_lm_loss', step * expected_tokens),
                                 ('updates', 'updates/train_lm_loss', step)]:
        files = list((path / 'tensorboard').glob(f'from_*/{coord}/events.out.tfevents.*'))
        observed = []
        for f in files:
            acc = EventAccumulator(str(f)).Reload()
            if tag in acc.Tags()['scalars']:
                observed.extend(acc.Scalars(tag))
        assert any(v.step == expected for v in observed), (path, tag, expected)
    return event


def checkpoint(path):
    result = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    return result['state']


def verify_status(folder, expected=None):
    state = checkpoint(folder / 'final.pt')
    if not state.get('finished'):
        raise RuntimeError(f'Missing terminal reason in {folder}')
    if expected is not None and state['step'] != expected:
        raise RuntimeError(f'{folder} ended at {state["step"]}, expected {expected}')
    return state


def resume_path(folder):
    latest = folder / 'latest.pt'
    if latest.exists():
        return ['--resume', str(latest)]
    rolling = sorted(folder.glob('ckpt_step*.pt'))
    if rolling:
        return ['--resume', str(rolling[-1])]
    return []


def run_fixed(primary, control, stage, label_flags, loops=1, micro_steps_per_update=None):
    from_path = primary / f'plateau_R{loops}.pt'
    base = checkpoint(from_path)
    start = base['step']
    if loops == 1:
        final_r2 = checkpoint(primary / 'plateau_R2.pt')
        assert final_r2['loops'] == 2
        end = final_r2['step']
    elif loops == 2:
        assert loops == 2 and start == 30000
        end = 35000
    else:
        assert loops == 3 and start == 41000
        end = 51000
    assert start < end and base['loops'] == loops
    continuation = resume_path(control) or ['--resume', str(from_path)]
    if micro_steps_per_update is not None:
        restored = checkpoint(continuation[-1])
        assert start <= restored['step'] <= end and restored['loops'] == loops
        assert restored['micro_step'] == restored['step'] * micro_steps_per_update
    flags = ['--no_grow', '--target_step', str(end), '--branch_from_step', str(start), '--eval_on_start']
    if loops == 2:
        flags += ['--ramp_steps', '0']
    stage(f'fixed-r{loops}', 29788, control, args=(*continuation, *flags, *label_flags))
    fixed = verify_status(control, end)
    assert fixed['loops'] == loops
    return start, fixed['step']


def main():
    profile = os.environ['RESOURCE_PROFILE']
    single_node = profile == RTX_PROFILES.get(PER_NODE)
    four_rtx = single_node and PER_NODE == 4
    fixed = [r for r in (1, 2, 3) if os.environ.get(f'LOOP_FIXED_R{r}_ONLY') == '1']
    pairwise = os.environ.get('LOOP_PAIRWISE')
    if pairwise is not None:
        assert pairwise in PAIRWISE and not fixed and four_rtx
    if fixed:
        assert len(fixed) == 1
        assert four_rtx
    micro_batch = 2 if four_rtx else 4
    world_size = PER_NODE if single_node else 2 * PER_NODE
    node = 0 if single_node else node_rank()
    assert torch.cuda.device_count() == PER_NODE
    devices = [torch.cuda.get_device_properties(i) for i in range(PER_NODE)]
    if single_node:
        assert 'sm_120' in torch.cuda.get_arch_list()
        assert all('RTX 5090' in d.name and (d.major, d.minor) == (12, 0) for d in devices), devices
        assert (DATA / 'manifest.json').is_file(), 'The resumed trajectory requires the complete corpus'
    else:
        assert profile == PROFILES[PER_NODE]
        assert all('H100' in d.name and 'MIG' not in d.name and d.total_memory >= 75 * 2**30 for d in devices), devices
    coord = RECEIPTS / f'coord-{ATTEMPT}'
    coord.mkdir(parents=True, exist_ok=True)
    details = coord / f'node-{node}.json'
    publish(details, {'node': node, 'host': socket.gethostname(), 'torch': torch.__version__,
                      'cuda': torch.version.cuda, 'profile': profile, 'world_size': world_size,
                      'devices': [{'name': d.name, 'bytes': d.total_memory, 'capability': [d.major, d.minor]}
                                  for d in devices]})
    print(details.read_text(), flush=True)
    if single_node:
        session = Path(tempfile.mkdtemp(prefix='session-', dir=coord))
    else:
        session, address = rendezvous(coord, node)
        print(f'Rendezvous node {node}: {session} via {address}', flush=True)

    # On an eviction, reuse complete prepared shards and process only the unfinished partition.
    prep = None
    prep_log = None
    if not (DATA / 'manifest.json').is_file():
        prep_log = (RECEIPTS / f'data-acp-{ATTEMPT}-node{node}.log').open('a', buffering=1)
        prep = subprocess.Popen([PY, '-u', str(HERE / 'prepare_data.py'), str(ROOT), 'train',
                                 '--partition', str(node), '--partition-count', '2',
                                 '--workers', '16' if PER_NODE == 1 else '24'], stdout=prep_log, stderr=subprocess.STDOUT)

    def stage(label, port, folder, data=DATA, args=()):
        if (folder / 'final.pt').is_file():
            print(f'Reusing terminal stage {label} from {folder}', flush=True)
            return
        env = {k: v for k, v in os.environ.items() if k not in (
            'MASTER_ADDR', 'MASTER_PORT', 'WORLD_SIZE', 'RANK', 'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'GROUP_RANK')}
        logs = session / f'nccl-{label}'
        logs.mkdir(exist_ok=True)
        env.update(NCCL_DEBUG='INFO', NCCL_DEBUG_SUBSYS='INIT,NET,GRAPH', NCCL_IB_DISABLE='0',
                   NCCL_DEBUG_FILE=str(logs / 'nccl.%h.%p.log'), TORCH_NCCL_ASYNC_ERROR_HANDLING='1')
        if single_node:
            rendezvous_args = ('--standalone', '--nnodes=1')
            hardware_args = ('--require_rtx5090',)
        else:
            rendezvous_args = ('--nnodes=2', f'--node-rank={node}', f'--master-addr={address}', f'--master-port={port}')
            hardware_args = ('--require_h100_per_node', str(PER_NODE))
        command = [PY, '-m', 'torch.distributed.run', *rendezvous_args, f'--nproc-per-node={PER_NODE}',
                   '--max-restarts=0', str(HERE / 'experiment1.py'), *hardware_args,
                   '--data_dir', str(data), '--out_dir', str(folder), '--micro_batch', str(micro_batch), *args]
        print('Stage', label, command, flush=True)
        stage_log = session / f'{label}-node{node}.log'
        with stage_log.open('a', buffering=1) as output:
            subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT, check=True)
        publish(session / f'{label}-node{node}-exit.json', {'state': 'SUCCEEDED'})
        if not single_node:
            wait_for(session / f'{label}-node{1 - node}-exit.json', 180)
        wait_for(folder / 'final.pt', 60)

    try:
        qualification_name = f'rtx5090-{PER_NODE}' if single_node else f'{PER_NODE}pernode'
        qualified = RECEIPTS / f'qualification-{qualification_name}.json'
        if not four_rtx and not qualified.is_file():
            if node == 0:
                fixture()
            smoke_data = ROOT / 'input/smoke_bins'
            wait_for(smoke_data / 'manifest.json', 5400)
            smoke = ROOT / f'qualification-{ATTEMPT}'
            sample_flags = ('--heldout_sequences', '4', '--eval_every', '1', '--no_svd',
                            '--no_grow', '--ckpt_every', '1', '--log_every', '1')
            first = smoke / 'first'
            stage('smoke', 29785, first, smoke_data, (*sample_flags, '--max_steps', '1'))
            continued = smoke / 'restore'
            stage('restore', 29786, continued, smoke_data,
                  (*sample_flags, '--resume', str(first / 'final.pt'), '--max_steps', '1'))
            if node == 0:
                initial = evidence(first, 1)
                follow = evidence(continued, 2)
                assert verify_status(continued, 2)['micro_step'] == 2 * (64 // (world_size * micro_batch))
                publish(qualified, {'status': 'PASS', 'first': initial, 'restored': follow,
                                    'topology': [str(coord / f'node-{i}.json') for i in range(world_size // PER_NODE)],
                                    'session': str(session), 'world_size': world_size})
            wait_for(qualified, 240)

        if node == 0 and not (DATA / 'manifest.json').exists():
            subprocess.run([PY, '-u', str(HERE / 'prepare_data.py'), str(ROOT), 'finalize'], timeout=21600, check=True)
        manifest = wait_for(DATA / 'manifest.json', 21600)
        import hashlib
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        if node == 0:
            repo = Path('/data/250010109/Research_System')
            subprocess.run([PY, str(repo / 'tools/check_assets.py'), '--strict', '--asset',
                            'dclm_gpt2_loop_exp1_source_20261205', '--asset', 'dclm_gpt2_loop_exp1_bins_20261205'], check=True)
            frozen = RECEIPTS / 'data_freeze.json'
            if frozen.exists():
                assert json.loads(frozen.read_text())['manifest_sha256'] == digest
            else:
                data_meta = json.loads(manifest.read_text())
                publish(frozen, {'manifest_sha256': digest, 'train_tokens': data_meta['train']['tokens'],
                                 'train_sequences': data_meta['train']['sequences'], 'heldout_sequences': 1024})
        assert json.loads(wait_for(RECEIPTS / 'data_freeze.json', 300).read_text())['manifest_sha256'] == digest

        primary = ROOT / 'main'
        label_flags = ['--heldout_sae_labels', str(ROOT / 'teacher_sae/heldout_labels.npz')] if four_rtx else []
        if pairwise is not None:
            loops, fork, minimum, end, source, asset = PAIRWISE[pairwise]
            subprocess.run([PY, str(repo / 'tools/check_assets.py'), '--strict', '--asset', asset, '--asset',
                            'annotation_loop_exp1_teacher_sae_20261206'], check=True)
            assert json.loads(qualified.read_text())['status'] == 'PASS'
            folder = ROOT / pairwise
            resume = resume_path(folder) or ['--resume', str(ROOT / source)]
            restored = checkpoint(resume[-1])
            accum = 64 // (world_size * micro_batch)
            assert minimum <= restored['step'] <= end and restored['loops'] == loops
            assert restored['micro_step'] == restored['step'] * accum
            flags = ['--no_grow', '--target_step', str(end), '--branch_from_step', str(fork),
                     '--eval_on_start', '--measure_query_svd', '--pin_eval_checkpoints']
            stage(pairwise, 29788, folder, args=(*resume, *flags, *label_flags))
            terminal = verify_status(folder, end)
            assert terminal['loops'] == loops and terminal['micro_step'] == end * accum
            publish(RECEIPTS / f'{pairwise}_pairwise_completed.json', {
                'status': 'SUCCEEDED', 'fork_step': fork, 'initial_resume_step': minimum,
                'final_step': end, 'loops': loops, 'manifest_sha256': digest,
                'world_size': world_size, 'output': str(folder), 'session': str(session),
            })
            return
        if fixed:
            loops = fixed[0]
            source = 2 if loops == 1 else loops
            checks = ['--asset', f'loop_exp1_plateau_r{source}_20261206',
                      '--asset', 'annotation_loop_exp1_teacher_sae_20261206']
            if loops == 1:
                checks += ['--asset', 'loop_exp1_plateau_r1_20261206']
            subprocess.run([PY, str(repo / 'tools/check_assets.py'), '--strict', *checks], check=True)
            assert json.loads(qualified.read_text())['status'] == 'PASS'
            control = ROOT / f'fixed_r{loops}_parallel'
            start, end = run_fixed(primary, control, stage, label_flags, loops, 64 // (world_size * micro_batch))
            if loops == 1:
                canonical = ROOT / 'fixed_r1'
                if not canonical.exists():
                    try:
                        canonical.symlink_to(control.name, target_is_directory=True)
                    except FileExistsError:
                        print(f'Keeping existing {canonical}; completed control is at {control}', flush=True)
            publish(RECEIPTS / f'fixed_r{loops}_parallel_completed.json', {'status': 'SUCCEEDED',
                    'paired_from_step': start, 'paired_target_step': end, 'control_step': end,
                    'manifest_sha256': digest, 'world_size': world_size, 'output': str(control),
                    'session': str(session)})
            return
        resume = resume_path(primary)
        bridge = os.environ.get('LOOP_MIGRATED_STATE')
        if bridge:
            migration = json.loads((Path(bridge).parent / 'receipt.json').read_text())
            assert PER_NODE == 1 and migration['world_size_after'] == 2
            assert migration['manifest_sha256'] == digest
            if not resume or checkpoint(resume[-1])['step'] <= migration['optimizer_step']:
                resume = ['--resume', bridge]
        if single_node:
            assert resume, 'Missing complete-state checkpoint for the continuation'
        if four_rtx:
            recovery = json.loads((ROOT / 'recovery_4x5090/receipt.json').read_text())
            assert recovery['manifest_sha256'] == digest
            frozen = recovery['checkpoint']
            if checkpoint(resume[-1])['step'] <= recovery['step']:
                resume = ['--resume', frozen]
            if not qualified.is_file():
                smoke = ROOT / f'qualification-{ATTEMPT}/four_rank_restore'
                target = recovery['step'] + 1
                sample_args = ['--resume', frozen, '--heldout_sequences', '4', '--no_grow', '--no_svd',
                               '--eval_every', '1', '--ckpt_every', '0', '--log_every', '1', '--max_steps', '1']
                stage('restore', 29786, smoke, args=sample_args)
                sampled = evidence(smoke, target)
                smoke_state = verify_status(smoke, target)
                assert smoke_state['micro_step'] == target * (64 // (world_size * micro_batch))
                publish(qualified, {'status': 'PASS', 'world_size': world_size, 'from': frozen,
                                    'restored': sampled, 'topology': str(details), 'session': str(session)})
        if single_node:
            restored = checkpoint(resume[-1])
            assert restored['micro_step'] == restored['step'] * (64 // (world_size * micro_batch))
        stage('main', 29787, primary, args=(*resume, *label_flags))
        main_state = verify_status(primary)
        start, end = run_fixed(primary, ROOT / 'fixed_r1', stage, label_flags)
        if node == 0:
            publish(RECEIPTS / 'completed.json', {'status': 'SUCCEEDED', 'main_step': main_state['step'],
                    'main_stop': main_state['finished'], 'paired_from_step': start, 'paired_target_step': end,
                    'control_step': end, 'manifest_sha256': digest, 'world_size': world_size})
    finally:
        if prep is not None:
            print(f'Data preparation node {node} subprocess state: {prep.poll()}', flush=True)
            if prep_log is not None:
                prep_log.close()


if __name__ == '__main__':
    main()
