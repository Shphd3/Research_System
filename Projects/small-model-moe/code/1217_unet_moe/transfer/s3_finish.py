"""Finish the missing suffix of the frozen ss_tf12 compact suite."""
import argparse
from datetime import datetime, timezone
import fcntl
from itertools import groupby
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'synthetic_structure'))
import ss3_complete as prior

NAME, DATA = 'ss_tf12', 'ss_v3'
ARMS = ('unb_cuv_5', 'aux_cuv_5', 'par_cuv_5', 'cap_cuv_5', 'cap_craw_5')
HARD_ARMS = {'par_cuv_5', 'cap_cuv_5', 'cap_craw_5'}
ROOT_FILES = prior.ROOT_FILES | {'study.md', 'reference_access.json'}
TEST_ROWS = 16384


def verify_bundle(root, spec, r, audit):
    ss = r.s
    launch = spec['launch']
    assert Path(launch[0]).name == 's3_route.py'
    assert launch[1:] == [NAME, DATA, '--arms', *ARMS], 'original launch or arm order differs'
    assert root.name == NAME and spec['data'] == DATA and spec['kind'] == ss.KIND
    assert spec['modes'] == list(ARMS) and spec['cells'] == list(ss.CELLS) and spec['lr'] == .003
    assert spec['torch'] == str(torch.__version__)
    assert spec['gpu'] == torch.cuda.get_device_name()
    assert spec['mem'] == int(torch.cuda.get_device_properties(0).total_memory)

    paths = [ss.HERE / name for name in prior.SOURCE_FILES] + [p.resolve() for p in ss.EXTRA_FILES]
    assert len({path.name for path in paths}) == len(paths) == 24
    frozen = root / 'src'
    assert {p.name for p in frozen.iterdir()} == {p.name for p in paths}
    assert all(p.is_file() and not p.is_symlink() for p in frozen.iterdir())
    sources = {p.name: ss.sha(frozen / p.name) for p in paths}
    origin = {str(path): ss.sha(path) for path in paths}
    assert sources == spec['source'] and origin == spec['origin']
    assert all(origin[str(path)] == sources[path.name] for path in paths)
    assert ss.sha(root / 'prior.md') == spec['prior']
    assert ss.sha(root / 'study.md') == spec['study']
    qualified = prior.read_json(root / 'qualified.json')
    assert qualified.keys() == set(ARMS)

    cert = ss.ROOT / 'certificates' / DATA / 'manifest.json'
    extra_paths = [(r.BASE / name).resolve() for name in prior.EXTRAS] + [cert]
    assert spec['extras'] == {str(path): ss.sha(path) for path in extra_paths}
    certificate = prior.read_json(cert)
    ss.check_files(cert.parent, certificate['files'])
    assert certificate['kind'] == ss.KIND and certificate['files']['ss3_audit.py'] == sources['ss3_audit.py']

    r.strict(['um1217_inputs_ss_reader', 'um1217_inputs_' + DATA], audit / 'access.json')
    r.strict(['um1217_ss_tf9'], audit / 'reference_access.json')
    reader = r.verify('inputs/ss_reader')
    data = r.verify('inputs/' + DATA)
    reference = r.verify('ss_tf9')
    assert spec['reference'] == ss.sha(ss.ROOT / 'ss_tf9/manifest.json')
    for filename in ['gates.py', 'ss_model.py', 'ss_inputs.py', 'ss_tasks.py', *r.FILES[:-1]]:
        assert reference['files']['src/' + filename] == sources[filename], filename
    assert spec['readers'] == [entry['parameters'] for entry in reader['records']]
    assert spec['reader'] == data['reader'] == ss.sha(ss.ROOT / 'inputs/ss_reader/manifest.json')
    assert spec['digest'] == certificate['dataset'] == ss.sha(ss.ROOT / 'inputs' / DATA / 'manifest.json')
    assert spec['kind'] == data['kind'] and spec['split'] == data['split']
    assert spec['families'] == data['families'] == list(range(36101, 36125))
    assert len(data['records']) == certificate['worlds'] == 96
    assert {(item['family'], item['sibling']) for item in data['records']} == {
        (family, sibling) for family in data['families'] for sibling in range(4)}
    assert (data['steps'], data['batch'], data['snapshots']) == (ss.END, ss.BATCH, list(ss.GRID))
    for filename in ('ss_tasks.py', 'ss3_tasks.py', 'sources.py'):
        assert data['files'][filename] == sources[filename], filename
    return data, qualified


def verify_snapshots(outputs, metrics_eval, grid, mode):
    assert outputs.keys() == metrics_eval.keys() == set(grid.values()), 'snapshot phases'
    parts = ('', 'base_')
    if mode in HARD_ARMS:
        parts += ('hard_', 'hard_base_', 'coarse_', 'hard_coarse_')
    for phase, snapshot in outputs.items():
        assert snapshot['choices'].shape == (TEST_ROWS, 2), (phase, 'choices')
        assert snapshot['confidence'].shape == (TEST_ROWS,), (phase, 'confidence')
        if mode in HARD_ARMS:
            assert snapshot['soft_routes'].shape == (TEST_ROWS, 8), phase
            assert snapshot['direct'].shape == (TEST_ROWS,), phase
        for prefix in parts:
            pred, nll = snapshot[prefix + 'pred'], snapshot[prefix + 'nll']
            assert pred.shape == nll.shape == (TEST_ROWS,), (phase, prefix)
            assert (pred < 16).all() and (nll >= 0).all(), (phase, prefix)
        assert all(np.isfinite(values).all() for values in snapshot.values()), phase
        assert metrics_eval[phase]['old_n'] == 8192
        assert metrics_eval[phase]['target_seen_n'] == 1536
        assert metrics_eval[phase]['target_zero_n'] == 512


def completed_run(dest, cfg, ss, labs, model, fingerprint, gpu):
    assert dest.is_dir() and not dest.is_symlink(), dest
    files = {path.name: path for path in dest.iterdir()}
    assert files.keys() == prior.RUN_FILES, ('incomplete or unexpected run paths', dest)
    for name, path in files.items():
        assert not path.is_symlink() and (path.is_dir() if name == 'tensorboard' else path.is_file()), path
    assert any(files['tensorboard'].iterdir()), dest
    metrics = prior.read_json(files['metrics.json'])
    assert ss.sha(files['final.pt']) == metrics['sha'], ('checkpoint hash', dest)
    expected_cfg = prior.json_value(cfg)
    assert prior.read_json(files['config.json']) == expected_cfg, ('run config', dest)
    state = torch.load(files['final.pt'], map_location='cpu', weights_only=False)
    assert prior.json_value(state['config']) == expected_cfg, ('checkpoint config', dest)
    end, batch = ss.END, ss.BATCH
    current = prior.read_json(files['current.json'])
    assert metrics['step'] == state['step'] == state['data_cursor'] == current['step'] == end, ('step', dest)
    assert metrics['tokens'] == state['tokens'] == current['tokens'] == end * batch, ('tokens', dest)
    start = prior.read_json(files['start.json'])
    assert state['start'] == start['start'] == metrics['start'] and start['restore'] is None, dest
    assert start['parent'] == cfg['parent'] and start['seed'] == cfg['seed'] and start['gpu'] == gpu, dest
    assert start['budget'] == metrics['budget'] == model.budget(), dest
    blocks = prior.read_json(files['blocks.json'])
    assert blocks[0]['from_step'] == 0 and blocks[-1]['to_step'] == end, dest
    assert current['last'] == blocks[-1] and metrics['updates'] == sum(block['elapsed'] for block in blocks), dest
    assert all(left['to_step'] == right['from_step'] for left, right in zip(blocks, blocks[1:])), dest

    model.load_state_dict(state['model'], strict=True)
    assert all(torch.isfinite(value).all() for value in state['model'].values()), dest
    assert fingerprint(model) == metrics['final'], ('model fingerprint', dest)
    assert state['model']['examples'].item() == end * batch, dest
    conditional = cfg['train']['conditional_sgd']
    for side in ('evidence', 'context'):
        value = state['model'][side]
        if side in conditional['sides']:
            assert abs(value.trace().item() - (1. - .875**end)) < .0001, (dest, side)
        else:
            assert value.abs().max() == 0, (dest, side)
    optimizer = state['optimizer']['state']
    # The private weight is written by the conditional update, outside AdamW.
    assert len(optimizer) == sum(1 for _ in model.parameters()) - 1, dest
    assert all(int(value['step'].item()) == end for value in optimizer.values()), ('optimizer step', dest)
    verify_snapshots(state['outputs'], metrics['eval'], ss.GRID, cfg['mode'])

    with np.load(files['updates.npz']) as updates:
        rows = updates['rows']
        columns = [*labs, *(f'load{i}' for i in range(8))]
        assert rows.shape == (end, len(columns)) and rows.dtype == np.float32, ('update table shape or dtype', dest)
        assert np.isfinite(rows).all(), ('nonfinite update table', dest)
        np.testing.assert_array_equal(updates['columns'], columns)
        np.testing.assert_array_equal(rows, state['history'])
        np.testing.assert_array_equal(updates['counts'], np.repeat(batch, end))
        steps = np.arange(end)
        np.testing.assert_array_equal(updates['rare'], ((steps >= ss.WARM) & (steps < ss.JOINT)) * 24)
        lr, warmup = cfg['train']['lr'], cfg['train']['warmup']
        rates = np.array([lr * min((step + 1) / warmup, 1.) for step in range(end)])
        np.testing.assert_array_equal(updates['lr'], rates)
        np.testing.assert_array_equal(updates['private_step'], conditional['gain'] * batch * rates / .003)
        np.testing.assert_allclose(rows[:, 0] + cfg['balance'] * rows[:, 1] + rows[:, 4], rows[:, 3], atol=2e-6)
        np.testing.assert_allclose(rows[:, 6:].sum(1), 1., atol=2e-5)
    return metrics, ss.digest(rows[:ss.WARM])


def record_run(run, metrics, warm_hash, reference):
    item, cell, mode, name = run
    family, world = item['family'], item['w']
    for key, value in [(('seed', family, mode), metrics['start']),
                       (('old', family, mode, cell[3]), warm_hash)]:
        assert reference.setdefault(key, value) == value, ('trajectory mismatch', key, world)
    return dict(w=world, family=family, sibling=item['sibling'], mode=mode, cell=cell,
                name=name, sha=metrics['sha'])


def complete(root, r):
    ss = r.s
    assert not os.path.lexists(root / 'manifest.json'), ('sealed suite', root)
    paths = list(root.iterdir())
    assert {path.name for path in paths} <= ROOT_FILES, ('unexpected suite paths', root)
    assert all(not path.is_symlink() for path in paths), root
    spec = prior.read_json(root / 'config.json')
    resume = root / 'resume'
    resume.mkdir(exist_ok=True)
    audit = Path(tempfile.mkdtemp(prefix='attempt-', dir=resume))
    for path in (Path(__file__), Path(prior.__file__)):
        shutil.copyfile(path, audit / path.name)
    ss.save(audit / 'invocation.json', dict(utc=datetime.now(timezone.utc).isoformat(),
            command=[sys.executable, *sys.argv], cwd=str(Path.cwd()), tf_parent=os.environ['TF_PARENT'],
            cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'], originals={filename: ss.sha(root / filename)
                for filename in ('config.json', 'qualified.json', 'access.json', 'reference_access.json',
                                 'prior.md', 'study.md')}))
    data, qualified = verify_bundle(root, spec, r, audit)
    # The shared ordering helper uses STANDARD only as the ordered arm sequence.
    ordering = SimpleNamespace(CELLS=spec['cells'], STANDARD=spec['modes'], rng=ss.rng)
    plan = prior.ordered_runs(data, ordering)
    names = [run[3] for run in plan]
    assert len(set(names)) == len(names) == 1920
    train = root / 'train'
    reused = prior.prefix_length(train, names)
    models = {mode: ss.st.build(mode) for mode in ARMS}
    reference, completed = {}, []

    def config_for(run):
        item, cell, mode, _ = run
        cfg = ss.st.config(item, cell, mode, spec)
        assert cfg['seed'] == 100000 + item['family']
        return cfg

    def accept(run, cfg):
        item, _, mode, name = run
        metrics, warm = completed_run(train / name, cfg, ss, r.cr.LABS,
                                      models[mode], r.cr.fingerprint, spec['gpu'])
        if item['family'] == data['records'][0]['family']:
            assert metrics['start'] == qualified[mode]['first'], ('qualification initialization', name)
            assert metrics['budget'] == qualified[mode]['budget'], ('qualification budget', name)
        return record_run(run, metrics, warm, reference)

    for run in plan[:reused]:
        completed.append(accept(run, config_for(run)))
    alignment_path = root / 'alignment.json'
    if alignment_path.exists():
        assert reused == len(plan), 'alignment exists before all runs are complete'
        assert prior.read_json(alignment_path) == [dict(key=list(key), value=value) for key, value in reference.items()]
    ss.save(audit / 'plan.json', dict(reused=completed, to_train=names[reused:]))
    print('verified prefix', reused, 'remaining', len(plan) - reused, flush=True)

    with (audit / 'completed.jsonl').open('x', buffering=1) as journal:
        for world, runs in groupby(plan[reused:], key=lambda run: run[0]['w']):
            content = None
            for run in runs:
                item, _, _, name = run
                if content is None:
                    content = ss.st.Contents(DATA, item)
                cfg = config_for(run)
                dest = train / name
                assert not os.path.lexists(dest), ('unexpected destination', dest)
                trained = ss.st.train(dest, cfg, content)
                entry = accept(run, cfg)
                assert trained['sha'] == entry['sha'] and trained['step'] == ss.END
                assert trained['tokens'] == ss.END * ss.BATCH
                completed.append(entry)
                journal.write(json.dumps(entry, allow_nan=False) + '\n')
            print('aligned', item['family'], world, flush=True)

    assert len(completed) == len(plan)
    for filename, value in spec['source'].items():
        assert ss.sha(root / 'src' / filename) == value, filename
    if not alignment_path.exists():
        ss.save(audit / 'alignment.json', [dict(key=key, value=value) for key, value in reference.items()])
        os.link(audit / 'alignment.json', alignment_path)
    ss.seal(root, dict(id='um1217_' + NAME, checks=spec['source'], records=completed,
                      kind=ss.KIND, families=data['families'], split=data['split']))
    files = prior.read_json(root / 'manifest.json')['files']
    assert all(files[f"train/{entry['name']}/final.pt"] == entry['sha'] for entry in completed)
    ss.register(NAME)


def main(name):
    assert name == NAME
    os.environ['TF_PARENT'] = 'ss_p3'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import s3_route as r

    r.init()
    ss = r.s
    for key, original in ss._ORIGINAL.items():
        if getattr(ss, key) is not original:
            setattr(ss.st, key, getattr(ss, key))
    root = ss.ROOT / name
    assert not root.is_symlink() and not os.path.lexists(root / 'manifest.json'), root
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with torch.cuda.stream(torch.cuda.Stream()):
            complete(root, r)
    finally:
        os.close(fd)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=(NAME,))
    main(parser.parse_args().name)
