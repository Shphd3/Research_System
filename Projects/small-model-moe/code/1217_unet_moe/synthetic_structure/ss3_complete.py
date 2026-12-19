"""Complete the missing suffix of an interrupted standard SS3 suite."""
import argparse
from datetime import datetime, timezone
import fcntl
from itertools import groupby, product
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import torch

SOURCE_FILES = ('sources.py', 'ss_inputs.py', 'ss_tasks.py', 'ss_train.py', 'ss_model.py',
                'gates.py', 'ss_extra.py', 'ss_likelihood.py', 'ss_group.py', 'ss3_tasks.py',
                'ss3_train.py', 'ss3_audit.py')
EXTRAS = ('engine.py', 'universal.py', '../1216_causal_experts/events.py',
          '../1215_attention_update_allocation/telemetry.py')
RUN_FILES = {'config.json', 'start.json', 'current.json', 'updates.npz', 'events.json',
             'blocks.json', 'final.pt', 'metrics.json', 'tensorboard'}
ROOT_FILES = {'src', 'access.json', 'prior.md', 'config.json', 'check', 'qualified.json',
              'train', 'resume', 'alignment.json'}


def read_json(path):
    return json.loads(path.read_text())


def json_value(value):
    return json.loads(json.dumps(value, allow_nan=False))


def verify_bundle(root, spec, ss, access):
    tag = spec['data']
    assert tag.isidentifier() and spec['kind'] == ss.KIND
    assert spec['modes'] == list(ss.STANDARD) and spec['cells'] == list(ss.CELLS)
    assert spec['lr'] == .003
    launch = spec['launch']
    assert Path(launch[0]).name == 'ss3_train.py'
    parser = argparse.ArgumentParser(prog='ss3_train.py')
    parser.add_argument('name')
    parser.add_argument('tag')
    parser.add_argument('--arms', nargs='+', default=ss.STANDARD)
    parser.add_argument('--cells', nargs='+', default=ss.CELLS)
    parser.add_argument('--lr', type=float, default=.003)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(launch[1:])
    assert (args.name, args.tag, args.lr) == (root.name, tag, spec['lr'])
    assert list(args.arms) == spec['modes'] and list(args.cells) == spec['cells']
    assert not args.check_only

    frozen = root / 'src'
    assert {p.name for p in frozen.iterdir()} == set(SOURCE_FILES)
    sources = {name: ss.sha(frozen / name) for name in SOURCE_FILES}
    assert spec['source'] == sources
    origin = {str(ss.HERE / name): ss.sha(ss.HERE / name) for name in SOURCE_FILES}
    assert spec['origin'] == origin
    assert origin == {str(ss.HERE / name): value for name, value in sources.items()}
    assert ss.sha(root / 'prior.md') == spec['prior']
    assert (root / 'access.json').is_file()
    qualification = read_json(root / 'qualified.json')
    assert qualification.keys() == set(ss.STANDARD)

    assert spec['torch'] == str(torch.__version__)
    assert spec['gpu'] == torch.cuda.get_device_name()
    assert spec['mem'] == int(torch.cuda.get_device_properties(0).total_memory)
    cert = ss.ROOT / 'certificates' / tag / 'manifest.json'
    extras = [(ss.BASE / name).resolve() for name in EXTRAS] + [cert]
    assert spec['extras'] == {str(path): ss.sha(path) for path in extras}
    reference = read_json(cert)
    ss.check_files(cert.parent, reference['files'])
    assert reference['kind'] == ss.KIND
    assert reference['files']['ss3_audit.py'] == sources['ss3_audit.py']

    ss.strict(['um1217_inputs_ss_reader', 'um1217_inputs_' + tag], access)
    reader = ss.verify('inputs/ss_reader')
    data = ss.verify('inputs/' + tag)
    assert spec['readers'] == [item['parameters'] for item in reader['records']]
    assert spec['reader'] == data['reader'] == ss.sha(ss.ROOT / 'inputs/ss_reader/manifest.json')
    assert spec['digest'] == reference['dataset'] == ss.sha(ss.ROOT / 'inputs' / tag / 'manifest.json')
    assert spec['kind'] == data['kind'] and spec['split'] == data['split']
    assert spec['families'] == data['families']
    assert len(data['records']) == reference['worlds']
    assert (data['steps'], data['batch'], data['snapshots']) == (ss.END, ss.BATCH, list(ss.GRID))
    for name in ('ss_tasks.py', 'ss3_tasks.py', 'sources.py'):
        assert data['files'][name] == sources[name], name
    return data


def ordered_runs(data, ss):
    plan = []
    for item in data['records']:
        order = list(product(ss.CELLS, ss.STANDARD))
        ss.rng(item['w'], 506).shuffle(order)
        for cell, mode in order:
            plan.append((item, cell, mode, f"w{item['w']}_{cell}_{mode}"))
    return plan


def prefix_length(train, names):
    if not train.exists() and not train.is_symlink():
        return 0
    assert train.is_dir() and not train.is_symlink(), train
    entries = {path.name: path for path in train.iterdir()}
    unexpected = entries.keys() - set(names)
    assert not unexpected, ('unexpected training paths', sorted(unexpected))
    count = len(entries)
    assert entries.keys() == set(names[:count]), ('training paths are not a complete prefix', count)
    return count


def completed_run(dest, cfg, ss):
    assert dest.is_dir() and not dest.is_symlink(), dest
    entries = {path.name: path for path in dest.iterdir()}
    assert RUN_FILES <= entries.keys() <= RUN_FILES | {'geometry.npz'}, ('incomplete or unexpected run paths', dest)
    for name, path in entries.items():
        assert not path.is_symlink() and (path.is_dir() if name == 'tensorboard' else path.is_file()), path
    assert any(entries['tensorboard'].iterdir()), entries['tensorboard']
    metrics = read_json(entries['metrics.json'])
    assert ss.sha(entries['final.pt']) == metrics['sha'], ('checkpoint hash', dest)
    assert read_json(entries['config.json']) == json_value(cfg), ('run config', dest)
    state = torch.load(entries['final.pt'], map_location='cpu', weights_only=False)
    assert json_value(state['config']) == json_value(cfg), ('checkpoint config', dest)
    end, batch = ss.END, ss.BATCH
    current = read_json(entries['current.json'])
    assert metrics['step'] == state['step'] == state['data_cursor'] == current['step'] == end, dest
    assert metrics['tokens'] == state['tokens'] == current['tokens'] == end * batch, dest
    start = read_json(entries['start.json'])
    assert state['start'] == start['start'] == metrics['start'] and start['restore'] is None, dest
    assert start['parent'] == cfg['parent'] and start['seed'] == cfg['seed'], dest
    assert start['budget'] == metrics['budget'], dest
    blocks = read_json(entries['blocks.json'])
    assert blocks[0]['from_step'] == 0 and blocks[-1]['to_step'] == end, dest
    assert current['last'] == blocks[-1] and metrics['updates'] == sum(block['elapsed'] for block in blocks), dest
    assert all(left['to_step'] == right['from_step'] for left, right in zip(blocks, blocks[1:])), dest
    assert set(state['outputs']) == set(ss.GRID.values()), dest

    with np.load(entries['updates.npz']) as updates:
        rows = updates['rows']
        mu = ss.st.ss_group.weight(cfg['mode'])
        columns = [*ss.st.LABS, *(f'load{i}' for i in range(8))]
        if mu:
            columns.append('grouped_nll')
        assert rows.shape == (end, len(columns)) and np.isfinite(rows).all(), dest
        np.testing.assert_array_equal(updates['columns'], columns)
        np.testing.assert_array_equal(rows, state['history'])
        np.testing.assert_array_equal(updates['counts'], np.repeat(batch, end))
        steps = np.arange(end)
        np.testing.assert_array_equal(updates['rare'], ((steps >= ss.WARM) & (steps < ss.JOINT)) * 24)
        warmup = ss.st.TRAIN['warmup']
        rates = [cfg['train']['lr'] * min((step + 1) / warmup, 1.) for step in range(end)]
        np.testing.assert_array_equal(updates['lr'], rates)
    return metrics, ss.digest(rows[:ss.WARM])


def record_run(run, metrics, warm_hash, reference):
    item, cell, mode, name = run
    world, family = item['w'], item['family']
    for key, value in [(('seed', family, 'standard'), metrics['start']),
                       (('old', family, mode, cell[3]), warm_hash)]:
        assert reference.setdefault(key, value) == value, ('trajectory mismatch', key, world)
    return dict(w=world, family=family, sibling=item['sibling'], mode=mode, cell=cell,
                name=name, sha=metrics['sha'])


def complete(root, ss):
    assert not os.path.lexists(root / 'manifest.json'), ('sealed suite', root)
    unexpected = {path.name for path in root.iterdir()} - ROOT_FILES
    assert not unexpected, ('unexpected suite paths', sorted(unexpected))
    for path in root.iterdir():
        assert not path.is_symlink(), path
    spec = read_json(root / 'config.json')
    resume = root / 'resume'
    resume.mkdir(exist_ok=True)
    audit = Path(tempfile.mkdtemp(prefix='attempt-', dir=resume))
    shutil.copyfile(__file__, audit / 'ss3_complete.py')
    ss.save(audit / 'invocation.json', dict(utc=datetime.now(timezone.utc).isoformat(),
            command=[sys.executable, *sys.argv], cwd=str(Path.cwd()), config=ss.sha(root / 'config.json'),
            qualified=ss.sha(root / 'qualified.json'), original_access=ss.sha(root / 'access.json')))
    data = verify_bundle(root, spec, ss, audit / 'access.json')
    plan = ordered_runs(data, ss)
    names = [run[3] for run in plan]
    assert len(set(names)) == len(names) == len(data['records']) * len(ss.CELLS) * len(ss.STANDARD)
    train = root / 'train'
    reused = prefix_length(train, names)
    completed, reference = [], {}
    for run in plan[:reused]:
        item, cell, mode, name = run
        cfg = ss.st.config(item, cell, mode, spec)
        assert cfg['seed'] == 100000 + item['family']
        metrics, warm_hash = completed_run(train / name, cfg, ss)
        completed.append(record_run(run, metrics, warm_hash, reference))
    alignment_path = root / 'alignment.json'
    if alignment_path.exists():
        assert reused == len(plan), 'alignment exists before all runs are complete'
        expected = [dict(key=list(key), value=value) for key, value in reference.items()]
        assert read_json(alignment_path) == expected
    ss.save(audit / 'plan.json', dict(reused=completed, to_train=names[reused:]))
    print('verified prefix', reused, 'remaining', len(plan) - reused, flush=True)

    with (audit / 'completed.jsonl').open('x', buffering=1) as journal:
        for world, runs in groupby(plan[reused:], key=lambda run: run[0]['w']):
            content = None
            for run in runs:
                item, cell, mode, name = run
                if content is None:
                    content = ss.st.Contents(spec['data'], item)
                cfg = ss.st.config(item, cell, mode, spec)
                assert cfg['seed'] == 100000 + item['family']
                dest = train / name
                ss.st.train(dest, cfg, content)
                metrics, warm_hash = completed_run(dest, cfg, ss)
                entry = record_run(run, metrics, warm_hash, reference)
                completed.append(entry)
                journal.write(json.dumps(entry, allow_nan=False) + '\n')
            print('aligned', item['family'], world, flush=True)

    assert len(completed) == len(plan)
    for name, value in spec['source'].items():
        assert ss.sha(root / 'src' / name) == value, name
    if not alignment_path.exists():
        alignment = [dict(key=key, value=value) for key, value in reference.items()]
        ss.save(audit / 'alignment.json', alignment)
        os.link(audit / 'alignment.json', alignment_path)
    ss.seal(root, dict(id='um1217_' + root.name, checks=spec['source'], records=completed,
                      kind=ss.KIND, families=data['families'], split=data['split']))
    ss.register(root.name)


def main(name):
    import ss3_train as ss

    assert name.startswith('ss_') and name.isidentifier()
    root = ss.ROOT / name
    assert not root.is_symlink(), root
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
    assert not os.path.lexists(root / 'manifest.json'), ('sealed suite', root)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with torch.cuda.stream(torch.cuda.Stream()):
            complete(root, ss)
    finally:
        os.close(fd)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('name')
    main(cli.parse_args().name)
