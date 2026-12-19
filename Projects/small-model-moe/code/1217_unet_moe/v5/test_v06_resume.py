import csv
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

import v06_resume as resume


FIELDS = ('arm', 'step', 'bucket', 'top1_nll')
BUCKETS = ('all', 'tail')
PREFIX = ('p0', 'p1', 'p2', 'p3')
SUFFIX = ('r0', 'r1')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value) + '\n')


def read(path):
    return json.loads(path.read_text())


def check_files(root, files):
    for name, digest in files.items():
        assert sha(root / name) == digest, name


def seal(root, metadata):
    assert not (root / 'manifest.json').exists()
    save(root / 'manifest.json', dict(metadata, files=digests(root)))


def digests(root):
    return {path.relative_to(root).as_posix(): sha(path) for path in root.rglob('*') if path.is_file()}


def write_csv(path, fields, rows):
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)


def emit(path, events):
    path.write_text(''.join(json.dumps(event) + '\n' for event in events))


def points(label, steps):
    return [(label, step, bucket, '1.25000' if bucket == 'all' else '') for step in steps for bucket in BUCKETS]


def write_arm(root, label, steps):
    folder = root / label
    folder.mkdir()
    checkpoints = {}
    for name in ('mix.pt', 'final.pt'):
        path = folder / name
        path.write_bytes(f'opaque {root.name} {label} {name}'.encode())
        checkpoints[name] = sha(path)
    for name in ('budget.json', 'document_sums.npz'):
        (folder / name).write_bytes(b'fixture')
    (folder / 'tensorboard').mkdir()
    (folder / 'tensorboard/events').write_bytes(b'fixture tensorboard')
    end = steps[-1]
    save(folder / 'finish.json', dict(reload_matches=True, checkpoints=checkpoints,
                                     progress=dict(step=end, answers=end, optimizer_seconds=1., group_steps={'gain': end})))
    write_csv(folder / 'trace.csv', ('step', 'phase', 'answers_total'),
              [(step, 'mix' if step <= 128 else 'review', step) for step in range(1, end + 1)])
    write_csv(folder / 'summary.csv', FIELDS, points(label, steps))
    return [dict(event='initial', arm=label),
            *(dict(event='eval', arm=label, step=step, answers=step) for step in steps),
            dict(event='arm_done', arm=label, step=end, checkpoints=checkpoints)]


@pytest.fixture
def study(tmp_path):
    u = SimpleNamespace(ROOT=tmp_path, sha=sha, read=read, save=save, seal=seal,
                        check_files=check_files, hashlib=hashlib)
    original, suffix, dest = (tmp_path / 'analysis' / name for name in ('old', 'replay', 'new'))
    lock = tmp_path / 'locked.json'
    steps = [0, 128, 192]
    full = dict(lm='fixture', mix=128, review=64, eval_steps=steps, test_rows=3,
                arms=[dict(label=label, view='prefix') for label in (*PREFIX, *SUFFIX)])
    save(lock, full)
    for root, names, cfg in ((original, PREFIX, full), (suffix, SUFFIX, dict(full, arms=full['arms'][4:]))):
        (root / 'src').mkdir(parents=True)
        source = root / 'src/v06_train.py'
        source.write_text('# same training code\n')
        save(root / 'config.json', cfg)
        save(root / 'access.json', dict(receipt=root.name))
        save(root / 'environment.json', dict(command=[root.name], device='fixture'))
        save(root / 'inputs.json', {})
        save(root / 'stream.json', dict(stream='fixture'))
        for name in ('test_masks.npz', 'features.npz'):
            (root / name).write_bytes(name.encode())
        np.savez(root / 'native_document_sums.npz', buckets=BUCKETS, top1=np.array([1.25, 0.]))
        refs = dict(model=dict(label='fixture'), inputs={},
                    **{key: sha(root / name) for name, key in resume.BOUND.items()})
        save(root / 'references.json', refs)
        events = [event for label in names for event in write_arm(root, label, steps)]
        if root == original:
            folder = root / 'r0'
            folder.mkdir()
            (folder / 'budget.json').write_text('{}')
            events.extend([dict(event='initial', arm='r0'), dict(event='eval', arm='r0', step=0, answers=0)])
        emit(root / 'progress.jsonl', events)
        if root == suffix:
            schema = dict(checkpoint='fixture')
            save(root / 'schema.json', schema)
            rows = points('native', [0]) + [row for label in names for row in points(label, steps)]
            write_csv(root / 'summary.csv', FIELDS, rows)
            seal(root, dict(kind=resume.KIND, config=cfg, references=refs, schema=schema,
                            sources={'/training/v06_train.py': sha(source)}))
    return u, original, suffix, dest, lock


def test_recover_preserves_rows_and_checkpoint_bytes(study):
    u, original, suffix, dest, lock = study
    before = digests(original), digests(suffix)
    assert resume.recover(u, 'new', 'old', 'replay', lock) == dest
    assert before == (digests(original), digests(suffix))
    manifest = read(dest / 'manifest.json')
    check_files(dest, manifest['files'])
    assert manifest['config'] == read(lock) and manifest['kind'] == resume.KIND
    assert manifest['references'] == read(suffix / 'references.json')
    fields, rows = resume.read_csv(dest / 'summary.csv')
    expected = points('native', [0]) + [row for label in (*PREFIX, *SUFFIX) for row in points(label, [0, 128, 192])]
    assert fields == list(FIELDS) and [tuple(row.values()) for row in rows] == [tuple(map(str, row)) for row in expected]
    assert (dest / 'recovery/original/access.json').read_bytes() == (original / 'access.json').read_bytes()
    _, _, events = resume.read_events(dest / 'progress.jsonl')
    assert [event['arm'] for event in events if event['event'] == 'arm_done'] == [*PREFIX, *SUFFIX]
    assert len(events) == 5 * (len(PREFIX) + len(SUFFIX))
    recovery = read(dest / 'recovery.json')
    assert recovery['original']['sealed'] is False and recovery['original']['excluded_files'] == ['r0/budget.json']
    assert recovery['suffix']['manifest_sha256'] == sha(suffix / 'manifest.json')
    assert [arm['checkpoint_config_source'] for arm in recovery['arms']] == ['old'] * 4 + ['replay'] * 2
    assert read(dest / 'recovery/suffix/config.json') == read(suffix / 'config.json')
    for name, source in [('p0/final.pt', original), ('r0/mix.pt', suffix)]:
        copy, raw = dest / name, source / name
        assert copy.read_bytes() == raw.read_bytes() and not copy.samefile(raw)


@pytest.mark.parametrize('fault', ['gap', 'duplicate', 'config', 'hash', 'overlap', 'symlink', 'runtime',
                                  'source', 'checkpoint', 'trace', 'views', 'terminal'])
def test_reject_invalid_recovery_before_creating_output(study, fault):
    u, original, suffix, dest, lock = study
    if fault in ('gap', 'duplicate', 'terminal'):
        path = original / 'progress.jsonl'
        _, _, events = resume.read_events(path)
        if fault == 'gap':
            del events[2]
        elif fault == 'duplicate':
            events.insert(2, events[1])
        else:
            events.append(dict(event='arm_done', arm='r0', step=192, checkpoints={}))
        emit(path, events)
    elif fault == 'config':
        save(lock, dict(read(lock), review=65))
    elif fault == 'hash':
        (suffix / 'r0/final.pt').write_bytes(b'changed sealed checkpoint')
    elif fault == 'overlap':
        (original / 'r1').mkdir()
    elif fault == 'symlink':
        path = original / 'r0/budget.json'
        path.unlink()
        path.symlink_to(suffix / 'r0/budget.json')
    elif fault == 'runtime':
        save(original / 'environment.json', dict(command=['old'], device='other'))
    elif fault == 'source':
        (original / 'src/v06_train.py').write_bytes(b'changed source')
    elif fault == 'checkpoint':
        (original / 'p1/mix.pt').write_bytes(b'changed original checkpoint')
    elif fault == 'trace':
        path = original / 'p2/trace.csv'
        lines = path.read_text().splitlines(keepends=True)
        path.write_text(''.join(lines[:2] + lines[3:]))
    elif fault == 'views':
        full = read(lock)
        full['arms'][0]['view'] = 'different'
        save(lock, full)
        save(original / 'config.json', full)
    with pytest.raises(AssertionError):
        resume.recover(u, 'new', 'old', 'replay', lock)
    assert not dest.exists()


def test_partition_accepts_none_view_only_in_prefix(study):
    _, _, suffix, _, lock = study
    full, replay = read(lock), read(suffix / 'config.json')
    full['arms'][0]['view'] = 'none'
    assert resume.partition(full, replay) == (list(PREFIX), list(SUFFIX))


def test_partition_rejects_disordered_or_overlapping_suffix(study):
    _, _, suffix, _, lock = study
    full, replay = read(lock), read(suffix / 'config.json')
    assert resume.partition(full, replay) == (list(PREFIX), list(SUFFIX))
    for arms in (list(reversed(replay['arms'])), [full['arms'][0], replay['arms'][1]], full['arms'], []):
        with pytest.raises(AssertionError):
            resume.partition(full, dict(replay, arms=arms))
