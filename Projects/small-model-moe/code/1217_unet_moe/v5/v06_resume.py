"""Recover completed v06 arms into a new sealed analysis folder."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np


KIND = 'v5_v06_natural_continuation'
COMMON = ('access.json', 'environment.json', 'features.npz', 'inputs.json',
          'native_document_sums.npz', 'references.json', 'stream.json', 'test_masks.npz')
BOUND = {'features.npz': 'features_sha256', 'stream.json': 'stream_sha256',
         'test_masks.npz': 'test_masks_sha256'}
CHECKPOINTS = {'mix.pt', 'final.pt'}


def no_symlinks(path):
    assert all(not member.is_symlink() for member in (path, *path.absolute().parents)), path


def inventory(root):
    no_symlinks(root)
    assert root.is_dir(), root
    files = {}
    for path in root.rglob('*'):
        assert not path.is_symlink(), path
        if path.is_file():
            files[path.relative_to(root).as_posix()] = path
        else:
            assert path.is_dir(), path
    return files


def labels(cfg):
    names = [arm['label'] for arm in cfg['arms']]
    assert len(names) == len(set(names)) and all(name.isidentifier() and name not in ('native', 'src', 'recovery')
                                                for name in names)
    return names


def partition(full, replay):
    full_names, replay_names = labels(full), labels(replay)
    assert 0 < len(replay_names) < len(full_names), 'expected a positive prefix and suffix'
    split = len(full_names) - len(replay_names)
    assert replay == dict(full, arms=full['arms'][split:]), 'suffix is not the locked ordered suffix'
    full_views = {arm['view'] for arm in full['arms']} - {'none'}
    replay_views = {arm['view'] for arm in replay['arms']} - {'none'}
    assert full_views == replay_views, 'different feature views'
    return full_names[:split], replay_names


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)
    assert fields and len(fields) == len(set(fields)), path
    assert all(row.keys() == set(fields) and None not in row.values() for row in rows), path
    return fields, rows


def read_events(path):
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    assert all(line.endswith(b'\n') for line in lines), path
    return raw, lines, [json.loads(line) for line in lines]


def arm_events(events, label, steps, *, complete):
    expected = [('initial', None), *(('eval', step) for step in steps)]
    if complete:
        expected.append(('arm_done', steps[-1]))
        assert len(events) == len(expected), label
    else:
        assert len(events) <= len(expected), label
    for event, (kind, step) in zip(events, expected):
        assert (event['arm'], event['event']) == (label, kind), (label, event)
        if step is not None:
            assert event['step'] == step, (label, event)


def check_summary(rows, label, steps, buckets):
    assert [(row['arm'], int(row['step']), row['bucket']) for row in rows] == [
        (label, step, bucket) for step in steps for bucket in buckets], label


def check_arm(u, root, hashes, cfg, label, events, fields, buckets):
    steps = cfg['eval_steps']
    arm_events(events, label, steps, complete=True)
    folder = root / label
    required = {'budget.json', 'document_sums.npz', 'finish.json', 'summary.csv', 'trace.csv', *CHECKPOINTS}
    members = {name.removeprefix(label + '/') for name in hashes if name.startswith(label + '/')}
    assert required <= members, (label, required - members)
    assert ('top1_positions.npz' in members) == (cfg['test_rows'] >= 1024), label
    finish = u.read(folder / 'finish.json')
    progress = finish['progress']
    assert finish['reload_matches'] is True and progress['step'] == steps[-1], label
    checkpoints = finish['checkpoints']
    assert checkpoints.keys() == CHECKPOINTS and events[-1]['checkpoints'] == checkpoints, label
    for name, digest in checkpoints.items():
        assert hashes[f'{label}/{name}'] == digest, (label, name)
    _, trace = read_csv(folder / 'trace.csv')
    assert [int(row['step']) for row in trace] == list(range(1, steps[-1] + 1)), (label, 'trace steps')
    assert [row['phase'] for row in trace] == ['mix'] * cfg['mix'] + ['review'] * cfg['review'], label
    exposures = {key for key in progress if key not in ('step', 'optimizer_seconds', 'group_steps')}
    for event in events[1:-1]:
        step = event['step']
        for key in exposures:
            assert event[key] == (int(trace[step - 1][key + '_total']) if step else 0), (label, step, key)
    assert all(progress[key] == events[-2][key] for key in exposures), label
    arm_fields, rows = read_csv(folder / 'summary.csv')
    assert arm_fields == fields, label
    check_summary(rows, label, steps, buckets)
    return rows


def compare_native(original, suffix):
    with np.load(original, allow_pickle=False) as left, np.load(suffix, allow_pickle=False) as right:
        assert set(left.files) == set(right.files)
        for key in right.files:
            first, second = left[key], right[key]
            assert first.dtype == second.dtype and first.shape == second.shape, key
            np.testing.assert_array_equal(first, second, err_msg=key)
        return right['buckets'].tolist()


def recover(u, dest_tag, original_tag, suffix_tag, lock):
    tags = (dest_tag, original_tag, suffix_tag)
    assert len(set(tags)) == 3 and all(tag.isidentifier() and tag != 'native' for tag in tags)
    out, original, suffix = (u.ROOT / 'analysis' / tag for tag in tags)
    no_symlinks(out)
    assert not out.exists(), out
    no_symlinks(lock)
    lock_sha = u.sha(lock)
    original_files, suffix_files = inventory(original), inventory(suffix)
    assert 'manifest.json' not in original_files, original
    manifest_path = suffix_files['manifest.json']
    manifest_sha = u.sha(manifest_path)
    sealed = u.read(manifest_path)
    assert sealed['kind'] == KIND
    suffix_hashes = sealed['files']
    assert suffix_hashes.keys() == suffix_files.keys() - {'manifest.json'}, 'suffix manifest inventory'
    u.check_files(suffix, suffix_hashes)

    full, replay = u.read(lock), u.read(suffix_files['config.json'])
    assert u.read(original_files['config.json']) == full and replay == sealed['config'], 'config binding'
    prefix, remaining = partition(full, replay)
    incomplete = remaining[0]
    assert [label for label in prefix + remaining if (original / label).is_dir()] == [*prefix, incomplete]
    assert [label for label in prefix + remaining if (suffix / label).is_dir()] == remaining
    assert not any(f'{incomplete}/{name}' in original_files for name in (*CHECKPOINTS, 'finish.json')), incomplete
    steps = full['eval_steps']
    assert steps == sorted(set(steps)) and steps[0] == 0 and steps[-1] == full['mix'] + full['review']
    assert full['mix'] in steps

    source_hashes = {'src/' + Path(path).name: digest for path, digest in sealed['sources'].items()}
    assert len(source_hashes) == len(sealed['sources']) and 'src/v06_train.py' in source_hashes
    for files in (original_files, suffix_files):
        assert {name for name in files if name.startswith('src/')} == source_hashes.keys(), 'training sources'
    assert all(suffix_hashes[name] == digest for name, digest in source_hashes.items())
    original_hashes = {name: u.sha(path) for name, path in original_files.items()
                       if name in (*COMMON, 'config.json', 'progress.jsonl')
                       or name in source_hashes or name.split('/', 1)[0] in prefix}
    assert all(original_hashes[name] == digest for name, digest in source_hashes.items()), 'original training sources'
    refs = sealed['references']
    schema = sealed['schema']
    assert u.read(suffix_files['schema.json']) == schema
    assert refs['model']['label'] == full['lm'], 'model label'
    for files, hashes in ((original_files, original_hashes), (suffix_files, suffix_hashes)):
        assert u.read(files['references.json']) == refs and u.read(files['inputs.json']) == refs['inputs']
        assert all(hashes[name] == refs[key] for name, key in BOUND.items()), 'reference hashes'
        u.read(files['access.json'])
    assert u.read(original_files['stream.json']) == u.read(suffix_files['stream.json'])
    environments = [u.read(files['environment.json']) for files in (original_files, suffix_files)]
    for env in environments:
        assert env['command']
    assert {k: v for k, v in environments[0].items() if k != 'command'} == {
        k: v for k, v in environments[1].items() if k != 'command'}, 'runtime mismatch'
    buckets = compare_native(original_files['native_document_sums.npz'], suffix_files['native_document_sums.npz'])

    fields, sealed_rows = read_csv(suffix_files['summary.csv'])
    native_rows = [row for row in sealed_rows if row['arm'] == 'native']
    check_summary(native_rows, 'native', [0], buckets)
    original_raw, original_lines, original_events = read_events(original_files['progress.jsonl'])
    suffix_raw, _, suffix_events = read_events(suffix_files['progress.jsonl'])
    block = len(steps) + 2
    cut = block * len(prefix)
    assert len(original_events) >= cut and len(suffix_events) == block * len(remaining), 'progress length'
    arm_events(original_events[cut:], incomplete, steps, complete=False)
    combined_rows = list(native_rows)
    replay_rows = list(native_rows)
    arm_records = []
    for root, names, hashes, events in ((original, prefix, original_hashes, original_events[:cut]),
                                       (suffix, remaining, suffix_hashes, suffix_events)):
        for i, label in enumerate(names):
            rows = check_arm(u, root, hashes, full, label, events[i * block:(i + 1) * block], fields, buckets)
            combined_rows.extend(rows)
            if root == suffix:
                replay_rows.extend(rows)
            arm_records.append(dict(label=label, source=root.name, checkpoint_config_source=root.name,
                                    config_sha256=hashes['config.json'],
                                    files={name: digest for name, digest in hashes.items()
                                           if name.startswith(label + '/')}))
    assert replay_rows == sealed_rows, 'sealed root summary does not match its arms'
    script = Path(__file__).resolve()
    script_sha = u.sha(script)
    provenance = dict(original=dict(path=str(original), sealed=False, accepted_files=original_hashes,
                                    excluded_files=sorted(original_files.keys() - original_hashes.keys()),
                                    excluded_arm=incomplete, excluded_events=original_events[cut:]),
                      suffix=dict(path=str(suffix), manifest_sha256=manifest_sha),
                      lock=dict(path=str(lock), sha256=lock_sha), arms=arm_records,
                      script=dict(file='recovery/v06_resume.py', sha256=script_sha),
                      checkpoint_scope='Checkpoints are copied verbatim. Original prefix checkpoints embed the full recipe. Sealed suffix checkpoints embed the suffix recipe. The merged root config is the full locked recipe.')

    # Bind the bytes being copied to the records that were verified above.
    assert u.sha(lock) == lock_sha and u.sha(manifest_path) == manifest_sha
    assert u.hashlib.sha256(original_raw).hexdigest() == original_hashes['progress.jsonl']
    assert u.hashlib.sha256(suffix_raw).hexdigest() == suffix_hashes['progress.jsonl']
    copies = {name: (suffix_files[name], suffix_hashes[name]) for name in (*COMMON, 'schema.json', *source_hashes)}
    copies['config.json'] = original_files['config.json'], original_hashes['config.json']
    for arm in arm_records:
        files = original_files if arm['source'] == original_tag else suffix_files
        copies.update({name: (files[name], digest) for name, digest in arm['files'].items()})
    for name in ('access.json', 'environment.json', 'progress.jsonl'):
        copies['recovery/original/' + name] = original_files[name], original_hashes[name]
    for name in ('access.json', 'environment.json', 'config.json'):
        copies['recovery/suffix/' + name] = suffix_files[name], suffix_hashes[name]
    copies.update({'recovery/suffix/manifest.json': (manifest_path, manifest_sha),
                   'recovery/locked_config.json': (lock, lock_sha),
                   'recovery/v06_resume.py': (script, script_sha)})
    out.mkdir(exist_ok=False)
    for name, (source, _) in copies.items():
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, path)
    (out / 'progress.jsonl').write_bytes(b''.join(original_lines[:cut]) + suffix_raw)
    with (out / 'summary.csv').open('x', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(combined_rows)
    u.save(out / 'recovery.json', provenance)
    u.check_files(out, {name: digest for name, (_, digest) in copies.items()})
    u.seal(out, dict(kind=KIND, config=full, references=refs, sources=sealed['sources'], schema=schema,
                     recovery=dict(file='recovery.json', sha256=u.sha(out / 'recovery.json'),
                                   suffix_manifest_sha256=manifest_sha)))
    u.check_files(out, u.read(out / 'manifest.json')['files'])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest')
    parser.add_argument('original')
    parser.add_argument('suffix')
    parser.add_argument('lock', type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import universal as u

    recover(u, args.dest, args.original, args.suffix, args.lock)


if __name__ == '__main__':
    main()
