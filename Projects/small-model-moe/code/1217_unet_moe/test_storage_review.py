import csv
import json
import os
import re
import sqlite3

import pytest

import storage_review as review


def write_json(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')
    return path


def record(root_index, path):
    info = path.lstat()
    return (root_index, str(path), info.st_size, info.st_blocks * 512, info.st_dev,
            info.st_ino, info.st_nlink, info.st_mtime_ns)


def snapshot(path, rows):
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE s(r integer,p text,b integer,a integer,d integer,i integer,n integer,t integer)')
        db.executemany('INSERT INTO s VALUES (?,?,?,?,?,?,?,?)', rows)
    return path


def read_csv(path):
    assert path.read_bytes().startswith(b'\xef\xbb\xbf')
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def rule(id, pattern, *, manifest=True, certificate=True):
    return dict(id=id, action='候选迁移', reason='fixture', retain='keep index', rx=pattern,
                manifest=manifest, certificate=certificate, kind='cold')


def test_inventory(tmp_path):
    root = tmp_path / 'disk'
    run = root / '1217_unet_moe' / 'remote' / 'tag'
    results = run / 'results'
    results.mkdir(parents=True)
    (root / 'storage_cleanup_manifests').mkdir()
    (results / 'DONE').touch()
    write_json(run / 'execution_certificate.json', {'job': {'state': 'SUSPENDED'}})
    names = ('closed', 'open', 'probe', 'legacy_probe', 'moved', 'changed', 'hard', 'duplicate',
             'duplicate_path', 'unlisted', 'empty')
    paths = {name: results / (name + '.bin') for name in names}
    for name, path in paths.items():
        path.write_bytes(b'' if name == 'empty' else b'x' * 16384)
    os.link(paths['hard'], results / 'hard_alias.bin')
    declared = write_json(results / 'training.manifest.json', dict(id='asset', files={
        p.name: 'a' * 64 for name, p in paths.items() if name != 'unlisted'}))
    write_json(results / 'manifest.json', dict(id='asset', files={}))
    catalog = write_json(tmp_path / 'catalog.json', {'assets': [
        {'id': 'other', 'locations': [{}]},
        {'id': 'legacy', 'identity': {'manifest': {'bytes': 16384, 'path': str(paths['legacy_probe']), 'sha256': 'b' * 64}}},
        {'id': 'asset', 'payload_status': 'MODEL_STATE_PRESENT',
         'identity': {'manifest': str(declared), 'sha256': review.digest(declared.read_bytes())},
         'locations': [{'path': str(results), 'probes': [{'path': paths['probe'].name}]}]},
    ]})
    linked = results / 'symlink.bin'
    linked.write_bytes(b'file at snapshot')
    rows = [record(0, p) for p in (*paths.values(), linked)]
    rows.append(record(1, paths['duplicate']))
    stale_path = list(record(1, paths['duplicate_path']))
    stale_path[5] += 2**40
    rows.append(stale_path)
    paths['moved'].rename(results / 'gone')
    paths['changed'].write_bytes(b'changed')
    linked.unlink()
    linked.symlink_to(paths['closed'])
    proc = tmp_path / 'proc'
    fd = proc / '123' / 'fd'
    fd.mkdir(parents=True)
    (fd / '0').symlink_to(paths['open'])
    (fd / '1').symlink_to(results / 'vanished')
    db_path = snapshot(tmp_path / 'snapshot.db', rows)
    before_db = db_path.read_bytes()
    pattern = re.escape(str(results)) + r'/[^/]+\.bin'
    plan = write_json(tmp_path / 'plan.json', dict(root=str(root), exclusions=[], rules=[
        rule('M1', pattern), rule('M2', pattern, manifest=False, certificate=False),
    ]))
    out = root / 'storage_cleanup_manifests' / 'review'
    review.run(db_path, catalog, out, plan, argv=['fixture'], proc=proc)
    good, = read_csv(out / 'actionable.csv')
    assert (good['id'], good['group'], good['path']) == ('M1', '1217/remote/tag', str(paths['closed']))
    assert good['manifest_path'] == str(declared) and good['manifest_sha256'] == 'a' * 64
    assert good['hash_status'] == 'manifest_only_unverified'
    assert good['mtime_shanghai'].endswith('+08:00')
    assert int(good['estimated_net']) == max(int(good['allocated']) - 8192, 0)
    rejects = {os.path.basename(row['path']): row['exclusion'] for row in read_csv(out / 'exclusions.csv')}
    assert rejects == {
        'open.bin': 'open_local_descriptor', 'probe.bin': 'registered_probe_or_manifest',
        'legacy_probe.bin': 'registered_probe_or_manifest',
        'moved.bin': 'missing_or_moved', 'changed.bin': 'changed_identity_size_or_mtime',
        'hard.bin': 'snapshot_link_count', 'duplicate.bin': 'duplicate_inode',
        'unlisted.bin': 'not_listed_in_manifest', 'empty.bin': 'zero_size',
        'symlink.bin': 'symlink', 'duplicate_path.bin': 'duplicate_snapshot_path',
    }
    totals = json.loads((out / 'totals.json').read_bytes())
    assert totals['open_check']['races'] == 1 and totals['open_check']['matched_inodes'] == 1
    assert totals['snapshot']['inodes'] == len(rows) - 1
    assert totals['by_root_index']['1']['inodes'] == 2
    assert totals['gross'] == int(good['allocated'])
    assert totals['plan_sha256'] == review.digest(plan.read_bytes())
    assert totals['catalog_sha256'] == review.digest(catalog.read_bytes())
    assert (out / 'plan.json').read_bytes() == plan.read_bytes() and db_path.read_bytes() == before_db
    empty, = [row for row in read_csv(out / 'summary.csv') if row['id'] == 'M2']
    assert (empty['actionable'], empty['excluded'], empty['gross']) == ('0', '0', '0')
    with pytest.raises(FileExistsError):
        review.run(db_path, catalog, out, plan, argv=['fixture'], proc=proc)


def test_protection_manifest_identity_and_output_boundary(tmp_path):
    root = tmp_path / 'disk'
    namespace = root / 'storage_cleanup_manifests'
    namespace.mkdir(parents=True)
    area = root / '1216_causal_experts' / 'remote' / 'r8' / 'results' / 'train'
    area.mkdir(parents=True)
    files = [area / f'{name}.pt' for name in ('protected', 'probe', 'other')]
    for path in files:
        path.write_bytes(b'payload')
    manifest = write_json(area / 'manifest.json', dict(id='asset', files={p.name: 'a' * 64 for p in files}))
    asset = dict(id='asset', payload_status='MODEL_STATE_PRESENT',
                 identity=dict(manifest=str(manifest), sha256='b' * 64),
                 locations=[dict(path=str(area), probes=[dict(expected='file', path=files[1].name)])])
    registry = review.Registry({'assets': [asset]}, root)
    assert registry.lookup(files[2])[1] == 'unverified_manifest'
    assert registry.certificate(files[2])[1] == 'certificate_missing_or_moved'
    remote = area.parent.parent
    (area.parent / 'DONE').touch()
    write_json(remote / 'execution_certificate.json', {'job': {'state': 'RUNNING'}})
    assert review.Registry({'assets': []}, root).certificate(files[2])[1] == 'certificate_job_not_finished'
    proc = tmp_path / 'proc'
    proc.mkdir()
    db_path = snapshot(tmp_path / 'db', [record(0, path) for path in files])
    with sqlite3.connect(db_path) as db:
        rules = [(rule('M', '.*', manifest=False, certificate=False), re.compile('.*'))]
        accepted, excluded, _ = review.candidates(db, rules, registry, [str(files[0])], [], proc)
        assert [row['path'] for row in accepted] == [str(files[2])]
        assert {row['exclusion'] for row in excluded} == {'protected_path', 'registered_probe_or_manifest'}
        accepted, excluded, _ = review.candidates(db, rules, registry, [str(area) + '/'], [], proc)
        assert not accepted and len(excluded) == 3
        with pytest.raises(ValueError):
            review.require_output(db, area / 'new', root, [db_path])
        with pytest.raises(ValueError):
            review.require_output(db, namespace / 'new', root, [namespace / 'new' / 'plan.json'])
    prior = namespace / 'legacy'
    prior.mkdir()
    file = prior / 'report.csv'
    file.write_bytes(b'inventory')
    other = snapshot(tmp_path / 'other.db', [record(0, file)])
    with sqlite3.connect(other) as db:
        with pytest.raises(ValueError):
            review.require_output(db, prior / 'nested', root, [other])
