"""Inventory a read-only SQLite storage snapshot and report migration candidates."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
from datetime import datetime, timedelta, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import sys


SHANGHAI = timezone(timedelta(hours=8))
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
PRESENT = {'MODEL_STATE_PRESENT', 'PREPARED_DATA_PRESENT'}
FINISHED = {'SUCCEEDED', 'SUSPENDED'}
PROC_RACE = (FileNotFoundError, ProcessLookupError, NotADirectoryError)
FILE_FIELDS = ('id', 'action', 'group', 'path', 'allocated', 'size', 'nlink', 'mtime_shanghai',
               'dev', 'inode', 'asset_id', 'certificate', 'manifest_path', 'manifest_sha256',
               'hash_status', 'reason', 'retain', 'estimated_net')
SUMMARY_FIELDS = ('dimension', 'id', 'group', 'extension', 'actionable', 'excluded', 'gross', 'estimated_net')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def within(path, root):
    return path == root or root in path.parents


def lstat_local(path, root):
    """Inspect local path components without following directory or file links."""
    current = root
    for part in path.relative_to(root).parts:
        current = current / part
        try:
            info = current.lstat()
        except (FileNotFoundError, NotADirectoryError):
            return None, 'missing_or_moved'
        except PermissionError:
            return None, 'local_access_denied'
        if stat.S_ISLNK(info.st_mode):
            return None, 'symlink'
        if current == path:
            return info, None
        if not stat.S_ISDIR(info.st_mode):
            return None, 'missing_or_moved'
    return root.lstat(), None


def metadata_bytes(path, root):
    """Open metadata below root with no symlink traversal, including parent components."""
    parts = path.relative_to(root).parts
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, 'rb') as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise OSError(errno.EINVAL, 'metadata must be a regular file', path)
            return handle.read()
    finally:
        os.close(directory)


def inspect_open(keys, proc=Path('/proc')):
    """Capture the visible local descriptor identities and report coverage."""
    started = datetime.now(timezone.utc)
    opened, counts = set(), Counter()

    for entry in proc.iterdir():
        if not entry.name.isascii() or not entry.name.isdecimal():
            continue
        counts['processes'] += 1
        try:
            descriptors = list((entry / 'fd').iterdir())
        except PROC_RACE:
            counts['races'] += 1
            continue
        except PermissionError:
            counts['access_denied'] += 1
            continue
        for fd in descriptors:
            try:
                info = fd.stat()
            except PROC_RACE:
                counts['races'] += 1
                continue
            except PermissionError:
                counts['access_denied'] += 1
                continue
            counts['descriptors'] += 1
            key = info.st_dev, info.st_ino
            if key in keys:
                opened.add(key)
    return opened, dict(started=started.isoformat(), finished=datetime.now(timezone.utc).isoformat(),
                        processes=counts['processes'], descriptors=counts['descriptors'],
                        races=counts['races'], access_denied=counts['access_denied'], matched_inodes=len(opened))


class Registry:
    def __init__(self, catalog, root):
        self.root = root
        self.probes = set()
        self.declared = defaultdict(list)
        self.manifests = {}
        self.certificates = {}
        for asset in catalog['assets']:
            for location in asset.get('locations', ()):
                if 'path' in location:
                    for probe in location.get('probes', ()):
                        if probe.get('expected', 'file') == 'file':
                            self.probes.add(Path(os.path.normpath(Path(location['path']) / probe['path'])))
            identity = asset.get('identity')
            if identity is not None and 'manifest' in identity:
                declaration = identity['manifest']
                if isinstance(declaration, dict):
                    self.probes.add(Path(os.path.normpath(declaration['path'])))
                else:
                    manifest = Path(declaration)
                    if within(manifest, root):
                        self.declared[manifest.parent].append((manifest, asset))
                        self.probes.add(manifest)

    def lookup(self, path):
        for parent in path.parents:
            if parent not in self.manifests:
                declared = self.declared[parent]
                canonical = parent / 'manifest.json'
                info, error = lstat_local(canonical, self.root)
                if declared:
                    checked = []
                    for manifest, asset in declared:
                        current, failure = lstat_local(manifest, self.root)
                        if failure or not stat.S_ISREG(current.st_mode):
                            checked.append((manifest, asset, None))
                            continue
                        raw = metadata_bytes(manifest, self.root)
                        body = json.loads(raw)
                        valid = (digest(raw) == asset['identity']['sha256'] and body['id'] == asset['id']
                                 and asset['payload_status'] in PRESENT)
                        checked.append((manifest, asset, body['files'] if valid else None))
                    self.manifests[parent] = checked
                elif info is not None or error in ('symlink', 'local_access_denied'):
                    self.manifests[parent] = [(canonical, None, None)]
                else:
                    self.manifests[parent] = []
            nearest = self.manifests[parent]
            if nearest:
                member = path.relative_to(parent).as_posix()
                matches = [(manifest, asset, files[member]) for manifest, asset, files in nearest
                           if files is not None and member in files]
                if len(matches) == 1:
                    manifest, asset, sha = matches[0]
                    return dict(asset_id=asset['id'], manifest_path=str(manifest), manifest_sha256=sha,
                                hash_status='manifest_only_unverified'), None
                reason = ('ambiguous_manifest' if matches else 'not_listed_in_manifest'
                          if any(files is not None for _, _, files in nearest) else 'unverified_manifest')
                return dict(manifest_path=str(nearest[0][0])), reason
            if parent == self.root:
                break
        return {}, 'missing_manifest'

    def certificate(self, path):
        parts = path.relative_to(self.root).parts
        if 'remote' not in parts[:-2]:
            return {}, 'missing_remote_certificate'
        remote = parts.index('remote')
        run = self.root.joinpath(*parts[:remote + 2])
        if run not in self.certificates:
            certificate = run / 'execution_certificate.json'
            done = run / 'results' / 'DONE'
            info, error = lstat_local(certificate, self.root)
            complete, done_error = lstat_local(done, self.root)
            details = dict(certificate=str(certificate))
            if error or not stat.S_ISREG(info.st_mode):
                result = details, 'certificate_' + (error or 'non_regular')
            elif done_error or not stat.S_ISREG(complete.st_mode):
                result = details, 'done_' + (done_error or 'non_regular')
            else:
                state = json.loads(metadata_bytes(certificate, self.root))['job']['state']
                result = details, None if state in FINISHED else 'certificate_job_not_finished'
            self.certificates[run] = result
        return self.certificates[run]


def snapshot_totals(db):
    """Count allocated and logical bytes once per inode globally and per root index."""
    overall = db.execute('SELECT count(*), sum(a), sum(b) FROM '
                         '(SELECT max(a) a, max(b) b FROM s GROUP BY d,i)').fetchone()
    roots = db.execute('SELECT r,count(*),sum(a),sum(b) FROM '
                       '(SELECT r,max(a) a,max(b) b FROM s GROUP BY r,d,i) GROUP BY r ORDER BY r')
    def totals(values):
        count, allocated, size = values
        return dict(inodes=count, allocated=allocated if count else 0, size=size if count else 0)
    return totals(overall), {str(r): totals(values) for r, *values in roots}


def require_output(db, out, root, inputs):
    namespace = root / 'storage_cleanup_manifests'
    if out == namespace or not within(out, namespace) or out.resolve() != out:
        raise ValueError('OUT must be a new directory below the local storage_cleanup_manifests directory')
    for path in inputs:
        if within(out, path) or within(path, out):
            raise ValueError(f'OUT overlaps input {path}')
    for low, high in db.execute('SELECT min(p),max(p) FROM s GROUP BY r'):
        scanned = Path(os.path.commonpath((Path(low).parent, Path(high).parent)))
        if within(out, scanned):
            raise ValueError(f'OUT is under an observed scan subtree: {scanned}')


def group_name(path, root):
    parts = path.relative_to(root).parts[:-1]
    for i, part in enumerate(parts):
        project = part.split('_', 1)[0]
        if project in ('1216', '1217'):
            return '/'.join((project, *parts[i + 1:i + 3]))
    return '/'.join(parts[:3]) or '.'


def file_row(rule, path, root, size, allocated, dev, inode, nlink, stamp):
    seconds, nanos = divmod(stamp, 1_000_000_000)
    when = (EPOCH + timedelta(seconds=seconds, microseconds=nanos // 1000)).astimezone(SHANGHAI)
    return dict(id=rule['id'], action=rule['action'], group=group_name(path, root), path=str(path),
                allocated=allocated, size=size, nlink=nlink, mtime_shanghai=when.isoformat(),
                dev=dev, inode=inode, asset_id='', certificate='', manifest_path='', manifest_sha256='',
                hash_status='', reason=rule['reason'], retain=rule['retain'], estimated_net=0)


def candidates(db, rules, registry, protected, input_paths, proc):
    exact = {Path(p) for p in protected if not p.endswith('/')}
    prefixes = [Path(p) for p in protected if p.endswith('/')]
    exact.update(input_paths)
    duplicates = set(db.execute('SELECT d,i FROM s GROUP BY d,i HAVING count(*) > 1'))
    duplicate_paths = {p for p, in db.execute('SELECT p FROM s GROUP BY p HAVING count(*) > 1')}
    pending, rejected = [], []
    root = registry.root
    for text, size, allocated, dev, inode, nlink, stamp in db.execute('SELECT p,b,a,d,i,n,t FROM s ORDER BY p,r'):
        rule = next((rule for rule, pattern in rules if pattern.fullmatch(text)), None)
        if rule is None:
            continue
        path = Path(text)
        if not within(path, root) or '..' in path.parts:
            raise ValueError(f'matched snapshot path outside root: {path}')
        row = file_row(rule, path, root, size, allocated, dev, inode, nlink, stamp)
        reason = None
        if path in registry.probes:
            reason = 'registered_probe_or_manifest'
        elif path in exact or any(within(path, base) for base in prefixes):
            reason = 'protected_path'
        elif path.name in ('manifest.json', 'training.manifest.json', 'execution_certificate.json', 'DONE'):
            reason = 'provenance_metadata'
        elif nlink != 1:
            reason = 'snapshot_link_count'
        elif (dev, inode) in duplicates:
            reason = 'duplicate_inode'
        elif text in duplicate_paths:
            reason = 'duplicate_snapshot_path'
        elif size == 0:
            reason = 'zero_size'
        else:
            info, reason = lstat_local(path, root)
            if reason is None:
                if not stat.S_ISREG(info.st_mode):
                    reason = 'non_regular'
                elif info.st_nlink != 1:
                    reason = 'current_link_count'
                elif (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) != (dev, inode, size, stamp):
                    reason = 'changed_identity_size_or_mtime'
        if reason is None and rule['manifest']:
            details, reason = registry.lookup(path)
            row.update(details)
        if reason is None and rule['certificate']:
            details, reason = registry.certificate(path)
            row.update(details)
        if reason is None:
            pending.append((rule, row))
        else:
            rejected.append(dict(row, exclusion=reason))
    opened, coverage = inspect_open({(row['dev'], row['inode']) for _, row in pending}, proc)
    actionable = []
    for rule, row in pending:
        if (row['dev'], row['inode']) in opened:
            rejected.append(dict(row, exclusion='open_local_descriptor'))
        else:
            row['estimated_net'] = max(row['allocated'] - 8192, 0) if rule['kind'] == 'cold' else 0
            actionable.append(row)
    return actionable, sorted(rejected, key=lambda row: row['path']), coverage


def summarize(rules, actionable, excluded):
    totals = defaultdict(lambda: dict(actionable=0, excluded=0, gross=0, estimated_net=0))
    for rule, _ in rules:
        totals['rule', rule['id'], '', '']
    for field, rows in (('actionable', actionable), ('excluded', excluded)):
        for row in rows:
            extension = Path(row['path']).suffix.lower()
            for key in (('rule', row['id'], '', ''), ('group', '', row['group'], ''),
                        ('extension', '', '', extension), ('group_extension', '', row['group'], extension)):
                count = totals[key]
                count[field] += 1
                if field == 'actionable':
                    count['gross'] += row['allocated']
                    count['estimated_net'] += row['estimated_net']
    return [dict(zip(SUMMARY_FIELDS[:4], key, strict=True), **counts) for key, counts in totals.items()]


def write_csv(path, fields, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(db_path, catalog_path, out, plan_path, *, argv, proc=Path('/proc')):
    plan_bytes, catalog_bytes = plan_path.read_bytes(), catalog_path.read_bytes()
    plan, catalog = json.loads(plan_bytes), json.loads(catalog_bytes)
    root = Path(plan['root'])
    if not root.is_absolute() or root.resolve(strict=True) != root:
        raise ValueError('plan root must be an absolute local directory without symlinks')
    out = out.absolute()
    inputs = [path.resolve(strict=True) for path in (db_path, catalog_path, plan_path)]
    rules = [(rule, re.compile(rule['rx'])) for rule in plan['rules']]
    if len({rule['id'] for rule, _ in rules}) != len(rules):
        raise ValueError('duplicate rule IDs')
    registry = Registry(catalog, root)
    with closing(sqlite3.connect(inputs[0].as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('PRAGMA temp_store = MEMORY')
        db.execute('BEGIN')
        require_output(db, out, root, inputs)
        out.mkdir(exist_ok=False)
        overall, by_root = snapshot_totals(db)
        actionable, rejected, coverage = candidates(db, rules, registry, plan['exclusions'], inputs, proc)
    (out / 'plan.json').write_bytes(plan_bytes)
    write_csv(out / 'actionable.csv', FILE_FIELDS, actionable)
    write_csv(out / 'exclusions.csv', (*FILE_FIELDS, 'exclusion'), rejected)
    write_csv(out / 'summary.csv', SUMMARY_FIELDS, summarize(rules, actionable, rejected))
    totals = dict(command=argv, plan_sha256=digest(plan_bytes), catalog_sha256=digest(catalog_bytes),
                  root=str(root), snapshot=overall, by_root_index=by_root, actionable=len(actionable),
                  excluded=len(rejected), exclusions_by_reason=dict(Counter(row['exclusion'] for row in rejected)),
                  gross=sum(row['allocated'] for row in actionable), estimated_net=sum(row['estimated_net'] for row in actionable),
                  open_check=coverage, scan_symlinks_excluded=None,
                  symlinks='The snapshot producer omits symlinks and supplies no count. Current matched symlinks appear in exclusions.csv.',
                  accounting='Each snapshot inode contributes once globally and once per root index where observed. An inode shared across root indices can appear in multiple root totals. Maximum recorded sizes are used for repeated identities. Rule totals assign each candidate to its first match. Directory prefixes cover descendants. Duplicate paths, duplicate inodes and multiple links are excluded from actionable totals.',
                  scope='Descriptor check covers visible local processes at the recorded time. Permission denials and races are counted. This inventory is advisory and does not authorize operations.')
    (out / 'totals.json').write_text(json.dumps(totals, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('db', 'catalog', 'out', 'plan'):
        parser.add_argument('--' + flag, required=True, type=Path)
    args = parser.parse_args()
    run(args.db, args.catalog, args.out, args.plan, argv=[sys.executable, *sys.argv])


if __name__ == '__main__':
    main()
