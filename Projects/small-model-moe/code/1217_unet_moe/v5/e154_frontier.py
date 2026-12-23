"""Densely evaluate native continuation runs on a certified DEV panel."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np

import e149_read as read
import e153_role as role


base, e99, u = read.base, read.e99, read.u
KINDS = ('native', 'output')
MODES = (*KINDS, *role.MODES)
STREAMS = (303970, 430000, 495536)
PANELS = {'early': (0, 512), 'late': (3072, 3584)}
KIND = 'v5_e154_frontier'
VERSION = 1


def _runner(mode):
    if mode in KINDS:
        return read
    if mode in role.MODES:
        return role
    raise ValueError(f'Unknown E154 mode: {mode!r}')


def load_checkpoint(path, *, sha256, mode):
    """Use the selected upstream loader and verify the recorded mode."""
    model, opt, saved = _runner(mode).load_checkpoint(path, sha256=sha256)
    assert saved['fork_config']['e145']['gate']['mode'] == mode
    return model, opt, saved


@contextmanager
def frontier_scope(panel, pilot):
    """Wrap one E129-based run while preserving the upstream source bindings."""
    lo, hi = PANELS[panel]
    native_schedule, native_open = base.schedule, base.open_inputs
    native_snapshot, native_seal = base.snapshot_code, u.seal
    certificate_path = u.ROOT / 'checks' / 'e154_panels.json'
    suffix = '_pilot' if pilot else ''
    receipt = None

    def schedule(start, pilot):
        stop, evaluations, checkpoints = native_schedule(start, pilot)
        if pilot:
            return stop, evaluations, checkpoints
        dense = {start + offset for offset in range(896, 2049, 64)}
        return stop, tuple(sorted(dense.union(evaluations))), checkpoints

    def open_inputs(parent, start):
        nonlocal receipt
        if start not in STREAMS:
            raise ValueError(f'Unknown E154 stream start: {start}')
        cfg, checkpoint, fingerprint, words, early, groups, stream, sources = native_open(parent, start)
        certificate_sha = u.sha(certificate_path)
        certificate = u.read(certificate_path)
        assert u.sha(certificate_path) == certificate_sha
        assert certificate['version'] == VERSION and certificate['disjoint'] is True
        assert certificate['streams'][str(start)] == stream['continuation_sha256']

        early_hash = u.digest(early)
        assert early_hash == stream['dev_sha256']
        dev, dev_binding = early, sources['corpus']
        if panel == 'late':
            corpus_root = u.ROOT / 'inputs' / 'dclm'
            assert Path(dev_binding['path']) == corpus_root
            _, dev_binding = e99.open_seal(corpus_root, ('dev.npy', 'dev_index.npy'),
                                            expected=dev_binding['manifest_sha256'])
            dev = np.load(corpus_root / 'dev.npy', mmap_mode='r', allow_pickle=False)[lo:hi]
        assert dev.shape == early.shape == (hi - lo, cfg['arch']['span'] + 1)
        assert dev.dtype == early.dtype == np.uint16
        dev_hash = u.digest(dev)
        assert certificate['panels'][panel] == dev_hash
        _, evaluations, _ = schedule(base.START, pilot)
        receipt = dict(version=VERSION, panel=panel, dev_span=[lo, hi], rows=len(dev), early_hash=early_hash,
                       dev_hash=dev_hash, dev_source=dev_binding,
                       parent=dict(tag=parent, checkpoint=str(checkpoint), fingerprint=fingerprint,
                                   sha256=sources['parent']['files']['train/final.pt'],
                                   manifest_sha256=sources['parent']['manifest_sha256']),
                       train_spans=dict(parent=[0, stream['parent_rows']], continuation=[start, stream['stop']]),
                       continuation_sha256=stream['continuation_sha256'], evaluation_coordinates=list(evaluations),
                       certificate=dict(path=str(certificate_path), sha256=certificate_sha))
        return cfg, checkpoint, fingerprint, words, dev, groups, stream, sources

    def snapshot(out):
        code = native_snapshot(out)
        script = Path(__file__).resolve()
        for path in (script, script.with_name('test_e154_frontier.py')):
            code[str(path)] = u.sha(path)
            shutil.copyfile(path, out / 'src' / path.name)
        return code

    def seal(out, metadata):
        settings = metadata['settings']
        assert settings['fork']['pilot'] == pilot
        assert list(settings['evaluation_coordinates']) == receipt['evaluation_coordinates']
        assert settings['origin_fingerprint'] == receipt['parent']['fingerprint']
        assert u.sha(certificate_path) == receipt['certificate']['sha256']
        u.save(out / 'panel.json', receipt)
        return native_seal(out, dict(metadata, kind=KIND + suffix, upstream_kind=metadata['kind']))

    with patch.object(base, 'schedule', schedule), patch.object(base, 'open_inputs', open_inputs), \
            patch.object(base, 'snapshot_code', snapshot), patch.object(u, 'seal', seal):
        yield


def run(tag, *, mode, parent='e70a2', stream_start=303970, lr=.0004, panel='late', pilot=False):
    runner = _runner(mode)
    with frontier_scope(panel, pilot):
        return runner.run(tag, parent=parent, stream_start=stream_start, lr=lr, head='beta',
                          mode=mode, balance='aux', lb=.01, layers='all', pilot=pilot)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--mode', required=True, choices=MODES)
    parser.add_argument('--parent', choices=e99.PARENTS, default='e70a2')
    parser.add_argument('--stream-start', type=int, choices=STREAMS, default=303970)
    parser.add_argument('--lr', type=float, default=.0004)
    parser.add_argument('--panel', choices=PANELS, default='late')
    parser.add_argument('--pilot', action='store_true')
    return parser.parse_args(argv)


def main(argv=None):
    args = vars(parse_args(argv))
    return run(args.pop('tag'), **args)


if __name__ == '__main__':
    main()
