import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ss3_complete import completed_run, prefix_length, record_run


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, allow_nan=False))


@pytest.fixture
def archived_run(tmp_path):
    dest = tmp_path / 'train' / 'w10_c1n1_flat'
    dest.mkdir(parents=True)
    (dest / 'tensorboard').mkdir()
    (dest / 'tensorboard' / 'event-fixture').write_bytes(b'fixture')
    lab = ('ce', 'balance', 'grad_norm', 'total')
    trainer = SimpleNamespace(LABS=lab, TRAIN={'warmup': 8},
                              ss_group=SimpleNamespace(weight=lambda mode: 0))
    protocol = SimpleNamespace(END=4, BATCH=128, WARM=1, JOINT=3, GRID={1: 'old', 4: 'review'},
                               sha=sha, digest=lambda rows: hashlib.sha256(rows.tobytes()).hexdigest(),
                               st=trainer)
    cfg = dict(mode='flat', train={'lr': .003, 'betas': (.9, .95)}, parent='input', seed=100001)
    rows = np.ones((4, 12), dtype=np.float32)
    write(dest / 'config.json', cfg)
    write(dest / 'start.json', dict(start='initial', budget={'count': 8}, restore=None,
                                    parent=cfg['parent'], seed=cfg['seed']))
    block = dict(from_step=0, to_step=4, elapsed=.5, first_ce=1., last_ce=1.)
    write(dest / 'blocks.json', [block])
    write(dest / 'current.json', dict(step=4, tokens=512, last=block))
    write(dest / 'events.json', {})
    np.savez(dest / 'updates.npz', rows=rows, columns=[*lab, *(f'load{i}' for i in range(8))],
             counts=np.repeat(128, 4), rare=[0, 24, 24, 0],
             lr=[.003 * ((step + 1) / 8) for step in range(4)])
    torch.save(dict(config=cfg, step=4, tokens=512, data_cursor=4, history=rows,
                    start='initial', outputs={'old': {}, 'review': {}}), dest / 'final.pt')
    metrics = dict(start='initial', budget={'count': 8}, step=4, tokens=512, updates=.5,
                   sha=sha(dest / 'final.pt'))
    write(dest / 'metrics.json', metrics)
    return dest, cfg, protocol, metrics


def test_reuses_unchanged_complete_run(archived_run):
    dest, cfg, protocol, metrics = archived_run
    before = {path: sha(path) for path in dest.rglob('*') if path.is_file()}
    names = [dest.name, 'w10_c0n1_flat']
    assert prefix_length(dest.parent, names) == 1
    reused, warm_hash = completed_run(dest, cfg, protocol)
    assert reused == metrics
    reference = {}
    item = dict(w=10, family=1, sibling=0)
    record = record_run((item, 'c1n1', 'flat', dest.name), reused, warm_hash, reference)
    assert record['sha'] == metrics['sha']
    assert reference == {('seed', 1, 'standard'): 'initial', ('old', 1, 'flat', '1'): warm_hash}
    assert {path: sha(path) for path in dest.rglob('*') if path.is_file()} == before


def test_rejects_checkpoint_hash_mismatch(archived_run):
    dest, cfg, protocol, _ = archived_run
    with (dest / 'final.pt').open('ab') as checkpoint:
        checkpoint.write(b'changed')
    with pytest.raises(AssertionError, match='checkpoint hash'):
        completed_run(dest, cfg, protocol)


def test_rejects_partial_and_unknown_paths(archived_run):
    dest, cfg, protocol, _ = archived_run
    pending = dest.parent / 'w10_c0n1_flat'
    pending.mkdir()
    assert prefix_length(dest.parent, [dest.name, pending.name]) == 2
    with pytest.raises(AssertionError, match='incomplete or unexpected'):
        completed_run(pending, cfg, protocol)
    unknown = dest.parent / 'unknown-half-run'
    unknown.mkdir()
    with pytest.raises(AssertionError, match='unexpected training paths'):
        prefix_length(dest.parent, [dest.name, pending.name])
    assert pending.is_dir() and unknown.is_dir()


def test_rejects_gap_before_existing_run(tmp_path):
    train = tmp_path / 'train'
    (train / 'first').mkdir(parents=True)
    (train / 'third').mkdir()
    with pytest.raises(AssertionError, match='not a complete prefix'):
        prefix_length(train, ['first', 'second', 'third'])
