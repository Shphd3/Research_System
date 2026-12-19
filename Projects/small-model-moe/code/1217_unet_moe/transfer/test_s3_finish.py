import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from s3_finish import ARMS, TEST_ROWS, completed_run, prior, record_run

LABS = ('ce', 'balance', 'grad_norm', 'total', 'coarse', 'private_norm')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, allow_nan=False))


class FixtureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.private = nn.Parameter(torch.zeros(1))
        self.register_buffer('examples', torch.tensor(512))
        self.register_buffer('context', torch.ones(1, 1) * (1. - .875**4))
        self.register_buffer('evidence', torch.zeros(1, 1))

    def budget(self):
        return {'count': 8}


def fingerprint(model):
    return hashlib.sha256(model.weight.detach().numpy().tobytes()).hexdigest()


@pytest.fixture
def archive(tmp_path):
    def make(*, step=4, width=14):
        dest = tmp_path / 'train' / 'w10_c1n1_cap_cuv_5'
        dest.mkdir(parents=True)
        (dest / 'tensorboard').mkdir()
        (dest / 'tensorboard' / 'event-fixture').write_bytes(b'fixture')
        ss = SimpleNamespace(END=4, BATCH=128, WARM=1, JOINT=3, GRID={4: 'review'}, sha=sha,
                             digest=lambda rows: hashlib.sha256(rows.tobytes()).hexdigest())
        cfg = dict(mode='cap_cuv_5', parent='input', seed=100001, balance=.01,
                   train=dict(lr=.003, warmup=8, conditional_sgd=dict(gain=5., sides=('context',))))
        model = FixtureModel()
        rows = np.tile(np.array([1., 0., 0., 2., 1., 0., *([.125] * 8)], dtype=np.float32), (4, 1))[:, :width]
        rates = np.array([.003 * (k + 1) / 8 for k in range(4)])
        block = dict(from_step=0, to_step=4, elapsed=.5)
        write(dest / 'config.json', cfg)
        write(dest / 'start.json', dict(start='seed', budget=model.budget(), restore=None,
                                        parent=cfg['parent'], seed=cfg['seed'], gpu='fixture'))
        write(dest / 'current.json', dict(step=4, tokens=512, last=block))
        write(dest / 'blocks.json', [block])
        write(dest / 'events.json', {})
        np.savez(dest / 'updates.npz', rows=rows, columns=[*LABS, *(f'load{i}' for i in range(width - len(LABS)))],
                 counts=np.repeat(128, 4), rare=[0, 24, 24, 0], lr=rates, private_step=5 * 128 * rates / .003)
        snapshot = dict(choices=np.zeros((TEST_ROWS, 2), dtype=np.uint8), confidence=np.ones(TEST_ROWS),
                        soft_routes=np.ones((TEST_ROWS, 8)) / 4, direct=np.ones(TEST_ROWS))
        for prefix in ('', 'base_', 'hard_', 'hard_base_', 'coarse_', 'hard_coarse_'):
            snapshot[prefix + 'pred'] = np.zeros(TEST_ROWS, dtype=np.uint8)
            snapshot[prefix + 'nll'] = np.ones(TEST_ROWS, dtype=np.float32)
        state = dict(config=cfg, step=step, data_cursor=step, tokens=512, model=model.state_dict(),
                     start='seed', history=rows, outputs={'review': snapshot},
                     optimizer={'state': {0: {'step': torch.tensor(4.)}}})
        torch.save(state, dest / 'final.pt')
        metrics = dict(start='seed', final=fingerprint(model), budget=model.budget(), step=4, tokens=512,
                       updates=.5, sha=sha(dest / 'final.pt'),
                       eval={'review': dict(old_n=8192, target_seen_n=1536, target_zero_n=512)})
        write(dest / 'metrics.json', metrics)
        return dest, cfg, ss, model, metrics, rows

    return make


def audit(fixture):
    dest, cfg, ss, model, _, _ = fixture
    return completed_run(dest, cfg, ss, LABS, model, fingerprint, 'fixture')


def test_complete_prefix_is_reused_without_changes(archive):
    fixture = archive()
    dest, _, ss, _, metrics, rows = fixture
    before = {path: sha(path) for path in dest.rglob('*') if path.is_file()}
    assert prior.prefix_length(dest.parent, [dest.name, 'next']) == 1
    actual, warm = audit(fixture)
    assert actual == metrics and warm == ss.digest(rows[:ss.WARM])
    assert {path: sha(path) for path in dest.rglob('*') if path.is_file()} == before


def test_uses_original_arm_order_and_rejects_a_later_run(tmp_path):
    item = dict(w=10, family=1, sibling=0)
    cells = ('c0n0', 'c0n1', 'c1n0', 'c1n1')
    rng = lambda world, salt: np.random.default_rng([world, salt])
    ss = SimpleNamespace(CELLS=cells, STANDARD=ARMS, rng=rng)
    runs = prior.ordered_runs({'records': [item]}, ss)
    expected = [(cell, mode) for cell in cells for mode in ARMS]
    rng(10, 506).shuffle(expected)
    assert [(cell, mode) for _, cell, mode, _ in runs] == expected
    names = [run[3] for run in runs]
    train = tmp_path / 'train'
    (train / names[0]).mkdir(parents=True)
    (train / names[2]).mkdir()
    with pytest.raises(AssertionError, match='not a complete prefix'):
        prior.prefix_length(train, names)


def test_rejects_corrupted_checkpoint(archive):
    fixture = archive()
    with (fixture[0] / 'final.pt').open('ab') as handle:
        handle.write(b'changed')
    with pytest.raises(AssertionError, match='checkpoint hash'):
        audit(fixture)


def test_rejects_incomplete_run(archive):
    fixture = archive()
    (fixture[0] / 'metrics.json').unlink()
    with pytest.raises(AssertionError, match='incomplete or unexpected'):
        audit(fixture)


@pytest.mark.parametrize(('overrides', 'message'), [({'step': 3}, 'step'), ({'width': 12}, 'update table shape')])
def test_rejects_wrong_step_or_standard_trainer_columns(archive, overrides, message):
    with pytest.raises(AssertionError, match=message):
        audit(archive(**overrides))


def test_alignment_separates_modes_and_checks_siblings_with_same_old_rule():
    first = dict(w=10, family=1, sibling=0)
    sibling = dict(w=11, family=1, sibling=1)
    reference = {}
    for mode, initial in [('cap_cuv_5', 'cap-init'), ('cap_craw_5', 'raw-init')]:
        metrics = dict(start=initial, sha='sha')
        record_run((first, 'c0n1', mode, 'first'), metrics, 'warm', reference)
        record_run((sibling, 'c1n1', mode, 'matching'), metrics, 'warm', reference)
        record_run((sibling, 'c1n0', mode, 'other-old-rule'), metrics, 'other-warm', reference)
        with pytest.raises(AssertionError, match='trajectory mismatch.*old'):
            record_run((sibling, 'c1n1', mode, 'changed'), metrics, 'bad-warm', reference)
