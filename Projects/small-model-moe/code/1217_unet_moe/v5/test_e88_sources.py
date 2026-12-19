from copy import deepcopy
from itertools import combinations
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch

import e88_sources as sources
from per_layer import PerLayer


def test_subset_pairing_order_and_overlap():
    n = 576
    line = np.arange(n)
    index = np.empty(n, dtype=[('shard', 'i8'), ('line', 'i8'), ('text', 'i8'), ('tokens', 'i8')])
    index['shard'] = line % 2
    for key in ('line', 'text', 'tokens'):
        index[key] = line
    panel = dict(line=line, index=index, block=np.repeat(np.arange(6, 12), 96),
                 kind=np.tile(np.repeat(np.arange(4), 24), 6), pos=np.ones(n, dtype=int),
                 token=np.full(n, 5), target=np.full(n, 6), x=np.tile([2, 5, 0], (n, 1)))
    blocks, masks, complement, rows = sources.subset_plan(panel)
    assert blocks.tolist() == list(range(6, 12)) and masks[0].all() and complement[0] == -1
    assert [tuple(blocks[mask]) for mask in masks[1:]] == list(combinations(blocks, 3))
    np.testing.assert_array_equal(masks[complement[1:]], ~masks[1:])
    np.testing.assert_array_equal(complement[complement[1:]], np.arange(1, 21))
    for subset in range(21):
        for i, kind in enumerate(sources.SOURCES):
            expected = np.flatnonzero(np.isin(panel['block'], blocks[masks[subset]]) & (panel['kind'] == kind))
            np.testing.assert_array_equal(np.flatnonzero(rows[subset, i]), expected)
    overlap = sources.source_overlap(panel, rows, complement)
    assert len(overlap) == 80
    assert overlap[0] == dict(subset=1, complement=20, source=0, complement_source=0,
                              line=0, physical=0, text=0, document_tokens=0, shard=2,
                              token=1, target=1, xy_pair=1, token_or_target=2, visible_token=2)
    with pytest.raises(AssertionError, match='reused document identity'):
        sources.check_documents(dict(source=panel, target=panel))


def test_replay_uses_absolute_threshold_and_reports_failed_rows():
    atol = sources.REPLAY_ATOL
    observed = np.array([[0., atol], [1e5, 1e5 + 2 * atol], [np.nan, 1.]])
    expected = np.array([[0., 0.], [1e5, 1e5], [0., 1.]])
    error, failed, checks = sources.replay_audit(observed, expected, ['baseline', 'adam', 'zero'], [44, 92])
    np.testing.assert_array_equal(failed, [[False, False], [False, True], [True, False]])
    assert checks[1] == dict(arm='adam', max_abs=error[1, 1], worst_row=1, worst_line=92,
                             over_threshold=1, nonfinite=0)
    assert checks[2]['nonfinite'] == 1 and checks[2]['max_abs'] is None


def test_measure_uses_actual_adamw_and_restores_state(monkeypatch):
    monkeypatch.setattr(sources, 'GROUPS', ('l0.q', 'l1.qk'))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(88)
        model = PerLayer(vocab=9, dim=4, heads=1, span=3, experts=3, hidden=4, depth=2,
                         balance='aux', rotary=True).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.1, foreach=False)
    dynamics = sources.dynamics
    panel = dynamics.Panel(torch.tensor([[1, 2, 0], [3, 2, 0], [4, 5, 0], [6, 5, 0]]),
                           torch.ones(4, dtype=torch.long), torch.tensor([3, 1, 7, 8]), torch.tensor([0, 0, 2, 2]))
    target = dynamics.Panel(panel.x, panel.pos, panel.y, torch.arange(4))
    # Establish nonzero AdamW moments before comparing the independent writes.
    for param in model.parameters():
        param.grad = torch.full_like(param, .03)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    state = deepcopy(dict(model=model.state_dict(), optimizer=optimizer.state_dict()))
    rows = np.array([[[1, 1, 0, 0], [0, 0, 1, 1]], [[1, 0, 0, 0], [0, 0, 0, 1]],
                     [[1, 1, 0, 0], [0, 0, 1, 1]]], dtype=bool)
    seen = []
    pending = sources.measure(model, optimizer, panel, target, rows, 2,
                              lambda subset, count: seen.append((subset, count)))
    first = next(pending)
    sources.direct._optimizer_equal(model.state_dict(), state['model'])
    sources.direct._optimizer_equal(optimizer.state_dict(), state['optimizer'])
    assert all(param.grad is None for param in model.parameters())
    all_writes, = pending
    assert seen == [(0, [2, 2]), (1, [1, 1]), (2, [2, 2])]
    np.testing.assert_array_equal(all_writes['gain'][2], first['gain'])
    np.testing.assert_array_equal(all_writes['gain'], first['baseline_nll'] - all_writes['nll'])
    np.testing.assert_array_equal(first['zero_gain'], first['baseline_nll'] - first['zero_nll'])
    assert (first['zero_update_norm'] > 0).all()
    # Compare against the original E71 path with dense source labels.
    dense = dynamics.Panel(panel.x, panel.pos, panel.y, panel.kind // 2)
    expected = {(arm['group'], arm['action'], arm['source']): arm
                for arm in dynamics.sweep(model, optimizer, dense, target, groups=sources.GROUPS,
                                          actions=('adam', 'zero'), batch_size=2)}
    for j, group in enumerate(sources.GROUPS):
        for i in range(2):
            np.testing.assert_array_equal(first['gain'][i, j], expected[group, 'adam', i]['gain'].numpy())
        np.testing.assert_array_equal(first['zero_gain'][j], expected[group, 'zero', None]['gain'].numpy())
    sources.direct._optimizer_equal(model.state_dict(), state['model'])
    sources.direct._optimizer_equal(optimizer.state_dict(), state['optimizer'])
    assert all(param.grad is None for param in model.parameters())


def test_existing_output_is_never_reopened(tmp_path, monkeypatch):
    out = tmp_path / 'analysis' / 'occupied'
    out.mkdir(parents=True)
    marker = out / 'existing.txt'
    marker.write_text('original')
    for name in ('engine', 'per_layer', 'pyramid', 'util', 'universal'):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(ROOT=tmp_path))
    with pytest.raises(FileExistsError):
        sources.run('occupied', 'e71a1024')
    assert marker.read_text() == 'original' and list(out.iterdir()) == [marker]
