import csv

import numpy as np
import pytest
import torch

import e71_direct as direct
import lex_triples


@pytest.fixture
def inputs():
    train = np.zeros((42, 22), dtype=np.uint16)
    train[:, -1] = 40 + np.arange(len(train))
    index = np.zeros(len(train), dtype=[('text', 'i8'), ('tokens', 'i8'), ('shard', 'i8'), ('line', 'i8')])
    for key in ('text', 'tokens', 'line'):
        index[key] = np.arange(len(train))
    groups = np.zeros(100, dtype=np.int64)
    groups[10:18] = 2
    counts = np.ones_like(groups)
    assignment = np.zeros_like(groups)
    assignment[1:5] = np.arange(4)
    splits = {}
    for number, name in enumerate(direct.SIDES):
        lines = 2 + 12 * number + np.arange(12)
        for b in range(4):
            a, repeat, linked = lines[3 * b:3 * b + 3]
            token, target = b + 1, 10 + 4 * number + b
            train[[a, repeat, linked], 0] = token
            train[repeat, 3] = target
            train[linked, 1] = target
            train[[a, repeat, linked], 16] = token
            train[[a, repeat, linked], 17] = target
        splits[name] = lex_triples.split_columns(train, index, groups, counts, lines,
                                                np.full(12, 16), 4, 1, 60)
    train[26:, 16:18] = (1, 2)
    return splits, (train, index, groups, counts), assignment


def build(inputs, fold):
    return direct.build_panels(*inputs, fold, width=60, blocks=4, samples=1, train_stop=2,
                               t3_stop=26, common_ranges=((26, 34), (34, 42)))


def test_folds_common_rows_and_mask(inputs):
    folds = [build(inputs, fold) for fold in (0, 1)]
    train = inputs[1][0]
    all_lines = []
    for fold, panels in enumerate(folds):
        for side_number, side in enumerate(direct.SIDES):
            data = panels[side]
            all_lines.extend(data['line'])
            half = (fold + side_number) % 2
            np.testing.assert_array_equal(data['block'], np.repeat(np.arange(2 * half, 2 * half + 2), 4))
            np.testing.assert_array_equal(data['kind'], np.tile(np.arange(4), 2))
            common = data['kind'] == 3
            start = 26 + 8 * side_number + 4 * fold
            np.testing.assert_array_equal(data['line'][common], [start, start + 1])
            np.testing.assert_array_equal(data['pos'][common], data['pos'][data['kind'] == 0])
            x = direct.masked_inputs(train, data)
            np.testing.assert_array_equal(x[:, :17], train[data['line'], :17])
            assert not x[:, 17:].any() and (train[data['line'], 17] != 0).all()
    assert len(set(all_lines)) == len(all_lines)


def test_rejects_recomputed_but_unmatched_triple(inputs):
    splits, arrays, _ = inputs
    data = splits['source']
    train = arrays[0]
    train[data['line'][0], 17] = 18
    arrays[2][18] = 2
    splits['source'] = lex_triples.split_columns(*arrays, data['line'], data['pos'], 4, 1, 60)
    with pytest.raises(AssertionError, match='target'):
        build(inputs, 0)


def test_rejects_document_identity_leakage(inputs):
    splits, arrays, _ = inputs
    train, index = arrays[:2]
    line = splits['source']['line'][0]
    train[0] = train[line]
    with pytest.raises(AssertionError, match='train_overlap'):
        build(inputs, 0)
    train[0] = 0
    line = splits['target']['line'][6]
    index['tokens'][line] = index['tokens'][splits['source']['line'][0]]
    splits['target']['index'][6] = index[line]
    with pytest.raises(AssertionError, match='excluded'):
        build(inputs, 0)


def test_effect_arrays_and_csv_orientation(tmp_path):
    baseline = torch.tensor([3.0, 4.0])
    gain = torch.tensor([0.5, -0.25])
    switched = torch.tensor([[True, False], [False, False]])
    arm = dict(group='l0.qk', action='adam', source=2, gain=gain, switched=switched,
               baseline_nll=baseline, target_mean_gain=gain, first_order=torch.tensor([0.4, -0.2]),
               grad_dot=torch.tensor([1.0, -1.0]), cosine=torch.tensor([0.5, -0.5]),
               source_grad_norm=torch.tensor(2.0), target_grad_norm=torch.ones(2),
               target_switch_rate=switched.float(), update_norm=torch.tensor(0.03),
               parameter_count=32, zero_gradient=False)
    zero = dict(arm, action='zero', source=None, grad_dot=None, cosine=None,
                source_grad_norm=None, zero_gradient=None)
    assert direct.write_effects(tmp_path, (arm, zero), 2) == 2
    with np.load(tmp_path / 'effects.npz', allow_pickle=False) as effects:
        np.testing.assert_array_equal(effects['source'], [2, -1])
        np.testing.assert_array_equal(effects['gain'], [gain.tolist(), gain.tolist()])
        np.testing.assert_array_equal(effects['baseline_nll'], baseline.numpy())
        assert effects['switched'].shape == (2, 2, 2)
    with (tmp_path / 'metrics.csv').open(newline='') as file:
        rows = list(csv.DictReader(file))
    assert [(row['source'], row['target']) for row in rows] == [('2', '0'), ('2', '1'), ('-1', '0'), ('-1', '1')]
    assert float(rows[0]['gain']) == 0.5 and float(rows[1]['first_order']) < 0
    assert float(rows[0]['route_switch']) == 0.5 and float(rows[0]['route_switch_l0']) == 1.0
    assert rows[2]['grad_dot'] == rows[2]['source_grad_norm'] == ''
    assert float(rows[2]['first_order']) > 0
