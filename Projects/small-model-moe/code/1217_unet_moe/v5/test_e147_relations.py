from itertools import product

import numpy as np
import pytest

from e147_relations import COLUMNS, build


PROBES = ('donor', 'retell', 'bridge', 'mismatch', 'novel', 'old', 'atomic', 'audit')


def labels(truth, rows):
    return np.array([truth[0, a] ^ truth[1, b] ^ truth[2, c] for a, b, c in rows[:, :3]])


@pytest.mark.parametrize('pairs,support', [(3, 4), (6, 8), (9, 12)])
def test_rotation_keeps_probe_questions_answers_and_order(pairs, support):
    reference = build(147, 0, pairs=pairs, support=support)
    for rotation in (-1, 0, 1, 2, 3):
        data = build(147, rotation, pairs=pairs, support=support)
        np.testing.assert_array_equal(data['truth'], reference['truth'])
        np.testing.assert_array_equal(data['base'], reference['base'])
        for key in PROBES:
            np.testing.assert_array_equal(data[key][:, :7], reference[key][:, :7])
        for key in (*PROBES, 'base', 'singles', 'neutral'):
            rows = data[key]
            unit = rows[:, 5]
            np.testing.assert_array_equal(rows[:, 7], np.where(unit < 0, -1, (unit + rotation) % 3))
        for role in range(3):
            historical = np.concatenate((data['base'], data['singles']))
            baseline = np.concatenate((reference['base'], reference['singles']))
            hist = np.bincount(historical[:, role], minlength=support + 2 * pairs)
            ref_hist = np.bincount(baseline[:, role], minlength=support + 2 * pairs)
            np.testing.assert_array_equal(np.sort(hist), np.sort(ref_hist))


@pytest.mark.parametrize('rotation', range(3))
def test_history_has_no_missing_bit_and_every_hidden_pair_can_flip(rotation):
    pairs, support = 6, 8
    data = build(147, rotation, pairs=pairs, support=support)
    truth = data['truth']
    history = np.concatenate((data['base'], data['singles']))
    audit = data['audit']
    assert (data['base'][:, :3] < support).all()
    assert ((data['singles'][:, :3] >= support).sum(axis=1) == 1).all()
    for unit in range(pairs):
        edge = (unit + rotation) % 3
        start = support + 2 * unit
        assert not np.isin(history[:, edge], (start, start + 1)).any()
        alternative = truth.copy()
        alternative[edge, start:start + 2] ^= 1
        np.testing.assert_array_equal(labels(alternative, history), history[:, 3])
        np.testing.assert_array_equal(alternative.sum(axis=1), truth.sum(axis=1))
        assert (alternative[edge, start:start + 2] == 1 - truth[edge, start:start + 2]).all()
        affected = (audit[:, 5] == unit) & (audit[:, 6] == edge)
        np.testing.assert_array_equal(labels(alternative, audit), audit[:, 3] ^ affected)
    assert (data['neutral'][:, 3] == -1).all()
    assert (data['neutral'][:, 6] == data['neutral'][:, 7]).all()
    assert (data['singles'][:, 6] != data['singles'][:, 7]).all()
    for role in range(3):
        combined = np.concatenate((data['singles'], data['neutral']))
        count = np.bincount(combined[:, role], minlength=support + 2 * pairs)
        np.testing.assert_array_equal(count[support:], np.full(2 * pairs, 2 * support**2))


@pytest.mark.parametrize('pairs,support', [(3, 4), (6, 8), (9, 12)])
def test_denominators_templates_and_xor(pairs, support):
    data = build(8, 2, pairs=pairs, support=support)
    single_role = 4 * pairs * support**2
    sizes = dict(base=2 * support**3, singles=2 * single_role, neutral=single_role,
                 donor=2 * pairs, retell=2 * pairs, bridge=24 * pairs, mismatch=24 * pairs,
                 novel=8 * pairs, old=64, atomic=6 * pairs, audit=3 * single_role)
    assert set(data) == {'truth', *sizes}
    assert COLUMNS == ('a', 'b', 'c', 'y', 'template', 'unit', 'edge', 'missing')
    truth = data['truth']
    assert truth.shape == (3, support + 2 * pairs) and truth.dtype == np.int64
    np.testing.assert_array_equal(truth[:, :4], np.tile([0, 0, 1, 1], (3, 1)))
    np.testing.assert_array_equal(truth[:, :support].sum(axis=1), np.full(3, support // 2))
    np.testing.assert_array_equal(truth[:, support::2] + truth[:, support + 1::2], np.ones((3, pairs)))
    for name, count in sizes.items():
        rows = data[name]
        assert rows.shape == (count, 8) and rows.dtype == np.int64
        if name != 'neutral':
            np.testing.assert_array_equal(rows[:, 3], labels(truth, rows))
        if name in ('base', 'singles', 'neutral', 'audit'):
            np.testing.assert_array_equal(np.bincount(rows[:, 4]), [count // 2, count // 2])
        else:
            assert (rows[:, 4] == int(name not in ('donor', 'atomic'))).all()
    for name, count in (('singles', 2 * single_role // 3), ('neutral', single_role // 3),
                        ('audit', single_role)):
        np.testing.assert_array_equal(np.bincount(data[name][:, 6]), np.full(3, count))
    present = {tuple(row) for row in data['base'][:, :5]} | {tuple(row) for row in data['singles'][:, :5]}
    assert all(tuple(row) in present for row in data['old'][:, :5])
    for row in data['bridge']:
        assert (tuple(row[:5]) in present) == (row[6] != row[7])


def test_probe_geometry_and_mismatch_preserve_original_unit_metadata():
    pairs, support = 6, 8
    data = build(147, 1, pairs=pairs, support=support)
    truth, donor, retell = (data[key] for key in ('truth', 'donor', 'retell'))
    np.testing.assert_array_equal(donor[:, :4], retell[:, :4])
    np.testing.assert_array_equal(donor[:, 5:], retell[:, 5:])
    bridge, mismatch = data['bridge'], data['mismatch']
    np.testing.assert_array_equal(bridge[:, 3:], mismatch[:, 3:])
    expected_bridge = set()
    expected_atomic = set()
    for a, b, c, _, _, unit, _, _ in donor:
        assert a == b == c and (a - support) // 2 == unit
        for edge in range(3):
            for left, right in product((0, 2), repeat=2):
                triple = [left, right]
                triple.insert(edge, a)
                expected_bridge.add((*triple, unit, edge))
            triple = [0, 0, 0]
            triple[edge] = a
            expected_atomic.add((*triple, unit, edge))
    assert len(np.unique(donor[:, :3], axis=0)) == 2 * pairs
    assert {tuple(row[[0, 1, 2, 5, 6]]) for row in bridge} == expected_bridge
    assert {tuple(row[[0, 1, 2, 5, 6]]) for row in data['atomic']} == expected_atomic
    for original, control in zip(bridge, mismatch, strict=True):
        unit, edge = original[5:7]
        np.testing.assert_array_equal(np.flatnonzero(original != control), [edge])
        assert (control[edge] - support) // 2 == (unit + 1) % pairs
        assert truth[edge, control[edge]] == truth[edge, original[edge]]
    for unit in range(pairs):
        abc = data['novel'][data['novel'][:, 5] == unit, :3]
        expected_units = (unit + np.arange(3)) % pairs
        np.testing.assert_array_equal((abc - support) // 2, np.tile(expected_units, (8, 1)))
        assert {tuple(row) for row in (abc - support) % 2} == set(product(range(2), repeat=3))


def test_seed_reproducibility_independent_of_global_rng():
    state = np.random.get_state()
    try:
        np.random.seed(10)
        before = np.random.get_state()
        original = build(-147, 2)
        after = np.random.get_state()
        assert before[0] == after[0] and before[2:] == after[2:]
        np.testing.assert_array_equal(before[1], after[1])
        np.random.seed(2048)
        seen_again = build(-147, 2)
        for key, array in original.items():
            np.testing.assert_array_equal(array, seen_again[key])
        assert not np.array_equal(original['truth'], build(148, 2)['truth'])
    finally:
        np.random.set_state(state)


@pytest.mark.parametrize('kwargs', [dict(pairs=0), dict(pairs=4), dict(support=0), dict(support=6)])
def test_invalid_population_sizes(kwargs):
    with pytest.raises(ValueError):
        build(7, 0, **kwargs)
