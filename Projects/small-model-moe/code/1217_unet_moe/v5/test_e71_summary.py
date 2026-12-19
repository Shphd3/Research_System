import numpy as np
import pytest

import e71_summary as summary


SHAPE = (6, 4, 2)


def fixture_effects():
    keys = sorted(summary._keys(('all',), summary.WRITES))
    base = np.full(np.prod(SHAPE), 10.0)
    gain = np.zeros((len(keys), *SHAPE))
    switched = np.zeros((*gain.shape, summary.LAYERS), dtype=bool)
    rows = []
    for index, (group, action, source) in enumerate(keys):
        gain[index] = 0.25 if action == 'zero' else 0.5
        switched[index, :3, 0, :, 2] = True
        if (action, source) == ('adam', 0):
            gain[index, :, 2] = -0.75
        route = switched[index].mean(axis=(0, 2))
        for j in summary.KINDS:
            row = dict(group=group, action=action, source=str(source), target=str(j),
                       gain=str(gain[index, :, j].mean()), first_order='0.125' if action == 'zero' else '0.5',
                       grad_dot='' if action == 'zero' else '1.0', cosine='' if action == 'zero' else '0.5',
                       source_grad_norm='' if action == 'zero' else '2.0', target_grad_norm='1.0',
                       update_norm='0.03', parameter_count='11', route_switch=str(route[j].mean()))
            row.update({f'route_switch_l{k}': str(value) for k, value in enumerate(route[j])})
            rows.append(row)
    groups, actions, sources = (np.asarray(column) for column in zip(*keys))
    return dict(group=groups, action=actions, source=sources, baseline_nll=base,
                gain=gain.reshape(len(keys), -1), switched=switched.reshape(len(keys), -1, summary.LAYERS)), rows


def test_gain_orientation_info_and_metrics_completeness():
    effects, rows = fixture_effects()
    arms = summary.read_arms(effects, rows, SHAPE, ('all',))
    gains = {(row['action'], row['source'], row['target']): row for row in summary.transfer_rows({}, arms)}
    assert gains['adam', 0, 2]['gain'] == -0.75
    assert gains['zero', -1, 2]['gain'] == 0.25
    info = gains['info', 0, 2]
    assert info['gain'] == info['lo'] == info['hi'] == -1.0
    assert info['linear'] == 0.375 and info['route_switch'] is info['norm'] is None
    assert gains['adam', 0, 0]['route_switch'] == pytest.approx(0.5 / 6)
    with pytest.raises(AssertionError, match='metrics rows'):
        summary.read_arms(effects, rows[:-1], SHAPE, ('all',))
    rows[0]['route_switch_l0'] = '0.9'
    with pytest.raises(AssertionError):
        summary.read_arms(effects, rows, SHAPE, ('all',))


def test_contrast_keeps_block_and_sample_pairing():
    arms = {key: {'gain': np.full(SHAPE, -2.0)} for key in summary._keys(('all',), ('normalized', 'adam', 'info'))}
    adam_a, adam_c = (arms['all', 'adam', i]['gain'] for i in (0, 2))
    adam_a[:, 0, 0] = 1 + np.arange(6)
    adam_c[:3, 2, 0] = 1
    rows = {row['action']: row for row in summary.contrast_rows({}, arms, ('all',))}
    assert rows['normalized']['contrast'] == rows['normalized']['simultaneous_sign_fraction'] == 0
    assert rows['adam']['simultaneous_sign_fraction'] == 3 / 12
    expected = ((adam_a[:, 0] + adam_c[:, 2] - adam_a[:, 2] - adam_c[:, 0]) / 2).mean(1)
    assert rows['adam']['contrast'] == expected.mean()
    assert rows['adam']['hi'] - rows['adam']['contrast'] == pytest.approx(2.571 * expected.std(ddof=1) / np.sqrt(6))


def test_locality_checks_linear_partitions_but_preserves_finite_residual():
    word = {'all': 39, 'body': 36, 'rest': 3}
    arms = {}
    for key in summary._keys(summary.GROUPS, ('adam', 'info', 'zero')):
        group = key[0]
        count = word[group] if group in word else 2 if group.endswith('.qk') else 1
        arms[key] = dict(linear=np.full(4, count * 0.125), parameter_count=count,
                         gain=np.full(SHAPE, -1.0 if group == 'all' else 0.25))
    row = next(summary.locality_rows({}, arms))
    assert row['all_linear'] == row['separate_plus_rest_linear'] == row['merged_qk_plus_rest_linear']
    assert row['all_gain'] == -1.0 and row['body_plus_rest_gain'] == 0.5
    arms['l0.qk', 'adam', 0]['linear'][0] += 0.1
    with pytest.raises(AssertionError):
        list(summary.locality_rows({}, arms))


def test_panel_order_and_disjoint_folds():
    def panel(first_block, first_line):
        block, kind, sample = np.indices(SHAPE).reshape(3, -1)
        return dict(block=block + first_block, kind=kind, sample=sample,
                    line=first_line + np.arange(np.prod(SHAPE)))

    first = dict(source=panel(0, 10), target=panel(6, 100))
    second = dict(source=panel(6, 200), target=panel(0, 300))
    assert summary.panel_shape(first['source'], 0, samples=2) == SHAPE
    reference, lines = {}, {}
    summary.check_panels(reference, 0, first, lines)
    summary.check_panels(reference, 1, second, lines)
    summary.check_panels(reference, 0, first, lines)
    shuffled = {key: value[::-1] for key, value in first['source'].items()}
    with pytest.raises(AssertionError, match='block'):
        summary.panel_shape(shuffled, 0, samples=2)
    with pytest.raises(AssertionError):
        summary.check_panels(reference, 0, dict(first, source=shuffled), lines)
    leaking = dict(second['source'], line=first['target']['line'])
    with pytest.raises(AssertionError, match='folds share'):
        summary.check_panels({0: first}, {0: lines[0]} and 1, dict(second, source=leaking), {0: lines[0]})
