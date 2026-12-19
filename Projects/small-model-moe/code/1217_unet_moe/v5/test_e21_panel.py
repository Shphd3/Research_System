from copy import deepcopy
from xml.etree import ElementTree as ET

import numpy as np
import pytest

import e21_panel as panel


def fixture():
    steps = [0, 8, 16, 32, 40]
    buckets = tuple(panel.report.nr.BUCKETS)
    counts = np.array([[4, 1, 3, 1, 2, 1, 1], [12, 3, 9, 3, 6, 3, 3]])
    support = dict(steps=np.array(steps), buckets=np.array(buckets), counts=counts,
                   line=np.array([0, 1]), index=np.array([12, 15]))
    groups, measured = [], {}
    for start in range(2):
        group = []
        for column in range(3):
            tag = f'm{start}a{column}'
            arm = dict(tag=tag, cfg=dict(lm=f'm{start}', seed=start + 10, eval_steps=steps,
                                        mix=32, review=8, batch=16, lr=.001 * (column + 1)),
                       refs=dict(base_fingerprint=str(start), inputs={'shared': 'same'}),
                       stream={'train': 'same', 'test': 'same'})
            group.append(arm)
            rate = np.array([.125, .25]) * (start + 1) * (column + 1)
            fraction = np.array([0., .25, .5, 1., .75])
            sums = (4. + start - fraction[:, None, None] * rate[None, :, None]) * counts[None]
            costs = {step: dict(answers=131072 * step, update_wall_seconds=step, wall_seconds=1 + step)
                     for step in steps}
            rows = []
            for i, step in enumerate(steps):
                for bucket in panel.joint.BUCKETS:
                    j = buckets.index(bucket)
                    n = int(counts[:, j].sum())
                    nll = sums[i, :, j].sum() / n
                    rows.append(dict(run=tag, step=step, bucket=bucket, n=n, nll=nll,
                                     reduction_nats=4. + start - nll, **costs[step]))
            measured[tag] = support, sums, rows, costs
        groups.append(group)
    return groups, measured


def test_panel_pools_models_before_resampling_and_preserves_direction():
    groups, measured = fixture()
    tables = panel.summarize(groups, lambda arm: measured[arm['tag']])
    paired = {(r['run_arm'], r['reference_arm'], r['effect'], r['bucket']): r for r in tables['paired']}
    assert len(paired) == 3 * 4 * 4
    row = paired[3, 1, 'mix_endpoint', 'all']
    assert row['n'] == 16 and row['n_documents'] == 2
    # The mean advantages of column 3 over column 1 are .375 and .75 on the two documents.
    assert row['delta_nats'] == -(4 * .375 + 12 * .75) / 16
    assert paired[3, 1, 'review_increment', 'all']['delta_nats'] > 0.
    assert len(tables['per_model']) == 2 * 3 * 4 * 4
    assert all(row['reference'] == row['lm'] + 'a0' for row in tables['milestones'])
    curve = next(r for r in tables['mean_curve'] if (r['arm'], r['step'], r['bucket']) == (3, 32, 'all'))
    assert curve['n'] == 16 and curve['n_models'] == 2 and curve['answers'] == 4194304
    assert curve['start_nll_min'] == 4. and curve['start_nll_max'] == 5.
    assert curve['reduction_nats'] == 3 * -row['delta_nats'] / 2
    assert curve['nll'] == 4.5 - curve['reduction_nats']


def test_panel_rejects_missing_or_mismatched_start():
    groups, measured = fixture()
    measure = lambda arm: measured[arm['tag']]
    with pytest.raises(AssertionError, match='at least two'):
        panel.summarize(groups[:1], measure)
    with pytest.raises(ValueError):
        panel.summarize([groups[0], groups[1][:-1]], measure)
    broken = deepcopy(groups)
    broken[1][0]['stream']['train'] = 'wrong'
    with pytest.raises(AssertionError, match='different training or evaluation stream'):
        panel.summarize(broken, measure)
    broken = deepcopy(groups)
    broken[1][0]['refs']['base_fingerprint'] = '0'
    with pytest.raises(AssertionError, match='duplicate start fingerprint'):
        panel.summarize(broken, measure)
    broken = deepcopy(groups)
    broken[1][1]['cfg']['lr'] *= 2
    with pytest.raises(AssertionError, match='column config'):
        panel.summarize(broken, measure)
    support, sums, rows, costs = measured['m1a1']
    changed = sums.copy()
    changed[0, 0, 0] += 1.
    measured['m1a1'] = support, changed, rows, costs
    with pytest.raises(AssertionError, match='step zero'):
        panel.summarize(groups, measure)


def test_svg_uses_measured_mix_points_and_requested_arm_order():
    groups, measured = fixture()
    tables = panel.summarize(groups, lambda arm: measured[arm['tag']])
    svg = panel.render_svg(tables['mean_curve'], 32, (3, 1, 2), ('Third & last', 'First', 'Second'))
    root = ET.fromstring(svg)
    ns = {'s': 'http://www.w3.org/2000/svg'}
    assert root.attrib['viewBox'].split()[2] == '1080'
    lines = root.findall('.//s:polyline', ns)
    assert len(lines) == 12
    assert [line.attrib['data-arm'] for line in lines[:3]] == ['3', '1', '2']
    for line in lines:
        points = [tuple(map(float, point.split(','))) for point in line.attrib['points'].split()]
        assert len(points) == 4
        x, y = np.array(points).T
        expected = [row['reduction_nats'] for row in tables['mean_curve'] if row['bucket'] == line.attrib['data-bucket']
                    and row['arm'] == int(line.attrib['data-arm']) and row['step'] <= 32]
        np.testing.assert_allclose((x - x[0]) / (x[-1] - x[0]), [0., .25, .5, 1.], atol=2e-6)
        np.testing.assert_allclose((y[0] - y) / (y[0] - y[-1]), np.array(expected) / expected[-1], atol=1e-5)
    texts = [node.text for node in root.findall('.//s:text', ns)]
    assert '4.194' in texts and 'Third & last' in texts
