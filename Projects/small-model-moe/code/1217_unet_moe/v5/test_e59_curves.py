from hashlib import sha256
from xml.etree import ElementTree as ET

import pytest

import e59_curves as chart


NS = {'s': 'http://www.w3.org/2000/svg'}
NAMES = ('Native', 'Input & output', 'Read', 'Detached')


def test_panel_recounts_equal_weight_and_checks_denominator():
    models = ('aaaa', 'bbbb', 'cccc', 'dddd')
    groups = [[f'{lm}{arm}' for arm in chart.ARMS] for lm in models]
    settings = dict(mix=1024, starts=[dict(lm=lm, fingerprint=lm) for lm in models], groups=groups)
    learning, archived = [], []
    steps = (0, 512, 768, 1024, 1040, 1056, 1088, 1104)
    for arm in chart.ARMS:
        for bucket in chart.BUCKETS:
            for step in steps:
                change = -step / 4096 + arm * (step - 1024) / 4096 if step > 1024 else -step / 4096
                for i, lm in enumerate(models):
                    nll = 4 + i + change
                    learning.append(dict(arm=arm, lm=lm, run=groups[i][arm - 1], step=step, bucket=bucket,
                                         n=17, nll=nll, reduction_nats=-change, answers=4096 * step,
                                         update_wall_seconds=step / 8, wall_seconds=step / 4))
                archived.append(dict(arm=arm, bucket=bucket, step=step, answers=4096 * step, n=17, n_models=4,
                                     n_documents=5, nll=5.5 + change, reduction_nats=-change, nll_min=4 + change,
                                     nll_max=7 + change, start_nll_min=4, start_nll_max=7))
    _, _, _, _, curve = chart.panel_curves(settings, learning, archived, NAMES)
    row, = (row for row in curve if (row['arm'], row['bucket'], row['step']) == (4, 'tail_first', 1088))
    assert row['n'] == 17 and row['n_models'] == 4
    assert row['review_delta_vs_arm1_nats'] == 3 * 64 / 4096
    assert set(chart.curve_series(curve, 'tail_first')) == {1, 2, 3}
    assert [x for x, _, _ in chart.curve_series(curve, 'tail_first')[1]] == [4096 * step / 1e6 for step in steps[:4]]
    review = chart.curve_series(curve, 'tail_first', review=True)
    assert set(review) == {2, 3}
    assert [x for x, _, _ in review[2]] == [0, 16, 32, 64]
    for first in (True, False):
        svg = ET.fromstring(chart.learning_svg(curve, NAMES, first=first))
        lines = svg.findall('.//s:polyline', NS)
        assert len(lines) == (5 if first else 12)
        assert all(len(line.attrib['points'].split()) == 4 for line in lines)
        assert 'Input & output' in list(svg.itertext())
        assert all('id' not in node.attrib for node in svg.iter())
    wrong_reduction = [*learning[:-1], dict(learning[-1], reduction_nats=learning[-1]['reduction_nats'] + .01)]
    with pytest.raises(AssertionError):
        chart.panel_curves(settings, wrong_reduction, archived, NAMES)
    learning[-1]['n'] = 18
    with pytest.raises(AssertionError):
        chart.panel_curves(settings, learning, archived, NAMES)


def test_final_streak_deadline_and_quality_missing_cells():
    steps = [128, 256, 512, 768, 1024]
    passing = [True, True, False, True, True]
    assert chart.streak_steps(steps, passing, 512) == (None, None)
    assert chart.streak_steps(steps, passing, 768) == (768, None)
    assert chart.streak_steps(steps, passing, 1024) == (768, 1024)
    assert chart.streak_steps(steps, [True, True, True, True, False], 1024) == (None, None)
    models = ('aaaa', 'bbbb', 'cccc', 'dddd')
    rows = [dict(reference_arm=base, lm=lm, at_step=deadline,
                 confirm_step='' if lm == 'aaaa' else str(deadline if lm == 'bbbb' else 256))
            for base in (1, 2) for lm in models for deadline in chart.DEADLINES]
    svg = ET.fromstring(chart.quality_svg(rows, models, NAMES))
    labels = [node.text for node in svg.findall('.//s:text', NS)]
    assert labels.count('—') == 6 and labels.count('256') == 12
    assert labels.count('1024') == 4
    assert 'Read vs Input & output' in labels
    assert 'Detached' not in labels


def test_source_hash_binds_copied_panel(tmp_path):
    panel = tmp_path / 'panel'
    panel.mkdir()
    path = panel / 'learning.csv'
    path.write_bytes(b'original\n')
    evidence = {'/archive/panel/learning.csv': sha256(b'original\n').hexdigest()}
    chart.check_source(panel, evidence, 'learning.csv')
    path.write_bytes(b'changed\n')
    with pytest.raises(AssertionError):
        chart.check_source(panel, evidence, 'learning.csv')
