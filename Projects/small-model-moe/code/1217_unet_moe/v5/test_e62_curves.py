from hashlib import sha256
import json
from statistics import fmean
from xml.etree import ElementTree as ET

import pytest

import e62_curves as chart
from e59_curves import write_csv


NS = {'svg': 'http://www.w3.org/2000/svg'}
COUNTS = dict(all=4096, common=1000, middle=2000, tail=1096, tail_first=700, tail_seen=396)


def fixture_rows():
    def nll(run, bucket, step):
        arm = chart.RUNS.index(run)
        group = chart.BUCKETS.index(bucket)
        return 4. + group / 3 - step / 1024 + (-1) ** group * arm * step / 8192

    curve, pairs = [], []
    for run in chart.RUNS:
        for bucket in chart.BUCKETS:
            for step in chart.STEPS:
                value, n = nll(run, bucket, step), COUNTS[bucket]
                curve.append(dict(run=run, rule=chart.RULES[run], bucket=bucket, step_delta=step,
                                  step=chart.START_STEP + step, n=n, nll=value, nll_sum=value * n,
                                  tokens_since_start=step * chart.PER_STEP,
                                  tokens_seen=chart.START_TOKENS + step * chart.PER_STEP))
    for left, right in chart.PAIRS:
        for bucket in chart.BUCKETS:
            for step in (*chart.STEPS, None):
                support = chart.STEPS[-3:] if step is None else (step,)
                baseline, actual = (fmean(nll(run, bucket, t) for t in support) for run in (left, right))
                checkpoint = '' if step is None else str(chart.START_STEP + step)
                row = dict(reference=left, run=right, bucket=bucket, step=checkpoint,
                           effect='last_three_mean' if step is None else 'checkpoint',
                           effect_steps=chart.LAST_THREE if step is None else checkpoint,
                           n=COUNTS[bucket], n_sequences=2, draws=2048, valid_draws=2048, zero_denominator_draws=0)
                for key, value in dict(reference_nll=baseline, run_nll=actual, delta_nats=actual - baseline).items():
                    row.update({key: value, f'{key}_lower_95': value - .001, f'{key}_upper_95': value + .002})
                pairs.append(row)
    return curve, pairs


def test_curve_axis_completeness_and_shared_start():
    rows, _ = fixture_rows()
    points = chart.curve_points(rows, COUNTS)
    expected = [step * 262144 / 1e6 for step in (0, 4, 8, 12, 16, 20, 24)]
    assert [x for x, _, _ in chart.learning_series(points, 'all')[1]] == expected
    with pytest.raises(AssertionError):
        chart.curve_points(rows[:-1], COUNTS)
    with pytest.raises(AssertionError):
        chart.curve_points([*rows, rows[0]], COUNTS)
    for change in (dict(n=2), dict(nll=float('nan')), dict(nll_sum=2), dict(tokens_since_start=1),
                   dict(tokens_seen=chart.START_TOKENS + 1)):
        with pytest.raises(AssertionError):
            chart.curve_points([dict(rows[0], **change), *rows[1:]], COUNTS)
    bad = [dict(row, nll=7.0, nll_sum=7.0 * row['n'])
           if (row['run'], row['step_delta']) == ('e62d', 0) else row for row in rows]
    with pytest.raises(AssertionError):
        chart.curve_points(bad, COUNTS)


def test_paired_direction_intervals_denominators_and_unique_rows():
    rows, paired = fixture_rows()
    points = chart.curve_points(rows, COUNTS)
    paired_points = chart.paired_points(paired, points, COUNTS, 2, 2048)
    assert len(paired_points) == 18
    assert paired_points['e62f', 'e62h', 'all'][0] == pytest.approx(20 / 8192)
    value, low, high = paired_points['e62h', 'e62d', 'common']
    assert value < 0 and low < value < high
    for change in (dict(reference='e62d'), dict(n=1), dict(effect_steps='1908'), dict(delta_nats=1.),
                   dict(delta_nats_lower_95=2., delta_nats_upper_95=-2.)):
        with pytest.raises((AssertionError, KeyError)):
            chart.paired_points([*paired[:-1], dict(paired[-1], **change)], points, COUNTS, 2, 2048)
    for bad in (paired[:-1], [*paired, paired[-1]]):
        with pytest.raises(AssertionError):
            chart.paired_points(bad, points, COUNTS, 2, 2048)


def test_sealed_panel_copies_csv_and_writes_editable_svg(tmp_path):
    panel, out = tmp_path / 'panel', tmp_path / 'figures'
    panel.mkdir()
    curve, paired = fixture_rows()
    write_csv(panel / 'curve.csv', curve)
    write_csv(panel / 'paired.csv', paired)
    write_csv(panel / 'quality.csv', [dict(run='e62h', reference='e62f', first_step='')])
    settings = dict(order=list(chart.RUNS), steps=[chart.START_STEP + step for step in chart.STEPS],
                    seed=121962, draws=2048, interval=.95, full_update_targets=262144,
                    evaluation=dict(seq_ids=[0, 512], denominators=COUNTS, full_targets=4096),
                    source=dict(manifest_sha256='a0'),
                    arms={name: dict(manifest=name, manifest_sha256=name, contract={}) for name in chart.RUNS})
    (panel / 'settings.json').write_text(json.dumps(settings))
    (panel / 'extra.txt').write_text('sealed extra')
    files = {path.name: sha256(path.read_bytes()).hexdigest() for path in panel.iterdir()}
    manifest = dict(kind='v5_e62_compare', settings=settings, files=files)
    (panel / 'manifest.json').write_text(json.dumps(manifest))
    chart.run(panel, out)
    for name in chart.TABLES:
        assert (out / name).read_bytes() == (panel / name).read_bytes()
    origins = json.loads((out / 'origins.json').read_text())
    assert origins['files']['curve.csv'] == files['curve.csv']
    assert origins['paired_steps'] == [16, 20, 24]
    learning = ET.parse(out / 'learning.svg').getroot()
    paired_svg = ET.parse(out / 'paired.svg').getroot()
    for svg in (learning, paired_svg):
        assert svg.find('svg:desc', NS).text and svg.findall('.//svg:text', NS)
        assert not svg.findall('.//svg:image', NS)
    lines = learning.findall('.//svg:polyline', NS)
    assert len(lines) == 12 and all(len(line.attrib['points'].split()) == 7 for line in lines)
    assert '6.29' in list(learning.itertext())
    assert 'Soft match − E48' in list(paired_svg.itertext())
    assert 'Middle' in list(paired_svg.itertext())
    with pytest.raises(FileExistsError):
        chart.run(panel, out)
    (panel / 'extra.txt').write_text('changed')
    with pytest.raises(AssertionError, match='extra.txt'):
        chart.run(panel, tmp_path / 'reject')
