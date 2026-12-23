import base64
import csv
from decimal import Decimal
import re
from xml.etree import ElementTree

import pytest

import e154_figure as figure


FIELDS = ('tag', 'k', 's', *figure.METRICS, 'ignored')


def fixture_rows():
    for tag in figure.TAGS:
        for k in figure.STEPS:
            loss = Decimal(4) - Decimal(k) / 10000
            values = dict.fromkeys(figure.METRICS, loss)
            if tag == 'e154native' and k == 1600:
                values['common'] = Decimal('3.84645')
            if tag == 'e154output' and k in (1408, 1536):
                values = dict.fromkeys(figure.METRICS, Decimal('3.8400'))
            yield dict(tag=tag, k=k, s=Decimal(k) / (8 if tag == 'e154native' else 4), ignored='fixture', **values)


def write_table(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_joint_gate_distinguishes_first_hit_from_consecutive_confirmation(tmp_path):
    table = write_table(tmp_path / 'e154qa.csv', reversed(list(fixture_rows())))
    records = figure.read_table(table)
    limits, passed, milestones = figure.quality(records, *figure.DEFAULT)
    assert limits['common'] == Decimal('3.8464')
    assert milestones == {'e154native': (1536, 1728), 'e154output': (1408, 1600)}
    assert passed['e154output'][1408] and not passed['e154output'][1472]
    assert not passed['e154native'][1600]
    assert all(records['e154native'][1600][key] <= limits[key] for key in figure.METRICS if key != 'common')
    limits, passed, milestones = figure.quality(records, 1536, Decimal('.001'))
    assert limits['common'] == Decimal('3.8474') and passed['e154native'][1600]
    assert milestones['e154native'] == (1536, 1600)
    records['e154native'][1600]['common'] = limits['common']
    assert figure.quality(records, 1536, Decimal('.001'))[1]['e154native'][1600]


def test_no_hit_and_no_confirmation(tmp_path):
    records = figure.read_table(write_table(tmp_path / 'e154qa.csv', fixture_rows()))
    for row in records['e154output'].values():
        row['all'] = Decimal(9)
    assert figure.quality(records, *figure.DEFAULT)[2]['e154output'] == (None, None)
    records['e154output'][2048]['all'] = Decimal(3)
    assert figure.quality(records, *figure.DEFAULT)[2]['e154output'] == (2048, None)


@pytest.mark.parametrize('bad', ('duplicate', 'missing', 'step', 'time', 'origin_time', 'infinite', 'origin_loss'))
def test_invalid_tables_are_rejected(tmp_path, bad):
    rows = list(fixture_rows())
    if bad == 'duplicate':
        rows.append(rows[1])
    elif bad == 'missing':
        rows.pop()
    elif bad == 'step':
        rows[1]['k'] = 129
    elif bad == 'time':
        rows[2]['s'] = rows[1]['s']
    elif bad == 'origin_time':
        rows[0]['s'] = 1
    elif bad == 'infinite':
        rows[1]['tail_first'] = 'Infinity'
    else:
        rows[len(figure.STEPS)]['tail_seen'] = 4.1
    with pytest.raises(ValueError):
        figure.read_table(write_table(tmp_path / 'e154qa.csv', rows))


def test_cli_svgs_offline_states_and_exclusive_output(tmp_path):
    table = write_table(tmp_path / 'e154qa.csv', fixture_rows())
    out = tmp_path / 'artifacts'
    figure.main(['--table', str(table), '--out', str(out)])
    assert {p.name for p in out.iterdir()} == {'curves.svg', 'gate.svg', 'index.html'}
    originals = {p.name: p.read_text(encoding='utf-8') for p in out.iterdir()}
    for key in ('curves.svg', 'gate.svg'):
        root = ElementTree.fromstring(originals[key])
        assert root.attrib['viewBox'].startswith('0 0 1080 ')
        assert all(ord(char) < 128 or char == '·' for char in ''.join(root.itertext()))
    assert originals['curves.svg'].count('<polyline') == 8
    assert 'Output minus Native +0.00000 nats' in originals['curves.svg']
    assert 'Native at 1600 · +0.00005 nats vs Common limit' in originals['gate.svg']
    assert 'confirmed at 1728' in originals['gate.svg']
    page = originals['index.html']
    assert '预测损失下降，训练省时了吗？' in page and '超限 0.00005 nat' in page
    assert '<td>1536</td><td>1728</td><td>216</td>' in page
    assert '<td>1408</td><td>1600</td><td>400</td>' in page
    assert '真实运行审计' not in page
    assert '原生第 1088 步的 Common' in page and '原生第 1856 步的 Common' in page
    assert 'type="reset"' in page and '<script' not in page
    assert 'id="e154-s1536-0" checked' in page and page.count('type="radio"') == 6
    embedded = [base64.b64decode(value).decode('utf-8') for value in
                re.findall(r'src="data:image/svg\+xml;base64,([^"\s]+)"', page)]
    assert len(embedded) == len(set(embedded)) == 7
    assert originals['gate.svg'] in embedded and originals['curves.svg'] in embedded
    assert any('Native at 1088 ·' in svg for svg in embedded)
    assert any('Native at 1856 ·' in svg for svg in embedded)
    assert str(tmp_path) not in page
    with pytest.raises(ValueError, match='must be empty'):
        figure.main(['--table', str(table), '--out', str(out)])
    assert originals == {p.name: p.read_text(encoding='utf-8') for p in out.iterdir()}


def test_existing_empty_output_and_existing_unrelated_file(tmp_path):
    table = write_table(tmp_path / 'e154qa.csv', fixture_rows())
    empty = tmp_path / 'empty'
    empty.mkdir()
    figure.render(table, empty)
    assert (empty / 'index.html').is_file()
    occupied = tmp_path / 'occupied'
    occupied.mkdir()
    sentinel = occupied / 'keep.txt'
    sentinel.write_text('keep', encoding='utf-8')
    with pytest.raises(ValueError, match='must be empty'):
        figure.render(table, occupied)
    assert list(occupied.iterdir()) == [sentinel] and sentinel.read_text(encoding='utf-8') == 'keep'
