import base64
import csv
from decimal import Decimal
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

import e161_figure as figure


L_FIELDS = ('world', 'i', 'k', 'loss', 'acc')
C_FIELDS = ('tag', 'k', *figure.METRICS)
SVG = '{http://www.w3.org/2000/svg}'


def learning_rows():
    for j, world in enumerate(figure.WORLDS, 1):
        for i in range(6):
            for k in figure.ROUNDS:
                gain = Decimal(k * j + 2 * i) / 1000
                if world == 'a' and k == 17:
                    gain = -gain
                yield dict(world=world, i=i, k=k, loss=gain, acc=gain / 2)


def credit_rows():
    yield dict(tag='e145bn', k='ignored', **dict.fromkeys(figure.METRICS, 'ignored'))
    for j, tag in enumerate((figure.BASELINE, *figure.VARIANTS)):
        for k in figure.STEPS:
            baseline = Decimal(6) - Decimal(k) / 1000
            values = {key: baseline + Decimal((i + 1) * j * bool(k)) / 100000
                      for i, key in enumerate(figure.METRICS)}
            yield dict(tag=tag, k=k, **values)


def write(path, fields, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class FigureTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.checks = self.root / 'checks'
        self.checks.mkdir()
        self.learning = self.checks / figure.LEARNING_CSV
        self.credit = self.checks / figure.CREDIT_CSV
        write(self.learning, L_FIELDS, reversed(list(learning_rows())))
        write(self.credit, C_FIELDS, reversed(list(credit_rows())))

    def test_equal_pair_weights_and_pp_conversion(self):
        records = figure.read_learning(self.learning)
        self.assertEqual(records['c'][2], {'loss': Decimal('.007'), 'acc': Decimal('.35')})
        self.assertEqual(records['a'][17], {'loss': Decimal('-.039'), 'acc': Decimal('-1.95')})
        self.assertEqual(list(records), ['c', 'a', 'b'])

    def test_loss_minus_baseline_at_each_measured_step(self):
        records = figure.read_credit(self.credit)
        self.assertEqual(tuple(records), tuple(figure.VARIANTS))
        for tag, rows in records.items():
            self.assertEqual(tuple(rows), figure.STEPS)
            self.assertEqual(list(rows[0].values()), [0] * 4)
        self.assertEqual(records['e163reverse'][128]['tail_first'], Decimal('.00006'))
        self.assertEqual(records['e163joint'][2048]['tail_seen'], Decimal('.00016'))

    def test_rejects_missing_duplicate_and_wrong_learning_coordinates(self):
        rows = list(learning_rows())
        for bad in (rows[1:], [*rows, rows[0]], [dict(rows[0], i=6), *rows[1:]],
                    [dict(rows[0], loss='NaN'), *rows[1:]]):
            with self.subTest(first=bad[0], size=len(bad)):
                write(self.learning, L_FIELDS, bad)
                with self.assertRaises(ValueError):
                    figure.read_learning(self.learning)

    def test_rejects_wrong_credit_start_on_every_metric(self):
        rows = list(credit_rows())
        index = next(i for i, row in enumerate(rows) if row['tag'] == 'e163reverse' and row['k'] == 0)
        for key in figure.METRICS:
            with self.subTest(metric=key):
                bad = [*rows]
                bad[index] = dict(rows[index], **{key: '6.00001'})
                write(self.credit, C_FIELDS, bad)
                with self.assertRaisesRegex(ValueError, 'must start'):
                    figure.read_credit(self.credit)

    def test_rejects_missing_duplicate_and_wrong_credit_coordinates(self):
        rows = list(credit_rows())
        for bad in (rows[:-1], [*rows, rows[-1]], [*rows[:-1], dict(rows[-1], k=2047)]):
            write(self.credit, C_FIELDS, bad)
            with self.assertRaises(ValueError):
                figure.read_credit(self.credit)

    def test_cli_produces_exclusive_offline_artifacts(self):
        out = self.root / 'output'
        argv = ['--checks', str(self.checks), '--out', str(out)]
        figure.main(argv)
        files = {p.name: p.read_text(encoding='utf-8') for p in out.iterdir()}
        self.assertEqual(set(files), {'learning.svg', 'credit.svg', 'index.html'})
        with self.assertRaises(FileExistsError):
            figure.main(argv)
        self.assertEqual(files, {p.name: p.read_text(encoding='utf-8') for p in out.iterdir()})
        for name in ('learning.svg', 'credit.svg'):
            root = ElementTree.fromstring(files[name])
            self.assertTrue(root.attrib['viewBox'].startswith('0 0 1060 '))
            self.assertTrue(''.join(root.itertext()).isascii())
            self.assertIsNone(root.find(f'.//{SVG}image'))
        learn = ElementTree.fromstring(files['learning.svg'])
        self.assertIn('Controlled task', ''.join(learn.itertext()))
        curves = learn.findall(f'.//{SVG}polyline')
        segments = [item for item in curves if item.attrib['stroke-dasharray'] == '5 5']
        self.assertEqual(len(segments), 6)
        self.assertTrue(all(len(item.attrib['points'].split()) == 2 for item in segments))
        credit = ElementTree.fromstring(files['credit.svg'])
        self.assertIn('Real DCLM text | Loss minus MoE + Gated Attention', ''.join(credit.itertext()))
        points = [item.attrib['points'].split() for item in credit.findall(f'.//{SVG}polyline')]
        curve = next(coords for coords in points if len(coords) == 8)
        xs = [float(pair.split(',')[0]) for pair in curve]
        self.assertAlmostEqual((xs[4] - xs[0]) / (xs[-1] - xs[0]), .5)
        self.assertIn('+0.00016', files['credit.svg'])
        page = files['index.html']
        embedded = [base64.b64decode(data).decode('utf-8') for data in
                    re.findall(r'src="data:image/svg\+xml;base64,([^"]+)"', page)]
        self.assertEqual(embedded[:2], [files['learning.svg'], files['credit.svg']])
        self.assertEqual(len(embedded), 3)
        self.assertIn('>Overall</text>', embedded[2])
        self.assertIn('>Common</text>', embedded[2])
        self.assertIn('<td>-0.03900</td>', page)
        self.assertIn('overflow-x:auto', page)
        self.assertIn('tabindex="0"', page)
        self.assertEqual(page.count('type="radio"'), 2)
        self.assertNotIn('<script', page)
        for content in (*files.values(), *embedded):
            self.assertNotIn(str(self.root), content)


if __name__ == '__main__':
    unittest.main()
