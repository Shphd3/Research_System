"""Small SVG and CSV checks using synthetic audited results."""

import csv
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import stage_plot as plot


NS = {'svg': plot.SVG_NS}


def fixture():
    paired, audited = {}, {}
    offsets = [0, 100, 200, 300]
    for run, modes in plot.stage_audit.RUNS.items():
        arms, summaries, contrasts = {}, {}, []
        for i, mode in enumerate(modes):
            arms[mode] = {str(offset): dict(step=26200 + offset, effective_targets=130944 * offset,
                         train_seconds=float(offset), params_total=100, train_peak_allocated_bytes=80 if offset else None,
                         eval_peak_allocated_bytes=90, effective_targets_per_second=130944 if offset else None,
                         groups={g: dict(ce=3. - i * offset / 100000, count=100 + j)
                                 for j, g in enumerate(plot.GROUPS)}) for offset in offsets}
            if mode == 'native':
                continue
            points = {str(offset): {g: dict(delta=-i * offset / 100000, lo=-i * offset / 100000 - .001,
                                            hi=-i * offset / 100000 + .001) for g in plot.GROUPS} for offset in offsets}
            contrasts.append(dict(lhs=mode, rhs='native', checkpoints=points))
            summaries[mode] = dict(last_two_vs_native=dict(groups=points['300']),
                                   steady_median_update_seconds_ratio=1.125)
        paired[run] = dict(offsets=offsets, arms=arms, contrasts=contrasts)
        audited[run] = dict(arms=summaries)
    repeat = dict(newer='e172r', older='e170r', last_two_nonzero_mean=dict(groups={
        g: dict(delta=.0001, lo=-.002, hi=.002) for g in plot.GROUPS}))
    return paired, dict(runs=audited, native_repeats=[repeat], validation=dict(start=0, rows=1024))


class StagePlotTest(unittest.TestCase):
    def test_steady_step_percentage_format(self):
        cases = ((-0.031, '-0.031%'), (0.005, '+0.0050%'), (3.1e-8, '+3.1e-08%'),
                 (0.0, '0.0%'), (-0.0, '0.0%'), (0.0999, '+0.10%'),
                 (0.1, '+0.1%'), (-0.1, '-0.1%'), (12.5, '+12.5%'))
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(plot.format_percentage(value), expected)

    def test_units_modes_and_symbol_counts(self):
        paired, audited = fixture()
        rows = list(plot.curves(paired))
        self.assertEqual(len(rows), sum(len(r['arms']) for r in paired.values()) * 4 * 4)
        one = next(row for row in rows if (row['run'], row['mode'], row['offset'], row['group']) ==
                   ('e172r', 'coupled', 300, 'all'))
        self.assertEqual(one['delta'], -.012)
        self.assertEqual(one['count'], 100)
        self.assertEqual(one['paired_source'], 'e172r/paired.json')
        self.assertEqual(one['effective_targets'], 39_283_200)
        native = next(row for row in rows if row['mode'] == 'native' and row['offset'] == 0)
        self.assertEqual((native['delta'], native['lo'], native['hi']), (0., 0., 0.))
        self.assertIsNone(native['effective_targets_per_second'])
        forest = plot.paired_figure(audited)
        strings = {element.text for element in forest.iter('text')}
        self.assertTrue({'E172R Coupled', 'E172R vs E170R', '+12.5%'} <= strings)
        self.assertIn('Average of checkpoints at 200 and 300 updates. Paired 95% intervals from resampled validation blocks.',
                      strings)
        self.assertIn('One trajectory per arm. Points left of zero favor the named arm. '
                      'Native repeats subtract earlier runs from later runs.', strings)
        titles = [element.text for element in forest.iter('title')]
        self.assertTrue(any(title.startswith('E172R Coupled, Overall, -12 ') for title in titles))
        trajectory = plot.trajectories(paired, rows, audited['validation'])
        labels = {element.text for element in trajectory.iter('text')}
        self.assertTrue({'0', '13.09', '26.19', '39.28', 'Prior shared', 'Shifted', 'Input only'} <= labels)
        self.assertIn('V7 cross-entropy differences from native over training', labels)
        marks = [element for element in trajectory.iter() if element.get('stroke') == 'white']
        self.assertEqual(len(marks), (len(plot.STYLES)) * 4 * 4 + len(plot.STYLES))

    def test_single_run_svg_is_standalone_and_lines_are_in_bounds(self):
        paired, audit = fixture()
        paired = {'e170r': paired['e170r']}
        audit = dict(audit, runs={'e170r': audit['runs']['e170r']}, native_repeats=[])
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            plot.write_outputs(out, paired, audit)
            ids = set()
            for name in ('trajectories.svg', 'paired.svg'):
                svg = ET.parse(out / name).getroot()
                self.assertEqual(svg.tag, f'{{{plot.SVG_NS}}}svg')
                if name == 'paired.svg':
                    labels = [element.text for element in svg.findall('.//svg:text', NS)]
                    self.assertIn('One trajectory per arm. Points left of zero favor the named arm.', labels)
                    self.assertFalse(any('Native repeats' in label for label in labels))
                _, _, width, height = map(float, svg.attrib['viewBox'].split())
                self.assertEqual(width, 1120.)
                for element in svg.iter():
                    if 'id' in element.attrib:
                        value = element.attrib['id']
                        self.assertNotIn(value, ids)
                        ids.add(value)
                for segment in svg.findall('.//svg:line', NS):
                    for key, bound in (('x1', width), ('x2', width), ('y1', height), ('y2', height)):
                        self.assertTrue(0 <= float(segment.attrib[key]) <= bound)
            with (out / 'curves.csv').open(newline='', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3 * 4 * 4)
            self.assertEqual({row['run'] for row in rows}, {'e170r'})
            self.assertEqual(rows[0]['train_peak_allocated_bytes'], '')

    def test_refuses_existing_output_before_writing_any_other_file(self):
        paired, audit = fixture()
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            existing = out / 'paired.svg'
            existing.write_bytes(b'preserved')
            with self.assertRaises(FileExistsError):
                plot.write_outputs(out, paired, audit)
            self.assertEqual(existing.read_bytes(), b'preserved')
            self.assertEqual(sorted(p.name for p in out.iterdir()), ['paired.svg'])


if __name__ == '__main__':
    unittest.main()
