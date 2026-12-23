"""Small NumPy-only checks for paired stage audits."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import compare
import stage_audit as audit


class StageAuditTest(unittest.TestCase):
    def test_missing_success_rejects_run(self):
        with tempfile.TemporaryDirectory() as work:
            base = Path(work)
            (base / 'e170r').mkdir()
            with self.assertRaisesRegex(FileNotFoundError, 'success'):
                audit.load_run(base, 'e170r')
            (base / 'e170r' / 'success').write_text('2026-12-21T12:30:00+01:00\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'timestamp must be UTC'):
                audit.load_run(base, 'e170r')

    def test_changed_frozen_source_rejects_run(self):
        with tempfile.TemporaryDirectory() as work:
            base = Path(work)
            directory = base / 'e170r'
            (directory / 'run').mkdir(parents=True)
            source = directory / 'src'
            source.mkdir()
            (directory / 'success').write_text('2026-12-21T12:30:00Z\n', encoding='utf-8')
            content = b'# frozen fixture\r\n'
            digests = {name: hashlib.sha256(content).hexdigest() for name in audit.SOURCES}
            for name in digests:
                (source / name).write_bytes(content)
            config = dict(modes=audit.RUNS['e170r'], parent_step=26200, parent_sha256='a' * 64,
                          model=dict(seq=1024, n_loops=10), accum=16,
                          effective_tokens_per_update=130944, raw_tokens_per_update=131072,
                          validation=dict(start=0, rows=1024, batch=16, eot=50256, groups=compare.GROUPS),
                          data_sha256={name: 'b' * 64 for name in audit.DATA}, source_sha256=digests)
            (directory / 'run' / 'config.json').write_text(json.dumps(config), encoding='utf-8')
            audit.verify_frozen_sources(directory, digests)
            (source / 'route.py').write_bytes(b'# changed\r\n')
            with self.assertRaisesRegex(ValueError, 'source SHA256 differs for route.py'):
                audit.load_run(base, 'e170r')

    def test_source_cannot_escape_frozen_directory(self):
        with tempfile.TemporaryDirectory() as work:
            directory = Path(work)
            source = directory / 'src'
            source.mkdir()
            external = directory / 'outside.py'
            external.write_bytes(b'outside')
            (source / 'linked.py').symlink_to(external)
            (source / 'nested').mkdir()
            for name in ('../outside.py', str(external), 'linked.py', 'nested'):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    audit.verify_frozen_sources(directory, {name: 'a' * 64})

    def test_correlated_interaction_uses_weighted_points_and_shared_draws(self):
        denominators = np.array([1, 5, 2, 10])
        native = np.arange(4)[None, :, None] + np.array([8, 12, 16, 20])[:, None, None]
        pick = native + np.array([1., -1., 3., -3.])[None, :, None]
        view = native + np.array([4., -4., 2., -2.])[None, :, None]
        effects = np.array([0., 1., -2., .5])[:, None, None]
        coupled = pick + view - native + effects
        ce = np.broadcast_to(np.stack((coupled, pick, view, native)), (4, 4, 4, 4))
        counts = np.broadcast_to(denominators[None, None, :, None], ce.shape)
        sums = ce * counts
        points = sums.sum(axis=-2) / counts.sum(axis=-2)
        draws = compare.sample_blocks(sums, counts, 64, 2, 19)
        stats = audit.estimate_trajectory(audit.interaction(*points), audit.interaction(*draws.swapaxes(0, 1)))
        for i, offset in enumerate(audit.OFFSETS):
            np.testing.assert_allclose(list(stats['checkpoints'][str(offset)]['all'].values()), effects[i, 0, 0], atol=1.e-12)
        np.testing.assert_allclose(list(stats['last_two_nonzero_mean']['groups']['all'].values()), -.75, atol=1.e-12)
        np.testing.assert_allclose(points[3, 0, 0], denominators @ np.arange(8., 12.) / denominators.sum())

    def test_cross_run_rejects_data_schedule_or_row_drift(self):
        config = dict(zip(audit.SHARED_CONFIG, range(len(audit.SHARED_CONFIG))))
        counts = np.array([[2, 1, 0, 1], [2, 0, 1, 1]])
        state = dict(trains={1: dict(zip(compare.PAIR_FIELDS, (8, 'idx', 'input', .001, 12, 16)))},
                     checkpoints={0: (counts.astype(np.float64), counts, np.ones(4))})
        baseline = config, None, {'native': state}
        audit.check_cross_run(dict(e170r=baseline, e171r=deepcopy(baseline)))
        for key, pattern in (('input_sha256', 'input_sha256'), ('lr', 'paired lr'),
                             ('row_indices_sha256', 'row_indices_sha256')):
            trial = deepcopy(baseline)
            trial[2]['native']['trains'][1][key] = -1
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, pattern):
                audit.check_cross_run(dict(e170r=baseline, e171r=trial))
        trial = deepcopy(baseline)
        trial[2]['native']['checkpoints'][0][0][0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'initial per-row losses'):
            audit.check_cross_run(dict(e170r=baseline, e171r=trial))
        trial = deepcopy(baseline)
        trial[0]['data_sha256'] = 'different'
        with self.assertRaisesRegex(ValueError, 'data_sha256'):
            audit.check_cross_run(dict(e170r=baseline, e171r=trial))

    def test_screening_closed_boundaries_and_cost_units(self):
        def flags(all_ce, common, rare):
            groups = {name: {'delta': x} for name, x in zip(compare.QUALITY, (all_ce, common, rare), strict=True)}
            return tuple(audit.screening(groups).values())
        self.assertEqual(flags(.0005, .0005, -.002), (True, False))
        self.assertEqual(flags(.00050001, .0005, -.002), (False, False))
        self.assertEqual(flags(-.001, 0., 0.), (False, True))
        self.assertEqual(flags(-.001, 0., .00000001), (False, False))
        self.assertEqual(audit.cost_ratios(400., 200., 3., 1.),
                         dict(train_seconds_ratio=2., steady_median_update_seconds_ratio=3.,
                              break_even_data_fraction_total=.5, break_even_data_fraction_steady=1. / 3.))
        arm = dict(starts={'first': {'offset': 0}, 'second': {'offset': 2}},
                   trains={1: {'seconds': 20.}, 2: {'seconds': 2.}, 3: {'seconds': 30.}, 4: {'seconds': 4.}})
        self.assertEqual(audit.steady_median(arm), 3.)


if __name__ == '__main__':
    unittest.main()
