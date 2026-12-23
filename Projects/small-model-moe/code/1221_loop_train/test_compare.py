"""Synthetic CPU tests for committed pairs and matched quality."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import compare


class CompareTest(unittest.TestCase):
    def test_blocks_recompute_weighted_ce_and_share_draws(self):
        n = np.array([1, 5, 2, 10])[None, None, :, None]
        loss = n * np.array([1., 3., 2., 6.])[None, None, :, None]
        samples = compare.sample_blocks(np.concatenate((loss, loss + 2 * n)),
                                        np.concatenate((n, n)), 24, 2, 19)
        rng = np.random.default_rng(19)
        weights = rng.multinomial(2, [.5, .5], size=24)
        expected = (weights @ [16, 64]) / (weights @ [6, 12])
        np.testing.assert_allclose(samples[:, 0, 0, 0], expected)
        np.testing.assert_allclose(samples[:, 1, 0, 0] - samples[:, 0, 0, 0], 2.)
        with self.assertRaisesRegex(ValueError, 'empty group denominator'):
            compare.sample_blocks(np.zeros_like(loss), np.zeros_like(n), 1, 2, 19)

    def test_match_requires_next_check_and_reports_start_cost(self):
        def points(values):
            return {str(offset): dict(step=26200 + offset, effective_targets=128 * offset,
                                      train_seconds=offset / 2, groups={k: dict(ce=ce) for k in compare.QUALITY})
                    for offset, ce in zip((100, 200, 300), values)}
        arms = dict(native=points((3., 2., 1.8)), early=points((2., 1.9, 1.7)),
                    miss=points((2., 2.1, 1.7)))
        result = compare.matched_quality(arms, 'native', [100, 200, 300])
        self.assertEqual(result['threshold_offset'], 200)
        early = result['arms']['early']
        self.assertEqual(early['first_confirmed']['offset'], 100)
        self.assertEqual(early['first_confirmed']['confirmation_offset'], 200)
        self.assertEqual(early['ratio_to_reference'], dict(effective_targets=.5, train_seconds=.5))
        self.assertIsNone(result['arms']['miss']['first_confirmed'])
        self.assertIsNone(result['arms']['miss']['ratio_to_reference'])

    def test_committed_trajectory_ignores_tail_and_rejects_tampered_pair(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            make_run(root)
            report = compare.compare(root, 3, 'native', 20, 2, 19)
            self.assertEqual(report['offsets'], [0, 1, 2, 3])
            self.assertEqual(report['arms']['common']['3']['train_seconds'], 6.)
            self.assertEqual(report['arms']['common']['3']['trimmed_updates'], 2)
            self.assertAlmostEqual(report['contrasts'][0]['last_two_nonzero_mean']['groups']['all']['delta'], -.25)
            path = root / 'common' / 'from_000000_common.jsonl'
            records = [json.loads(line) for line in path.read_text().splitlines()]
            train2 = next(row for row in records if row['event'] == 'train' and row['offset'] == 2)
            train2['input_sha256'] = 'b' * 64
            path.write_text(''.join(json.dumps(row) + '\n' for row in records))
            with self.assertRaisesRegex(ValueError, 'paired input_sha256 differs at offset 2'):
                compare.compare(root, 3, 'native', 20, 2, 19)


def make_run(root):
    sha = 'a' * 64
    config = dict(modes=['native', 'common'], parent_step=26200, parent_sha256=sha, train_rows=1000,
                  effective_tokens_per_update=12, raw_tokens_per_update=16, check_every=1,
                  model=dict(seq=4), validation=dict(start=10, rows=4, groups=list(compare.GROUPS)))
    (root / 'config.json').write_text(json.dumps(config))
    counts = np.array([[3, 1, 1, 1], [3, 0, 2, 1], [3, 2, 1, 0], [3, 1, 1, 1]])
    for mode in config['modes']:
        directory = root / mode
        directory.mkdir()
        segment = f'from_000000_{mode}'

        def event(kind, offset, **extra):
            step = config['parent_step'] + offset
            return dict(event=kind, arm=mode, segment=segment, offset=offset, step=step,
                        tokens_seen=step * 12, raw_tokens_seen=step * 16, **extra)

        def assessment(offset):
            loss = 4. - .5 * offset - (.25 if offset and mode == 'common' else 0.)
            sums = counts * loss
            n, total = counts.sum(axis=0), sums.sum(axis=0)
            groups = {key: dict(count=int(n[i]), nll_sum=float(total[i]), mean=float(total[i] / n[i]))
                      for i, key in enumerate(compare.GROUPS)}
            name = f'eval_{offset:06d}_{segment}.npz'
            row = event('eval', offset, file=name, eval_seconds=.1, cuda_peak_allocated_bytes=100,
                        groups=groups, loss=loss, eval_targets=int(n[0]))
            np.savez(directory / name, nll_sum=sums, count=counts, groups=compare.GROUPS, row_indices=np.arange(10, 14))
            (directory / name.replace('.npz', '.json')).write_text(json.dumps(row))
            return row

        records = [event('start', 0, parent_sha256=sha, train_rows=1000, val_rows=4, stop_offset=3,
                         params_total=100, startup_seconds=.2), assessment(0)]
        for offset in (1, 2, 3):
            record = event('train', offset, seconds=2., lr=.001, grad_norm=1., loss=1.,
                           raw_tokens=16, effective_tokens=12, sampler_cursor=offset * 4,
                           row_indices_sha256=sha, input_sha256=sha, cuda_peak_allocated_bytes=123)
            final_eval = assessment(offset)
            records.extend((record, final_eval))
            if offset == 1:
                smoke = {**record, 'train': record, 'passed': True, 'tensorboard_verified': True,
                         'checkpoint_roundtrip': True}
            if offset in (1, 3):
                records.append(event('commit', offset, checkpoint='checkpoint.pt', sampler_cursor=offset * 4,
                                     save_seconds=.25, segment_seconds=3., verified_roundtrip=offset == 1))
        records.append(event('train', 4, input_sha256='uncommitted'))
        (directory / f'{segment}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in records))
        done = event('done', 3, parent_sha256=sha, checkpoint='checkpoint.pt', final_eval=final_eval, smoke=smoke)
        (directory / 'done_000003.json').write_text(json.dumps(done))


if __name__ == '__main__':
    unittest.main()
