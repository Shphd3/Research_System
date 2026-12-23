"""CPU checks for the fixed evaluation panel and rolling schedule."""

import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

import joint
import panels
import runner


class PanelTest(unittest.TestCase):
    def test_first_input_eot_reset_and_rows_are_independent(self):
        eot = panels.EOT
        rows = np.array([[7, 7, 3, eot, 7, 3, 3, eot, 7],
                         [3, 0, 3, eot, eot, 7, 7, 0, 3]], dtype=np.uint16)
        buckets = np.full(50304, 1, dtype=np.int64)
        buckets[0] = 0
        buckets[[3, 7, eot]] = [3, 4, 3]
        actual = panels.masks(rows, buckets)
        expected = {name: np.zeros((2, 8), dtype=bool) for name in panels.NAMES}
        for i, row in enumerate(rows):
            seen = set() if row[0] == eot else {row[0]}
            for j, token in enumerate(row[1:]):
                expected['all'][i, j] = True
                expected['common'][i, j] = buckets[token] == 0
                if buckets[token] >= 3:
                    expected['rare_repeat' if token in seen else 'rare_first'][i, j] = True
                if token == eot:
                    seen.clear()
                else:
                    seen.add(token)
        for name in panels.NAMES:
            np.testing.assert_array_equal(actual[name], expected[name])


class ResumeTest(unittest.TestCase):
    def test_rotation_absolute_borders_and_short_run_extension(self):
        modes = ('native', 'common', 'current')
        self.assertEqual(list(joint.stages(modes, 100, 1)), [(1, modes)])
        schedule = list(joint.stages(modes, 100, 250))
        self.assertEqual(schedule, [(100, modes), (200, ('common', 'current', 'native')),
                                    (250, ('current', 'native', 'common'))])
        committed = dict(native=100, common=1, current=0)
        first_block = [(name, committed[name] + 1, stop) for name in schedule[0][1]
                       if committed[name] < (stop := schedule[0][0])]
        self.assertEqual(first_block, [('common', 2, 100), ('current', 1, 100)])

    def test_v7_parent_batch_geometry_and_first_resume_cursor(self):
        self.assertEqual((joint.SEQ, joint.MICRO, joint.ACCUM), (1024, 8, 16))
        self.assertEqual((joint.EFFECTIVE, joint.RAW), (130944, 131072))
        cfg = dict(d_model=384, stride=1, aux_ntp=0, seq=1024, micro_batch=8,
                   global_batch=128, steps=26500)
        cursor = 26200 * 128
        next_cursor = 26201 * 128
        n_rows = next_cursor + 128
        parent = dict(step=26200, arms={'base': {}},
                      config=dict(model=cfg, arms=['base'], autocast='bfloat16', accum=16,
                                  effective_tokens_per_update=130944, raw_tokens_per_update=131072),
                      sampler=dict(cursor=cursor, permutation=torch.empty(n_rows, device='meta', dtype=torch.int64)))
        self.assertIs(joint.validate_parent(parent, n_rows, 1), cfg)
        self.assertEqual(joint.expected_cursor(cursor, n_rows, 0), cursor)
        self.assertEqual(joint.expected_cursor(cursor, n_rows, 1), next_cursor)
        sampled = runner.Sampler(256, joint.MICRO, 7).next_update(joint.ACCUM)
        self.assertEqual(sampled.shape, (16, 8))

    def test_cursor_matches_runner_across_epoch_boundaries(self):
        sampler = runner.Sampler(83, joint.MICRO, 7)
        sampler.next_update(3)
        parent_cursor = sampler.cursor
        for offset in range(1, 12):
            sampler.next_update(joint.ACCUM)
            self.assertEqual(sampler.cursor, joint.expected_cursor(parent_cursor, 83, offset))

    def test_config_refuses_reuse_with_changed_data_or_scope(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'config.json'
            data_path = Path(temp) / 'train.bin'
            data_path.write_bytes(b'v7')
            binding = joint.data_binding(data_path)
            self.assertEqual(binding, dict(path=str(data_path.resolve()), bytes=2,
                                           mtime_ns=data_path.stat().st_mtime_ns))
            hashes = {name: 'a' * 64 for name in joint.DATA_FILES}
            config = dict(data={'train.bin': binding}, data_sha256=hashes, validation={'rows': 16})
            joint.bind_config(path, config)
            joint.bind_config(path, config)
            with self.assertRaises(ValueError):
                joint.bind_config(path, dict(config, data={'train.bin': dict(binding, bytes=3)}))
            with self.assertRaises(ValueError):
                joint.bind_config(path, dict(config, data_sha256={**hashes, 'val.npy': 'b' * 64}))
            with self.assertRaises(ValueError):
                joint.bind_config(path, dict(config, validation={'rows': 32}))

    def test_cpu_optimizer_steps_cannot_mutate_parent_tensor(self):
        step = torch.tensor(26200.)
        state = joint.own_cpu_tensors({'step': step, 'nested': [step]})
        state['step'].add_(1)
        state['nested'][0].add_(2)
        self.assertEqual(step.item(), 26200.)
        self.assertEqual(state['step'].item(), 26201.)


if __name__ == '__main__':
    unittest.main()
