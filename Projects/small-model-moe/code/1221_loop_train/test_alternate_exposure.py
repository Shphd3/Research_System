"""Synthetic CPU checks for the X191 sampler rotation and publication."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

import alternate_exposure as alternate


class AlternateExposureTest(unittest.TestCase):
    def setUp(self):
        self.order = np.array([8, 1, 7, 2, 6, 3, 5, 4, 0, 9], dtype=np.int64)

    def test_both_branches_preserve_rows_and_input(self):
        before = self.order.copy()
        a, slices, selected_a = alternate.rotate(self.order, 2, 2, 'A')
        b, _, selected_b = alternate.rotate(self.order, 2, 2, 'B')
        self.assertEqual(selected_a, ('P', 'A', 'D', 'B', 'tail'))
        self.assertEqual(selected_b, ('P', 'B', 'D', 'A', 'tail'))
        np.testing.assert_array_equal(a, [8, 1, 7, 2, 5, 4, 6, 3, 0, 9])
        np.testing.assert_array_equal(b, [8, 1, 6, 3, 5, 4, 7, 2, 0, 9])
        np.testing.assert_array_equal(a[4:6], b[4:6])
        self.assertFalse(np.isin(a[2:6], self.order[4:6]).any())
        self.assertFalse(np.isin(b[2:6], self.order[2:4]).any())
        for result in (a, b):
            np.testing.assert_array_equal(np.sort(result), np.arange(len(before)))
            self.assertFalse(np.shares_memory(result, self.order))
        np.testing.assert_array_equal(self.order, before)
        self.assertEqual(alternate.describe_blocks(self.order, slices, selected_b)['D']['alternate_slice'], [4, 6])
        with self.assertRaisesRegex(ValueError, 'do not fit'):
            alternate.rotate(self.order, 6, 2, 'B')

    def test_panel_membership_uses_original_a_b_and_tail(self):
        _, slices, _ = alternate.rotate(self.order, 2, 2, 'B')
        panel = dict(source_row=np.array([[7, 6], [2, 3]]), test_row=np.array([[9, 0], [0, 9]]))
        self.assertEqual(alternate.validate_panel_rows({'gap0': panel, 'gap1': panel}, self.order, slices, 2), 8)
        with self.assertRaisesRegex(ValueError, 'source_row'):
            alternate.validate_panel_rows({'gap1': dict(panel, source_row=panel['source_row'][:, ::-1])},
                                          self.order, slices, 2)
        with self.assertRaisesRegex(ValueError, 'test_row'):
            alternate.validate_panel_rows({'gap0': dict(panel, test_row=np.array([[8, 0], [0, 9]]))},
                                          self.order, slices, 2)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            alternate.validate_panel_rows({'gap0': panel}, self.order, slices, 3)

    def test_order_rejects_duplicate_wrong_shape_and_mismatch(self):
        saved = torch.from_numpy(self.order.copy())
        alternate.validate_order(self.order, saved, len(self.order))
        duplicate = self.order.copy()
        duplicate[0] = duplicate[1]
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            alternate.validate_order(duplicate, saved, len(self.order))
        with self.assertRaisesRegex(ValueError, 'full int64 permutation'):
            alternate.validate_order(self.order.reshape(2, 5), saved, len(self.order))
        with self.assertRaisesRegex(ValueError, 'saved sampler permutation layout'):
            alternate.validate_order(self.order, saved.to(torch.int32), len(self.order))
        with self.assertRaisesRegex(ValueError, 'differs'):
            alternate.validate_order(self.order[::-1], saved, len(self.order))

    def test_output_cannot_overlap_inputs_or_existing_paths(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent, receipt, output = (root / name for name in ('base.pt', 'audit.json', 'alternate.pt'))
            parent.write_bytes(b'original')
            alternate.check_destinations(receipt, output, [parent])
            with self.assertRaisesRegex(ValueError, 'distinct'):
                alternate.check_destinations(receipt, receipt, [parent])
            with self.assertRaisesRegex(ValueError, 'distinct'):
                alternate.check_destinations(receipt, parent, [parent])
            output.symlink_to(root / 'missing.pt')
            with self.assertRaises(FileExistsError):
                alternate.check_destinations(receipt, output, [parent])
            self.assertEqual(parent.read_bytes(), b'original')

    def test_full_checkpoint_roundtrip_preserves_state_and_never_replaces(self):
        import runner

        weight = torch.arange(4.).reshape(2, 2)
        arm = dict(model={'emb.weight': weight, 'head.weight': weight}, adam={'step': torch.tensor(3)},
                   muon=[torch.ones(2, 2)], rng={'cpu': torch.arange(3, dtype=torch.uint8)})
        original = dict(step=3, sampler=dict(permutation=torch.from_numpy(self.order.copy()), cursor=2,
                                              rng=np.random.default_rng(1).bit_generator.state), arms={'base': arm})
        rotated, _, _ = alternate.rotate(self.order, 2, 2, 'B')
        permutation = torch.from_numpy(rotated)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'alternate.pt'
            digest = alternate.publish_checkpoint(runner, path, original, permutation)
            self.assertEqual(digest, alternate.history.digest(path))
            saved = runner.load_checkpoint(path)
            runner.equal_tree(saved, alternate.with_order(original, permutation))
            alternate.check_tied(saved['arms']['base']['model'])
            with self.assertRaises(FileExistsError):
                alternate.publish_checkpoint(runner, path, original, torch.from_numpy(self.order.copy()))
            self.assertEqual(digest, alternate.history.digest(path))
            np.testing.assert_array_equal(original['sampler']['permutation'].numpy(), self.order)


if __name__ == '__main__':
    unittest.main()
