"""CPU checks for protected groups, attention decomposition and sample boundaries."""

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from replay import N, P, SPAN, archive_samples, geometry, local_samples, protect_groups, ranking_evidence, tail_attention


class ReplayTests(unittest.TestCase):
    def test_decomposition_matches_explicit_attention_probabilities(self):
        q = torch.tensor([[[[1.]]]])
        k = torch.tensor([[[[0.]]]])
        v = torch.tensor([[[[10.]]]])
        pk = torch.tensor([[[[0.], [math.log(3.)]]]])
        pv = torch.tensor([[[[2.], [6.]]]])
        pooled_v = torch.tensor([[[[4.]]]])
        grouped = (torch.zeros((1, 1, 2), dtype=torch.long), torch.zeros_like(k),
                   pooled_v, torch.tensor([[[math.log(2.)]]]))
        future = torch.zeros((1, 1), dtype=torch.bool)
        def run(mode):
            return tail_attention(q, k, v, pk, pv, future, grouped, mode,
                                  verify_joint=mode == "merge").item()
        self.assertAlmostEqual(run("v"), (4 * 4 + 10) / 5, delta=2e-6)
        self.assertAlmostEqual(run("mass"), (2 * (0.25 * 2 + 0.75 * 6) + 10) / 3, delta=2e-6)
        self.assertAlmostEqual(run("merge"), (2 * 4 + 10) / 3, delta=2e-6)

    def test_lossless_ranking_records_small_flip_and_rejects_large_error(self):
        native = torch.tensor([[[0.0, -1e-5, -1.0], [1.0, 0.0, -1.0]]])
        small = torch.tensor([[[-2e-5, 0.0, -1.0], [1.0, 0.0, -1.0]]])
        evidence = ranking_evidence(native, small, native.argmax(-1), small.argmax(-1))
        torch.testing.assert_close(evidence["full_top1_flip"], torch.tensor([[True, False]]))
        torch.testing.assert_close(evidence["full_top1_ids"][0, 0], torch.tensor([0, 1]))
        torch.testing.assert_close(evidence["full_native_logits"][0, 0], native[0, 0, :2])
        torch.testing.assert_close(evidence["full_replay_logits"][0, 0], small[0, 0, :2])
        large = small.clone()
        large[0, 1, 1] = 2.0
        with self.assertRaisesRegex(RuntimeError, "Lossless ranking error"):
            ranking_evidence(native, large, native.argmax(-1), large.argmax(-1))

    def test_archive_validates_shape_unique_ids_and_shared_separator(self):
        tokens = np.zeros((N, 2, SPAN), dtype=np.int64)
        tokens[:, 1, P + 1:] = 1
        docs = np.array([f"doc-{index}" for index in range(N)])
        duplicate_docs = docs.copy()
        duplicate_docs[1] = duplicate_docs[0]
        mismatched = tokens.copy()
        mismatched[0, 1, P] = 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "valid.npz"
            np.savez(path, tokens=tokens, ids=docs)
            actual, metadata = archive_samples(path)
            np.testing.assert_array_equal(actual, tokens)
            np.testing.assert_array_equal(metadata["doc_ids"], docs)
            for name, saved_tokens, saved_docs, error in (
                ("shape", tokens[:, :, :-1], docs, ValueError),
                ("duplicate", tokens, duplicate_docs, ValueError),
                ("separator", mismatched, docs, AssertionError),
            ):
                path = Path(directory) / f"{name}.npz"
                np.savez(path, tokens=saved_tokens, ids=saved_docs)
                with self.subTest(name=name), self.assertRaises(error):
                    archive_samples(path)

    def test_group_ranking_uses_only_the_last_sixteen_prefix_queries(self):
        q = torch.ones((1, 1, 20, 1))
        q[:, :, :4] = -100
        k = torch.arange(20, dtype=torch.float32).view_as(q) / 10
        v = torch.zeros_like(k)
        groups, _, _, bias = protect_groups(q, k, v, 3)
        self.assertEqual(groups[0, 0, -1], 0)
        self.assertEqual(groups[0, 0, -2], 1)
        self.assertEqual(groups[0, 0, 0], 2)
        torch.testing.assert_close(bias[..., :2], torch.zeros_like(bias[..., :2]))

    def test_tail_queries_do_not_attend_to_future_tail_values_or_keys(self):
        q = torch.ones((1, 1, 3, 1))
        k = torch.arange(3, dtype=torch.float32).view_as(q)
        v = k + 1
        pk, pv = k[:, :, :2], v[:, :, :2]
        comp = protect_groups(q[:, :, :2], pk, pv, 1)
        future = torch.ones((3, 3), dtype=torch.bool).triu(1)
        changed_k, changed_v = k.clone(), v.clone()
        changed_k[:, :, -1] += 20
        changed_v[:, :, -1] += 90
        for compressed, mode in ((None, "merge"), (comp, "merge"), (comp, "v"), (comp, "mass")):
            before = tail_attention(q, k, v, pk, pv, future, compressed, mode)
            after = tail_attention(q, changed_k, changed_v, pk, pv, future, compressed, mode)
            torch.testing.assert_close(before[:, :, :-1], after[:, :, :-1], rtol=0, atol=0)
            self.assertFalse(torch.equal(before[:, :, -1], after[:, :, -1]))

    def test_geometry_centers_by_head_and_uses_the_fixed_offset(self):
        signs = torch.cat((torch.ones(128), -torch.ones(128)))
        x = torch.stack((signs, torch.zeros_like(signs)), dim=-1)[None, None]
        expected = torch.tensor([[253 / 255, -1., 1.]])
        torch.testing.assert_close(geometry(x), expected)

    def test_local_spans_can_continue_only_on_the_same_document(self):
        width = 300
        val = np.arange(4 * width, dtype=np.uint16).reshape(4, width)
        docs = np.array([[0] * 150 + [1] * 150, [1] * 150 + [2] * 150,
                         [3] * 300, [3] * 300])
        tokens, metadata = local_samples(val, docs, start=0, count=2)
        np.testing.assert_array_equal(metadata["row_ids"], [0, 2])
        np.testing.assert_array_equal(metadata["offsets"], [150, 0])
        np.testing.assert_array_equal(metadata["end_rows"], [1, 2])
        np.testing.assert_array_equal(metadata["doc_ids"], [1, 3])
        np.testing.assert_array_equal(tokens[0, 0], np.arange(150, 150 + SPAN))
        with self.assertRaises(ValueError):
            local_samples(val, docs, start=0, count=3)


if __name__ == "__main__":
    unittest.main()
