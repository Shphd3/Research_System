"""Unit checks for the paired estimands and original target alignment."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from summarize import (
    ARCHIVE_METHODS, N_DOCS, N_QUERIES, OFFSETS, POLICIES, SEEDS,
    audit_archive, bootstrap_counts, boundary_tables, document_rows, probe_tables, recipient_metrics,
)


class SummarizeTests(unittest.TestCase):
    def test_archive_aligns_permuted_methods_before_reducing_one_nll_difference(self):
        methods = np.asarray(ARCHIVE_METHODS)
        order = np.arange(len(methods))
        old_order = np.roll(order, 2)
        new_order = order[::-1]
        shape = (N_DOCS, 2, len(methods), N_QUERIES, 3)
        archived = np.full(shape, -30.0)
        reproduced = np.full(shape, -40.0)
        archived[..., 1] = old_order[None, None, :, None]
        reproduced[..., 2] = new_order[None, None, :, None]
        changed_method = methods[new_order].tolist().index("protect_mid")
        reproduced[1, 1, changed_method, 5, 2] += 8
        ids = np.arange(N_DOCS)
        tokens = np.zeros((N_DOCS, 2, 273), dtype=np.int64)
        saved = dict(ids=ids, tokens=tokens, methods=methods[old_order], s=archived)
        replay = dict(doc_ids=ids, tokens=tokens, methods=methods[new_order], s=reproduced,
                      metric_names=np.array(["accuracy", "kl", "nll"]))
        with patch("summarize.load_npz", return_value=saved):
            rows = audit_archive(Path("."), [replay] * len(SEEDS))
        self.assertEqual([row["seed"] for row in rows], list(SEEDS))
        for row in rows:
            self.assertEqual(row["n_methods"], len(methods))
            self.assertEqual(row["max_abs_target_nll_difference"], 8)
            self.assertEqual(row["max_abs_method_mean_nll_difference"], 8 / (N_DOCS * 2 * N_QUERIES))

    def test_bootstrap_counts_match_explicit_draw_indices_row_by_row(self):
        documents, draws, seed = 7, 13, 1219
        indices = np.random.default_rng(seed).integers(0, documents, (draws, documents))
        expected = (indices[..., None] == np.arange(documents)).sum(axis=1)
        np.testing.assert_array_equal(bootstrap_counts(documents, draws, seed), expected)

    def test_unknown_target_stays_in_assigned_bucket_and_has_own_count(self):
        methods = ("base", "drop_v6", "drop_v0", "drop_v6_route_lock", "l9_00", "l9_01", "l9_10", "l9_11")
        targets = np.ones((N_DOCS, N_QUERIES), dtype=np.int64)
        targets[0, 0] = 0
        scores = np.zeros((N_DOCS, len(methods), N_QUERIES, 3))
        scores[:, methods.index("drop_v6"), :, 0] = 1
        scores[0, methods.index("drop_v6"), 0, 0] = 5
        archive = dict(methods=np.asarray(methods), s=scores, metric_names=np.array(["nll", "kl", "accuracy"]),
                       target_ids=targets, l6_gate_mean=np.zeros((N_DOCS, 5)), source_loops=np.array([0, 1, 2, 4, 6]),
                       route_methods=np.array(["drop_v6", "drop_v6_route_lock"]), route_loops=np.arange(6, 10),
                       route_overlap=np.zeros((N_DOCS, 2, 4, N_QUERIES)),
                       moe_relative_l2=np.zeros((N_DOCS, 2, 4, N_QUERIES)))
        _, _, rows = probe_tables([archive] * len(SEEDS), np.array([3, 3]))
        by_group = {row["group"]: row for row in rows if row["condition"] == "drop_v6" and row["seed"] == "all"}
        bucket = by_group["3"]
        self.assertEqual((bucket["n_targets"], bucket["n_unk_targets"]), (targets.size, 1))
        self.assertEqual(bucket["mean_delta_nll"], (targets.size + 4) / targets.size)
        self.assertEqual((by_group["unk"]["n_targets"], by_group["unk"]["mean_delta_nll"]), (1, 5))
        self.assertIsNone(by_group["0"]["mean_delta_nll"])
    def test_document_bootstrap_uses_three_seed_mean_before_drawing(self):
        values = np.array([[1., 10.], [2., 20.], [3., 30.]])
        counts = np.array([[2, 0], [1, 1], [0, 2]])
        rows = document_rows([({"metric": "test"}, values)], counts)
        self.assertEqual([row["mean"] for row in rows], [5.5, 11., 16.5, 11.])
        self.assertTrue(all(row["ci95_low"] is None for row in rows[:3]))
        self.assertAlmostEqual(rows[3]["ci95_low"], 2.45)
        self.assertAlmostEqual(rows[3]["ci95_high"], 19.55)

    def test_bank_uses_three_same_and_four_cross_donors_and_excludes_self(self):
        records = []
        for donor, category, loss in zip("abcdefgh", ["finance"] * 4 + ["river"] * 4,
                                         [900, -2, 1, 4, 0, 2, 4, 6], strict=True):
            records.append(dict(recipient_cue="a", recipient_category="finance", donor_cue=donor,
                                donor_category=category, m_loss=loss, native_m=0.5, native_l9_attention_mass=0.2))
        row = recipient_metrics(records)
        self.assertEqual(row["same_m_loss"], 1)
        self.assertEqual(row["cross_m_loss"], 3)
        self.assertAlmostEqual(row["same_abs_m_loss"], 7 / 3)
        self.assertEqual(row["native_m"], 0.5)

    def test_shifted_first_compares_with_same_original_target(self):
        meta = {"doc_ids": np.arange(N_DOCS), "tasks": np.array(["continuation", "summary"]),
                "boundary_offsets": np.array(OFFSETS), "policies": np.array(POLICIES),
                "metric_names": np.array(["nll", "kl", "accuracy"])}
        for offset in OFFSETS:
            positions = np.arange(257 + offset, 273)
            meta[f"target_positions{offset}"] = positions
            meta[f"query_positions{offset}"] = positions - 1
            scores = np.zeros((N_DOCS, 2, 2, len(positions), 3))
            scores[:, :, 0, :, 0] = positions - 256 + offset
            meta[f"s{offset}"] = scores
        original = {"doc_ids": np.arange(N_DOCS, 2 * N_DOCS), "tasks": meta["tasks"]}
        effects, curve = boundary_tables([meta] * 3, [original] * 3)
        picked = {row["offset"]: values[0, 0] for row, values in effects
                  if row["task"] == "all" and row["metric"] == "delta_nll_change_vs_original_same_target"}
        self.assertEqual(picked, {1: 1, 4: 4})
        for offset in OFFSETS:
            self.assertEqual([row["position"] for row, _ in curve if row["task"] == "all" and row["offset"] == offset],
                             list(range(offset + 1, 17)))


if __name__ == "__main__":
    unittest.main()
