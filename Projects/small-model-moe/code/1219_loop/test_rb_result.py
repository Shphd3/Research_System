"""Synthetic checks for the logged loss denominator and the paired windows."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rb_result import CURVE_ROWS, PANEL_ARMS, POSITIONS, SEEDS, STEPS, TRAIN_TARGETS_PER_STEP, load_run, loss_rows, paired_rows


class ReadbackResultTests(unittest.TestCase):
    def test_logged_evaluation_matches_array_and_completed_token_schedule(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            config = dict(arm="pool", seed=1213, steps=96, batch=16, eval_every=48, eval_rows=128,
                          row_tokens=256, targets_per_row=255, first_train_row=32768, eval_start=0, base_step=1024)
            info = {"config": config, "initial": {"model_sha256": "fixture"}}
            (directory / "config.json").write_text(json.dumps(info), encoding="utf-8")
            events = []
            for step in range(97):
                if step:
                    events.append(dict(event="train", step=step, tokens_seen=step * 4080,
                                       effective_tokens=4080, loss=3.0))
                if step in STEPS:
                    values = np.full((128, 255), 3.0 - step / 96, dtype=np.float32)
                    np.save(directory / f"eval_{step:06d}.npy", values)
                    events.append(dict(event="eval", step=step, tokens_seen=step * 4080,
                                       eval_targets=32640, loss=float(values.mean())))
            path = directory / "metrics.jsonl"
            path.write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
            _, _, arrays = load_run(directory, "pool", 1213)
            self.assertEqual(arrays[96].shape, (CURVE_ROWS, POSITIONS))
            self.assertEqual(TRAIN_TARGETS_PER_STEP * STEPS[-1], 391680)
            events[-1]["loss"] += 0.1
            path.write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "logged evaluation loss"):
                load_run(directory, "pool", 1213)

    def test_window_denominators_and_document_pairing(self):
        n_seeds, n_rows = len(SEEDS), 2
        panel = {arm: np.zeros((n_seeds, n_rows, POSITIONS)) for arm in PANEL_ARMS}
        panel["aligned"][:, :, :128] = 12
        panel["aligned"][:, :, 128:144] = [[1, 9], [2, 12], [3, 15]][0:3] if False else 0
        panel["aligned"][:, :, 128:144] = np.array([[1, 9], [2, 12], [3, 15]])[..., None]
        panel["aligned"][:, :, 144:] = 5
        panel["shift"] = panel["aligned"] + 4
        rows = list(loss_rows(panel["aligned"], {"arm": "aligned"}))
        counts = {row["window"]: row["n_targets"] for row in rows if row["seed"] == "all"}
        self.assertEqual(counts, {"all": 510, "prefix": 256, "suffix": 254, "first16": 32, "later": 222})
        draws = np.array([[0, 0], [0, 1], [1, 1]])
        contrasts = list(paired_rows(panel, draws))
        first = [row for row in contrasts if row["contrast"] == "aligned-pool" and row["window"] == "first16"]
        self.assertEqual([row["mean_delta_nll"] for row in first], [5, 7, 9, 7])
        self.assertTrue(all(row["ci95_low"] is None for row in first[:-1]))
        np.testing.assert_allclose([first[-1]["ci95_low"], first[-1]["ci95_high"]], [2.25, 11.75])
        shift = next(row for row in contrasts if row["contrast"] == "shift-aligned" and row["window"] == "all"
                     and row["seed"] == "all")
        self.assertEqual((shift["mean_delta_nll"], shift["ci95_low"], shift["ci95_high"]), (4, 4, 4))


if __name__ == "__main__":
    unittest.main()
