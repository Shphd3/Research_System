"""Standard-library tests of training evidence, paired signs, and SVG layout."""

import json
from pathlib import Path
import tempfile
import unittest
from xml.etree import ElementTree

from micro_results import ARMS, EVAL_STEPS, EVAL_TARGETS, SEEDS, STEPS, TOKENS_PER_STEP, load_panel, result_rows, validation_svg


def write_fixture(root, arm, seed):
    directory = root / "train" / f"{arm}_{seed}"
    directory.mkdir(parents=True)
    info = {"config": {"arm": arm, "seed": seed, "steps": 128, "batch": 16, "eval_every": 32,
                       "eval_rows": 128, "targets_per_row": 511},
            "initial": {"model_sha256": f"same-weights-{seed}"}}
    (directory / "config.json").write_text(json.dumps(info), encoding="utf-8")
    rows = []
    effects = {"v6": (0, 0, 0), "ends": (0.125, 0.25, 0.375), "latest": (0.5, 0.25, 0.75)}
    for step in range(STEPS + 1):
        coordinates = {"step": step, "tokens_seen": step * 8176}
        if step:
            rows.append(dict(event="train", effective_tokens=8176, loss=8.0, **coordinates))
        if step in EVAL_STEPS:
            loss = 8.0 - step / 128 + effects[arm][SEEDS.index(seed)]
            rows.append(dict(event="eval", eval_targets=65408, loss=loss, **coordinates))
    path = directory / "metrics.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
    return directory


class MicroResultsTests(unittest.TestCase):
    def test_panel_requires_realized_counts_and_matching_initial_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {(arm, seed): write_fixture(root, arm, seed) for arm in ARMS for seed in SEEDS}
            panel = load_panel(root)
            self.assertEqual(len(panel), 9)
            self.assertEqual(panel["v6", 1213][128]["tokens_seen"], 1046528)
            path = paths["ends", 1213] / "config.json"
            original = path.read_text(encoding="utf-8")
            info = json.loads(original)
            info["initial"]["model_sha256"] = "different"
            path.write_text(json.dumps(info), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "model_sha256"):
                load_panel(root)
            path.write_text(original, encoding="utf-8")
            metrics = paths["latest", 1215] / "metrics.jsonl"
            rows = [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines()]
            rows[-1]["eval_targets"] -= 1
            metrics.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "target count"):
                load_panel(root)

    def test_paired_directions_and_svg_series(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for arm in ARMS:
                for seed in SEEDS:
                    write_fixture(root, arm, seed)
            evaluations, contrasts = result_rows(load_panel(root))
        self.assertEqual(len(evaluations), 60)
        self.assertEqual(len(contrasts), 60)
        final = {(r["arm"], r["reference"], r["seed"]): r["delta_nll"] for r in contrasts if r["step"] == STEPS}
        self.assertAlmostEqual(final["ends", "v6", "all"], 0.25)
        self.assertAlmostEqual(final["latest", "v6", "all"], 0.5)
        self.assertAlmostEqual(final["latest", "ends", "all"], 0.25)
        self.assertEqual(final["latest", "ends", 1214], 0)
        self.assertTrue(all(row["tokens_seen"] == row["step"] * TOKENS_PER_STEP
                            and row["eval_targets"] == EVAL_TARGETS for row in contrasts))
        svg = ElementTree.fromstring(validation_svg(evaluations, contrasts))
        ns = {"svg": "http://www.w3.org/2000/svg"}
        self.assertEqual(svg.attrib["viewBox"], "0 0 940 478")
        for name, count in (("micro-absolute", 3), ("micro-relative", 2)):
            group = svg.find(f"svg:g[@id='{name}']", ns)
            self.assertEqual(len(group.findall("svg:g/svg:polyline", ns)), count)
        self.assertIsNotNone(svg.find("svg:g[@id='micro-relative']/svg:line[@stroke='#7b899b'][@stroke-width='1.8']", ns))
        self.assertTrue(all(int(label.attrib["font-size"]) >= 18 for label in svg.findall(".//svg:text", ns)))


if __name__ == "__main__":
    unittest.main()
