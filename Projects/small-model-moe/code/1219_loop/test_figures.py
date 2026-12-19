"""Mock-only tests for figure data selection and SVG coordinates."""

from pathlib import Path
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np

from figures import (
    ALLOCATIONS, architecture_figure, boundary_data, boundary_figure, layer_data, number,
    policy_data, policy_figure, scale, tick_range,
)


class FigureTests(unittest.TestCase):
    def test_axes_map_endpoints_and_keep_negative_and_positive_values(self):
        self.assertEqual(scale(-0.4, (-0.4, 0.4), (320, 100)), 320)
        self.assertEqual(scale(0, (-0.4, 0.4), (320, 100)), 210)
        self.assertEqual(scale(0.4, (-0.4, 0.4), (320, 100)), 100)
        ticks = tick_range([-0.395, 0.317])
        self.assertLess(ticks[0], -0.395)
        self.assertGreater(ticks[-1], 0.317)
        self.assertIn(0, ticks)
        self.assertEqual(number(-0.066, 3), "−0.066")

    def test_policy_selects_only_hold_full_all_nll(self):
        rows = [dict(panel="hold", arm=arm, reference="full", window="all", metric="NLL",
                     mean=str(0.01 * (i + 1)), low="0", high="0.14")
                for i, (arm, _, _) in enumerate(ALLOCATIONS)]
        decoys = [{**rows[0], key: value, "mean": "8"} for key, value in (
            ("panel", "orig"), ("reference", "none"), ("window", "first"), ("metric", "KL"))]
        selected = policy_data([*decoys, *reversed(rows)])
        self.assertEqual([row[0] for row in selected], ["Early", "Late", "Uniform", "Middle"])
        np.testing.assert_allclose([row[2] for row in selected], [0.01, 0.02, 0.03, 0.04])
        self.assertEqual(selected[-1][1], (24, 68, 160, 160, 68, 24))
        self.assertIn("0.0400", policy_figure(selected).render())

    def test_boundary_compares_identical_targets_across_offsets(self):
        data = {"policies": np.array(["protect_up", "protect_down"]),
                "metric_names": np.array(["kl", "nll", "accuracy"]), "boundary_offsets": np.array([0, 1, 4])}
        for offset in (0, 1, 4):
            positions = np.arange(257 + offset, 273)
            data[f"target_positions{offset}"] = positions
            scores = np.full((2, 2, 2, len(positions), 3), 99.0)
            scores[:, :, 0, :, 1] = 1.0
            scores[:, :, 1, :, 1] = 1.0 + positions - 256 - offset * 0.1
            data[f"s{offset}"] = scores
        with patch("figures.load_seeds", return_value=[data] * 3):
            native, pairs = boundary_data(Path("."))
        np.testing.assert_allclose(native, np.arange(1, 17))
        np.testing.assert_allclose(pairs, [(2, 2, 1.9), (5, 5, 4.6)])

    def test_boundary_first_label_clears_the_column_and_grid(self):
        native = np.array([-0.395, 0.317, *([0.05] * 14)])
        pairs = [(2, 0.317, 0.249), (5, 0.047, -0.066)]
        svg = ElementTree.fromstring(boundary_figure(native, pairs).render())
        ns = {"svg": "http://www.w3.org/2000/svg"}
        labels = {node.text: node for node in svg.findall("svg:text", ns)}
        first = labels["−0.395"]
        self.assertEqual(first.attrib["text-anchor"], "start")
        self.assertGreater(float(first.attrib["x"]), 132 + 12)
        grid_rows = [float(line.attrib["y1"]) for line in svg.findall("svg:line", ns)
                     if line.attrib["x1"] == "107" and line.attrib["x2"] == "887"]
        self.assertGreaterEqual(min(abs(float(first.attrib["y"]) - row) for row in grid_rows),
                                int(first.attrib["font-size"]))
        self.assertIn("Loss with early priority − loss with late priority (nats per token)", labels)

    def test_layer_geometry_selects_v_and_labeled_metrics(self):
        names = ["full"] + [f"one{loop}{suffix}" for suffix in ("", "_v") for loop in range(1, 7)]
        names.reverse()
        scores = np.zeros((2, 2, len(names), 16, 3))
        scores[:, :, names.index("full"), :, 1] = 2
        geom = np.full((2, 2, 6, 2, 3), 99.0)
        for loop in range(1, 7):
            scores[:, :, names.index(f"one{loop}"), :, 1] = 2 + loop
            scores[:, :, names.index(f"one{loop}_v"), :, 1] = 2 + loop / 10
            geom[:, :, loop - 1, 0, 2] = loop / 10
            geom[:, :, loop - 1, 0, 0] = -loop / 20
        data = dict(s=scores, methods=np.array(names), metric_names=np.array(["kl", "nll", "accuracy"]),
                    geometry=geom, geometry_tensors=np.array(["V", "K"]),
                    geometry_metrics=np.array(["offset128_cos", "centered_rank", "adjacent_cos"]))
        with patch("figures.load_seeds", return_value=[data] * 3):
            effects, cosines = layer_data(Path("."))
        loops = np.arange(1, 7)
        np.testing.assert_allclose(effects, [loops, loops / 10])
        np.testing.assert_allclose(cosines, [loops / 10, -loops / 20])

    def test_architecture_is_standalone_and_ids_are_prefixed(self):
        text = architecture_figure().render()
        svg = ElementTree.fromstring(text)
        self.assertEqual(svg.attrib["viewBox"], "0 0 940 861")
        ids = [node.attrib["id"] for node in svg.iter() if "id" in node.attrib]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(identifier.startswith("architecture-") for identifier in ids))
        self.assertTrue(all(int(node.attrib["font-size"]) >= 18
                            for node in svg.iter() if "font-size" in node.attrib))
        self.assertFalse(text.startswith("<?xml"))
        self.assertNotIn("<style", text)


if __name__ == "__main__":
    unittest.main()
