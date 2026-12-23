"""P0 synthetic fixtures. No model inference."""
import itertools
import unittest

import numpy as np
import stats


def fixture():
    combos = list(itertools.product(range(96), range(2), (1, 2, 3), *[range(2)] * 4))
    np.random.default_rng(123).shuffle(combos)
    return [dict(id=i, g=g, style=s, k=k, ask=q, a=a, b=b, c=c, labels=[4, 6],
                 ans=(q + sum([a, b, c][-k:])) % 2)
            for i, (g, s, k, q, a, b, c) in enumerate(combos)]


ROWS = fixture()
TRUTH = np.array([r['ans'] for r in ROWS])


def evaluate(pred):
    logits = np.column_stack((1 - pred, pred))
    return stats.score(ROWS, logits, np.ones(stats.N) * 3)


class TestP0(unittest.TestCase):
    def test_perfect(self):
        res = evaluate(TRUTH)
        for key, cell in res['cells'].items():
            self.assertTrue(cell['passed'])
            self.assertEqual(cell['accuracy']['num'], 1536)
            self.assertEqual(cell['margin']['lo95'], 1)
            self.assertEqual(cell['nll']['hi95'], 3)
            for name, edge in cell['edges'].items():
                self.assertEqual(edge['active'], name in 'abc'[-int(key[-1]):])
                self.assertEqual(edge['both_correct']['num'], 768)
                self.assertEqual(edge['flip_rate']['mean'], float(edge['active']))
        self.assertTrue(res['depths']['3']['eligible'])

    def test_random(self):
        res = evaluate(np.random.default_rng(1220).integers(2, size=stats.N))
        for cell in res['cells'].values():
            self.assertFalse(cell['passed'])
            self.assertLess(abs(cell['accuracy']['mean'] - .5), .05)

    def test_constant_or_ties(self):
        for choice in (0, 1, .5):
            res = evaluate(np.full(stats.N, choice))
            for cell in res['cells'].values():
                self.assertFalse(cell['passed'])
                self.assertEqual(cell['accuracy']['mean'], 0 if choice == .5 else .5)
                self.assertEqual(cell['tie_rate']['mean'], float(choice == .5))
                self.assertEqual(cell['edges']['c']['flip_rate']['mean'], 0)
                self.assertEqual(cell['edges']['c']['both_correct']['mean'], 0)

    def test_last_edge_shortcut(self):
        res = evaluate(np.array([r['ask'] ^ r['c'] for r in ROWS]))
        self.assertTrue(res['depths']['1']['eligible'])
        for k in [2, 3]:
            self.assertFalse(res['depths'][str(k)]['passed'])
            cell = res['cells'][f'style1_k{k}']
            self.assertEqual(cell['edges']['b']['both_correct']['mean'], 0)
            self.assertEqual(cell['edges']['c']['flip_rate']['mean'], 1)
            self.assertEqual(cell['edges']['c']['both_correct']['lo95'], .5)

    def test_cluster_and_eligibility(self):
        # Entire groups fail together in just one wording of the two-link condition.
        bad = np.array([r['g'] < 48 and r['style'] == 0 and r['k'] == 2 for r in ROWS])
        res = evaluate(TRUTH ^ bad)
        rng = np.random.default_rng(122014)
        ref = (rng.integers(96, size=(10_000, 96)) >= 48).mean(axis=1)
        self.assertEqual(res['cells']['style0_k2']['accuracy']['lo95'], np.quantile(ref, .025))
        self.assertTrue(res['cells']['style1_k2']['passed'])
        self.assertFalse(res['depths']['2']['passed'])
        self.assertTrue(res['depths']['3']['passed'])
        self.assertFalse(res['depths']['3']['eligible'])

    def test_invalid_design(self):
        for row in (dict(ROWS[1], id=0), dict(ROWS[0], ans=1-TRUTH[0])):
            with self.assertRaises(ValueError):
                stats.index_panel([row] + ROWS[1:])


if __name__ == '__main__':
    unittest.main()
