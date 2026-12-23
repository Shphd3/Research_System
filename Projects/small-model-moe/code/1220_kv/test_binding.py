import re
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from binding import ARMS, PanelTokenizer, build_panels, cue_attention, cue_swap, groups, measure
from model import build_model, model_config, native_sdpa
from value_quant import make_plan


class WordTokenizer:
    def __init__(self):
        self.vocab = {}

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError('Unexpected special tokens')
        matches = list(re.finditer(r'[A-Za-z]+|[^\w\s]', text))
        ids = [self.vocab.setdefault(match.group(), 3 + len(self.vocab)) for match in matches]
        return SimpleNamespace(ids=ids, offsets=[match.span() for match in matches])


class BindingTests(unittest.TestCase):
    def test_panel_counterbalances_without_appending_the_answer(self):
        people, colors = groups()
        self.assertEqual(people.shape, (72, 2))
        self.assertEqual(colors.shape, (72, 2))
        for round_names in people.reshape(4, 36):
            self.assertEqual(len(set(round_names)), 36)
        for round_colors in colors.reshape(12, 12):
            self.assertEqual(len(set(round_colors)), 12)

        remap = np.arange(200, dtype=np.uint16) + 100
        panels = build_panels({160: PanelTokenizer(WordTokenizer(), remap), 384: PanelTokenizer(WordTokenizer())})
        for size, panel in panels.items():
            for name in ('short', 'long'):
                ids, i, j = panel[name], panel[f'{name}_i'], panel[f'{name}_j']
                self.assertEqual(ids.shape[:2], (72, 4))
                np.testing.assert_array_equal(np.take_along_axis(ids, i[..., None], axis=-1)[..., 0], panel['a'])
                np.testing.assert_array_equal(np.take_along_axis(ids, j[..., None], axis=-1)[..., 0], panel['b'])
                np.testing.assert_array_equal(i[:, :2], i[:, 2:])
                np.testing.assert_array_equal(j[:, :2], j[:, 2:])
                np.testing.assert_array_equal(panel['asked'][:, :2], panel['asked'][:, 2:])
                np.testing.assert_array_equal(panel['correct_is_b'][0], [False, True, True, False])
                self.assertTrue(np.all(ids[:, :, -1] != panel['a']))
                self.assertTrue(np.all(ids[:, :, -1] != panel['b']))
                for text, query in zip(panel[f'{name}_text'].flat, panel['asked'].flat, strict=True):
                    self.assertTrue(text.endswith(f'\nThe color for {query} is'))
                if size == 160:
                    self.assertTrue(np.all(ids[:, :, 0] == remap[2]))
                if name == 'long':
                    self.assertTrue(np.all(ids.shape[-1] - 1 - np.maximum(i, j) > 256))
                    self.assertLessEqual(ids.shape[-1], 511)

    def test_donor_intervention_is_confined_to_slots_and_respects_causality(self):
        rng = torch.Generator().manual_seed(27)
        q = torch.randn(4, 4, 6, 2, generator=rng)
        k = torch.randn(4, 2, 6, 2, generator=rng)
        values = torch.randn(4, 2, 6, 4, generator=rng)
        positions = torch.tensor([[2, 4]] * 4)
        donor = torch.tensor([2, 3, 0, 1])
        actual_k, actual_v = cue_swap(k, values, positions, donor, 'KF', 2)
        expected_k, expected_v = k.clone(), values.clone()
        for row, source in enumerate(donor.tolist()):
            for pos in (2, 4):
                expected_k[row, :, pos] = k[source, :, pos]
                expected_v[row, :, pos, 2:] = values[source, :, pos, 2:]
        torch.testing.assert_close(actual_k, expected_k, rtol=0, atol=0)
        torch.testing.assert_close(actual_v, expected_v, rtol=0, atol=0)
        before = native_sdpa(q, k, values, None)
        after = native_sdpa(q, actual_k, actual_v, None)
        torch.testing.assert_close(after[..., :2, :], before[..., :2, :], rtol=0, atol=0)
        self.assertFalse(torch.allclose(after[..., -1, :], before[..., -1, :]))

        repeated = k.repeat_interleave(2, dim=1)
        scores = (q[:, :, -1:, :] @ repeated.transpose(-1, -2)).squeeze(-2) / (2 ** 0.5)
        torch.testing.assert_close(cue_attention(q, k, positions), scores.softmax(-1)[..., [2, 4]])

    def test_model_measure_keeps_query_and_color_tokens_and_restores_hook(self):
        cfg = model_config('v6')
        cfg.update(vocab=19, seq=8, d_model=16, n_heads=4, n_kv_heads=2, head_dim=8,
                   n_routed=2, d_expert=8, top_k=1, d_shared=4, og_rank=2, swa_window=3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(84)
            net = build_model('v6', cfg).eval()
        ids = torch.tensor([[1, 2, 7, 3, 8, 2, 4], [1, 2, 7, 3, 8, 3, 4],
                            [1, 3, 7, 2, 8, 2, 4], [1, 3, 7, 2, 8, 3, 4]])
        positions = torch.tensor([[2, 4]] * 4)
        source = torch.eye(16, dtype=torch.float64).repeat(2, 1, 1)
        stats = {write: {'source': source} for write in (4, 6)}
        plans = {mode: make_plan(stats, mode, 3) for mode in ('direct', 'matrix')}

        def passthrough(loop, q, k, v, mask, window, native):
            return native(q, k, v, mask)

        net.attention_transform = passthrough
        actual = measure(net, ids, positions, torch.full((4,), 7), torch.full((4,), 8),
                         torch.tensor([False, True, True, False]), plans)
        self.assertEqual(actual['margin'].shape, (4, len(ARMS)))
        self.assertEqual(actual['ai'].shape, (4, 4))
        torch.testing.assert_close(actual['v0_max_error'], torch.zeros(4), rtol=0, atol=0)
        torch.testing.assert_close(actual['margin'][:, 4], actual['margin'][:, 0], rtol=0, atol=0)
        torch.testing.assert_close(actual['correct_prob'][:, 4], actual['correct_prob'][:, 0], rtol=0, atol=0)
        self.assertIs(net.attention_transform, passthrough)


if __name__ == '__main__':
    unittest.main()
