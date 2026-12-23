"""Synthetic CPU checks of lexical isolation, endpoints and factorial effects."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import lexical_switch as lexical
import score_contrast as contrast
import switch_uptake as switch


class LexicalSwitchTest(unittest.TestCase):
    def test_mask_map(self):
        self.assertEqual(lexical.FROZEN_MASKS, {0: 0, 3: 1, 4: 2, 7: 3, 8: 28, 11: 29, 12: 30, 15: 31})
        self.assertEqual(lexical.SCORED_MASKS, (0, 15, 1, 2, 5, 6, 9, 10, 13, 14))

    def test_untie_preserves_values_and_strict_load_isolates_both_roles(self):
        model = nn.Module()
        model.emb = nn.Embedding(3, 2)
        model.head = nn.Linear(2, 3, bias=False)
        model.head.weight = model.emb.weight
        model.register_buffer('other', torch.tensor([4.]))
        old = model.state_dict()
        changed = old['emb.weight'] + 2
        new = dict(old, **{'emb.weight': changed, 'head.weight': changed, 'other': torch.ones(1)})
        groups = lexical.lexical_groups(switch.check_states(old, new, model.state_dict()))
        original = {key: value.clone() for key, value in old.items()}
        lexical.untie_for_eval(model)
        self.assertFalse(model.training)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        self.assertNotEqual(model.emb.weight.data_ptr(), model.head.weight.data_ptr())
        for key, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, original[key], rtol=0., atol=0.)
        # Freeze a separate CPU checkpoint: old above still references the live embedding.
        old = original
        for mask, expected_i, expected_o in ((1, changed, old['head.weight']), (2, old['emb.weight'], changed)):
            model.load_state_dict(lexical.mixed_state(mask, groups, old, new), strict=True)
            torch.testing.assert_close(model.emb.weight, expected_i, rtol=0., atol=0.)
            torch.testing.assert_close(model.head.weight, expected_o, rtol=0., atol=0.)

    def test_known_game_and_four_setting_interactions(self):
        effect = np.array([[[-2., -1., -1.], [0., 0., 0.]]])
        values = []
        for mask in range(16):
            i, o, e, g = (int(bool(mask & bit)) for bit in lexical.BITS.values())
            values.append(10 + effect * (i + 2 * o + e + 4 * o * e + 8 * i * e * g))
        total, groups, contrasts = lexical.attributions(values)
        np.testing.assert_allclose(total, 16 * effect)
        for name, value in dict(I=1+8/3, O=4, E=3+8/3, G=8/3).items():
            np.testing.assert_allclose(groups[name]['shapley'], value * effect)
        np.testing.assert_allclose(groups['O']['alone'], 2 * effect)
        np.testing.assert_allclose(groups['O']['removal'], 6 * effect)
        np.testing.assert_allclose(contrasts['O_minus_I'], (4 - 1 - 8/3) * effect)
        for name in ('E_and_O', 'E_and_I'):
            np.testing.assert_allclose(contrasts[name], 4 * effect)
        panel = dict(y=np.array([41]), bucket=np.array([2]))
        report = lexical.summarize(np.stack(values), panel, 2)
        self.assertEqual(report['contrasts']['E_and_O']['A_minus_B']['ce']['mean'], -8.)
        self.assertIsNone(lexical.summarize(np.stack(values), panel, 3)['total']['A_minus_B']['ce']['mean'])

    def test_game_reuses_frozen_endpoints_and_rejects_mismatch(self):
        base_groups = dict(H=list(switch.TIED), E=['ffn.w2'], R=[], S=[], M=[])
        frozen = dict(groups=base_groups, parent_sha256='parent', after_sha256='after', train_file={}, train_sha256='train',
                      bucket_sha256='buckets', panel_sha256={}, mode=switch.MODE, pairs=dict.fromkeys(contrast.GAPS, 1),
                      batch=contrast.BATCH, prefix=contrast.TEST_PREFIX, autocast='bfloat16')
        manifest = dict(frozen, groups=lexical.lexical_groups(base_groups), bits=lexical.BITS,
                        frozen_manifest_sha256='frozen', frozen_masks={str(k): v for k, v in lexical.FROZEN_MASKS.items()},
                        masks={str(mask): {} for mask in lexical.SCORED_MASKS}, endpoint_atol=switch.ENDPOINT_ATOL,
                        endpoint_checks={str(mask): dict.fromkeys(lexical.FIELDS, 0.) for mask in (0, 15)})

        def data(value):
            return {gap: np.full((1, 2, 3), value, dtype=np.float64) for gap in contrast.GAPS}

        tied = {mask: data(mask) for mask in lexical.FROZEN_MASKS.values()}
        measured = {mask: data(100 + mask) for mask in lexical.MIXED_MASKS}
        measured.update({0: data(0), 15: data(31)})
        with patch.object(switch, 'load_mask', side_effect=lambda path, mask, receipt, counts: measured[mask]):
            game = lexical.load_game(SimpleNamespace(), manifest, frozen, 'frozen', tied)
            self.assertIs(game[0], tied[0])
            self.assertIs(game[15], tied[31])
            self.assertIs(game[3], tied[1])
            self.assertIs(game[1], measured[1])
            with self.assertRaisesRegex(ValueError, 'manifest'):
                lexical.load_game(SimpleNamespace(), manifest, frozen, 'different', tied)
            measured[15]['gap1'][0, 1, 2] += 2e-5
            with self.assertRaisesRegex(AssertionError, 'gap1_within_ce'):
                lexical.load_game(SimpleNamespace(), manifest, frozen, 'frozen', tied)


if __name__ == '__main__':
    unittest.main()
