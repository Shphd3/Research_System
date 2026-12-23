"""Small CPU checks for V6 source selection and joint sharing."""

import unittest

import torch

from grain import compress
from model import build_model, model_config
from policy_slots import WRITES, joint, slots


class FusionToy:
    def __init__(self):
        self.fusion_transform = None

    def __call__(self, ids):
        raw_slots = tuple(ids.new_tensor([float(w)]) for w in WRITES)
        reads = []
        for count, loop in enumerate(WRITES[1:], start=2):
            raw = raw_slots[:count]
            gates = ids.new_tensor([1, 2, 3, 4, 5])[:count]
            gates = gates / gates.sum()
            fused = (gates.unsqueeze(-1) * torch.stack(raw)).sum(dim=0)
            changed = self.fusion_transform(loop, raw[0], raw, gates, fused)
            reads.append(torch.stack((raw[0], changed)))
        return torch.stack(reads).squeeze(-1)


class PolicySlotsTests(unittest.TestCase):
    def test_source_selection_renormalizes_only_eligible_writes(self):
        net = FusionToy()
        net.fusion_transform = original = object()
        cases = {
            0: [1, 8 / 5, 24 / 9, 54 / 14],
            1: [2 / 3, 6 / 4, 22 / 8, 52 / 13],
            2: [2 / 3, 8 / 6, 18 / 7, 48 / 12],
            4: [2 / 3, 8 / 6, 24 / 10, 38 / 11],
            'two': [2 / 3, 6 / 4, 16 / 5, 30 / 6],
            'current': [1, 2, 4, 6],
        }
        for drop, values in cases.items():
            with self.subTest(drop=drop):
                output = slots(net, torch.empty(()), drop)
                torch.testing.assert_close(output[:, 0], torch.zeros(4))
                torch.testing.assert_close(output[:, 1], torch.tensor(values, dtype=output.dtype))
                self.assertIs(net.fusion_transform, original)

    def test_fusion_hook_is_restored_after_failure(self):
        class FailingToy(FusionToy):
            def __call__(self, ids):
                raise RuntimeError('forward failed')

        net = FailingToy()
        net.fusion_transform = original = object()
        with self.assertRaisesRegex(RuntimeError, 'forward failed'):
            slots(net, torch.empty(()), 0)
        self.assertIs(net.fusion_transform, original)

    def test_joint_matches_grain_and_preserves_prefix(self):
        cfg = dict(model_config('v6'), vocab=17, seq=8, d_model=8, n_heads=2,
                   n_kv_heads=1, head_dim=4, n_routed=4, d_expert=8,
                   d_shared=4, og_rank=2, swa_window=4)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1219)
            net = build_model('v6', cfg).eval()
        with torch.no_grad():
            net.raw_scale.fill_(1)
        ids = torch.tensor([[1, 3, 5, 7, 9, 11]])
        native = net(ids)
        torch.testing.assert_close(joint(net, ids, 4, {}), native, rtol=0, atol=0)
        for write, side, n in ((0, 'V', 4), (2, 'K', 2), (4, 'V', 4), (6, 'K', 0)):
            with self.subTest(write=write, side=side, n=n):
                torch.testing.assert_close(joint(net, ids, 4, {(write, side): n}),
                                           compress(net, ids, 4, write, side, n), rtol=0, atol=0)
        plan = {(6, 'K'): 4, (6, 'V'): 4}
        combined = joint(net, ids, 4, plan)
        torch.testing.assert_close(combined, compress(net, ids, 4, 6, 'KV', 4), rtol=0, atol=0)
        across_writes = joint(net, ids, 4, {**plan, (0, 'V'): 4})
        torch.testing.assert_close(across_writes[:, :4], native[:, :4])
        self.assertFalse(torch.equal(across_writes[:, 4:], combined[:, 4:]))
        self.assertIsNone(net.attention_transform)


if __name__ == '__main__':
    unittest.main()
