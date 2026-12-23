"""CPU checks for the forward substitution, paired sampler and checkpoint."""

import hashlib
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from runner import (
    Arm, STEPS, Sampler, digest, equal_tree, latest_class, learning_rate,
    load_checkpoint, save_checkpoint, token_counts, verify_smoke_tensorboard,
)


class Example(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = torch.nn.Parameter(torch.tensor([0.25, 0.75]))

    def forward(self, v0, vt):
        v_slots = [v0, vt]
        M = len(v_slots)
        sw = self.gate
        v_fused = sum(sw[..., s:s + 1] * v_slots[s] for s in range(M))
        return torch.cat((v0, v_fused))


class RunnerTests(unittest.TestCase):
    def test_digest_small_binary_file(self):
        data = b'first batch\x00\xff\n'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sample.bin'
            path.write_bytes(data)
            self.assertEqual(digest(path), hashlib.sha256(data).hexdigest())

    def test_first_update_tensorboard_readback(self):
        from torch.utils.tensorboard import SummaryWriter

        record = dict(step=1, tokens_seen=130944, effective_tokens=130944, loss=10.123456789, lr=3e-6)
        entries = (
            ('tokens/train_lm_loss', record['loss'], 130944),
            ('tokens/train_total_loss', record['loss'], 130944),
            ('progress/optimizer_step', 1, 130944),
            ('updates/train_lm_loss', record['loss'], 1),
            ('updates/learning_rate', 3e-6, 1),
            ('progress/tokens_seen', 130944, 1),
            ('progress/effective_tokens_per_update', 130944, 1),
        )
        with tempfile.TemporaryDirectory() as directory:
            with SummaryWriter(directory) as writer:
                for tag, value, coordinate in entries:
                    writer.add_scalar(tag, value, coordinate)
                writer.flush()
                verify_smoke_tensorboard(directory, record)
                with self.assertRaisesRegex(RuntimeError, 'coordinate'):
                    verify_smoke_tensorboard(directory, dict(record, tokens_seen=131072))

    def test_schedule_and_target_counts(self):
        cfg = dict(warmup=200, steps=STEPS, lr=6e-4)
        self.assertAlmostEqual(learning_rate(cfg, 1), 3e-6)
        self.assertAlmostEqual(learning_rate(cfg, 200), 6e-4)
        self.assertAlmostEqual(learning_rate(cfg, 201), 6e-4)
        middle = 201 + (STEPS - 200) // 2
        self.assertAlmostEqual(learning_rate(cfg, middle), 0.55 * cfg['lr'])
        expected = cfg['lr'] * (0.1 + 0.45 * (1 - math.cos(math.pi / (STEPS - 200))))
        self.assertAlmostEqual(learning_rate(cfg, STEPS), expected, places=14)
        self.assertEqual(token_counts(128, 1024), (130944, 131072))

    def test_runtime_override_retains_raw_branch_and_parameter_table(self):
        full, latest = Example(), latest_class(Example)()
        equal_tree(latest.state_dict(), full.state_dict())
        v0, vt = torch.tensor([2.0]), torch.tensor([6.0])
        torch.testing.assert_close(full(v0, vt), torch.tensor([2.0, 5.0]))
        torch.testing.assert_close(latest(v0, vt), torch.tensor([2.0, 6.0]))

    def test_rollover_and_checkpoint_restore(self):
        sampler = Sampler(n_rows=19, micro_batch=8, seed=42)
        reference = np.random.default_rng(42)
        first_perm, second_perm = reference.permutation(19), reference.permutation(19)
        np.testing.assert_array_equal(sampler.next_update(2), first_perm[:16].reshape(2, 8))

        model = torch.nn.Linear(2, 2)
        adam = torch.optim.AdamW([model.bias])
        arm = Arm(model, adam, SimpleNamespace(bufs=[torch.ones_like(model.weight)]),
                  {'cpu': torch.get_rng_state(), 'cuda': torch.arange(4, dtype=torch.uint8)})
        model(torch.ones(1, 2)).sum().backward()
        adam.step()
        payload = dict(step=1, sampler=sampler.state_dict(), arms={name: arm.state_dict() for name in ('full', 'latest')})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pt'
            save_checkpoint(path, payload, verify=True)
            snapshot = hashlib.sha256(path.read_bytes()).digest()
            loaded = load_checkpoint(path)
            restored = Sampler(n_rows=19, micro_batch=8, seed=0)
            restored.load_state_dict(loaded['sampler'])
            expected = np.stack((second_perm[:8], second_perm[8:16]))
            np.testing.assert_array_equal(restored.next_update(2), expected)
            np.testing.assert_array_equal(sampler.next_update(2), expected)
            np.testing.assert_array_equal(restored.next_update(3), sampler.next_update(3))
            recovered = torch.nn.Linear(2, 2)
            other = Arm(recovered, torch.optim.AdamW([recovered.bias]),
                        SimpleNamespace(bufs=[torch.zeros_like(recovered.weight)]), {})
            other.load_state_dict(loaded['arms']['full'])
            equal_tree(other.state_dict(), arm.state_dict())
            self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), snapshot)


if __name__ == '__main__':
    unittest.main()
