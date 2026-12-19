"""CPU checks for author initialization, replay and stream boundaries."""

import hashlib
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hrj_train import LR, SEQ, SPLIT_COUNTS, STEPS, learning_rate, read_split, stream_batch, validation_batches
from replay import AuthorLoop, forward_rounds


class ReferenceBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(512)
        self.qkv = nn.Linear(512, 1536, bias=False)
        self.out = nn.Linear(512, 512, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 2048, bias=False),
                                nn.GELU(), nn.Linear(2048, 512, bias=False))


class ReferenceModel(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.emb = nn.Embedding(8192, 512)
        self.lm = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 8192, bias=False))
        self.blocks = nn.ModuleList([ReferenceBlock() for _ in range(1 if kind == "loop" else 6)])
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=.02)
        for block in self.blocks:
            for weight in (block.out.weight, block.ff[-1].weight):
                weight.data.div_(math.sqrt(12))
        angles = torch.outer(torch.arange(512).float(), 10000 ** (-torch.arange(0, 64, 2).float() / 64))
        self.register_buffer("c", angles.cos(), persistent=False)
        self.register_buffer("s", angles.sin(), persistent=False)

    def forward(self, ids):
        hidden = self.emb(ids)
        length = ids.shape[1]
        def rotate(tensor):
            a, b = tensor[..., ::2], tensor[..., 1::2]
            return torch.stack((a * self.c[:length] - b * self.s[:length],
                                b * self.c[:length] + a * self.s[:length]), -1).flatten(-2)
        for step in range(6):
            block = self.blocks[step % len(self.blocks)]
            q, k, v = [x.view(len(ids), length, 8, 64).transpose(1, 2)
                       for x in block.qkv(block.ln(hidden)).chunk(3, -1)]
            attn = F.scaled_dot_product_attention(rotate(q), rotate(k), v, is_causal=True)
            hidden = hidden + block.out(attn.transpose(1, 2).flatten(-2))
            hidden = hidden + block.ff(hidden)
        return self.lm(hidden)


class AuthorTrainingTests(unittest.TestCase):
    @torch.inference_mode()
    def test_author_init_and_native_replay_match_reference_for_both_kinds(self):
        ids = torch.tensor([[4, 8, 1]])
        for kind in ("loop", "stack"):
            with self.subTest(kind=kind):
                torch.manual_seed(1213)
                reference = ReferenceModel(kind).eval()
                expected_rng = torch.get_rng_state()
                torch.manual_seed(1213)
                actual = AuthorLoop(kind).eval()
                torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
                self.assertEqual(list(actual.state_dict()), list(reference.state_dict()))
                for key, value in reference.state_dict().items():
                    torch.testing.assert_close(actual.state_dict()[key], value, rtol=0, atol=0)
                self.assertIsNot(actual.emb.weight, actual.lm[-1].weight)
                expected = reference(ids)
                torch.testing.assert_close(actual(ids), expected, rtol=0, atol=0)
                replayed = forward_rounds(actual, ids, 0, lambda _i, q, k, v:
                                          F.scaled_dot_product_attention(q, k, v, is_causal=True))
                torch.testing.assert_close(replayed, expected, rtol=0, atol=0)

    def test_stream_uses_cross_row_targets_and_rejects_overrun(self):
        original = np.arange(3 * SEQ + 1, dtype=np.uint16)
        inputs, targets = stream_batch(original, SEQ, 2, torch.device("cpu"))
        self.assertEqual(inputs.shape, (2, SEQ))
        self.assertEqual(targets[0, -1], inputs[1, 0])
        self.assertEqual(targets[-1, -1], 3 * SEQ)
        torch.testing.assert_close(targets.flatten(), torch.arange(SEQ + 1, 3 * SEQ + 1))
        with self.assertRaises(ValueError):
            stream_batch(original[:-1], SEQ, 2, torch.device("cpu"))

    def test_split_verifies_declared_count_size_and_sha(self):
        binary = np.array([2, 7, 3], dtype=np.uint16).tobytes()
        entry = {"sha": hashlib.sha256(binary).hexdigest(), "n": 3}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.bin"
            path.write_bytes(binary)
            tokens, digest = read_split(path, entry, 3)
            np.testing.assert_array_equal(tokens, [2, 7, 3])
            self.assertEqual(digest, entry["sha"])
            self.assertFalse(tokens.flags.writeable)
            del tokens
            with self.assertRaisesRegex(ValueError, "entries"):
                read_split(path, {**entry, "n": 2}, 3)
            path.write_bytes(binary[::-1])
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                read_split(path, entry, 3)
            path.write_bytes(binary + binary)
            with self.assertRaisesRegex(ValueError, "entries"):
                read_split(path, entry, 3)

    def test_corpus_budgets_learning_rate_and_eval_panels(self):
        self.assertEqual(SPLIT_COUNTS["train"] * 2, 196608002)
        self.assertEqual(SPLIT_COUNTS["valid"] * 2, 524290)
        self.assertAlmostEqual(learning_rate(1), LR / 150)
        self.assertAlmostEqual(learning_rate(150), LR)
        self.assertAlmostEqual(learning_rate(1575), LR * 0.55)
        self.assertAlmostEqual(learning_rate(STEPS), LR * 0.1)
        self.assertEqual([validation_batches(step) for step in (0, 500, STEPS)], [2, 4, 32])


if __name__ == "__main__":
    unittest.main()
