import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from panels import GROUPS, build_panels, save_panels


class StubTokenizer:
    def __init__(self, lengths, token_id):
        self.lengths = lengths
        self.token_id = token_id
        self.calls = []

    def encode(self, text, *, add_special_tokens):
        self.calls.append((text, add_special_tokens))
        return SimpleNamespace(ids=[self.token_id] * self.lengths[text[0]])


def jsonl(text):
    return json.dumps({'text': text}, ensure_ascii=False) + '\n'


class PanelsTests(unittest.TestCase):
    def test_group_order_dedup_lengths_bos_and_saved_schema(self):
        first = 'A ß' + 'x' * 4200
        duplicate = 'a\tSS\u2003' + 'x' * 260 + 'different tail'
        texts = [' \t\n\u2003', first, duplicate, 'b short Gemma', 'c short GPT',
                 'd fit', 'e dev', 'f select', 'g test', 'h too short for long', 'i long']
        lines = iter([*(jsonl(text) for text in texts), 'unread invalid JSON\n'])
        gemma = StubTokenizer(dict(A=512, b=511, c=512, d=512, e=513, f=512,
                                   g=512, h=512, i=512), token_id=3)
        gpt = StubTokenizer(dict(A=512, c=511, d=512, e=512, f=512, g=512,
                                 h=1023, i=1024), token_id=42)
        remap = np.array([0, 1, 23, 0], dtype=np.int64)
        groups = tuple((name, 1) for name, _ in GROUPS)
        panels, counts = build_panels(lines, gemma, remap, gpt, groups)
        self.assertEqual(next(lines), 'unread invalid JSON\n')
        self.assertEqual(tuple(panels), tuple(name for name, _ in groups))
        self.assertEqual(counts, dict(lines_read=11, empty=1, duplicate=1,
                                      too_short=2, too_short_long=1))
        self.assertEqual([panel.records[0]['line_no'] for panel in panels.values()],
                         [2, 6, 7, 8, 9, 11])
        self.assertEqual(panels['train'].records, [{
            'line_no': 2,
            'sha256': hashlib.sha256(('ass' + 'x' * 253).encode('utf-8')).hexdigest(),
            'text': first[:4096],
        }])
        self.assertEqual(gemma.calls[0], (first[:4096], False))
        self.assertEqual(gpt.calls[0], (first[:4096], False))
        self.assertTrue(all(not special for _, special in gemma.calls + gpt.calls))
        for name, panel in panels.items():
            self.assertEqual(panel.gemma.shape, (1, 512))
            self.assertEqual(panel.gemma.dtype, np.uint16)
            self.assertEqual(panel.gemma[0, 0], 23)
            np.testing.assert_array_equal(panel.gemma[0, 1:], np.zeros(511, dtype=np.uint16))
            expected_length = 1024 if name == 'long' else 512
            np.testing.assert_array_equal(panel.gpt, np.full((1, expected_length), 42))

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'panels'
            command = ['panels.py', '--out', str(out)]
            save_panels(out, panels, counts, command)
            for name, panel in panels.items():
                np.testing.assert_array_equal(np.load(out / f'{name}_160.npy'), panel.gemma)
                np.testing.assert_array_equal(np.load(out / f'{name}_384.npy'), panel.gpt)
                records = (out / f'{name}.jsonl').read_text(encoding='utf-8').splitlines()
                self.assertEqual([json.loads(line) for line in records], panel.records)
            stats = json.loads((out / 'stats.json').read_text(encoding='utf-8'))
            self.assertEqual(stats['counts'], {**counts, 'accepted': 6})
            self.assertEqual(stats['groups'], dict(groups))
            self.assertEqual(stats['command'], command)
            self.assertEqual(set(stats['versions']), {'python', 'numpy', 'tokenizers', 'zstandard'})

    def test_exhaustion_raises_for_first_unfilled_group(self):
        gemma = StubTokenizer({'a': 512}, token_id=3)
        gpt = StubTokenizer({'a': 512}, token_id=42)
        with self.assertRaisesRegex(ValueError, 'fit: 0/1 after 2 lines'):
            build_panels([jsonl('abc'), jsonl('A B C')], gemma, np.arange(4), gpt,
                         (('train', 1), ('fit', 1)))


if __name__ == '__main__':
    unittest.main()
