"""No model inference. Parse each displayed question without using the factorial key."""
from collections import Counter
import os
from pathlib import Path
import re
import unittest

from tokenizers import Tokenizer
from panel import make_panel


TOKENIZER = Path(os.environ.get('P0_TOKENIZER',
    '/data/250010109/MoE_Router/experiments/1219_loop/hrj/gpt2-tokenizer.json'))


def solve(text):
    context, query = text.split('\n')
    names = dict(re.findall(r"(\w+) chose the (\w+) box\.", context))
    boxes = dict(re.findall(r"The (\w+) box contains the (\w+) bag\.", context))
    bags = dict(re.findall(r"The (?:prize in the )?(\w+) bag (?:is|holds) the (\w+)\.", context))
    for mapping in (names, boxes, bags):
        assert len(mapping) == len(set(mapping.values())) == 2
    assert set(names.values()) == set(boxes)
    assert set(boxes.values()) == set(bags)
    assert not set(boxes).intersection(bags)
    who, color, unit = re.fullmatch(
        r"The prize in (?:(\w+)'s box|the (\w+) (box|bag)) is the", query).groups()
    if who:
        return 3, bags[boxes[names[who]]]
    if unit == "box":
        return 2, bags[boxes[color]]
    return 1, bags[color]


class TestPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizer.from_file(str(TOKENIZER))
        cls.rows = make_panel(cls.tok)

    def test_answers_from_plain_english(self):
        for i, row in enumerate(self.rows):
            self.assertEqual(i, row['id'])
            k, prize = solve(row['text'])
            self.assertEqual(k, row['k'])
            self.assertEqual([row['labels'][row['ans']]],
                             self.tok.encode(" " + prize, add_special_tokens=False).ids)
            self.assertEqual(self.tok.decode(row['ids']), row['text'])

    def test_balanced_and_reproducible(self):
        self.assertEqual(len(self.rows), 9216)
        self.assertEqual(make_panel(self.tok, groups=2), self.rows[:192])
        counts = Counter((r['g'], r['style'], r['k'], r['ask'], r['ans']) for r in self.rows)
        self.assertEqual(set(counts.values()), {4})
        self.assertEqual({(r['style'], len(r['ids'])) for r in self.rows}, {(0, 57), (1, 51)})
        self.assertEqual(len({tuple(r['ids']) for r in self.rows}), 9216)


if __name__ == '__main__':
    unittest.main()
