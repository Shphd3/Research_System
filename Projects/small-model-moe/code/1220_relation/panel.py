"""P0 paired, factorial prize retrieval. Only the supplied tokenizer is needed."""
import argparse
from itertools import product
import json
from pathlib import Path
import random

from tokenizers import Tokenizer


SEED = 122014
GROUPS = 96
NAMES = ("Mike John Alex Tom Jack Mark David Paul Kate Mary Jane Sam Alice Bob Anna "
         "Ben Kim Dan Matt Joe Jim Chris Michael Sarah James Peter Harry Henry George Max Jake Gary").split()
COLORS = "red blue green white black orange pink gold gray brown yellow purple".split()
ITEMS = ("key coin book ring stone map pen cup watch toy bell ball card hat brush "
         "ticket shell camera knife clock phone letter apple bottle candle button flower pencil").split()


def factors():
    return product(range(2), (1, 2, 3), range(2), range(2), range(2), range(2))


def group(rng, tok, g):
    persons = rng.sample(NAMES, 2)
    colors = rng.sample(COLORS, 4)
    boxes, bags = colors[:2], colors[2:]
    prizes = rng.sample(ITEMS, 2)
    first = [rng.getrandbits(1) for _ in range(3)]
    order = [(i, 1-i) for i in first]

    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids

    labels = []
    for prize in prizes:
        token, = ids(' ' + prize)
        labels.append(token)
    assert labels[0] != labels[1]

    for style, k, ask, a, b, c in factors():
        owners = {persons[i]: boxes[i ^ a] for i in order[0]}
        enclosed = {boxes[i]: bags[i ^ b] for i in order[1]}
        contents = {bags[i]: prizes[i ^ c] for i in order[2]}
        sentences = [f"{n} chose the {x} box." for n, x in owners.items()]
        sentences += [f"The {x} box contains the {y} bag." for x, y in enclosed.items()]
        sentences += [(f"The prize in the {y} bag is the {z}." if style == 0
                       else f"The {y} bag holds the {z}.") for y, z in contents.items()]
        if k == 1:
            subject, bag = f"the {bags[ask]} bag", bags[ask]
        elif k == 2:
            subject, bag = f"the {boxes[ask]} box", enclosed[boxes[ask]]
        else:
            subject, bag = f"{persons[ask]}'s box", enclosed[owners[persons[ask]]]
        ans = prizes.index(contents[bag])
        text = ' '.join(sentences) + f"\nThe prize in {subject} is the"
        seq = ids(text)
        for prize, label in zip(prizes, labels):
            assert ids(text + ' ' + prize) == seq + [label]
        yield dict(g=g, style=style, k=k, ask=ask, a=a, b=b, c=c, text=text,
                   ids=seq, labels=labels, ans=ans)


def make_panel(tok, groups=GROUPS):
    rng = random.Random(SEED)
    seen = set()
    lengths = {}
    rows = []
    for g in range(groups):
        block = dict(zip(factors(), group(rng, tok, g), strict=True))
        for (style, k, ask, a, b, c), row in block.items():
            assert row['text'] not in seen
            seen.add(row['text'])
            seq = row['ids']
            assert lengths.setdefault(style, len(seq)) == len(seq) <= 256
            assert row['ans'] == ask ^ (a if k >= 3 else 0) ^ (b if k >= 2 else 0) ^ c
            for j in range(3):
                edges = [a, b, c]
                edges[j] ^= 1
                other = block[(style, k, ask, *edges)]
                assert other['labels'] == row['labels']
                assert other['ans'] == row['ans'] ^ int(j >= 3-k)
                assert other['text'].split('\n')[1] == row['text'].split('\n')[1]
                changes = [(x, y) for x, y in zip(seq, other['ids'], strict=True) if x != y]
                assert len(changes) == 2 and changes[0] == changes[1][::-1]
            rows.append(dict(id=len(rows), **row))
    assert len(rows) == groups * 96
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    rows = make_panel(Tokenizer.from_file(args.tokenizer))
    with args.out.open('x', encoding='utf-8') as f:
        for row in rows:
            print(json.dumps(row, separators=(',', ':')), file=f)
    print('rows', len(rows), 'prompt tokens by style',
          {row['style']: len(row['ids']) for row in rows})


if __name__ == '__main__':
    main()
