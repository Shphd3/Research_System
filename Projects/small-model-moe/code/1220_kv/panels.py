"""Build disjoint same-document DCLM panels from one Zstandard JSONL stream."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import platform
import re
import sys
from typing import NamedTuple

import numpy as np
import tokenizers
import zstandard
from tokenizers import Tokenizer


GROUPS = (('train', 8192), ('fit', 256), ('dev', 128), ('select', 256),
          ('test', 1024), ('long', 512))
LENGTH = 512
LONG_LENGTH = 1024
TEXT_LIMIT = 4096
HASH_LIMIT = 256
WHITESPACE = re.compile(r'\s+')


class Panel(NamedTuple):
    gemma: np.ndarray
    gpt: np.ndarray
    records: list


def build_panels(lines, gemma, remap, gpt, groups=GROUPS):
    """Consume physical JSONL lines until all group quotas are filled."""
    source = enumerate(lines, start=1)
    seen = set()
    panels = {}
    counts = dict(lines_read=0, empty=0, duplicate=0, too_short=0, too_short_long=0)
    for name, quota in groups:
        gpt_length = LONG_LENGTH if name == 'long' else LENGTH
        gemma_rows = np.empty((quota, LENGTH), dtype=np.uint16)
        gpt_rows = np.empty((quota, gpt_length), dtype=np.int64)
        records = []
        for line_no, line in source:
            counts['lines_read'] += 1
            text = json.loads(line)['text'][:TEXT_LIMIT]
            prefix = WHITESPACE.sub('', text).casefold()[:HASH_LIMIT]
            if not prefix:
                counts['empty'] += 1
                continue
            digest = hashlib.sha256(prefix.encode('utf-8')).hexdigest()
            if digest in seen:
                counts['duplicate'] += 1
                continue
            seen.add(digest)

            gemma_ids = gemma.encode(text, add_special_tokens=False).ids
            if len(gemma_ids) < LENGTH:
                counts['too_short'] += 1
                continue
            gpt_ids = gpt.encode(text, add_special_tokens=False).ids
            if len(gpt_ids) < LENGTH:
                counts['too_short'] += 1
                continue
            if len(gpt_ids) < gpt_length:
                counts['too_short_long'] += 1
                continue

            row = len(records)
            gemma_rows[row] = remap[[2, *gemma_ids[:LENGTH - 1]]]
            gpt_rows[row] = gpt_ids[:gpt_length]
            records.append({'line_no': line_no, 'sha256': digest, 'text': text})
            if len(records) == quota:
                break
        else:
            raise ValueError(f'Insufficient eligible documents for {name}: {len(records)}/{quota} after {counts["lines_read"]} lines')
        panels[name] = Panel(gemma_rows, gpt_rows, records)
    return panels, counts


def save_panels(out, panels, counts, command):
    out.mkdir()
    for name, panel in panels.items():
        np.save(out / f'{name}_160.npy', panel.gemma)
        np.save(out / f'{name}_384.npy', panel.gpt)
        with (out / f'{name}.jsonl').open('w', encoding='utf-8') as stream:
            for record in panel.records:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    stats = {
        'counts': {**counts, 'accepted': sum(len(panel.records) for panel in panels.values())},
        'groups': {name: len(panel.records) for name, panel in panels.items()},
        'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                     'tokenizers': tokenizers.__version__, 'zstandard': zstandard.__version__},
        'command': command,
    }
    (out / 'stats.json').write_text(json.dumps(stats, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--gemma', type=Path, required=True)
    parser.add_argument('--remap', type=Path, required=True)
    parser.add_argument('--gpt', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    gemma = Tokenizer.from_file(str(args.gemma))
    gpt = Tokenizer.from_file(str(args.gpt))
    remap = np.load(args.remap)
    with args.raw.open('rb') as raw:
        with zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True) as reader:
            with io.TextIOWrapper(reader, encoding='utf-8', newline='\n') as lines:
                panels, counts = build_panels(lines, gemma, remap, gpt)
    save_panels(args.out, panels, counts, sys.argv)


if __name__ == '__main__':
    main()
