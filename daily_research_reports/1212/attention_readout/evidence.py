"""Read saved native outputs, reproduce the published cross-tabs and select the jacket pair."""
import hashlib
import json
from pathlib import Path

import numpy as np

root = Path('/data/250010109/MoE_Router/experiments/1212_representation_geometry')
files = ('inputs/stories.jsonl', 'full/stories.npz', 'full/receipt.json', 'analysis/paired_read.json')
hashes = dict(line.split(maxsplit=1)[::-1] for line in (root / 'SHA256SUMS').read_text().splitlines())
for file in files:
    if hashlib.sha256((root / file).read_bytes()).hexdigest() != hashes[file]:
        raise ValueError(f'Changed input: {file}')

receipt = json.loads((root / files[2]).read_text())
config = json.loads((Path(receipt['model']) / 'config.json').read_text())
dims = ['hidden_size', 'num_attention_heads', 'num_key_value_heads', 'head_dim',
        'vocab_size', 'num_hidden_layers', 'tie_word_embeddings']
if [config[k] for k in dims] != [1024, 16, 8, 128, 151936, 28, True] or receipt['interventions']:
    raise ValueError('Check model diagram against the run')
rows = [json.loads(line) for line in (root / files[0]).read_text().splitlines()]
with np.load(root / files[1]) as data:
    scores = data['qk'][:, 19, 4].astype(float)
    logits, top = data['logits'].astype(float), data['top']

published = json.loads((root / files[3]).read_text())
counts = {}
for style in ('name', 'use'):
    matrix = np.zeros((2, 2), dtype=int)
    families = set()
    for i, row in enumerate(rows):
        if row['family'] < 0 or row['style'] != style:
            continue
        families.add(row['family'])
        q = row['query']
        located = scores[i, q] > np.delete(scores[i], q).max()
        correct = top[i] == row['cids'][row['answer']]
        matrix[int(located), int(correct)] += 1
    counts[style] = matrix.tolist()
    key = 'joint_counts_rows_head_miss_hit_columns_open_miss_hit'
    if counts[style] != published[style][key] or len(families) != 128 or matrix.sum() != 2048:
        raise ValueError(f'Comparison differs from the published result: {style}')

pair = []
for i in (4, 6):
    r = rows[i]
    if (r['family'], r['style'], r['query'], r['positions'], len(r['ids']), r['colors']) != (
            -1, 'name', 1, [6, 15, 24, 33], 50, ['red', 'blue', 'green', 'yellow']):
        raise ValueError(f'Check illustration labels on prompt {i}')
    colors = [r['colors'][r['cids'].index(r['ids'][p])] for p in r['positions']]
    if colors[1] != r['colors'][r['answer']] or scores[i].argmax() != 1:
        raise ValueError('Check alignment of position and answer')
    pair.append(dict(id=i, text=r['text'], colors=colors, scores=scores[i].tolist(),
                     logits=logits[i].tolist(), answer=r['colors'][r['cids'].index(top[i])]))
if [j for j in range(50) if rows[4]['ids'][j] != rows[6]['ids'][j]] != [15, 33]:
    raise ValueError('Unmatched example')
print(json.dumps(dict(pair=pair, counts=counts, hashes={f: hashes[f] for f in files})))
