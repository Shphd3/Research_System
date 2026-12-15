"""Diagnose cross-layer Key coordinates using held-out frozen queries."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analyze import BASE, SEED, bootstrap_rows, write_rows
from native import NativeForward, load_model, with_rope
from retrieval import choose_in, metadata


SOURCES = (3, 13)


def capture(rows, reader, model, batch_size):
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        length = max(len(row['ids']) for row in batch)
        ids = torch.tensor([row['ids'] + [model.config.eos_token_id] * (length - len(row['ids']))
                            for row in batch], device='cuda')
        reader.forward(ids)
        yield batch


def map_keys(x, y):
    center = x.mean(0)
    x = x - center
    gram = x.T @ x
    gram.flat[::len(gram) + 1] += np.trace(gram) / len(gram) * .1
    mean = y.mean(0)
    weight = np.linalg.solve(gram, x.T @ (y - mean))
    return weight.astype(np.float32), (mean - center @ weight).astype(np.float32)


@torch.inference_mode()
def run(args):
    rng = np.random.default_rng(SEED + 2)
    original = args.retrieval
    receipt = json.loads((original / 'retrieval_receipt.json').read_text())
    deep_layer, query_head = receipt['deep_head']
    rows = [json.loads(line) for line in (original / 'paired_prompts.jsonl').read_text().splitlines()]
    fits = [r for r in rows if r['split'] == 'fit' and r['gold_region'] == 0]
    tests = [r for r in rows if r['split'] == 'test']
    model, implementation = load_model(args.model)
    key_head = query_head // (model.config.num_attention_heads // model.config.num_key_value_heads)
    levels = (*SOURCES, deep_layer)
    with NativeForward(model, implementation) as reader:
        data = {layer: [] for layer in levels}
        tokens = []
        for docs in capture(fits, reader, model, args.batch):
            for row_index, doc in enumerate(docs):
                positions = sorted({p for span in doc['facts'] for p in span})
                tokens.extend(positions)
                for layer in levels:
                    data[layer].append(reader.pre_keys[layer][row_index, key_head, positions].float().cpu().numpy())
        data = {layer: np.concatenate(pieces).astype(np.float64) for layer, pieces in data.items()}
        positions = np.array(tokens)
        order = np.arange(len(positions))
        for p in np.unique(positions):
            same = np.flatnonzero(positions == p)
            order[same] = rng.permutation(same)
        targets = {'aligned': data[deep_layer], 'position_shuffle': data[deep_layer][order]}
        maps = {(layer, condition): tuple(torch.tensor(x, device='cuda') for x in map_keys(data[layer], out))
                for layer in SOURCES for condition, out in targets.items()}
        score_lists = {f'L{l}_{cond}': [] for l, cond in maps}
        for docs in capture(tests, reader, model, args.batch):
            pos = torch.tensor([row['positions'] for row in docs], device='cuda')
            row_index = torch.arange(len(docs), device='cuda')
            last = torch.tensor([len(row['ids']) - 1 for row in docs], device='cuda')
            q = reader.qkv[deep_layer][0][row_index, query_head, last].float()
            cos, sin = (x.expand(len(docs), -1, -1)[row_index[:, None], pos] for x in reader.rope)
            for (layer, condition), (weight, bias) in maps.items():
                k = reader.pre_keys[layer][row_index[:, None], key_head, pos].float()
                transformed = with_rope((k @ weight + bias).unsqueeze(1), cos, sin).squeeze(1)
                score = torch.einsum('bd,bnd->bn', q, transformed) * model.config.head_dim ** -.5
                score_lists[f'L{layer}_{condition}'].append(score.cpu().numpy())
    scores = {key: np.concatenate(chunks) for key, chunks in score_lists.items()}
    targets, region, membership, _ = metadata(tests)
    with np.load(original / 'per_head_scores.npz') as native:
        scores.update({f'L{src}_raw': native[f'direct_l{src}'][:, deep_layer, query_head] for src in SOURCES})
        scores['native'] = native['native'][:, deep_layer, query_head]
        coarse_layer, coarse_head = receipt['group_head']
        predicted_region = native['semantic'][:, coarse_layer, coarse_head].argmax(-1)
    valid = membership == predicted_region[:, None]
    oracle = membership == region[:, None]
    predictions = {name: a.argmax(-1) for name, a in scores.items()}
    predictions['predicted_region_then_deep_fine'] = choose_in(scores['native'], valid)
    predictions['gold_region_then_deep_fine'] = choose_in(scores['native'], oracle)
    accuracy = {name: guess == targets for name, guess in predictions.items()}
    result = []
    for method, correct in accuracy.items():
        paired = correct.reshape(-1, 2)
        mean, lo, hi = bootstrap_rows(paired.mean(1), rng)
        result.append(dict(method=method, queries=len(correct), accuracy=mean, lo=lo, hi=hi,
                           both_contexts=float(paired.prod(1).mean())))
    write_rows(args.output / 'readout.csv', result)
    comparisons = []
    for layer in SOURCES:
        for baseline in ('raw', 'position_shuffle'):
            paired = accuracy[f'L{layer}_aligned'].astype(float) - accuracy[f'L{layer}_{baseline}']
            mean, lo, hi = bootstrap_rows(paired.reshape(-1, 2).mean(1), rng)
            comparisons.append(dict(layer=layer, baseline=baseline, delta=mean, lo=lo, hi=hi))
    write_rows(args.output / 'paired_differences.csv', comparisons)
    np.savez_compressed(args.output / 'scores.npz', **scores)
    info = dict(paired_prompts=str(original / 'paired_prompts.jsonl'), fit_contexts=len(fits),
                fit_positions=len(positions), holdout_queries=len(tests), reader_layer=deep_layer,
                query_head=query_head, kv_head=key_head, source_layers=SOURCES, ridge_relative_strength=.1)
    (args.output / 'alignment_receipt.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('retrieval', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=Path, default=BASE)
    parser.add_argument('--batch', type=int, default=16)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args)
